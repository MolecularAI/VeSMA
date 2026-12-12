"""Molecule batch protocol, chunked encoding monoid, and CPU/RDKit SMILES batch encoders.

A :class:`MoleculeBatch` is agnostic to streaming: it is an immutable batch of molecules
supporting ``len(batch)`` and projection ``batch[selector]``. Large catalogues stream through
``Iterator[ParsedBatch[B]]`` chunks and fold into one compact :class:`EncodedBatch` via the
:func:`merge_encoded` monoid.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Generic, Protocol, TypeVar, cast

import numpy as np

from .circularfp import CircularFingerprintConfig, cmol_circular_fingerprint_words
from .cmol import CMol
from .cmol_builder import cmol_from_seed
from .identity import WlToken, mol_seed_from_smiles
from .keyer import batch_keyer, rdkit_smiles_keyer, short_ring_wl_keyer
from .matcher import K, M
from .parallel import (
    effective_n_jobs,
    parallel_map_chunks,
    resolve_n_jobs,
)
from .processing import MoleculeProcessing

B = TypeVar("B")
K2 = TypeVar("K2")

__all__ = [
    "ATOM_CAP_REFUSAL",
    "CPU_BATCH_MIN_PARALLEL_ROWS",
    "EncodedBatch",
    "MoleculeBatch",
    "ParsedBatch",
    "SmilesEncoder",
    "concat_object_batches",
    "empty_encoded",
    "encode_chunk",
    "encode_smiles_chunks",
    "encode_smiles_cpu",
    "encode_smiles_rdkit",
    "intersect_encoded",
    "merge_encoded",
    "object_mol_array",
    "overlay_encoded",
    "parse_smiles_chunk_cpu",
    "parse_smiles_chunk_rdkit",
    "with_overflow_fallback",
]

CPU_BATCH_MIN_PARALLEL_ROWS = 512
ATOM_CAP_REFUSAL = "AtomCapExceeded"


def empty_indices() -> np.ndarray:
    return np.zeros(0, dtype=np.int32)


class MoleculeBatch(Protocol[M]):
    """A backend-agnostic batch of molecules supporting length and projection/selection."""

    def __len__(self) -> int: ...

    def __getitem__(self, selector: Any) -> MoleculeBatch[M]: ...


def object_mol_array(items: Sequence[M]) -> MoleculeBatch[M]:
    """Pack molecule objects into a 1-D object array supporting bool/int/slice selection."""
    array = np.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        array[index] = item
    return cast(MoleculeBatch[M], array)


def concat_object_batches(parts: Sequence[MoleculeBatch[M]]) -> MoleculeBatch[M]:
    """Join object-array batches end to end."""
    if not parts:
        return cast(MoleculeBatch[M], np.empty(0, dtype=object))
    return cast(MoleculeBatch[M], np.concatenate([cast(Any, part) for part in parts]))


@dataclass(frozen=True)
class ParsedBatch(Generic[B]):
    """One chunk of parsed molecules aligned back to its input SMILES by index arrays.

    ``batch`` holds only accepted molecules (no sentinel slots) so downstream matchers,
    keyers, and GPU fingerprint scans never handle dummy rows. ``kept_indices`` aligns
    every accepted row back to the caller's input sequence; ``failed_indices`` and
    ``overflow_indices`` identify refused and atom-cap-exceeded rows respectively.
    """

    batch: B
    kept_indices: np.ndarray  # (len(batch),) int32
    failed_indices: np.ndarray  # (row_count - len(batch),) int32
    overflow_indices: np.ndarray  # subset of failed_indices due to device atom cap
    row_count: int
    refusals: dict[str, int]


@dataclass(frozen=True)
class EncodedBatch(Generic[K]):
    """Compact encoded catalogue: keys and packed fingerprints aligned to input SMILES.

    ``kept_indices`` records the exact position in the input SMILES sequence for every
    accepted row, enabling head-to-head toolkit intersection, zero-rekey provenance
    lookup, and optional fallback patching of ``overflow_indices``.
    """

    keys: tuple[K, ...]
    fingerprints: np.ndarray  # (N_kept, n_bits // 64) uint64
    kept_indices: np.ndarray  # (N_kept,) int32
    row_count: int
    refusals: dict[str, int]
    overflow_indices: np.ndarray = field(default_factory=empty_indices)

    @property
    def refused(self) -> int:
        return sum(self.refusals.values())


type SmilesEncoder = Callable[
    [Sequence[str], CircularFingerprintConfig, int | None],
    EncodedBatch[WlToken],
]


def empty_encoded(n_bits: int) -> EncodedBatch[Any]:
    """Identity element of :func:`merge_encoded` for ``n_bits``-wide packed fingerprints."""
    return EncodedBatch(
        keys=(),
        fingerprints=np.zeros((0, n_bits // 64), dtype=np.uint64),
        kept_indices=empty_indices(),
        row_count=0,
        refusals={},
        overflow_indices=empty_indices(),
    )


def merge_encoded(
    parts: Iterable[EncodedBatch[K]],
    *,
    n_bits: int | None = None,
) -> EncodedBatch[K]:
    """Monoid fold: concatenate encoded chunks or files in order, shifting index arrays."""
    part_list = list(parts)
    refusals: Counter[str] = Counter()
    kept_parts: list[np.ndarray] = []
    fp_parts: list[np.ndarray] = []
    overflow_parts: list[np.ndarray] = []
    keys: list[K] = []
    offset = 0
    width = n_bits // 64 if n_bits is not None else None

    for part in part_list:
        if width is None and part.fingerprints.ndim == 2:
            width = int(part.fingerprints.shape[1])
        refusals.update(part.refusals)
        if part.keys:
            keys.extend(part.keys)
            fp_parts.append(part.fingerprints)
            kept_parts.append(part.kept_indices.astype(np.int32) + np.int32(offset))
        if part.overflow_indices.size:
            overflow_parts.append(
                part.overflow_indices.astype(np.int32) + np.int32(offset)
            )
        offset += part.row_count

    fp_width = width if width is not None else 0
    return EncodedBatch(
        keys=tuple(keys),
        fingerprints=(
            np.concatenate(fp_parts)
            if fp_parts
            else np.zeros((0, fp_width), dtype=np.uint64)
        ),
        kept_indices=np.concatenate(kept_parts) if kept_parts else empty_indices(),
        row_count=offset,
        refusals=dict(refusals),
        overflow_indices=(
            np.concatenate(overflow_parts) if overflow_parts else empty_indices()
        ),
    )


def overlay_encoded(
    base: EncodedBatch[K],
    patch: EncodedBatch[K],
    patch_indices: np.ndarray,
    *,
    replaced_reason: str | None = None,
) -> EncodedBatch[K]:
    """Overlay a retry pass over ``patch_indices`` back into ``base`` in sorted row order."""
    if patch.row_count != int(patch_indices.size):
        raise ValueError(
            f"patch row_count {patch.row_count} != len(patch_indices) {patch_indices.size}."
        )
    if not patch_indices.size:
        return base

    refusals = Counter(base.refusals)
    if replaced_reason is not None:
        remaining = refusals.get(replaced_reason, 0) - int(patch_indices.size)
        if remaining > 0:
            refusals[replaced_reason] = remaining
        else:
            refusals.pop(replaced_reason, None)
    refusals.update(patch.refusals)

    patch_set = set(patch_indices.tolist())
    remaining_overflow = np.asarray(
        [i for i in base.overflow_indices.tolist() if i not in patch_set],
        dtype=np.int32,
    )
    if patch.overflow_indices.size:
        mapped_overflow = patch_indices[patch.overflow_indices].astype(
            np.int32, copy=False
        )
        remaining_overflow = np.sort(
            np.concatenate([remaining_overflow, mapped_overflow])
        )

    if not patch.keys:
        return EncodedBatch(
            keys=base.keys,
            fingerprints=base.fingerprints,
            kept_indices=base.kept_indices,
            row_count=base.row_count,
            refusals=dict(refusals),
            overflow_indices=remaining_overflow,
        )

    mapped_kept = patch_indices[patch.kept_indices].astype(np.int32, copy=False)
    if not base.keys:
        return EncodedBatch(
            keys=patch.keys,
            fingerprints=patch.fingerprints,
            kept_indices=mapped_kept,
            row_count=base.row_count,
            refusals=dict(refusals),
            overflow_indices=remaining_overflow,
        )

    combined_kept = np.concatenate([base.kept_indices, mapped_kept])
    order = np.argsort(combined_kept, kind="stable")
    combined_keys = (*base.keys, *patch.keys)
    combined_fps = np.concatenate([base.fingerprints, patch.fingerprints])
    return EncodedBatch(
        keys=tuple(combined_keys[int(i)] for i in order),
        fingerprints=combined_fps[order],
        kept_indices=combined_kept[order],
        row_count=base.row_count,
        refusals=dict(refusals),
        overflow_indices=remaining_overflow,
    )


def intersect_encoded(
    left: EncodedBatch[K],
    right: EncodedBatch[K2],
) -> tuple[EncodedBatch[K], EncodedBatch[K2]]:
    """Restrict two encoded batches built over the same SMILES rows to common kept rows."""
    if left.row_count != right.row_count:
        raise ValueError(
            f"cannot intersect stocks of different row counts: "
            f"{left.row_count} vs {right.row_count}."
        )
    common = np.intersect1d(left.kept_indices, right.kept_indices, assume_unique=True)
    if not common.size:
        raise ValueError("no stock row could be read by both toolkits.")

    left_pos = np.searchsorted(left.kept_indices, common)
    right_pos = np.searchsorted(right.kept_indices, common)
    common_i32 = common.astype(np.int32, copy=False)

    merged_refusals: Counter[str] = Counter(left.refusals)
    extra_right_refusals = len(left.kept_indices) - int(common.size)
    if extra_right_refusals > 0:
        if len(right.refusals) == 1:
            only_reason = next(iter(right.refusals))
            merged_refusals[only_reason] += extra_right_refusals
        else:
            merged_refusals["SecondaryToolkitRefusal"] += extra_right_refusals

    left_kept = EncodedBatch(
        keys=tuple(left.keys[int(i)] for i in left_pos),
        fingerprints=left.fingerprints[left_pos],
        kept_indices=common_i32,
        row_count=left.row_count,
        refusals=dict(merged_refusals),
    )
    right_kept = EncodedBatch(
        keys=tuple(right.keys[int(i)] for i in right_pos),
        fingerprints=right.fingerprints[right_pos],
        kept_indices=common_i32,
        row_count=right.row_count,
        refusals=dict(merged_refusals),
    )
    return left_kept, right_kept


def with_overflow_fallback(
    primary: SmilesEncoder,
    fallback: SmilesEncoder,
) -> SmilesEncoder:
    """Compose a capped GPU encoder with a CPU retry pass over ``overflow_indices`` only."""

    def encode(
        smiles: Sequence[str],
        config: CircularFingerprintConfig = CircularFingerprintConfig(),
        n_jobs: int | None = None,
    ) -> EncodedBatch[WlToken]:
        result = primary(smiles, config, n_jobs)
        if not result.overflow_indices.size:
            return result
        overflow_smiles = tuple(smiles[int(i)] for i in result.overflow_indices)
        patch = fallback(overflow_smiles, config, n_jobs)
        return overlay_encoded(
            result,
            patch,
            result.overflow_indices,
            replaced_reason=ATOM_CAP_REFUSAL,
        )

    return encode


def encode_chunk(
    parsed: ParsedBatch[B],
    *,
    key: Callable[[B], Sequence[K]],
    fingerprint: Callable[[B], np.ndarray],
    n_bits: int,
) -> EncodedBatch[K]:
    """Encode one :class:`ParsedBatch` using backend-supplied batch keyer and fingerprinter."""
    width = n_bits // 64
    if not parsed.kept_indices.size:
        return EncodedBatch(
            keys=(),
            fingerprints=np.zeros((0, width), dtype=np.uint64),
            kept_indices=empty_indices(),
            row_count=parsed.row_count,
            refusals=dict(parsed.refusals),
            overflow_indices=parsed.overflow_indices,
        )
    keys = tuple(key(parsed.batch))
    fps = fingerprint(parsed.batch)
    return EncodedBatch(
        keys=keys,
        fingerprints=fps,
        kept_indices=parsed.kept_indices,
        row_count=parsed.row_count,
        refusals=dict(parsed.refusals),
        overflow_indices=parsed.overflow_indices,
    )


def encode_smiles_chunks(
    smiles: Sequence[str],
    worker: Callable[[tuple[str, ...]], EncodedBatch[K]],
    *,
    n_bits: int,
    n_jobs: int | None,
    max_chunk_size: int = 4096,
) -> EncodedBatch[K]:
    """Run ``worker`` over ``smiles`` (in parallel when worthwhile) and fold via :func:`merge_encoded`."""
    row_count = len(smiles)
    if row_count == 0:
        return empty_encoded(n_bits)
    jobs = resolve_n_jobs(n_jobs)
    if jobs == 1 or row_count < CPU_BATCH_MIN_PARALLEL_ROWS:
        return worker(tuple(smiles))
    chunk_size = max(
        1, min(max_chunk_size, -(-row_count // (effective_n_jobs(jobs) * 4)))
    )
    parts = parallel_map_chunks(worker, smiles, n_jobs=jobs, chunk_size=chunk_size)
    return merge_encoded(parts, n_bits=n_bits)


# --------------------------------------------------------------------------- CPU VeSMA batch


def parse_smiles_chunk_cpu(
    chunk: tuple[str, ...],
    *,
    processing: MoleculeProcessing = MoleculeProcessing.STOCK,
) -> ParsedBatch[MoleculeBatch[CMol]]:
    """Parse one SMILES chunk into a CPU :class:`MoleculeBatch` of :class:`CMol`."""
    mols: list[CMol] = []
    kept: list[int] = []
    failed: list[int] = []
    refusals: Counter[str] = Counter()

    for idx, smiles in enumerate(chunk):
        try:
            seed = mol_seed_from_smiles(smiles)
            mols.append(cmol_from_seed(seed, processing=processing))
            kept.append(idx)
        except Exception as exc:  # noqa: BLE001 - refusal reason is data
            refusals[type(exc).__name__] += 1
            failed.append(idx)

    return ParsedBatch(
        batch=object_mol_array(mols),
        kept_indices=np.asarray(kept, dtype=np.int32),
        failed_indices=np.asarray(failed, dtype=np.int32),
        overflow_indices=empty_indices(),
        row_count=len(chunk),
        refusals=dict(refusals),
    )


def cpu_cmol_fingerprints(
    batch: MoleculeBatch[CMol],
    config: CircularFingerprintConfig,
) -> np.ndarray:
    mols = cast(Sequence[CMol], batch)
    if not len(mols):
        return np.zeros((0, config.n_bits // 64), dtype=np.uint64)
    return np.stack([cmol_circular_fingerprint_words(mol, config) for mol in mols])


def cpu_encode_chunk(
    chunk: tuple[str, ...],
    config: CircularFingerprintConfig,
    processing: MoleculeProcessing,
) -> EncodedBatch[WlToken]:
    parsed = parse_smiles_chunk_cpu(chunk, processing=processing)
    wl_batch_key = cast(
        Callable[[MoleculeBatch[CMol]], list[WlToken]],
        batch_keyer(short_ring_wl_keyer),
    )
    return encode_chunk(
        parsed,
        key=wl_batch_key,
        fingerprint=partial(cpu_cmol_fingerprints, config=config),
        n_bits=config.n_bits,
    )


def encode_smiles_cpu(
    smiles: Sequence[str],
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    n_jobs: int | None = None,
    *,
    processing: MoleculeProcessing = MoleculeProcessing.STOCK,
) -> EncodedBatch[WlToken]:
    """Encode SMILES to VeSMA WL keys and circular fingerprints on CPU via ``spawn`` workers."""
    worker = partial(cpu_encode_chunk, config=config, processing=processing)
    return encode_smiles_chunks(
        smiles,
        worker,
        n_bits=config.n_bits,
        n_jobs=n_jobs,
        max_chunk_size=4096,
    )


# --------------------------------------------------------------------------- RDKit batch


def parse_smiles_chunk_rdkit(
    chunk: tuple[str, ...],
) -> ParsedBatch[MoleculeBatch[Any]]:
    """Parse one SMILES chunk into a :class:`MoleculeBatch` of RDKit molecules."""
    from rdkit import Chem

    mols: list[Any] = []
    kept: list[int] = []
    failed: list[int] = []
    refusals: Counter[str] = Counter()

    for idx, smiles in enumerate(chunk):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                refusals["RdkitParseFailure"] += 1
                failed.append(idx)
                continue
            mols.append(mol)
            kept.append(idx)
        except Exception as exc:  # noqa: BLE001 - refusal reason is data
            refusals[type(exc).__name__] += 1
            failed.append(idx)

    return ParsedBatch(
        batch=object_mol_array(mols),
        kept_indices=np.asarray(kept, dtype=np.int32),
        failed_indices=np.asarray(failed, dtype=np.int32),
        overflow_indices=empty_indices(),
        row_count=len(chunk),
        refusals=dict(refusals),
    )


def rdkit_encode_chunk(
    chunk: tuple[str, ...],
    n_bits: int,
) -> EncodedBatch[str]:
    from .rdkit_fingerprints import packed_ecfp4_words

    parsed = parse_smiles_chunk_rdkit(chunk)
    rdkit_batch_key = cast(
        Callable[[MoleculeBatch[Any]], list[str]],
        batch_keyer(rdkit_smiles_keyer),
    )
    return encode_chunk(
        parsed,
        key=rdkit_batch_key,
        fingerprint=lambda batch: packed_ecfp4_words(
            cast(Sequence[Any], batch), n_bits=n_bits
        ),
        n_bits=n_bits,
    )


def encode_smiles_rdkit(
    smiles: Sequence[str],
    *,
    n_bits: int = 256,
    n_jobs: int | None = None,
) -> EncodedBatch[str]:
    """Encode SMILES to RDKit canonical SMILES keys and packed ECFP4 fingerprints."""
    worker = partial(rdkit_encode_chunk, n_bits=n_bits)
    return encode_smiles_chunks(
        smiles,
        worker,
        n_bits=n_bits,
        n_jobs=n_jobs,
        max_chunk_size=8192,
    )
