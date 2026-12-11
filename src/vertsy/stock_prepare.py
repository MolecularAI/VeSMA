"""Composable, backend-injected stock preparation for VeSMA and RDKit.

Separates *what* a prepared catalogue holds (:class:`PreparedStock`) from *where* perception,
keying, and fingerprinting execute (CPU process pool or Metal GPU pipeline). Both encoders
produce bit-for-bit identical keys, fingerprints, kept row indices, and refusal counts.
"""

from __future__ import annotations

import multiprocessing as mp
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Generic, TypeVar

import numpy as np

from vesma.circularfp import CircularFingerprintConfig, cmol_circular_fingerprint_words
from vesma.cmol_builder import cmol_from_seed
from vesma.identity import MolSeed, WlToken, mol_seed_from_smiles
from vesma.keyer import short_ring_wl_keyer
from vesma.limits import GPU_MATCH_ATOM_CAP
from vesma.metal_circularfp import (
    compute_circular_fingerprints_metal,
    metal_circularfp_available,
)
from vesma.metal_retro import (
    REJECTION_NONE,
    PackedSeedBatch,
    metal_perceive_batch,
    metal_wl_hash,
    pack_mol_seeds,
)
from vesma.parallel import (
    chunked,
    effective_n_jobs,
    parallel_map_chunks,
    resolve_n_jobs,
)
from vesma.processing import MoleculeProcessing

from .core import K

K2 = TypeVar("K2")

__all__ = [
    "PreparedStock",
    "StockEncoder",
    "default_vesma_stock_encoder",
    "encode_vesma_stock_cpu",
    "encode_vesma_stock_metal",
    "intersect_prepared_stocks",
    "merge_prepared_stocks",
    "prepare_rdkit_stock",
    "prepare_vesma_stock",
]

GPU_STOCK_CHUNK_ROWS = 4096
CPU_STOCK_MIN_PARALLEL_ROWS = 512

type StockEncoder = Callable[
    [Sequence[str], CircularFingerprintConfig, int | None],
    PreparedStock[WlToken],
]


@dataclass(frozen=True)
class PreparedStock(Generic[K]):
    """A single toolkit's prepared catalogue, aligned back to its input SMILES by ``kept_indices``.

    ``kept_indices`` records the exact position in the input SMILES sequence for every
    accepted row. That single ``int32`` vector enables:

    - pure head-to-head intersection across backends without re-parsing;
    - zero-rekey report provenance lookup that recovers every colliding SMILES/annotation
      (e.g. stereoisomers sharing a key) directly from the cached keys.
    """

    keys: tuple[K, ...]
    fingerprints: np.ndarray  # (N_kept, n_bits // 64) uint64
    kept_indices: np.ndarray  # (N_kept,) int32
    row_count: int
    refusals: dict[str, int]

    @property
    def refused(self) -> int:
        return sum(self.refusals.values())


def merge_prepared_stocks(parts: Sequence[PreparedStock[K]]) -> PreparedStock[K]:
    """Concatenate prepared stock parts in order, offsetting ``kept_indices`` to the union."""
    usable = [part for part in parts if part.keys]
    if not usable:
        raise ValueError("no stock row could be read.")

    refusals: Counter[str] = Counter()
    offsets: list[np.ndarray] = []
    offset = 0
    for part in parts:
        refusals.update(part.refusals)
        if part.keys:
            offsets.append(part.kept_indices.astype(np.int32) + np.int32(offset))
        offset += part.row_count

    return PreparedStock(
        keys=tuple(key for part in usable for key in part.keys),
        fingerprints=np.concatenate([part.fingerprints for part in usable]),
        kept_indices=np.concatenate(offsets),
        row_count=offset,
        refusals=dict(refusals),
    )


def intersect_prepared_stocks(
    left: PreparedStock[K],
    right: PreparedStock[K2],
) -> tuple[PreparedStock[K], PreparedStock[K2]]:
    """Restrict two prepared stocks built over the same SMILES rows to their common kept rows."""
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

    # Preserve exact partition invariant: len(common) + sum(merged_refusals) == row_count.
    # Rows dropped by `left` are counted in `left.refusals`; only rows accepted by `left`
    # and dropped by `right` contribute additional refusals.
    merged_refusals: Counter[str] = Counter(left.refusals)
    extra_right_refusals = len(left.kept_indices) - int(common.size)
    if extra_right_refusals > 0:
        if len(right.refusals) == 1:
            only_reason = next(iter(right.refusals))
            merged_refusals[only_reason] += extra_right_refusals
        else:
            merged_refusals["SecondaryToolkitRefusal"] += extra_right_refusals

    left_kept = PreparedStock(
        keys=tuple(left.keys[int(i)] for i in left_pos),
        fingerprints=left.fingerprints[left_pos],
        kept_indices=common_i32,
        row_count=left.row_count,
        refusals=dict(merged_refusals),
    )
    right_kept = PreparedStock(
        keys=tuple(right.keys[int(i)] for i in right_pos),
        fingerprints=right.fingerprints[right_pos],
        kept_indices=common_i32,
        row_count=right.row_count,
        refusals=dict(merged_refusals),
    )
    return left_kept, right_kept


# --------------------------------------------------------------------------- CPU VeSMA encoder


def cpu_vesma_chunk(
    chunk: tuple[str, ...],
    config: CircularFingerprintConfig,
) -> tuple[tuple[WlToken, ...], np.ndarray, np.ndarray, dict[str, int]]:
    keys: list[WlToken] = []
    fps: list[np.ndarray] = []
    kept: list[int] = []
    refusals: Counter[str] = Counter()

    for idx, smiles in enumerate(chunk):
        try:
            seed = mol_seed_from_smiles(smiles)
            molecule = cmol_from_seed(seed, processing=MoleculeProcessing.STOCK)
            keys.append(short_ring_wl_keyer(molecule))
            fps.append(cmol_circular_fingerprint_words(molecule, config))
            kept.append(idx)
        except Exception as exc:  # noqa: BLE001 - refusal reason is data
            refusals[type(exc).__name__] += 1

    width = config.n_bits // 64
    fp_arr = np.stack(fps) if fps else np.zeros((0, width), dtype=np.uint64)
    return tuple(keys), fp_arr, np.asarray(kept, dtype=np.int32), dict(refusals)


def encode_vesma_stock_cpu(
    smiles: Sequence[str],
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    n_jobs: int | None = None,
) -> PreparedStock[WlToken]:
    """Prepare VeSMA stock keys and circular fingerprints on CPU using ``spawn`` workers."""
    row_count = len(smiles)
    width = config.n_bits // 64
    if row_count == 0:
        return PreparedStock(
            keys=(),
            fingerprints=np.zeros((0, width), dtype=np.uint64),
            kept_indices=np.zeros(0, dtype=np.int32),
            row_count=0,
            refusals={},
        )

    jobs = resolve_n_jobs(n_jobs)
    worker = partial(cpu_vesma_chunk, config=config)
    if jobs == 1 or row_count < CPU_STOCK_MIN_PARALLEL_ROWS:
        keys, fps, kept, refusals = worker(tuple(smiles))
        if not keys:
            raise ValueError("no stock row could be read by VeSMA.")
        return PreparedStock(
            keys=keys,
            fingerprints=fps,
            kept_indices=kept,
            row_count=row_count,
            refusals=refusals,
        )

    chunk_size = max(1, min(4096, -(-row_count // (effective_n_jobs(jobs) * 4))))
    chunks = chunked(smiles, chunk_size)
    results = parallel_map_chunks(worker, smiles, n_jobs=jobs, chunk_size=chunk_size)

    all_keys: list[WlToken] = []
    all_fps: list[np.ndarray] = []
    all_kept: list[np.ndarray] = []
    refusals_total: Counter[str] = Counter()
    offset = 0
    for chunk_items, (c_keys, c_fps, c_kept, c_refusals) in zip(chunks, results):
        refusals_total.update(c_refusals)
        if c_keys:
            all_keys.extend(c_keys)
            all_fps.append(c_fps)
            all_kept.append(c_kept + np.int32(offset))
        offset += len(chunk_items)

    if not all_keys:
        raise ValueError("no stock row could be read by VeSMA.")
    return PreparedStock(
        keys=tuple(all_keys),
        fingerprints=np.concatenate(all_fps),
        kept_indices=np.concatenate(all_kept),
        row_count=row_count,
        refusals=dict(refusals_total),
    )


# --------------------------------------------------------------------------- Metal VeSMA encoder


@dataclass(frozen=True)
class ParsedSeedChunk:
    """One CPU-parsed chunk ready for Metal perception, plus any oversized CPU fallbacks."""

    row_count: int
    gpu_indices: np.ndarray  # (M,) int32 local indices within chunk
    gpu_batch: PackedSeedBatch
    gpu_smiles: tuple[
        str, ...
    ]  # aligned with gpu_indices, only read on rare GPU refusals
    fallback_indices: np.ndarray  # (F,) int32 local indices for >64-atom molecules
    fallback_keys: tuple[WlToken, ...]
    fallback_fps: np.ndarray
    parse_refusals: dict[str, int]


def parse_seed_chunk_for_gpu(
    chunk: tuple[str, ...],
    config: CircularFingerprintConfig,
) -> ParsedSeedChunk:
    """Parse SMILES -> MolSeed in a worker process, packing <=64-atom rows for Metal."""
    seeds: list[MolSeed] = []
    gpu_indices: list[int] = []
    gpu_smiles: list[str] = []
    fb_indices: list[int] = []
    fb_keys: list[WlToken] = []
    fb_fps: list[np.ndarray] = []
    refusals: Counter[str] = Counter()

    for idx, smiles in enumerate(chunk):
        try:
            seed = mol_seed_from_smiles(smiles)
        except Exception as exc:  # noqa: BLE001 - refusal reason is data
            refusals[type(exc).__name__] += 1
            continue

        if seed.atom_count <= GPU_MATCH_ATOM_CAP:
            seeds.append(seed)
            gpu_indices.append(idx)
            gpu_smiles.append(smiles)
        else:
            try:
                mol = cmol_from_seed(seed, processing=MoleculeProcessing.STOCK)
                fb_keys.append(short_ring_wl_keyer(mol))
                fb_fps.append(cmol_circular_fingerprint_words(mol, config))
                fb_indices.append(idx)
            except Exception as exc:  # noqa: BLE001 - refusal reason is data
                refusals[type(exc).__name__] += 1

    width = config.n_bits // 64
    return ParsedSeedChunk(
        row_count=len(chunk),
        gpu_indices=np.asarray(gpu_indices, dtype=np.int32),
        gpu_batch=pack_mol_seeds(seeds),
        gpu_smiles=tuple(gpu_smiles),
        fallback_indices=np.asarray(fb_indices, dtype=np.int32),
        fallback_keys=tuple(fb_keys),
        fallback_fps=(
            np.stack(fb_fps) if fb_fps else np.zeros((0, width), dtype=np.uint64)
        ),
        parse_refusals=dict(refusals),
    )


def cpu_refusal_name(smiles: str) -> str:
    """Exact CPU exception class name for a row that Metal perception refused."""
    try:
        seed = mol_seed_from_smiles(smiles)
        cmol_from_seed(seed, processing=MoleculeProcessing.STOCK)
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__
    return "MetalPerceptionRejection"


def encode_parsed_chunk_on_metal(
    parsed: ParsedSeedChunk,
    config: CircularFingerprintConfig,
    offset: int,
    refusals_total: Counter[str],
) -> tuple[list[WlToken], np.ndarray | None, np.ndarray | None]:
    refusals_total.update(parsed.parse_refusals)
    width = config.n_bits // 64

    gpu_keys: list[WlToken] = []
    gpu_fps = np.zeros((0, width), dtype=np.uint64)
    gpu_kept = np.zeros(0, dtype=np.int32)

    if len(parsed.gpu_batch):
        perceived = metal_perceive_batch(
            parsed.gpu_batch,
            processing=MoleculeProcessing.STOCK,
            chunk_size=GPU_STOCK_CHUNK_ROWS,
        )
        ok_mask = perceived.rejection_reasons == REJECTION_NONE
        if not np.all(ok_mask):
            for bad_idx in np.flatnonzero(~ok_mask).tolist():
                refusals_total[cpu_refusal_name(parsed.gpu_smiles[bad_idx])] += 1

        if np.any(ok_mask):
            atoms_ok = perceived.atoms[ok_mask]
            bonds_ok = perceived.bonds[ok_mask]
            counts_ok = perceived.atom_counts[ok_mask]
            wl = metal_wl_hash(atoms_ok, bonds_ok, counts_ok)
            gpu_keys = list(zip(wl.hash_lo.tolist(), wl.hash_hi.tolist(), strict=True))
            gpu_fps = compute_circular_fingerprints_metal(
                atoms_ok, bonds_ok, counts_ok, config
            )
            gpu_kept = parsed.gpu_indices[ok_mask] + np.int32(offset)

    if not parsed.fallback_keys:
        if not gpu_keys:
            return [], None, None
        return gpu_keys, gpu_fps, gpu_kept

    # Rare >64-atom molecules: merge with GPU rows preserving exact input row order.
    fb_kept = parsed.fallback_indices + np.int32(offset)
    if not gpu_keys:
        return list(parsed.fallback_keys), parsed.fallback_fps, fb_kept

    combined_kept = np.concatenate([gpu_kept, fb_kept])
    order = np.argsort(combined_kept, kind="stable")
    combined_keys = [*gpu_keys, *parsed.fallback_keys]
    combined_fps = np.concatenate([gpu_fps, parsed.fallback_fps])
    return (
        [combined_keys[int(i)] for i in order],
        combined_fps[order],
        combined_kept[order],
    )


def encode_vesma_stock_metal(
    smiles: Sequence[str],
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    n_jobs: int | None = None,
) -> PreparedStock[WlToken]:
    """Prepare VeSMA stock using CPU ``spawn`` seed-parsing pipelined into Metal GPU.

    Workers parse 4,096-row SMILES chunks into compact :class:`PackedSeedBatch` arrays
    while the main process overlaps Metal ``perceive_molecules(STOCK)``,
    ``wl_hash_molecules``, and ``circular_fingerprint_kernel`` dispatches. Bounded memory
    at any catalogue size; molecules over 64 atoms fall back transparently to CPU.
    """
    row_count = len(smiles)
    width = config.n_bits // 64
    if row_count == 0:
        return PreparedStock(
            keys=(),
            fingerprints=np.zeros((0, width), dtype=np.uint64),
            kept_indices=np.zeros(0, dtype=np.int32),
            row_count=0,
            refusals={},
        )

    chunks = chunked(smiles, GPU_STOCK_CHUNK_ROWS)
    jobs = resolve_n_jobs(n_jobs)
    worker = partial(parse_seed_chunk_for_gpu, config=config)

    all_keys: list[WlToken] = []
    all_fps: list[np.ndarray] = []
    all_kept: list[np.ndarray] = []
    refusals_total: Counter[str] = Counter()
    offset = 0

    use_pool = (
        jobs != 1
        and row_count >= CPU_STOCK_MIN_PARALLEL_ROWS
        and len(chunks) > 1
        and effective_n_jobs(jobs) > 1
    )
    if use_pool:
        workers = min(effective_n_jobs(jobs), len(chunks))
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            for parsed in pool.imap(worker, chunks, chunksize=1):
                c_keys, c_fps, c_kept = encode_parsed_chunk_on_metal(
                    parsed, config, offset, refusals_total
                )
                if c_keys and c_fps is not None and c_kept is not None:
                    all_keys.extend(c_keys)
                    all_fps.append(c_fps)
                    all_kept.append(c_kept)
                offset += parsed.row_count
    else:
        for chunk in chunks:
            parsed = worker(chunk)
            c_keys, c_fps, c_kept = encode_parsed_chunk_on_metal(
                parsed, config, offset, refusals_total
            )
            if c_keys and c_fps is not None and c_kept is not None:
                all_keys.extend(c_keys)
                all_fps.append(c_fps)
                all_kept.append(c_kept)
            offset += parsed.row_count

    if not all_keys:
        raise ValueError("no stock row could be read by VeSMA.")
    return PreparedStock(
        keys=tuple(all_keys),
        fingerprints=np.concatenate(all_fps),
        kept_indices=np.concatenate(all_kept),
        row_count=row_count,
        refusals=dict(refusals_total),
    )


def default_vesma_stock_encoder() -> StockEncoder:
    """Metal pipeline when a Metal device is reachable, otherwise CPU process pool."""
    if metal_circularfp_available():
        return encode_vesma_stock_metal
    return encode_vesma_stock_cpu


def prepare_vesma_stock(
    smiles: Sequence[str],
    *,
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    encode: StockEncoder | None = None,
    n_jobs: int | None = None,
) -> PreparedStock[WlToken]:
    """Prepare VeSMA keys and packed circular fingerprints for ``smiles``."""
    encoder = encode if encode is not None else default_vesma_stock_encoder()
    return encoder(smiles, config, n_jobs)


# --------------------------------------------------------------------------- RDKit encoder


def rdkit_stock_chunk(
    chunk: tuple[str, ...],
    n_bits: int,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, dict[str, int]]:
    from rdkit import Chem

    from vesma.keyer import rdkit_mol_canonical_smiles
    from vesma.rdkit_fingerprints import packed_ecfp4_words

    mols = []
    keys: list[str] = []
    kept: list[int] = []
    refusals: Counter[str] = Counter()

    for idx, smiles in enumerate(chunk):
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                refusals["RdkitParseFailure"] += 1
                continue
            keys.append(rdkit_mol_canonical_smiles(mol))
            mols.append(mol)
            kept.append(idx)
        except Exception as exc:  # noqa: BLE001 - refusal reason is data
            refusals[type(exc).__name__] += 1

    width = n_bits // 64
    fps = (
        packed_ecfp4_words(mols, n_bits=n_bits)
        if mols
        else np.zeros((0, width), dtype=np.uint64)
    )
    return tuple(keys), fps, np.asarray(kept, dtype=np.int32), dict(refusals)


def prepare_rdkit_stock(
    smiles: Sequence[str],
    *,
    n_bits: int = 256,
    n_jobs: int | None = None,
) -> PreparedStock[str]:
    """Prepare RDKit canonical SMILES keys and packed ECFP4 fingerprints via ``spawn`` pool."""
    row_count = len(smiles)
    width = n_bits // 64
    if row_count == 0:
        return PreparedStock(
            keys=(),
            fingerprints=np.zeros((0, width), dtype=np.uint64),
            kept_indices=np.zeros(0, dtype=np.int32),
            row_count=0,
            refusals={},
        )

    jobs = resolve_n_jobs(n_jobs)
    worker = partial(rdkit_stock_chunk, n_bits=n_bits)
    if jobs == 1 or row_count < CPU_STOCK_MIN_PARALLEL_ROWS:
        keys, fps, kept, refusals = worker(tuple(smiles))
        if not keys:
            raise ValueError("no stock row could be read by RDKit.")
        return PreparedStock(
            keys=keys,
            fingerprints=fps,
            kept_indices=kept,
            row_count=row_count,
            refusals=refusals,
        )

    chunk_size = max(1, min(8192, -(-row_count // (effective_n_jobs(jobs) * 4))))
    chunks = chunked(smiles, chunk_size)
    results = parallel_map_chunks(worker, smiles, n_jobs=jobs, chunk_size=chunk_size)

    all_keys: list[str] = []
    all_fps: list[np.ndarray] = []
    all_kept: list[np.ndarray] = []
    refusals_total: Counter[str] = Counter()
    offset = 0
    for chunk_items, (c_keys, c_fps, c_kept, c_refusals) in zip(chunks, results):
        refusals_total.update(c_refusals)
        if c_keys:
            all_keys.extend(c_keys)
            all_fps.append(c_fps)
            all_kept.append(c_kept + np.int32(offset))
        offset += len(chunk_items)

    if not all_keys:
        raise ValueError("no stock row could be read by RDKit.")
    return PreparedStock(
        keys=tuple(all_keys),
        fingerprints=np.concatenate(all_fps),
        kept_indices=np.concatenate(all_kept),
        row_count=row_count,
        refusals=dict(refusals_total),
    )
