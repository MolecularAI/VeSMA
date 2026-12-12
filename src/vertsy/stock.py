"""Stock catalogues, SMILES file I/O, disk caching, and leaf provenance.

Batch SMILES parsing, perception, WL keying, and circular fingerprinting live in
:mod:`vesma.batch` and :mod:`vesma.metal_batch`. This module owns the retrosynthesis
stock layer:

* :class:`Catalogue` / :class:`Catalogues` monoid (``merge``, ``NOTHING``, ``notes_for``)
* plain, ``.gz``, and ``.bz2`` ``.smi`` streaming (no ``pandas`` dependency)
* ``joblib`` disk caching keyed by exact SMILES rows, fingerprint config, and ``atom_cap``
* multi-file deduplication (:func:`prepare_stock_slices`) and zero-rekey leaf provenance
"""

from __future__ import annotations

import bz2
import gzip
import platform
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any, Generic, TextIO, cast

from vesma.batch import (
    EncodedBatch,
    SmilesEncoder,
    encode_smiles_cpu,
    encode_smiles_rdkit,
    intersect_encoded,
    merge_encoded,
    with_overflow_fallback,
)
from vesma.circularfp import CircularFingerprintConfig
from vesma.identity import WlToken
from vesma.keyer import Keyer
from vesma.loading import cached_function, resolve_cache
from vesma.metal_batch import encode_smiles_metal
from vesma.metal_circularfp import metal_circularfp_available
from vesma.parallel import parallel_map_processes, resolve_n_jobs

from .core import K, M

PreparedStock = EncodedBatch
StockEncoder = SmilesEncoder
intersect_prepared_stocks = intersect_encoded
encode_vesma_stock_cpu = encode_smiles_cpu
encode_vesma_stock_metal = encode_smiles_metal
encode_vesma_stock_metal_full = with_overflow_fallback(
    encode_smiles_metal, encode_smiles_cpu
)

__all__ = [
    "NOTHING",
    "Catalogue",
    "Catalogues",
    "PreparedStock",
    "StockEncoder",
    "StockSlice",
    "catalogues_for_leaves",
    "default_vesma_stock_encoder",
    "encode_vesma_stock_cpu",
    "encode_vesma_stock_metal",
    "encode_vesma_stock_metal_full",
    "from_smiles",
    "intersect_prepared_stocks",
    "keys_from_smiles",
    "load_stock",
    "load_stock_parallel",
    "merge",
    "merge_prepared_stocks",
    "notes_for",
    "open_text_file",
    "parse_stock_smiles",
    "prepare_rdkit_stock",
    "prepare_stock_slices",
    "prepare_vesma_stock",
    "rdkit_stock_preparer",
    "read_smiles_file",
    "smiles_rows",
    "vesma_stock_preparer",
]

STOCK_CACHE_VERSION = 1
VESMA_STOCK_CACHE_VERSION = 4
RDKIT_STOCK_CACHE_VERSION = 3
PARALLEL_STOCK_MIN_ITEMS = 512


# --------------------------------------------------------------------------- Catalogue monoid


@dataclass(frozen=True)
class Catalogue(Mapping[Any, "tuple[str, ...]"]):
    """One stock file: the keys it carries, and what it says about the ones it annotates."""

    name: str
    keys: Collection[Any] = frozenset()
    notes: Mapping[Any, tuple[str, ...]] = field(default_factory=dict)

    def __getitem__(self, key: Any) -> tuple[str, ...]:
        found = self.notes.get(key)
        if found:
            return found
        if key in self.keys:
            return (self.name,)
        raise KeyError(key)

    def __contains__(self, key: Any) -> bool:
        return key in self.keys or key in self.notes

    def __iter__(self) -> Iterator[Any]:
        seen = set()
        for key in chain(self.keys, self.notes):
            if key not in seen:
                seen.add(key)
                yield key

    def __len__(self) -> int:
        return sum(1 for _ in self)


@dataclass(frozen=True)
class Catalogues(Mapping[Any, "tuple[str, ...]"]):
    """Several catalogues as one, holding them rather than copying them together."""

    parts: tuple[Catalogue, ...] = ()

    def __getitem__(self, key: Any) -> tuple[str, ...]:
        found = tuple(
            chain.from_iterable(part[key] for part in self.parts if key in part)
        )
        if not found:
            raise KeyError(key)
        return found

    def __contains__(self, key: Any) -> bool:
        return any(key in part for part in self.parts)

    def __iter__(self) -> Iterator[Any]:
        seen = set()
        for part in self.parts:
            for key in part:
                if key not in seen:
                    seen.add(key)
                    yield key

    def __len__(self) -> int:
        return sum(1 for _ in self)


NOTHING = Catalogues()
"""The empty catalogue: buys nothing, knows nothing, and is the identity of :func:`merge`."""


def merge(*catalogues: Catalogue | Catalogues) -> Catalogues:
    """Associative, with :data:`NOTHING` as its identity. Flattens nested :class:`Catalogues`."""
    parts: list[Catalogue] = []
    for catalogue in catalogues:
        if isinstance(catalogue, Catalogues):
            parts.extend(catalogue.parts)
        else:
            parts.append(catalogue)
    return Catalogues(tuple(parts))


def notes_for(
    catalogues: Mapping[Any, Sequence[str]], keys: Mapping[str, Any]
) -> dict[str, list[str]]:
    """``{smiles: [note, ...]}`` for the molecules ``keys`` names, skipping what is not stocked."""
    found: dict[str, list[str]] = {}
    for smiles, key in keys.items():
        notes = catalogues.get(key)
        if notes:
            found[smiles] = list(notes)
    return found


# --------------------------------------------------------------------------- SMILES file I/O


def open_text_file(path: Path) -> TextIO:
    """Open plain, ``.gz``, or ``.bz2`` UTF-8 text files."""
    if path.suffix == ".gz":
        return cast(TextIO, gzip.open(path, "rt", encoding="utf-8"))
    if path.suffix == ".bz2":
        return cast(TextIO, bz2.open(path, "rt", encoding="utf-8"))
    return path.open("rt", encoding="utf-8", newline="")


def smiles_rows(lines: Iterable[str]) -> Iterator[tuple[str, str]]:
    """Yield ``(smiles, annotation)`` per non-empty line; everything after first whitespace is note."""
    for raw in lines:
        stripped = raw.strip()
        if not stripped:
            continue
        head, *tail = stripped.split(maxsplit=1)
        note = " ".join(tail[0].split()) if tail else ""
        yield head, note


def read_smiles_file(path: Path) -> Iterator[tuple[str, str]]:
    """Stream ``(smiles, annotation)`` rows from a plain, ``.gz``, or ``.bz2`` ``.smi`` file."""
    with open_text_file(path) as handle:
        yield from smiles_rows(handle)


# --------------------------------------------------------------------------- Key-only stock loading


def parse_stock_smiles(
    smiles: str,
    keyer: Keyer[M, K],
) -> K | None:
    """Parse one stock row and return its key."""
    try:
        return keyer.from_smiles(smiles)
    except ValueError:
        return None


def cached_keys_from_smiles(
    smiles: tuple[str, ...],
    keyer_name: str,
    keyer_version: str,
    python_version: str,
    cache_version: int,
    keyer: Keyer[M, K],
    n_jobs: int | None,
) -> set[K]:
    """Encode stock from normalized SMILES rows, cached by exact tuple content."""
    if cache_version != STOCK_CACHE_VERSION:
        raise ValueError("Unsupported stock cache version.")
    return keys_from_smiles(smiles, keyer, n_jobs=n_jobs)


def keys_from_smiles(
    smiles: Sequence[str],
    keyer: Keyer[M, K],
    *,
    n_jobs: int | None = None,
) -> set[K]:
    """Encode a sequence of SMILES strings to a set of keys using ``keyer.from_smiles``."""
    jobs = resolve_n_jobs(n_jobs)
    if jobs == 1 or len(smiles) < PARALLEL_STOCK_MIN_ITEMS:
        results = tuple(parse_stock_smiles(item, keyer=keyer) for item in smiles)
    else:
        results = parallel_map_processes(
            partial(parse_stock_smiles, keyer=keyer),
            smiles,
            n_jobs=jobs,
        )
    return {token for token in results if token is not None}


def from_smiles(
    smiles: Iterable[str],
    keyer: Keyer[M, K],
    *,
    n_jobs: int | None = None,
    cache: bool | None = None,
) -> set[K]:
    """Encode stock from SMILES rows, cached by exact tuple content."""
    rows = tuple(smiles)
    if not resolve_cache(cache):
        return keys_from_smiles(rows, keyer, n_jobs=n_jobs)

    cached = cached_function(cached_keys_from_smiles, ignore=("keyer", "n_jobs"))
    return cached(
        rows,
        keyer.name,
        keyer.version(),
        platform.python_version(),
        STOCK_CACHE_VERSION,
        keyer,
        n_jobs,
    )


def load_stock(
    filepath: str | Path,
    keyer: Keyer[M, K],
    *,
    n_jobs: int | None = None,
    cache: bool | None = None,
) -> set[K]:
    """Load a set of molecule keys from a plain, ``.gz``, or ``.bz2`` ``.smi`` file."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Stock file not found: {path}")

    return from_smiles(
        (smiles for smiles, _ in read_smiles_file(path)),
        keyer,
        n_jobs=n_jobs,
        cache=cache,
    )


def load_stock_parallel(
    filepath: str | Path,
    keyer: Keyer[M, K],
    *,
    cache: bool | None = None,
) -> set[K]:
    """Load stock with all available workers."""
    return load_stock(filepath, keyer, n_jobs=-1, cache=cache)


# --------------------------------------------------------------------------- Prepared stocks & slices


def merge_prepared_stocks(parts: Sequence[PreparedStock[K]]) -> PreparedStock[K]:
    """Concatenate prepared stock parts in order, offsetting ``kept_indices`` to the union."""
    merged = merge_encoded(parts)
    if not merged.keys:
        raise ValueError("no stock row could be read.")
    return merged


def default_vesma_stock_encoder() -> StockEncoder:
    """Uncapped Metal-accelerated encoder when Metal is reachable, otherwise CPU process pool."""
    if metal_circularfp_available():
        return encode_vesma_stock_metal_full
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
    prepared = encoder(smiles, config, n_jobs)
    if len(smiles) > 0 and not prepared.keys:
        raise ValueError("no stock row could be read by VeSMA.")
    return prepared


def prepare_rdkit_stock(
    smiles: Sequence[str],
    *,
    n_bits: int = 256,
    n_jobs: int | None = None,
) -> PreparedStock[str]:
    """Prepare RDKit canonical SMILES keys and packed ECFP4 fingerprints."""
    prepared = encode_smiles_rdkit(smiles, n_bits=n_bits, n_jobs=n_jobs)
    if len(smiles) > 0 and not prepared.keys:
        raise ValueError("no stock row could be read by RDKit.")
    return prepared


@dataclass(frozen=True)
class StockSlice(Generic[K]):
    """One stock file's deduplicated SMILES aligned with its cached :class:`PreparedStock`."""

    path: Path
    smiles: tuple[str, ...]
    prepared: PreparedStock[K]


def prepare_vesma_stock_cached(
    smiles: tuple[str, ...],
    fingerprint: CircularFingerprintConfig,
    atom_cap: int | None,
    cache_version: int,
    n_jobs: int | None,
    encoder: StockEncoder,
) -> PreparedStock[WlToken]:
    if cache_version != VESMA_STOCK_CACHE_VERSION:
        raise ValueError("Unsupported VeSMA stock cache version.")
    return encoder(smiles, fingerprint, n_jobs)


def prepare_rdkit_stock_cached(
    smiles: tuple[str, ...],
    n_bits: int,
    cache_version: int,
    n_jobs: int | None,
) -> PreparedStock[str]:
    if cache_version != RDKIT_STOCK_CACHE_VERSION:
        raise ValueError("Unsupported RDKit stock cache version.")
    return encode_smiles_rdkit(smiles, n_bits=n_bits, n_jobs=n_jobs)


def vesma_stock_preparer(
    encoder: StockEncoder,
    *,
    fingerprint: CircularFingerprintConfig = CircularFingerprintConfig(
        n_bits=256, radius=2
    ),
    atom_cap: int | None = None,
    n_jobs: int | None = None,
) -> Callable[[tuple[str, ...]], PreparedStock[WlToken]]:
    """Build a cached single-file VeSMA stock preparer, keyed by ``atom_cap``."""
    cached = cached_function(prepare_vesma_stock_cached, ignore=("n_jobs", "encoder"))
    return lambda rows: cached(
        rows, fingerprint, atom_cap, VESMA_STOCK_CACHE_VERSION, n_jobs, encoder
    )


def rdkit_stock_preparer(
    *,
    n_bits: int = 256,
    n_jobs: int | None = None,
) -> Callable[[tuple[str, ...]], PreparedStock[str]]:
    """Build a cached single-file RDKit stock preparer."""
    cached = cached_function(prepare_rdkit_stock_cached, ignore=("n_jobs",))
    return lambda rows: cached(rows, n_bits, RDKIT_STOCK_CACHE_VERSION, n_jobs)


def prepare_stock_slices(
    paths: Sequence[Path],
    prepare_one: Callable[[tuple[str, ...]], PreparedStock[K]],
) -> tuple[PreparedStock[K], tuple[StockSlice[K], ...]]:
    """Deduplicate stock SMILES across files in order and prepare/cache each slice."""
    seen: set[str] = set()
    slices: list[StockSlice[K]] = []
    for path in paths:
        taken = tuple(
            smiles
            for smiles, _ in read_smiles_file(path)
            if smiles not in seen and not seen.add(smiles)  # type: ignore[func-returns-value]
        )
        if not taken:
            continue
        prepared = prepare_one(taken)
        if prepared.keys:
            slices.append(StockSlice(path=path, smiles=taken, prepared=prepared))
    if not slices:
        raise ValueError("no usable stock molecules could be parsed.")
    merged = merge_prepared_stocks([one.prepared for one in slices])
    return merged, tuple(slices)


def catalogues_for_leaves(
    slices: Sequence[StockSlice[Any]],
    wanted_keys: Collection[Any],
) -> Catalogues:
    """Zero-rekey provenance lookup for route leaves across already-prepared stock slices."""
    wanted = frozenset(wanted_keys)
    parts: list[Catalogue] = []
    for item in slices:
        matched_smiles_to_key: dict[str, Any] = {}
        matched_keys: set[Any] = set()
        for key, row_idx in zip(
            item.prepared.keys, item.prepared.kept_indices.tolist()
        ):
            if key in wanted:
                matched_keys.add(key)
                matched_smiles_to_key[item.smiles[row_idx]] = key

        notes: dict[Any, tuple[str, ...]] = {}
        first_row = next(read_smiles_file(item.path), None)
        if matched_smiles_to_key and first_row is not None and first_row[1]:
            for smiles, rest in read_smiles_file(item.path):
                key = matched_smiles_to_key.get(smiles)
                if key is None:
                    continue
                note = f"{item.path.name}: {rest}" if rest else item.path.name
                existing = notes.get(key, ())
                if note not in existing:
                    notes[key] = (*existing, note)

        parts.append(
            Catalogue(
                name=item.path.name,
                keys=frozenset(matched_keys),
                notes=notes,
            )
        )
    return merge(*parts)
