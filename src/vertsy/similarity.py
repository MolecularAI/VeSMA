"""Nearest-stock similarity heuristics: representation-agnostic interfaces and CPU scans.

Every stock-distance heuristic separates two independent choices:

- **Fingerprint** (:data:`Fingerprint`): maps a batch of molecules — in whatever representation the
  caller uses (VeSMA ``CMol``, a packed GPU/host batch, an RDKit ``Mol`` array, or a custom type)
  — into a 2-D feature matrix (packed ``uint64`` words or dense ``float32`` rows). Callers import
  the fingerprint provider they want (for example :mod:`vesma.circularfp`,
  :mod:`vesma.packed_circularfp`, or :mod:`vesma.rdkit_fingerprints`) and inject it at the call
  site.
- **Scan** (:class:`NearestScan`): computes ``weight * (1 - nearest_tanimoto)`` between query and
  stock fingerprints. Swapping the scan changes where the arithmetic runs (CPU numpy, Metal GPU,
  CUDA GPU) without changing the estimate.

This module depends only on NumPy and pure-CPU VeSMA; it has no dependency on RDKit, Metal, or
CUDA.

Cost and calibration notes preserved from empirical sweeps on PaRoutes n1:

- **Jaccard at 2048 bits, not Hamming or 128 bits**: Hamming correlates +0.80 with heavy-atom
  count against Jaccard's +0.06 at 2048 bits.
- **Weight**: ``weight`` has no default because a dimensionless distance has no natural cost; only
  the ratio of ``weight`` to ``rule_cost`` decides search behaviour. At ``weight <= min rule_cost``
  the estimate is admissible. Starting near ``weight = 10 * step_cost`` (e.g. ``weight = 1.0``
  against a 0.105 step) is a strong weighted-A* baseline on n1.
- **Packed vs dense**: packed ``uint64`` words cost ``n_bits / 8`` bytes per stock row (253 MB for
  988k rows at 2048 bits vs 8.1 GB unpacked) and are scored by :class:`HostNearestScan` (numpy
  ``bitwise_count``) or a GPU scan (:mod:`vertsy.metal_similarity`, :mod:`vertsy.cuda_similarity`).
  Dense ``float32`` matrices support count fingerprints, k-nearest averaging, and IDF weighting in
  one BLAS matmul via :class:`DenseNearestScan`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Generic, Protocol, cast

import numpy as np

from vesma.circularfp import (
    CircularFingerprintConfig,
    cmol_circular_fingerprint_words,
)
from vesma.cmol import CMol
from vesma.keyer import Keyer
from vesma.packed_circularfp import (
    NEAREST_BUDGET_BYTES,
    circular_fingerprints_packed,
    nearest_stock_distance,
)

from .core import K, M
from .heuristics import Heuristic
from .search import MoleculeBatch

__all__ = [
    "AtomsFromStock",
    "DenseNearestScan",
    "Fingerprint",
    "HostNearestScan",
    "NearestScan",
    "NearestStock",
    "PackedBatch",
    "batch_fingerprint",
    "cmol_circular",
    "cmol_circular_matrix",
    "cmol_circular_words",
    "cmol_stock",
    "colliding_stock_neighbours",
    "dense_stock",
    "dense_tanimoto",
    "packed_circular",
    "packed_nearest_stock",
    "packed_stock",
    "stock_of",
    "stock_similarity",
    "unpack_bits",
    "unpacked",
    "validate_packed_stock",
]


class NearestScan(Protocol):
    """Nearest-stock distance for a batch of fingerprints, however it is computed.

    The seam between "what a fingerprint is" and "where the Tanimoto scan happens".
    """

    def __call__(self, queries: Any, stock: Any, *, weight: float) -> np.ndarray: ...


class PackedBatch(Protocol):
    """The three arrays a packed molecule batch exposes, whatever else it carries.

    Structural rather than concrete so this module needs neither the Metal nor the CUDA
    matcher imported to score their batches.
    """

    atoms: np.ndarray
    bonds: np.ndarray
    atom_counts: np.ndarray

    def __len__(self) -> int: ...


# A batch of molecules as a matrix of fingerprints — one row per molecule, in whatever layout
# (dense float32, packed host uint64, or device uint64) the paired scan expects.
type Fingerprint[M] = Callable[[MoleculeBatch[M]], Any]


@dataclass(frozen=True)
class HostNearestScan:
    """Packed binary Tanimoto scan in NumPy (exact, portable, byte-budgeted).

    ``budget_bytes`` caps the working set rather than the row count; see
    :func:`vesma.packed_circularfp.nearest_stock_distance`.
    """

    budget_bytes: int = NEAREST_BUDGET_BYTES

    def __call__(
        self, queries: np.ndarray, stock: np.ndarray, *, weight: float
    ) -> np.ndarray:
        return nearest_stock_distance(
            queries, stock, weight=weight, budget_bytes=self.budget_bytes
        )


def dense_tanimoto(
    queries: np.ndarray,
    stock: np.ndarray,
    *,
    stock_norm: np.ndarray | None = None,
) -> np.ndarray:
    """Pairwise continuous Tanimoto ``a.b / (|a|^2 + |b|^2 - a.b)`` via one BLAS matmul.

    On 0/1 input ``|a|^2 == sum(a)``, so this agrees with binary Jaccard/Tanimoto; on count
    vectors it keeps the continuous form so everything remains dot products. An all-zero pair
    scores similarity ``0`` rather than ``nan``.
    """
    intersection = queries @ stock.T
    norms = (stock * stock).sum(axis=1) if stock_norm is None else stock_norm
    union = (queries * queries).sum(axis=1)[:, None] + norms[None, :] - intersection
    return intersection / np.maximum(union, 1.0)


@dataclass(frozen=True)
class DenseNearestScan:
    """Dense ``float32`` BLAS nearest-stock scan supporting counts, k-NN, and IDF scaling."""

    neighbours: int = 1
    scale: np.ndarray | None = None
    stock_norm: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.neighbours < 1:
            raise ValueError(
                f"neighbours must be at least one, got {self.neighbours!r}."
            )

    def __call__(
        self, queries: np.ndarray, stock: np.ndarray, *, weight: float
    ) -> np.ndarray:
        if weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {weight!r}.")
        if not len(queries):
            return np.zeros(0, dtype=np.float32)
        if not len(stock):
            raise ValueError("stock fingerprints must not be empty.")
        query = queries if self.scale is None else queries * self.scale
        tanimoto = dense_tanimoto(query, stock, stock_norm=self.stock_norm)
        take = min(self.neighbours, len(stock))
        if take == 1:
            nearest = tanimoto.max(axis=1)
        else:
            nearest = -np.partition(-tanimoto, take - 1, axis=1)[:, :take].mean(axis=1)
        return (weight * (1.0 - nearest)).astype(np.float32)


@dataclass(frozen=True)
class NearestStock(Generic[M]):
    """Distance to the nearest stock molecule: a fingerprint, then a scan. Nothing else.

    Satisfies :class:`vertsy.heuristics.Heuristic`: a molecule in the stock scores 0 and one
    sharing nothing with it scores ``weight``.
    """

    stock: Any
    weight: float
    fingerprint: Fingerprint[M]
    scan: NearestScan = HostNearestScan()

    def __post_init__(self) -> None:
        if self.weight < 0.0:
            raise ValueError(f"weight must be non-negative, got {self.weight!r}.")

    def __call__(self, molecules: MoleculeBatch[M]) -> np.ndarray:
        if not len(molecules):
            return np.zeros(0, dtype=np.float32)
        return self.scan(self.fingerprint(molecules), self.stock, weight=self.weight)

    @property
    def nbytes(self) -> int:
        return int(self.stock.nbytes)


def batch_fingerprint(
    fingerprint: Callable[[Sequence[M]], np.ndarray],
) -> Fingerprint[M]:
    """Lift a sequence-level fingerprint function onto a :class:`MoleculeBatch`."""

    def compute(molecules: MoleculeBatch[M]) -> np.ndarray:
        return fingerprint(cast("Sequence[M]", molecules))

    return compute


def unpack_bits(words: np.ndarray) -> np.ndarray:
    """Unpack ``(N, n_bits // 64)`` ``uint64`` words into a ``(N, n_bits)`` ``float32`` matrix."""
    if words.ndim != 2 or words.dtype != np.uint64:
        raise ValueError("words must be a 2-D uint64 array.")
    return np.unpackbits(words.view(np.uint8), axis=1, bitorder="little").astype(
        np.float32
    )


def unpacked(fingerprint: Fingerprint[M]) -> Fingerprint[M]:
    """Compose :func:`unpack_bits` after a packed ``uint64`` :data:`Fingerprint`."""

    def compute(molecules: MoleculeBatch[M]) -> np.ndarray:
        return unpack_bits(fingerprint(molecules))

    return compute


def packed_circular(
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    words: Callable[
        [np.ndarray, np.ndarray, np.ndarray, CircularFingerprintConfig], np.ndarray
    ] = circular_fingerprints_packed,
) -> Fingerprint[Any]:
    """VeSMA circular fingerprints over a packed batch.

    ``words`` defaults to the NumPy implementation and can be replaced with a device kernel such
    as :func:`vesma.metal_circularfp.compute_circular_fingerprints_metal`.
    """

    def fingerprint(molecules: MoleculeBatch[Any]) -> np.ndarray:
        batch = cast("PackedBatch", molecules)
        return words(batch.atoms, batch.bonds, batch.atom_counts, config)

    return fingerprint


def cmol_circular_words(
    molecules: Sequence[CMol],
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
) -> np.ndarray:
    """Packed VeSMA circular fingerprints ``(N, n_bits // 64)`` ``uint64`` for ``CMol`` rows."""
    if not molecules:
        return np.zeros((0, config.n_bits // 64), dtype=np.uint64)
    return np.stack(
        [cmol_circular_fingerprint_words(molecule, config) for molecule in molecules]
    )


def cmol_circular_matrix(
    molecules: Sequence[CMol],
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
) -> np.ndarray:
    """Unpacked VeSMA circular fingerprints ``(N, n_bits)`` ``float32`` for ``CMol`` rows."""
    return unpack_bits(cmol_circular_words(molecules, config))


def cmol_circular(
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
) -> Fingerprint[CMol]:
    """Packed VeSMA circular fingerprints for a frontier of ``CMol`` objects."""
    return batch_fingerprint(lambda rows: cmol_circular_words(rows, config))


def validate_packed_stock(
    fingerprints: np.ndarray,
    weight: float,
    n_bits: int,
) -> None:
    """Refuse a packed stock matrix that cannot match the heuristic's fingerprint width."""
    if n_bits <= 0 or n_bits % 64:
        raise ValueError("n_bits must be a positive multiple of 64.")
    if weight < 0.0:
        raise ValueError(f"weight must be non-negative, got {weight!r}.")
    if fingerprints.ndim != 2:
        raise ValueError("stock_fingerprints must be a two-dimensional array.")
    if not fingerprints.shape[0]:
        raise ValueError("stock_fingerprints must not be empty.")
    if fingerprints.dtype != np.uint64:
        raise ValueError("stock_fingerprints must have dtype uint64.")
    if fingerprints.shape[1] != n_bits // 64:
        raise ValueError(
            f"fingerprint width must be {n_bits // 64} uint64 words, "
            f"got {fingerprints.shape[1]}."
        )


def packed_nearest_stock(
    stock_fingerprints: np.ndarray,
    *,
    weight: float,
    fingerprint: Fingerprint[M],
    n_bits: int,
    scan: NearestScan = HostNearestScan(),
) -> NearestStock[M]:
    """:class:`NearestStock` over any packed ``uint64`` fingerprint provider, with width checked."""
    validate_packed_stock(stock_fingerprints, weight, n_bits)
    return NearestStock(stock_fingerprints, weight, fingerprint, scan)


def packed_stock(
    stock_fingerprints: np.ndarray,
    *,
    weight: float,
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    scan: NearestScan = HostNearestScan(),
    words: Callable[
        [np.ndarray, np.ndarray, np.ndarray, CircularFingerprintConfig], np.ndarray
    ] = circular_fingerprints_packed,
) -> NearestStock[Any]:
    """:class:`NearestStock` over a packed batch using VeSMA circular fingerprints."""
    return packed_nearest_stock(
        stock_fingerprints,
        weight=weight,
        fingerprint=packed_circular(config, words),
        n_bits=config.n_bits,
        scan=scan,
    )


def cmol_stock(
    stock_fingerprints: np.ndarray,
    *,
    weight: float,
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    scan: NearestScan = HostNearestScan(),
) -> NearestStock[CMol]:
    """:class:`NearestStock` over VeSMA ``CMol`` objects using VeSMA circular fingerprints."""
    return packed_nearest_stock(
        stock_fingerprints,
        weight=weight,
        fingerprint=cmol_circular(config),
        n_bits=config.n_bits,
        scan=scan,
    )


def dense_stock(
    stock_fingerprints: np.ndarray,
    *,
    weight: float,
    fingerprint: Fingerprint[M],
    neighbours: int = 1,
    idf: bool = False,
) -> NearestStock[M]:
    """:class:`NearestStock` over a precomputed dense ``float32`` stock matrix."""
    if weight < 0.0:
        raise ValueError(f"weight must be non-negative, got {weight!r}.")
    if neighbours < 1:
        raise ValueError(f"neighbours must be at least one, got {neighbours!r}.")
    if stock_fingerprints.ndim != 2:
        raise ValueError("stock_fingerprints must be a two-dimensional array.")
    if not stock_fingerprints.shape[0]:
        raise ValueError("stock_fingerprints must not be empty.")

    stock = stock_fingerprints
    scale = None
    if idf:
        document = (stock > 0).sum(axis=0)
        scale = np.sqrt(np.log(len(stock) / (1.0 + document)).clip(min=0.0)).astype(
            np.float32
        )
        stock = stock * scale
    stock_norm = (stock * stock).sum(axis=1)
    return NearestStock(
        stock,
        weight,
        fingerprint,
        DenseNearestScan(neighbours=neighbours, scale=scale, stock_norm=stock_norm),
    )


def stock_similarity(
    stock: Sequence[M],
    *,
    fingerprint: Callable[[Sequence[M]], np.ndarray],
    weight: float,
    neighbours: int = 1,
    idf: bool = False,
) -> NearestStock[M]:
    """Dense BLAS nearest-stock heuristic over any molecule representation and fingerprint.

    The caller supplies both the parsed stock molecules and the ``fingerprint`` function that
    turns a sequence of molecules into a ``float32`` matrix — for example
    :func:`cmol_circular_matrix` (pure VeSMA) or :func:`vesma.rdkit_fingerprints.ecfp4_matrix`
    (RDKit).
    """
    if not len(stock):
        raise ValueError("stock must be non-empty to score similarity to it.")
    return dense_stock(
        fingerprint(stock),
        weight=weight,
        fingerprint=batch_fingerprint(fingerprint),
        neighbours=neighbours,
        idf=idf,
    )


@dataclass(frozen=True)
class AtomsFromStock:
    """Extensive stock-distance heuristic: ``|m| * (1 - max_b T(m, b))``."""

    inner: Callable[[MoleculeBatch[Any]], np.ndarray]
    sizes: Callable[[MoleculeBatch[Any]], np.ndarray]

    def __call__(self, molecules: MoleculeBatch[Any]) -> np.ndarray:
        estimate = self.inner(molecules)
        if not len(molecules):
            return estimate
        counts = np.asarray(self.sizes(molecules), dtype=np.float32)[: len(estimate)]
        return (estimate * counts).astype(np.float32)


def stock_of(
    smiles: Sequence[str],
    keyer: Keyer[M, K],
    build_heuristic: Callable[[Sequence[str]], Heuristic[M]],
) -> tuple[frozenset[K], Heuristic[M]]:
    """Build buyable keys and a matching heuristic from one shared sequence of SMILES rows.

    Keeping both derived from the same input rows prevents the search stock and heuristic
    catalogue from silently referring to different molecule sets.
    """
    keys = frozenset(keyer.from_smiles(smi) for smi in smiles)
    return keys, build_heuristic(smiles)


def colliding_stock_neighbours(
    molecules: Sequence[M],
    stock: Sequence[M],
    *,
    fingerprint: Callable[[Sequence[M]], np.ndarray],
) -> list[tuple[int, int, float]]:
    """``(molecule index, stock index, similarity)`` for molecules indistinguishable from stock."""
    if not len(molecules):
        return []
    if not len(stock):
        raise ValueError("stock must be non-empty.")
    stock_matrix = fingerprint(stock)
    query = fingerprint(molecules)
    tanimoto = dense_tanimoto(query, stock_matrix)
    nearest = tanimoto.argmax(axis=1)
    best = tanimoto.max(axis=1)
    return [
        (index, int(nearest[index]), float(best[index]))
        for index in range(len(molecules))
        if best[index] >= 1.0 - 1e-9
    ]
