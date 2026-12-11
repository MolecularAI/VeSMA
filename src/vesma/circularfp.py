"""Small WL-like circular fingerprints for concrete molecular graphs.

This is intentionally an ECFP4 analogue rather than an RDKit-compatible Morgan
implementation.  Atom environments at radii zero through two are refined with the
same 64-bit mixers used by VeSMA's WL identity and folded into a binary bit vector.
The CPU implementation is the readable specification for the CUDA kernel.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .adjacency import BondMatrix
from .cmol import CMol
from .gmol import GMol
from .gmol_atoms import BUCKET_MAX, CHARGE_MAX, CHARGE_MIN
from .invariants import combine_uint64, mix_uint64

__all__ = [
    "CircularFingerprintConfig",
    "circular_fingerprint_words",
    "cmol_circular_fingerprint_words",
]

CIRCULAR_ATOM_FEATURE = np.uint64(0xA70F_4A7D_9E37_0003)
BOND_KIND_MASK = np.uint8(0x0F)


@dataclass(frozen=True)
class CircularFingerprintConfig:
    """Shape of the binary circular fingerprint."""

    n_bits: int = 2048
    radius: int = 2

    def __post_init__(self) -> None:
        if self.n_bits <= 0 or self.n_bits % 64:
            raise ValueError("n_bits must be a positive multiple of 64.")
        if self.radius < 0:
            raise ValueError("radius must be non-negative.")


def atom_labels(graph: GMol) -> np.ndarray:
    """Initial labels from concrete atom state available in packed CUDA batches."""
    masks = graph.atom_masks
    degree = np.count_nonzero(graph.bonds, axis=1).astype(np.uint64, copy=False)
    with np.errstate(over="ignore"):
        labels = np.full(graph.atom_count, CIRCULAR_ATOM_FEATURE, dtype=np.uint64)
        for values in (
            masks.Z_lo,
            masks.Z_hi,
            masks.A,
            masks.C,
            masks.H,
            degree,
        ):
            labels = combine_uint64(labels, values.astype(np.uint64, copy=False))
    return labels


def refined_labels_from_bonds(
    labels: np.ndarray,
    bonds: BondMatrix,
) -> np.ndarray:
    """One permutation-invariant WL refinement round directly on a bond matrix."""
    adjacency = bonds != 0
    degree = adjacency.sum(axis=1, dtype=np.uint64)
    bond_classes = (bonds & BOND_KIND_MASK).astype(np.uint64, copy=False)
    with np.errstate(over="ignore"):
        messages = combine_uint64(
            np.broadcast_to(labels[None, :], adjacency.shape),
            bond_classes,
        )
        aggregate = np.where(adjacency, messages, np.uint64(0)).sum(
            axis=1,
            dtype=np.uint64,
        )
        return mix_uint64(combine_uint64(combine_uint64(labels, degree), aggregate))


def refined_labels(
    labels: np.ndarray,
    graph: GMol,
) -> np.ndarray:
    """One permutation-invariant WL refinement round."""
    return refined_labels_from_bonds(labels, graph.bonds)


def cmol_atom_labels(molecule: CMol) -> np.ndarray:
    """Initial labels directly from ``CMol`` arrays, bit-identical to :func:`atom_labels`."""
    z = molecule.Z.astype(np.int64, copy=False)
    z_lo = np.where(
        z < 64, np.uint64(1) << np.clip(z, 0, 63).astype(np.uint64), np.uint64(0)
    )
    z_hi = np.where(
        z >= 64, np.uint64(1) << np.clip(z - 64, 0, 63).astype(np.uint64), np.uint64(0)
    )
    a_mask = molecule.A.astype(np.uint64, copy=False)
    c_shift = (
        np.clip(molecule.C, CHARGE_MIN, CHARGE_MAX).astype(np.int64) - CHARGE_MIN
    ).astype(np.uint64)
    c_mask = np.uint64(1) << c_shift
    h_mask = np.where(
        molecule.H < 0,
        np.uint64(0xFF),
        np.uint64(1) << np.clip(molecule.H, 0, BUCKET_MAX).astype(np.uint64),
    )
    degree = np.count_nonzero(molecule.bonds, axis=1).astype(np.uint64, copy=False)
    with np.errstate(over="ignore"):
        labels = np.full(molecule.atom_count, CIRCULAR_ATOM_FEATURE, dtype=np.uint64)
        for values in (z_lo, z_hi, a_mask, c_mask, h_mask, degree):
            labels = combine_uint64(labels, values)
    return labels


def set_label_bits(words: np.ndarray, labels: np.ndarray, n_bits: int) -> None:
    bits = labels % np.uint64(n_bits)
    for bit in bits.tolist():
        words[int(bit) // 64] |= np.uint64(1) << np.uint64(int(bit) % 64)


def circular_fingerprint_words(
    graph: GMol,
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
) -> np.ndarray:
    """Packed binary circular fingerprint, one uint64 per 64 bits."""
    words = np.zeros(config.n_bits // 64, dtype=np.uint64)
    labels = atom_labels(graph)
    set_label_bits(words, labels, config.n_bits)
    for _ in range(config.radius):
        labels = refined_labels(labels, graph)
        set_label_bits(words, labels, config.n_bits)
    return words


def cmol_circular_fingerprint_words(
    molecule: CMol,
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
) -> np.ndarray:
    """Packed binary circular fingerprint directly from a :class:`CMol` (no GMol round-trip)."""
    words = np.zeros(config.n_bits // 64, dtype=np.uint64)
    labels = cmol_atom_labels(molecule)
    set_label_bits(words, labels, config.n_bits)
    for _ in range(config.radius):
        labels = refined_labels_from_bonds(labels, molecule.bonds)
        set_label_bits(words, labels, config.n_bits)
    return words
