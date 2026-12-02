"""Thin RDKit fingerprint wrappers returning NumPy arrays compatible with VeSMA.

All RDKit imports are deferred to call time so this module stays importable when
the optional ``[rdkit]`` extra is not installed (matching ``vesma.keyer``,
``vesma.interop``, and ``vesma.rdkit_matcher``).

Two array layouts are produced:

- **Packed binary words**: ``(N, n_bits // 64)`` ``uint64`` — the same word layout
  as :mod:`vesma.circularfp`, :mod:`vesma.packed_circularfp`, and
  :func:`vesma.pathfp.folded_path_fingerprint_words`, ready for packed popcount
  scans on CPU, Metal, or CUDA.
- **Dense float matrices**: ``(N, width)`` ``float32`` — binary or count vectors
  ready for BLAS dot-product continuous Tanimoto scoring.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol as RdMol

__all__ = [
    "ECFP4_BITS",
    "ECFP4_RADIUS",
    "MACCS_BITS",
    "atom_pair_count_matrix",
    "atom_pair_generator",
    "atom_pair_matrix",
    "ecfp4_count_matrix",
    "ecfp4_matrix",
    "ecfp4_matrix_from_smiles",
    "maccs_matrix",
    "morgan_generator",
    "pack_bit_vectors",
    "packed_ecfp4_words",
    "parsed_smiles",
    "rdkit_fingerprint_matrix",
    "rdkit_path_matrix",
    "vector_counts",
]

ECFP4_RADIUS = 2
ECFP4_BITS = 2048
MACCS_BITS = 167


def vector_counts(vector: Any) -> dict[int, int]:
    """Index -> count, for either an RDKit bit vector or count vector."""
    if hasattr(vector, "GetNonzeroElements"):
        return dict(vector.GetNonzeroElements())
    return {int(index): 1 for index in vector.GetOnBits()}


@lru_cache(maxsize=8)
def morgan_generator(n_bits: int = ECFP4_BITS, *, radius: int = ECFP4_RADIUS) -> Any:
    """Reusable Morgan fingerprint generator cached per width and radius."""
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


@lru_cache(maxsize=8)
def atom_pair_generator(n_bits: int = ECFP4_BITS) -> Any:
    """Reusable hashed atom-pair generator cached per fingerprint width."""
    from rdkit.Chem import rdFingerprintGenerator

    return rdFingerprintGenerator.GetAtomPairGenerator(fpSize=n_bits)


def parsed_smiles(smiles: Sequence[str]) -> list[RdMol]:
    """Parse SMILES strings into RDKit ``Mol`` objects, naming the first invalid row."""
    from rdkit import Chem

    molecules: list[RdMol] = []
    for index, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"cannot parse SMILES at index {index}: {smi!r}")
        molecules.append(mol)
    return molecules


def rdkit_fingerprint_matrix(
    molecules: Sequence[RdMol],
    build: Callable[[RdMol], Any],
    width: int,
) -> np.ndarray:
    """Build a ``(len(molecules), width)`` ``float32`` matrix from an RDKit vector builder."""
    matrix = np.zeros((len(molecules), width), dtype=np.float32)
    for index, mol in enumerate(molecules):
        if mol is None:
            raise ValueError(f"molecule at index {index} is None.")
        counted = vector_counts(build(mol))
        if counted:
            matrix[index, list(counted)] = list(counted.values())
    return matrix


def ecfp4_matrix(
    molecules: Sequence[RdMol],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """Unpacked binary ECFP4 matrix, one ``float32`` row per RDKit molecule."""
    generator = morgan_generator(n_bits)
    return rdkit_fingerprint_matrix(molecules, generator.GetFingerprint, n_bits)


def ecfp4_count_matrix(
    molecules: Sequence[RdMol],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """Unpacked counted ECFP4 matrix, one ``float32`` row per RDKit molecule."""
    generator = morgan_generator(n_bits)
    return rdkit_fingerprint_matrix(molecules, generator.GetCountFingerprint, n_bits)


def rdkit_path_matrix(
    molecules: Sequence[RdMol],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """Unpacked RDKit topological path fingerprint matrix (``float32``)."""
    from rdkit import Chem

    return rdkit_fingerprint_matrix(
        molecules,
        lambda mol: Chem.RDKFingerprint(mol, fpSize=n_bits),
        n_bits,
    )


def atom_pair_matrix(
    molecules: Sequence[RdMol],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """Unpacked binary hashed atom-pair fingerprint matrix (``float32``)."""
    generator = atom_pair_generator(n_bits)
    return rdkit_fingerprint_matrix(molecules, generator.GetFingerprint, n_bits)


def atom_pair_count_matrix(
    molecules: Sequence[RdMol],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """Unpacked counted hashed atom-pair fingerprint matrix (``float32``)."""
    generator = atom_pair_generator(n_bits)
    return rdkit_fingerprint_matrix(molecules, generator.GetCountFingerprint, n_bits)


def maccs_matrix(molecules: Sequence[RdMol]) -> np.ndarray:
    """Unpacked 167-bit MACCS structural keys matrix (``float32``)."""
    from rdkit.Chem import rdMolDescriptors

    return rdkit_fingerprint_matrix(
        molecules,
        rdMolDescriptors.GetMACCSKeysFingerprint,
        MACCS_BITS,
    )


def ecfp4_matrix_from_smiles(
    smiles: Sequence[str],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """:func:`ecfp4_matrix` for molecules that arrive as SMILES strings."""
    return ecfp4_matrix(parsed_smiles(smiles), n_bits=n_bits)


def pack_bit_vectors(vectors: Sequence[Any], n_bits: int) -> np.ndarray:
    """Pack RDKit explicit bit vectors into ``(N, n_bits // 64)`` ``uint64`` words."""
    if n_bits <= 0 or n_bits % 64:
        raise ValueError("n_bits must be a positive multiple of 64.")
    from rdkit.Chem import DataStructs

    words = np.zeros((len(vectors), n_bits // 64), dtype=np.uint64)
    for index, vector in enumerate(vectors):
        raw = np.frombuffer(DataStructs.BitVectToBinaryText(vector), dtype=np.uint8)
        words[index] = raw.view(np.uint64)
    return words


def packed_ecfp4_words(
    molecules: Sequence[RdMol],
    n_bits: int = ECFP4_BITS,
) -> np.ndarray:
    """Packed binary ECFP4 words ``(N, n_bits // 64)`` ``uint64`` for RDKit molecules.

    Uses :func:`morgan_generator` so packed and unpacked ECFP4 always compute the
    exact same bits.
    """
    generator = morgan_generator(n_bits)
    return pack_bit_vectors(
        [generator.GetFingerprint(mol) for mol in molecules],
        n_bits,
    )
