"""Composable molecule-processing flags across parsing, stock preparation, and matching.

One ``IntFlag`` vocabulary describes which derived properties a molecule carries —
or needs computed — at every stage of the pipeline (parsing, stock encoding, pre-match,
and post-split) across CPU, Metal, and CUDA backends.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntFlag, auto

import numpy as np

from .bonds import BOND_CONCRETE_KINDS, BOND_TOPOLOGY_MASK
from .gmol import GMol
from .gmol_atoms import ALL_A_MASK
from .rings import RingDescriptors

__all__ = [
    "DEFAULT_REACTION_PROCESSING",
    "GPU_PARITY_REACTION_PROCESSING",
    "MoleculeProcessing",
    "ReactionProcessing",
    "processing_closure",
    "required_query_processing",
    "ring_descriptors_for",
]


class MoleculeProcessing(IntFlag):
    """Selectable molecule-processing operations around parsing and reaction application.

    Bit values are shared verbatim with the Metal and CUDA perception kernels so one
    flag word selects the exact same property subset on every backend.
    """

    NONE = 0
    # Perceived aromaticity (A, canonical DELOCALIZED bonds, authoritative H).
    AROMATICITY = auto()
    # x, the incident ring-bond count, plus bond RING/CHAIN topology.
    RING_CONNECTIVITY = auto()
    # R and r from relevant cycles, independent of atom order on every backend.
    RING_MEMBERSHIP = auto()
    # D, H, h, X derived from written state / hydrogen law.
    HYDROGENS = auto()
    # v and closed-shell configuration validation.
    VALENCE = auto()

    RING_DESCRIPTORS = RING_CONNECTIVITY | RING_MEMBERSHIP
    STOCK = AROMATICITY | VALENCE
    FULL = AROMATICITY | VALENCE | RING_DESCRIPTORS


@dataclass(frozen=True)
class ReactionProcessing:
    """Molecule processing requested before matching and after precursor splitting."""

    before_match: MoleculeProcessing = MoleculeProcessing.NONE
    after_split: MoleculeProcessing = MoleculeProcessing.FULL


DEFAULT_REACTION_PROCESSING = ReactionProcessing()
# Both device backends perceive the same ring descriptors as the CPU reference.
GPU_PARITY_REACTION_PROCESSING = DEFAULT_REACTION_PROCESSING


def processing_closure(flags: MoleculeProcessing) -> MoleculeProcessing:
    """Idempotent dependency closure on the :class:`MoleculeProcessing` lattice.

    - ``RING_MEMBERSHIP`` depends on ``RING_CONNECTIVITY`` (the ring-bond subgraph).
    - ``AROMATICITY`` and ``VALENCE`` both depend on / produce ``HYDROGENS``.
    """
    result = flags
    if result & MoleculeProcessing.RING_MEMBERSHIP:
        result |= MoleculeProcessing.RING_CONNECTIVITY
    if result & (MoleculeProcessing.AROMATICITY | MoleculeProcessing.VALENCE):
        result |= MoleculeProcessing.HYDROGENS
    return result


def ring_descriptors_for(flags: MoleculeProcessing) -> RingDescriptors:
    """Project :class:`MoleculeProcessing` onto :class:`RingDescriptors`."""
    closed = processing_closure(flags)
    selected = RingDescriptors.NONE
    if closed & MoleculeProcessing.RING_CONNECTIVITY:
        selected |= RingDescriptors.CONNECTIVITY
    if closed & MoleculeProcessing.RING_MEMBERSHIP:
        selected |= RingDescriptors.MEMBERSHIP
    return selected


def query_processing(query: GMol) -> MoleculeProcessing:
    """Minimum :class:`MoleculeProcessing` required on target molecules to match ``query``."""
    needed = MoleculeProcessing.NONE
    masks = query.atom_masks
    if masks.size:
        if np.any(masks.A != ALL_A_MASK):
            needed |= MoleculeProcessing.AROMATICITY
        if (
            np.any(masks.D != 0xFF)
            or np.any(masks.H != 0xFF)
            or np.any(masks.h != 0xFF)
            or np.any(masks.X != 0xFF)
        ):
            needed |= MoleculeProcessing.HYDROGENS
        if np.any(masks.v != 0xFF):
            needed |= MoleculeProcessing.VALENCE
        if np.any(masks.x != 0xFF):
            needed |= MoleculeProcessing.RING_CONNECTIVITY
        if np.any(masks.R != 0xFF) or np.any(masks.r != 0xFF):
            needed |= MoleculeProcessing.RING_MEMBERSHIP

    present_bonds = query.bonds[query.bonds != 0]
    if present_bonds.size:
        kinds = present_bonds & np.uint8(BOND_CONCRETE_KINDS)
        if np.any((kinds != 0) & (kinds != np.uint8(BOND_CONCRETE_KINDS))):
            needed |= MoleculeProcessing.AROMATICITY
        topo = present_bonds & np.uint8(BOND_TOPOLOGY_MASK)
        if np.any((topo != 0) & (topo != np.uint8(BOND_TOPOLOGY_MASK))):
            needed |= MoleculeProcessing.RING_CONNECTIVITY

    for predicate in query.predicates:
        for _, subpattern in predicate.subpatterns:
            needed |= query_processing(subpattern)

    return processing_closure(needed)


def required_query_processing(queries: Sequence[GMol]) -> MoleculeProcessing:
    """Minimum :class:`MoleculeProcessing` needed across an entire query collection."""
    needed = MoleculeProcessing.NONE
    for query in queries:
        needed |= query_processing(query)
        if needed == processing_closure(MoleculeProcessing.FULL):
            break
    return processing_closure(needed)
