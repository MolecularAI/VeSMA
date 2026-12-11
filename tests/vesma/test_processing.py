"""Tests for direct MolSeed parsing, MoleculeProcessing lattice, perceive_cmol, and process pools."""

from __future__ import annotations

import numpy as np
import pytest

from vesma import (
    CircularFingerprintConfig,
    MoleculeProcessing,
    ReactionProcessing,
    circular_fingerprint_words,
    cmol_circular_fingerprint_words,
    cmol_from_gmol,
    cmol_from_smiles,
    gmol_from_cmol,
    gmol_from_smiles,
    mol_seed_from_smiles,
    parse_reaction_smarts,
    perceive_cmol,
    processing_closure,
    required_processing,
)
from vesma.cpu_matcher import CpuReactionMatcher
from vesma.parallel import parallel_map_chunks, parallel_map_processes

DIVERSE_SMILES = (
    "C",
    "CCO",
    "CC(=O)O",
    "c1ccccc1",
    "C1=CC=CC=C1",
    "c1ccncc1",
    "c1cc[nH]c1",
    "c1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "C1CC1",
    "C12C3C4C1C5C2C3C45",
    "[13CH3]CO",
    "[NH4+]",
    "CC(=O)[O-]",
    "C[N+](=O)[O-]",
    "C[C@H](O)N",
    "C[C@@H](O)N",
    "C[H]",
    "[N+]([H])(C)(C)C",
    "[CH3:1]C(=O)[OH:2]",
    "O=S(=O)(O)c1ccc(N)cc1",
    "c1ccc(-c2ccncc2)cc1",
)


def _square_item(x: int) -> int:
    return x * x


def _sum_chunk(chunk: tuple[int, ...]) -> int:
    return sum(chunk)


@pytest.mark.parametrize("smiles", DIVERSE_SMILES)
def test_direct_mol_seed_matches_legacy_gmol_path_field_for_field(smiles: str) -> None:
    direct, info = cmol_from_smiles(smiles)
    legacy_gmol, _ = gmol_from_smiles(smiles)
    legacy = cmol_from_gmol(legacy_gmol, perceive_aromaticity=True)

    assert info.smarts_string == smiles.strip()
    assert info.messages == []
    for field in (
        "Z",
        "M",
        "A",
        "C",
        "D",
        "H",
        "h",
        "v",
        "X",
        "R",
        "r",
        "x",
        "bonds",
        "atom_map",
    ):
        np.testing.assert_array_equal(
            getattr(direct, field),
            getattr(legacy, field),
            err_msg=f"field {field!r} differed for {smiles!r}",
        )


def test_processing_closure_is_idempotent_and_tracks_dependencies() -> None:
    assert processing_closure(MoleculeProcessing.NONE) == MoleculeProcessing.NONE
    assert (
        processing_closure(MoleculeProcessing.RING_MEMBERSHIP)
        == MoleculeProcessing.RING_DESCRIPTORS
    )
    assert processing_closure(MoleculeProcessing.AROMATICITY) == (
        MoleculeProcessing.AROMATICITY | MoleculeProcessing.HYDROGENS
    )
    assert processing_closure(MoleculeProcessing.VALENCE) == (
        MoleculeProcessing.VALENCE | MoleculeProcessing.HYDROGENS
    )
    for flag in (
        MoleculeProcessing.NONE,
        MoleculeProcessing.HYDROGENS,
        MoleculeProcessing.AROMATICITY,
        MoleculeProcessing.VALENCE,
        MoleculeProcessing.RING_CONNECTIVITY,
        MoleculeProcessing.RING_MEMBERSHIP,
        MoleculeProcessing.STOCK,
        MoleculeProcessing.FULL,
    ):
        closed = processing_closure(flag)
        assert processing_closure(closed) == closed


@pytest.mark.parametrize("smiles", ("c1ccccc1OC", "c1ccc2[nH]ccc2c1", "C1=CC=CC=C1"))
def test_selective_cmol_from_smiles_and_perceive_cmol_upgrade(smiles: str) -> None:
    full = cmol_from_smiles(smiles, processing=MoleculeProcessing.FULL)[0]
    stock = cmol_from_smiles(smiles, processing=MoleculeProcessing.STOCK)[0]
    conn = cmol_from_smiles(
        smiles,
        processing=MoleculeProcessing.STOCK | MoleculeProcessing.RING_CONNECTIVITY,
    )[0]
    minimal = cmol_from_smiles(smiles, processing=MoleculeProcessing.NONE)[0]

    # STOCK computes A, H, v but leaves R, r, x unknown (-1).
    np.testing.assert_array_equal(stock.A, full.A)
    np.testing.assert_array_equal(stock.H, full.H)
    np.testing.assert_array_equal(stock.v, full.v)
    np.testing.assert_array_equal(stock.bonds, full.bonds)
    assert stock.R.tolist() == [-1] * stock.atom_count
    assert stock.r.tolist() == [-1] * stock.atom_count
    assert stock.x.tolist() == [-1] * stock.atom_count

    # RING_CONNECTIVITY-only populates x without computing R, r.
    np.testing.assert_array_equal(conn.x, full.x)
    assert conn.R.tolist() == [-1] * conn.atom_count
    assert conn.r.tolist() == [-1] * conn.atom_count

    # NONE leaves unwritten hydrogens and all derived descriptors at -1, while keeping written H.
    assert any(val == -1 for val in minimal.H.tolist())
    assert minimal.v.tolist() == [-1] * minimal.atom_count
    assert minimal.R.tolist() == [-1] * minimal.atom_count

    # Copy-on-write upgrades recover exact FULL molecule.
    upgraded_from_stock = perceive_cmol(stock, MoleculeProcessing.FULL)
    upgraded_from_minimal = perceive_cmol(minimal, MoleculeProcessing.FULL)
    for upgraded in (upgraded_from_stock, upgraded_from_minimal):
        for field in (
            "Z",
            "M",
            "A",
            "C",
            "D",
            "H",
            "h",
            "v",
            "X",
            "R",
            "r",
            "x",
            "bonds",
        ):
            np.testing.assert_array_equal(
                getattr(upgraded, field), getattr(full, field)
            )

    # Already-full molecule returns itself with zero work.
    assert perceive_cmol(full, MoleculeProcessing.FULL) is full


def test_required_processing_inspects_lhs_queries_and_recursive_smarts() -> None:
    bare = parse_reaction_smarts("[#6:1]~[#8:2]>>[#6:1].[#8:2]")
    assert required_processing([bare]) == MoleculeProcessing.NONE

    ring_bond = parse_reaction_smarts("[#6:1]@[#6:2]>>[#6:1].[#6:2]")
    assert MoleculeProcessing.RING_CONNECTIVITY in required_processing([ring_bond])
    assert MoleculeProcessing.RING_MEMBERSHIP not in required_processing([ring_bond])

    ring_size = parse_reaction_smarts("[c;r6:1][O:2]>>[c:1].[O:2]")
    needed = required_processing([ring_size])
    assert MoleculeProcessing.AROMATICITY in needed
    assert MoleculeProcessing.RING_MEMBERSHIP in needed
    assert MoleculeProcessing.RING_CONNECTIVITY in needed

    recursive = parse_reaction_smarts("[#6;$([#6;R1]):1]~[#8:2]>>[#6:1].[#8:2]")
    assert MoleculeProcessing.RING_MEMBERSHIP in required_processing([recursive])


@pytest.mark.parametrize("smiles", DIVERSE_SMILES)
@pytest.mark.parametrize("n_bits", (256, 2048))
def test_cmol_circular_fingerprint_words_bit_exact_with_gmol_reference(
    smiles: str, n_bits: int
) -> None:
    cfg = CircularFingerprintConfig(n_bits=n_bits, radius=2)
    full = cmol_from_smiles(smiles, processing=MoleculeProcessing.FULL)[0]
    stock = cmol_from_smiles(smiles, processing=MoleculeProcessing.STOCK)[0]
    expected = circular_fingerprint_words(gmol_from_cmol(full), cfg)
    np.testing.assert_array_equal(cmol_circular_fingerprint_words(full, cfg), expected)
    np.testing.assert_array_equal(cmol_circular_fingerprint_words(stock, cfg), expected)


def test_cpu_reaction_matcher_before_match_and_after_split_parity() -> None:
    smiles_list = ["c1ccccc1OC", "c1ccc(OC)cc1"]
    rule = parse_reaction_smarts("[c;R1;r6;x2:1][O:2][C:3]>>[c:1][O:2].[C:3]")

    full_mols = [
        cmol_from_smiles(s, processing=MoleculeProcessing.FULL)[0] for s in smiles_list
    ]
    stock_mols = [
        cmol_from_smiles(s, processing=MoleculeProcessing.STOCK)[0] for s in smiles_list
    ]

    ref = CpuReactionMatcher([rule])
    deferred = CpuReactionMatcher(
        [rule],
        processing=ReactionProcessing(
            before_match=MoleculeProcessing.RING_DESCRIPTORS,
            after_split=MoleculeProcessing.STOCK,
        ),
    )

    ref_precursors, ref_hits = ref.match(full_mols, n_jobs=1)
    def_precursors, def_hits = deferred.match(stock_mols, n_jobs=1)

    np.testing.assert_array_equal(def_hits, ref_hits)
    assert len(def_precursors) == len(ref_precursors)
    for got, want in zip(def_precursors, ref_precursors):
        np.testing.assert_array_equal(got.Z, want.Z)
        np.testing.assert_array_equal(got.A, want.A)
        np.testing.assert_array_equal(got.H, want.H)
        np.testing.assert_array_equal(got.bonds, want.bonds)
        assert got.R.tolist() == [-1] * got.atom_count


def test_parallel_map_processes_and_chunks_match_serial() -> None:
    items = list(range(100))
    expected = tuple(x * x for x in items)

    assert parallel_map_processes(_square_item, items, n_jobs=1) == expected
    assert (
        parallel_map_processes(_square_item, items, n_jobs=2, chunk_size=25) == expected
    )
    assert parallel_map_processes(_square_item, (), n_jobs=2) == ()

    chunk_sums_serial = parallel_map_chunks(_sum_chunk, items, n_jobs=1, chunk_size=25)
    chunk_sums_proc = parallel_map_chunks(_sum_chunk, items, n_jobs=2, chunk_size=25)
    assert chunk_sums_proc == chunk_sums_serial
    assert sum(chunk_sums_proc) == sum(items)


def test_mol_seed_from_smiles_atom_count() -> None:
    seed = mol_seed_from_smiles("c1ccccc1")
    assert seed.atom_count == 6
