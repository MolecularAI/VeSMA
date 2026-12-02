from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from vertsy.heuristics import strongest
from vertsy.similarity import (
    cmol_circular_matrix,
    cmol_circular_words,
    cmol_stock,
    colliding_stock_neighbours,
    stock_of,
    stock_similarity,
    unpack_bits,
)
from vesma import cmol_from_smiles
from vesma.circularfp import CircularFingerprintConfig
from vesma.keyer import short_ring_wl_keyer

STOCK = ("CCO", "c1ccccc1", "CC(=O)O", "CCN", "c1ccncc1")


def cmols(smiles: tuple[str, ...] | list[str]):
    return [cmol_from_smiles(smi)[0] for smi in smiles]


# --------------------------------------------------------------------------- RDKit-free core


def test_packages_and_pure_vesma_similarity_work_without_rdkit() -> None:
    """Neither importing vertsy/vesma nor scoring VeSMA circular fingerprints needs RDKit."""
    script = """
import sys
from importlib.abc import MetaPathFinder

class BlockRdkit(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname == "rdkit" or fullname.startswith("rdkit."):
            raise ModuleNotFoundError("rdkit blocked by test", name=fullname)
        return None

sys.meta_path.insert(0, BlockRdkit())

import vesma
import vesma.rdkit_fingerprints
import vertsy
import vertsy.similarity
import vertsy.cuda_similarity
import vertsy.metal_similarity
import vertsy.preprocess

stock_smiles = ("CCO", "c1ccccc1", "CC(=O)O")
stock_cmols = [vesma.cmol_from_smiles(s)[0] for s in stock_smiles]
dense = vertsy.similarity.stock_similarity(
    stock_cmols,
    fingerprint=vertsy.similarity.cmol_circular_matrix,
    weight=1.0,
)
assert dense(stock_cmols).tolist() == [0.0, 0.0, 0.0]

words = vertsy.similarity.cmol_circular_words(stock_cmols)
packed = vertsy.similarity.cmol_stock(words, weight=1.0)
assert packed(stock_cmols).tolist() == [0.0, 0.0, 0.0]

prepared = vertsy.preprocess.prepare_targets(("C(O)C", "CCO", "CCC"))
assert [t.duplicate_of for t in prepared] == [None, 1, None]
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"


def test_vesma_circular_similarity_agrees_between_packed_and_dense() -> None:
    """VeSMA circular fingerprints plug into both packed and dense scans and give the same answer."""
    config = CircularFingerprintConfig(n_bits=2048, radius=2)
    stock = cmols(STOCK)
    queries = cmols(["CCOC", "c1ccc(O)cc1", "CCO"])

    dense = stock_similarity(
        stock,
        fingerprint=lambda rows: cmol_circular_matrix(rows, config),
        weight=2.0,
    )
    packed = cmol_stock(cmol_circular_words(stock, config), weight=2.0, config=config)

    assert dense(queries) == pytest.approx(packed(queries), abs=1e-5)
    assert dense(stock) == pytest.approx(np.zeros(len(stock)), abs=1e-6)


def test_unpack_bits_handles_empty_batches() -> None:
    empty = np.zeros((0, 32), dtype=np.uint64)
    unpacked = unpack_bits(empty)
    assert unpacked.shape == (0, 2048)
    assert unpacked.dtype == np.float32


def test_vesma_stock_of_and_collisions_need_no_rdkit() -> None:
    keys, heuristic = stock_of(
        STOCK,
        short_ring_wl_keyer,
        lambda rows: stock_similarity(
            cmols(rows), fingerprint=cmol_circular_matrix, weight=1.0
        ),
    )
    assert keys == {short_ring_wl_keyer.from_smiles(smi) for smi in STOCK}
    assert heuristic(cmols(STOCK)) == pytest.approx(np.zeros(len(STOCK)), abs=1e-6)
    hits = colliding_stock_neighbours(
        cmols(["CCO", "CCOC"]),
        cmols(STOCK),
        fingerprint=cmol_circular_matrix,
    )
    assert hits == [(0, 0, pytest.approx(1.0))]


# --------------------------------------------------------------------------- RDKit fingerprints


def _rdkit_views():
    from vesma.rdkit_fingerprints import (
        atom_pair_count_matrix,
        atom_pair_matrix,
        ecfp4_count_matrix,
        ecfp4_matrix,
        maccs_matrix,
        rdkit_path_matrix,
    )

    return {
        "ecfp4": ecfp4_matrix,
        "ecfp4-count": ecfp4_count_matrix,
        "path": rdkit_path_matrix,
        "atompair": atom_pair_matrix,
        "atompair-count": atom_pair_count_matrix,
        "maccs": maccs_matrix,
    }


def _rdkit_mols(smiles: tuple[str, ...] | list[str]):
    from rdkit import Chem

    return [Chem.MolFromSmiles(smi) for smi in smiles]


def test_stock_must_be_keyed_the_way_precursors_are() -> None:
    """Stock membership is decided in token space, so raw file SMILES cannot be the key."""
    pytest.importorskip("rdkit.Chem")
    from rdkit import Chem

    from vesma.keyer import rdkit_mol_canonical_smiles, rdkit_token_from_smiles

    stereo = "C[C@H](N)C(=O)O"
    stereo_token = rdkit_token_from_smiles(stereo)
    assert stereo_token != stereo, "fixture must carry stereochemistry"

    precursor_key = rdkit_mol_canonical_smiles(Chem.MolFromSmiles(stereo))
    raw_stock = frozenset({stereo})
    keyed_stock = frozenset({rdkit_token_from_smiles(stereo)})

    assert precursor_key not in raw_stock, "buyable molecule looks unbuyable"
    assert precursor_key in keyed_stock


def test_fingerprint_rows_keep_their_shape() -> None:
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import ecfp4_matrix

    matrix = ecfp4_matrix(_rdkit_mols(STOCK), n_bits=2048)
    assert matrix.shape == (len(STOCK), 2048)
    assert matrix.dtype == np.float32
    assert set(np.unique(matrix)) <= {0.0, 1.0}


def test_unparseable_smiles_raises_instead_of_corrupting_the_batch() -> None:
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import ecfp4_matrix_from_smiles

    with pytest.raises(ValueError, match="cannot parse SMILES at index 1"):
        ecfp4_matrix_from_smiles(["CCO", "not_a_molecule", "CCN"])


def test_a_none_molecule_raises_instead_of_corrupting_the_batch() -> None:
    pytest.importorskip("rdkit.Chem")
    from rdkit import Chem

    from vesma.rdkit_fingerprints import ecfp4_matrix

    with pytest.raises(ValueError, match="molecule at index 1 is None"):
        ecfp4_matrix([Chem.MolFromSmiles("CCO"), None, Chem.MolFromSmiles("CCN")])


def test_similarity_matches_rdkit_tanimoto_exactly() -> None:
    """The matmul is an optimisation, not an approximation."""
    pytest.importorskip("rdkit.Chem")
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdMolDescriptors

    from vesma.rdkit_fingerprints import ecfp4_matrix, parsed_smiles

    queries = ["CCOC", "c1ccc(O)cc1"]
    scored = stock_similarity(
        parsed_smiles(STOCK), fingerprint=ecfp4_matrix, weight=1.0
    )(_rdkit_mols(queries))

    stock_fps = [
        rdMolDescriptors.GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(s), 2, nBits=2048
        )
        for s in STOCK
    ]
    for index, smi in enumerate(queries):
        query_fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
            Chem.MolFromSmiles(smi), 2, nBits=2048
        )
        expected = 1.0 - max(DataStructs.BulkTanimotoSimilarity(query_fp, stock_fps))
        assert scored[index] == pytest.approx(expected, abs=1e-6)


def test_similarity_vanishes_at_the_stock() -> None:
    """The property that makes this a heuristic at all: zero distance once buyable."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import ecfp4_matrix, parsed_smiles

    scored = stock_similarity(
        parsed_smiles(STOCK), fingerprint=ecfp4_matrix, weight=1.0
    )(_rdkit_mols(STOCK))
    assert scored == pytest.approx(np.zeros(len(STOCK)), abs=1e-6)


def test_similarity_weight_scales_the_estimate() -> None:
    """`weight` is the admissibility knob, and at 1.0 the estimate never exceeds a reaction."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import ecfp4_matrix, parsed_smiles

    query = ["CCCCCCCCCCCCCCCCCC(=O)N1CCC(c2ccccc2)CC1"]
    stock = parsed_smiles(STOCK)
    plain = stock_similarity(stock, fingerprint=ecfp4_matrix, weight=1.0)(
        _rdkit_mols(query)
    )
    scaled = stock_similarity(stock, fingerprint=ecfp4_matrix, weight=10.0)(
        _rdkit_mols(query)
    )

    assert 0.0 <= plain[0] <= 1.0
    assert scaled[0] == pytest.approx(10.0 * plain[0], rel=1e-6)


def test_similarity_rejects_an_empty_stock() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        stock_similarity([], fingerprint=cmol_circular_matrix, weight=1.0)


def test_similarity_scores_an_empty_query_batch() -> None:
    heuristic = stock_similarity(
        cmols(STOCK), fingerprint=cmol_circular_matrix, weight=1.0
    )
    assert heuristic([]).shape == (0,)


@pytest.mark.parametrize(
    "kind",
    ["atompair", "atompair-count", "ecfp4", "ecfp4-count", "maccs", "path"],
)
def test_every_fingerprint_vanishes_at_the_stock(kind: str) -> None:
    """The one property a heuristic cannot trade away, checked per view rather than assumed."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import parsed_smiles

    fp = _rdkit_views()[kind]
    stock = parsed_smiles(STOCK)
    scored = stock_similarity(stock, fingerprint=fp, weight=1.0)(stock)
    assert scored == pytest.approx(np.zeros(len(STOCK)), abs=1e-6)
    matrix = fp(stock)
    assert 0 < matrix.sum() < matrix.size


def test_strongest_takes_the_tightest_bound_and_keeps_both_properties() -> None:
    """`strongest` must dominate each part, vanish at the stock, and never sum."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import (
        ecfp4_matrix,
        maccs_matrix,
        parsed_smiles,
        rdkit_path_matrix,
    )

    query = ["CCCCCCCCCCCCCCCCCC(=O)N1CCC(c2ccccc2)CC1", "CCOC"]
    stock = parsed_smiles(STOCK)
    parts = [
        stock_similarity(stock, fingerprint=fp, weight=1.0)
        for fp in (ecfp4_matrix, maccs_matrix, rdkit_path_matrix)
    ]
    scored = [part(_rdkit_mols(query)) for part in parts]
    combined = strongest(*parts)(_rdkit_mols(query))

    assert combined == pytest.approx(np.maximum.reduce(scored))
    for one in scored:
        assert np.all(combined >= one - 1e-6)
        assert np.all(combined <= np.sum(scored, axis=0) + 1e-6)
    assert strongest(*parts)(stock) == pytest.approx(np.zeros(len(STOCK)), abs=1e-6)
    assert strongest(*parts)([]).shape == (0,)


def test_strongest_needs_something_to_combine() -> None:
    with pytest.raises(ValueError, match="at least one"):
        strongest()


def test_one_neighbour_is_the_incumbent_and_more_is_an_average() -> None:
    """`neighbours=1` must be the old behaviour exactly, and k>1 the mean of the k nearest."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import ecfp4_matrix, parsed_smiles

    query = _rdkit_mols(["CCOC", "CCCCCCCCCCCCCCCCCC(=O)N1CCC(c2ccccc2)CC1"])
    stock = parsed_smiles(STOCK)
    nearest = stock_similarity(stock, fingerprint=ecfp4_matrix, weight=1.0)(query)
    explicit = stock_similarity(
        stock, fingerprint=ecfp4_matrix, weight=1.0, neighbours=1
    )(query)
    assert nearest == pytest.approx(explicit)

    for k in (2, 3, len(STOCK)):
        averaged = stock_similarity(
            stock, fingerprint=ecfp4_matrix, weight=1.0, neighbours=k
        )(query)
        assert np.all(averaged >= nearest - 1e-6)
    assert stock_similarity(
        stock, fingerprint=ecfp4_matrix, weight=1.0, neighbours=999
    )(query).shape == (2,)
    with pytest.raises(ValueError, match="at least one"):
        stock_similarity(stock, fingerprint=ecfp4_matrix, weight=1.0, neighbours=0)


def test_idf_reweights_bits_without_breaking_the_contract() -> None:
    """Rarity weighting changes the estimate but not what a heuristic has to be."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import ecfp4_matrix, parsed_smiles

    stock = parsed_smiles(STOCK)
    plain = stock_similarity(stock, fingerprint=ecfp4_matrix, weight=1.0)
    weighted = stock_similarity(stock, fingerprint=ecfp4_matrix, weight=1.0, idf=True)
    query = _rdkit_mols(
        ["CCOC(=O)c1ccccc1", "CCCCCCCCCCCCCCCCCC(=O)N1CCC(c2ccccc2)CC1"]
    )

    assert not np.allclose(plain(query), weighted(query))
    assert weighted(stock) == pytest.approx(np.zeros(len(STOCK)), abs=1e-6)
    scored = weighted(query)
    assert np.all(scored >= -1e-6) and np.all(scored <= 1.0 + 1e-6)


def test_the_generators_reproduce_the_deprecated_calls_they_replaced() -> None:
    """Switching to RDKit's fingerprint generators must not move any estimate."""
    pytest.importorskip("rdkit.Chem")
    from rdkit.Chem import rdMolDescriptors

    from vesma.rdkit_fingerprints import atom_pair_generator, morgan_generator

    probes = _rdkit_mols(
        [
            "CCOC(=O)c1ccccc1",
            "Cn1nc(C2CCC(=O)NC2=O)c2ccc(N3CCNCC3)cc21",
            "O=S(=O)(N)c1ccc(Cl)cc1",
            "C1CNCCN1",
        ]
    )
    n_bits = 2048
    morgan = morgan_generator(n_bits)
    atom_pair = atom_pair_generator(n_bits)
    for mol in probes:
        assert list(morgan.GetFingerprint(mol).GetOnBits()) == list(
            rdMolDescriptors.GetMorganFingerprintAsBitVect(
                mol, 2, nBits=n_bits
            ).GetOnBits()
        )
        assert morgan.GetCountFingerprint(mol).GetNonzeroElements() == (
            rdMolDescriptors.GetHashedMorganFingerprint(
                mol, 2, nBits=n_bits
            ).GetNonzeroElements()
        )
        assert list(atom_pair.GetFingerprint(mol).GetOnBits()) == list(
            rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                mol, nBits=n_bits
            ).GetOnBits()
        )
        assert atom_pair.GetCountFingerprint(mol).GetNonzeroElements() == (
            rdMolDescriptors.GetHashedAtomPairFingerprint(
                mol, nBits=n_bits
            ).GetNonzeroElements()
        )


def test_a_generator_is_built_once_per_width_and_reused() -> None:
    """The reason for the cache: one generator per width, not one per molecule."""
    pytest.importorskip("rdkit.Chem")
    from vesma.rdkit_fingerprints import atom_pair_generator, morgan_generator

    assert morgan_generator(2048) is morgan_generator(2048)
    assert morgan_generator(2048) is not morgan_generator(1024)
    assert atom_pair_generator(2048) is atom_pair_generator(2048)
