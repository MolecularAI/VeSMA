"""Tests for composable PreparedStock[K], CPU/Metal stock parity, and zero-rekey provenance."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tests.vertsy import bench_host_aostar
from vertsy.stock import (
    encode_vesma_stock_cpu,
    encode_vesma_stock_metal,
    encode_vesma_stock_metal_full,
    intersect_prepared_stocks,
    merge_prepared_stocks,
    notes_for,
    prepare_rdkit_stock,
    prepare_vesma_stock,
    vesma_stock_preparer,
)
from vesma.batch import ATOM_CAP_REFUSAL, with_overflow_fallback
from vesma.circularfp import CircularFingerprintConfig
from vesma.keyer import rdkit_smiles_keyer, short_ring_wl_keyer
from vesma.limits import GPU_MATCH_ATOM_CAP
from vesma.metal_circularfp import metal_circularfp_available

MIXED_STOCK_SMILES = (
    "CCO",
    "c1ccccc1",
    "C1=CC=CC=C1",
    "c1ccncc1",
    "C[C@H](O)N",
    "C[C@@H](O)N",
    "[C]",  # refused by VeSMA (open-shell)
    "not-a-smiles",  # parse refusal
    "c1cccc1",  # refused by VeSMA (invalid delocalized ring)
    "C" * 70,  # >64 heavy atoms: exercises Metal -> CPU fallback path
    "CC(=O)O",
)


def test_vesma_cpu_stock_serial_matches_parallel() -> None:
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)
    rows = MIXED_STOCK_SMILES * 60  # 660 rows -> crosses parallel threshold
    serial = encode_vesma_stock_cpu(rows, config=cfg, n_jobs=1)
    parallel = encode_vesma_stock_cpu(rows, config=cfg, n_jobs=2)

    assert parallel.keys == serial.keys
    assert parallel.row_count == serial.row_count == len(rows)
    assert parallel.refusals == serial.refusals
    np.testing.assert_array_equal(parallel.kept_indices, serial.kept_indices)
    np.testing.assert_array_equal(parallel.fingerprints, serial.fingerprints)


@pytest.mark.gpu
@pytest.mark.metal
def test_vesma_metal_stock_pure_records_overflow_and_matches_cpu_under_cap() -> None:
    if not metal_circularfp_available():
        pytest.skip("Metal backend not available")
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)
    under_cap = tuple(s for s in MIXED_STOCK_SMILES if s != "C" * 70)
    cpu_under = encode_vesma_stock_cpu(under_cap, config=cfg, n_jobs=1)
    metal_under = encode_vesma_stock_metal(under_cap, config=cfg, n_jobs=1)

    assert metal_under.keys == cpu_under.keys
    assert metal_under.row_count == cpu_under.row_count
    assert metal_under.refusals == cpu_under.refusals
    assert metal_under.overflow_indices.size == 0
    np.testing.assert_array_equal(metal_under.kept_indices, cpu_under.kept_indices)
    np.testing.assert_array_equal(metal_under.fingerprints, cpu_under.fingerprints)

    # Pure Metal records >64-atom molecules in overflow_indices without running CPU fallback.
    metal_pure = encode_vesma_stock_metal(MIXED_STOCK_SMILES, config=cfg, n_jobs=1)
    overflow_pos = MIXED_STOCK_SMILES.index("C" * 70)
    np.testing.assert_array_equal(metal_pure.overflow_indices, [overflow_pos])
    assert metal_pure.refusals[ATOM_CAP_REFUSAL] == 1
    assert len(metal_pure.keys) + metal_pure.refused == metal_pure.row_count


@pytest.mark.gpu
@pytest.mark.metal
def test_vesma_metal_stock_matches_cpu_including_oversized_fallback_and_refusals() -> (
    None
):
    if not metal_circularfp_available():
        pytest.skip("Metal backend not available")
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)
    cpu = encode_vesma_stock_cpu(MIXED_STOCK_SMILES, config=cfg, n_jobs=1)
    metal = encode_vesma_stock_metal_full(MIXED_STOCK_SMILES, config=cfg, n_jobs=1)

    assert metal.keys == cpu.keys
    assert metal.row_count == cpu.row_count
    assert metal.refusals == cpu.refusals
    assert metal.overflow_indices.size == 0
    np.testing.assert_array_equal(metal.kept_indices, cpu.kept_indices)
    np.testing.assert_array_equal(metal.fingerprints, cpu.fingerprints)


def test_vesma_stock_preparer_separates_capped_and_uncapped_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)
    rows = ("CCO", "C" * 70)
    calls: list[str] = []

    def capped_encoder(smiles, config, n_jobs):
        calls.append("capped")
        kept = encode_vesma_stock_cpu(("CCO",), config=config, n_jobs=1)
        return kept.__class__(
            keys=kept.keys,
            fingerprints=kept.fingerprints,
            kept_indices=kept.kept_indices,
            row_count=2,
            refusals={ATOM_CAP_REFUSAL: 1},
            overflow_indices=np.asarray([1], dtype=np.int32),
        )

    def uncapped_encoder(smiles, config, n_jobs):
        calls.append("uncapped")
        return encode_vesma_stock_cpu(smiles, config=config, n_jobs=1)

    capped_prep = vesma_stock_preparer(
        capped_encoder, fingerprint=cfg, atom_cap=GPU_MATCH_ATOM_CAP, n_jobs=1
    )
    uncapped_prep = vesma_stock_preparer(
        uncapped_encoder, fingerprint=cfg, atom_cap=None, n_jobs=1
    )

    capped_res = capped_prep(rows)
    uncapped_res = uncapped_prep(rows)
    assert len(capped_res.keys) == 1
    assert len(uncapped_res.keys) == 2
    assert calls == ["capped", "uncapped"]
    # Second call hits cache for both without colliding.
    assert capped_prep(rows).keys == capped_res.keys
    assert uncapped_prep(rows).keys == uncapped_res.keys
    assert calls == ["capped", "uncapped"]

    # Composing with_overflow_fallback recovers the overflow row via CPU.
    patched = with_overflow_fallback(capped_encoder, uncapped_encoder)(rows, cfg, 1)
    assert patched.keys == uncapped_res.keys
    assert patched.refusals == {}
    assert patched.overflow_indices.size == 0
    np.testing.assert_array_equal(patched.kept_indices, [0, 1])


def test_intersect_and_merge_prepared_stocks() -> None:
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)
    vesma = prepare_vesma_stock(
        MIXED_STOCK_SMILES, config=cfg, encode=encode_vesma_stock_cpu, n_jobs=1
    )
    rdkit = prepare_rdkit_stock(MIXED_STOCK_SMILES, n_bits=256, n_jobs=1)
    v_common, r_common = intersect_prepared_stocks(vesma, rdkit)

    assert len(v_common.keys) == len(r_common.keys)
    np.testing.assert_array_equal(v_common.kept_indices, r_common.kept_indices)
    # Partition invariant holds even when rows fail both toolkits under different reasons.
    assert len(v_common.keys) + v_common.refused == v_common.row_count
    assert len(r_common.keys) + r_common.refused == r_common.row_count

    # Merging two halves matches preparing the whole slice.
    half = len(MIXED_STOCK_SMILES) // 2
    part1 = encode_vesma_stock_cpu(MIXED_STOCK_SMILES[:half], config=cfg, n_jobs=1)
    part2 = encode_vesma_stock_cpu(MIXED_STOCK_SMILES[half:], config=cfg, n_jobs=1)
    merged = merge_prepared_stocks([part1, part2])
    assert merged.keys == vesma.keys
    assert merged.row_count == vesma.row_count
    assert merged.refusals == vesma.refusals
    np.testing.assert_array_equal(merged.kept_indices, vesma.kept_indices)
    np.testing.assert_array_equal(merged.fingerprints, vesma.fingerprints)


def test_prepare_labelled_slices_for_backends_builds_only_needed_stock(
    tmp_path: Path,
) -> None:
    smi = tmp_path / "mini.smi"
    smi.write_text("CCO\nc1ccccc1\n")
    slices = bench_host_aostar.stock_slices([smi], None)

    vesma_only = bench_host_aostar.merge_stocks(
        [
            p
            for _, p in bench_host_aostar.prepare_labelled_slices_for_backends(
                slices, ("metal",), n_jobs=1
            )
        ]
    )
    assert len(vesma_only.wl_keys) == 2
    assert len(vesma_only.rdkit_keys) == 0
    assert vesma_only.usable == 2

    rdkit_only = bench_host_aostar.merge_stocks(
        [
            p
            for _, p in bench_host_aostar.prepare_labelled_slices_for_backends(
                slices, ("rdkit",), n_jobs=1
            )
        ]
    )
    assert len(rdkit_only.wl_keys) == 0
    assert len(rdkit_only.rdkit_keys) == 2
    assert rdkit_only.usable == 2

    both = bench_host_aostar.merge_stocks(
        [
            p
            for _, p in bench_host_aostar.prepare_labelled_slices_for_backends(
                slices, ("metal", "rdkit"), n_jobs=1
            )
        ]
    )
    assert len(both.wl_keys) == 2
    assert len(both.rdkit_keys) == 2
    assert both.usable == 2


def test_catalogues_for_leaves_zero_rekey_preserves_stereoisomer_and_overlap_collisions(
    tmp_path: Path,
) -> None:
    """Zero-rekey provenance reports all suppliers and all colliding stereoisomer IDs."""
    enamine = tmp_path / "enamine.smi"
    # Two enantiomers sharing the same stereochemistry-agnostic key + duplicate SMILES with 2 IDs.
    enamine.write_text(
        "C[C@H](O)N\tEN300-001\n"
        "C[C@@H](O)N\tEN300-002\n"
        "C[C@H](O)N\tEN300-003\n"
        "CCO\tEN300-999\n"
    )
    reagents = tmp_path / "reagents.smi"
    reagents.write_text("CCO\tethanol\n")
    bare = tmp_path / "bare.smi"
    bare.write_text("c1ccccc1\n")

    # Query using VeSMA WL keys (no RDKit involved!).
    leaf_smiles = ("CC(O)N", "CCO", "c1ccccc1", "CCC")
    wl_leaves = {s: short_ring_wl_keyer.from_smiles(s) for s in leaf_smiles}
    wl_cats = bench_host_aostar.catalogues_for_leaves(
        [enamine, reagents, bare], wl_leaves.values(), use_vesma=True, n_jobs=1
    )
    wl_found = notes_for(wl_cats, wl_leaves)
    assert wl_found["CC(O)N"] == [
        "enamine.smi: EN300-001",
        "enamine.smi: EN300-002",
        "enamine.smi: EN300-003",
    ]
    assert wl_found["CCO"] == ["enamine.smi: EN300-999", "reagents.smi: ethanol"]
    assert wl_found["c1ccccc1"] == ["bare.smi"]
    assert "CCC" not in wl_found

    # Exact same API works for RDKit-only runs too!
    rdkit_leaves = {s: rdkit_smiles_keyer.from_smiles(s) for s in leaf_smiles}
    rdkit_cats = bench_host_aostar.catalogues_for_leaves(
        [enamine, reagents, bare], rdkit_leaves.values(), use_vesma=False, n_jobs=1
    )
    rdkit_found = notes_for(rdkit_cats, rdkit_leaves)
    assert rdkit_found == wl_found
