"""Metal GPU standalone perception parity tests against CPU perception."""

from __future__ import annotations

import numpy as np
import pytest

from vesma import (
    CircularFingerprintConfig,
    MoleculeProcessing,
    cmol_circular_fingerprint_words,
    cmol_from_smiles,
    mol_seed_from_smiles,
)
from vesma.keyer import short_ring_wl_keyer
from vesma.metal_circularfp import (
    compute_circular_fingerprints_metal,
    metal_circularfp_available,
)
from vesma.metal_reaction_matcher import metal_stack_mols
from vesma.metal_retro import (
    REJECTION_NONE,
    metal_perceive_batch,
    metal_wl_hash,
    pack_mol_seeds,
)

pytestmark = [pytest.mark.gpu, pytest.mark.metal]

SAMPLE_SMILES = (
    "C",
    "CCO",
    "c1ccccc1",
    "C1=CC=CC=C1",
    "c1ccncc1",
    "c1cc[nH]c1",
    "c1ccc2ccccc2c1",
    "c1ccc2[nH]ccc2c1",
    "C12C3C4C1C5C2C3C45",
    "[13CH3]CO",
    "[NH4+]",
    "CC(=O)[O-]",
    "C[N+](=O)[O-]",
    "O=S(=O)(O)c1ccc(N)cc1",
    "c1ccc(-c2ccncc2)cc1",
    # Known chemistry refusals (open-shell radicals / invalid delocalized systems):
    "[C]",
    "[N]",
    "CC1(C)CCCC(C)(C)N1[O]",
    "c1cccc1",
)


def _skip_unless_metal() -> None:
    if not metal_circularfp_available():
        pytest.skip("Metal backend not available")


@pytest.mark.parametrize(
    "processing", (MoleculeProcessing.STOCK, MoleculeProcessing.FULL)
)
def test_metal_perceive_batch_matches_cpu_acceptance_wl_and_circfp(
    processing: MoleculeProcessing,
) -> None:
    _skip_unless_metal()
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)
    seeds = [mol_seed_from_smiles(s) for s in SAMPLE_SMILES]
    packed = pack_mol_seeds(seeds)

    result = metal_perceive_batch(packed, processing=processing, chunk_size=7)
    ok_mask = result.rejection_reasons == REJECTION_NONE

    wl = metal_wl_hash(
        result.atoms[ok_mask], result.bonds[ok_mask], result.atom_counts[ok_mask]
    )
    gpu_keys = list(zip(wl.hash_lo.tolist(), wl.hash_hi.tolist(), strict=True))
    gpu_fps = compute_circular_fingerprints_metal(
        result.atoms[ok_mask], result.bonds[ok_mask], result.atom_counts[ok_mask], cfg
    )

    gpu_pos = 0
    for idx, smiles in enumerate(SAMPLE_SMILES):
        try:
            cpu_mol = cmol_from_smiles(smiles, processing=processing)[0]
            cpu_ok = True
        except Exception:
            cpu_ok = False
        assert bool(ok_mask[idx]) is cpu_ok, f"acceptance mismatch on {smiles!r}"
        if not cpu_ok:
            continue
        assert gpu_keys[gpu_pos] == short_ring_wl_keyer(cpu_mol)
        np.testing.assert_array_equal(
            gpu_fps[gpu_pos], cmol_circular_fingerprint_words(cpu_mol, cfg)
        )
        if processing == MoleculeProcessing.FULL:
            expected_packed = metal_stack_mols([cpu_mol])
            np.testing.assert_array_equal(result.atoms[idx], expected_packed.atoms[0])
            np.testing.assert_array_equal(result.bonds[idx], expected_packed.bonds[0])
        gpu_pos += 1
