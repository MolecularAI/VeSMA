"""Cold-start performance benchmarks for stock preparation and template parsing."""

from __future__ import annotations

from time import perf_counter

import pytest

from tests.vertsy.bench_host_aostar import (
    STOCK_FILES,
    TEMPLATE_FILES,
    load_merged_library,
    stock_slices,
)
from vertsy.stock import encode_vesma_stock_cpu, encode_vesma_stock_metal
from vesma.circularfp import CircularFingerprintConfig
from vesma.metal_circularfp import metal_circularfp_available
from vesma.reaction import reaction_patterns_from_smarts

pytestmark = [pytest.mark.perf, pytest.mark.external_data]


def test_perf_stock_cold_start_enamine_sample() -> None:
    """Compare CPU serial vs CPU spawn vs Metal GPU stock preparation on 10k Enamine rows."""
    enamine = STOCK_FILES["enamine"]
    if not enamine.exists():
        pytest.skip(f"missing {enamine}")

    smiles = stock_slices([enamine], None)[0][1]
    sample = smiles[:: max(1, len(smiles) // 10_000)][:10_000]
    cfg = CircularFingerprintConfig(n_bits=256, radius=2)

    t0 = perf_counter()
    cpu_par = encode_vesma_stock_cpu(sample, config=cfg, n_jobs=-1)
    dt_cpu = perf_counter() - t0
    print(f"\n[perf] CPU spawn (10k): {dt_cpu:.2f}s (kept={len(cpu_par.keys)})")

    if metal_circularfp_available():
        # Warm up Metal shaders before timing
        _ = encode_vesma_stock_metal(sample[:16], config=cfg, n_jobs=1)
        t0 = perf_counter()
        metal = encode_vesma_stock_metal(sample, config=cfg, n_jobs=-1)
        dt_metal = perf_counter() - t0
        print(f"[perf] Metal GPU (10k): {dt_metal:.2f}s (kept={len(metal.keys)})")
        assert metal.keys == cpu_par.keys
        assert metal.refusals == cpu_par.refusals


def test_perf_raw68k_template_cold_parse() -> None:
    """Measure cold uncached template parsing for raw68k across spawn workers."""
    raw68k = TEMPLATE_FILES["raw68k"]
    if not raw68k.exists():
        pytest.skip(f"missing {raw68k}")
    lib = load_merged_library([("raw68k", raw68k)])
    sample = lib.smarts[:2000]
    t0 = perf_counter()
    patterns = reaction_patterns_from_smarts(sample, cache=False, n_jobs=-1)
    dt = perf_counter() - t0
    print(
        f"\n[perf] raw68k cold parse (2k, spawn): {dt:.2f}s -> {dt * len(lib.smarts) / len(sample):.1f}s full"
    )
    assert len(patterns) == len(sample)
