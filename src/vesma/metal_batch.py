"""Streaming Metal SMILES parsing into :class:`MetalMoleculeBatch` and pure-Metal batch encoding.

Stays strictly pure Metal: molecules exceeding :data:`GPU_MATCH_ATOM_CAP` (64 atoms) are
recorded in ``overflow_indices`` under :data:`ATOM_CAP_REFUSAL` rather than falling back to
CPU inside this module. Callers that want uncapped CPU parity compose
:func:`vesma.batch.with_overflow_fallback` around :func:`encode_smiles_metal`.
"""

from __future__ import annotations

import multiprocessing as mp
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import partial

import numpy as np

from .batch import (
    ATOM_CAP_REFUSAL,
    CPU_BATCH_MIN_PARALLEL_ROWS,
    EncodedBatch,
    ParsedBatch,
    empty_encoded,
    encode_chunk,
    merge_encoded,
)
from .circularfp import CircularFingerprintConfig
from .cmol_builder import cmol_from_seed
from .identity import MolSeed, WlToken, mol_seed_from_smiles
from .limits import GPU_MATCH_ATOM_CAP
from .metal_circularfp import compute_circular_fingerprints_metal
from .metal_retro import (
    REJECTION_NONE,
    MetalMoleculeBatch,
    PackedSeedBatch,
    _empty_batch,
    metal_concat_batches,
    metal_perceive_batch,
    metal_short_ring_wl_key,
    metal_stack_mols,
    pack_mol_seeds,
)
from .parallel import chunked, effective_n_jobs, resolve_n_jobs
from .processing import MoleculeProcessing

__all__ = [
    "METAL_BATCH_CHUNK_ROWS",
    "MetalMoleculeBatch",
    "ParsedSeedChunk",
    "encode_smiles_metal",
    "metal_circular_fingerprints",
    "metal_concat_batches",
    "metal_parse_smiles_batches",
    "metal_short_ring_wl_key",
    "metal_stack_mols",
    "parse_seed_chunk_for_metal",
]

METAL_BATCH_CHUNK_ROWS = 4096


@dataclass(frozen=True)
class ParsedSeedChunk:
    """One CPU-parsed SMILES chunk packed for Metal perception, with cap-overflow indices."""

    row_count: int
    gpu_indices: np.ndarray  # (M,) int32 local indices within chunk
    gpu_batch: PackedSeedBatch
    gpu_smiles: tuple[str, ...]  # aligned with gpu_indices for refusal diagnostics
    failed_indices: np.ndarray  # parse + overflow failures
    overflow_indices: np.ndarray  # >GPU_MATCH_ATOM_CAP rows
    parse_refusals: dict[str, int]


def parse_seed_chunk_for_metal(chunk: tuple[str, ...]) -> ParsedSeedChunk:
    """Parse SMILES -> :class:`MolSeed` and pack ``<= 64``-atom rows for Metal perception."""
    seeds: list[MolSeed] = []
    gpu_indices: list[int] = []
    gpu_smiles: list[str] = []
    failed: list[int] = []
    overflow: list[int] = []
    refusals: Counter[str] = Counter()

    for idx, smiles in enumerate(chunk):
        try:
            seed = mol_seed_from_smiles(smiles)
        except Exception as exc:  # noqa: BLE001 - refusal reason is data
            refusals[type(exc).__name__] += 1
            failed.append(idx)
            continue

        if seed.atom_count <= GPU_MATCH_ATOM_CAP:
            seeds.append(seed)
            gpu_indices.append(idx)
            gpu_smiles.append(smiles)
        else:
            refusals[ATOM_CAP_REFUSAL] += 1
            failed.append(idx)
            overflow.append(idx)

    return ParsedSeedChunk(
        row_count=len(chunk),
        gpu_indices=np.asarray(gpu_indices, dtype=np.int32),
        gpu_batch=pack_mol_seeds(seeds),
        gpu_smiles=tuple(gpu_smiles),
        failed_indices=np.asarray(failed, dtype=np.int32),
        overflow_indices=np.asarray(overflow, dtype=np.int32),
        parse_refusals=dict(refusals),
    )


def cpu_refusal_name(smiles: str, processing: MoleculeProcessing) -> str:
    """Exact CPU exception class name for a row that Metal perception rejected."""
    try:
        seed = mol_seed_from_smiles(smiles)
        cmol_from_seed(seed, processing=processing)
    except Exception as exc:  # noqa: BLE001
        return type(exc).__name__
    return "MetalPerceptionRejection"


def stream_parsed_seed_chunks(
    smiles: Sequence[str],
    *,
    chunk_size: int,
    n_jobs: int | None,
) -> Iterator[ParsedSeedChunk]:
    chunks = chunked(smiles, chunk_size)
    jobs = resolve_n_jobs(n_jobs)
    use_pool = (
        jobs != 1
        and len(smiles) >= CPU_BATCH_MIN_PARALLEL_ROWS
        and len(chunks) > 1
        and effective_n_jobs(jobs) > 1
    )
    if use_pool:
        workers = min(effective_n_jobs(jobs), len(chunks))
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            yield from pool.imap(parse_seed_chunk_for_metal, chunks, chunksize=1)
    else:
        for chunk in chunks:
            yield parse_seed_chunk_for_metal(chunk)


def perceive_seed_chunk_on_metal(
    parsed: ParsedSeedChunk,
    *,
    processing: MoleculeProcessing,
    chunk_size: int,
) -> ParsedBatch[MetalMoleculeBatch]:
    refusals: Counter[str] = Counter(parsed.parse_refusals)
    if not len(parsed.gpu_batch):
        return ParsedBatch(
            batch=_empty_batch(),
            kept_indices=np.zeros(0, dtype=np.int32),
            failed_indices=parsed.failed_indices,
            overflow_indices=parsed.overflow_indices,
            row_count=parsed.row_count,
            refusals=dict(refusals),
        )

    perceived = metal_perceive_batch(
        parsed.gpu_batch,
        processing=processing,
        chunk_size=chunk_size,
    )
    ok_mask = perceived.rejection_reasons == REJECTION_NONE
    failed = parsed.failed_indices
    if not np.all(ok_mask):
        bad_local = np.flatnonzero(~ok_mask)
        for bad_idx in bad_local.tolist():
            refusals[cpu_refusal_name(parsed.gpu_smiles[bad_idx], processing)] += 1
        gpu_failed = parsed.gpu_indices[bad_local]
        failed = (
            np.sort(np.concatenate([failed, gpu_failed])) if failed.size else gpu_failed
        )

    ok_batch = perceived.batch[ok_mask] if np.any(ok_mask) else _empty_batch()
    kept_indices = (
        parsed.gpu_indices[ok_mask] if np.any(ok_mask) else np.zeros(0, dtype=np.int32)
    )
    return ParsedBatch(
        batch=ok_batch,
        kept_indices=kept_indices,
        failed_indices=failed,
        overflow_indices=parsed.overflow_indices,
        row_count=parsed.row_count,
        refusals=dict(refusals),
    )


def metal_parse_smiles_batches(
    smiles: Sequence[str],
    *,
    processing: MoleculeProcessing = MoleculeProcessing.STOCK,
    chunk_size: int = METAL_BATCH_CHUNK_ROWS,
    n_jobs: int | None = None,
) -> Iterator[ParsedBatch[MetalMoleculeBatch]]:
    """Stream SMILES into perceived :class:`MetalMoleculeBatch` chunks with bounded memory."""
    if not smiles:
        return
    for parsed in stream_parsed_seed_chunks(
        smiles, chunk_size=chunk_size, n_jobs=n_jobs
    ):
        yield perceive_seed_chunk_on_metal(
            parsed, processing=processing, chunk_size=chunk_size
        )


def metal_circular_fingerprints(
    batch: MetalMoleculeBatch,
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
) -> np.ndarray:
    """Compute packed circular fingerprints on Metal for a :class:`MetalMoleculeBatch`."""
    if not len(batch):
        return np.zeros((0, config.n_bits // 64), dtype=np.uint64)
    return compute_circular_fingerprints_metal(
        batch.atoms, batch.bonds, batch.atom_counts, config
    )


def encode_smiles_metal(
    smiles: Sequence[str],
    config: CircularFingerprintConfig = CircularFingerprintConfig(),
    n_jobs: int | None = None,
    *,
    processing: MoleculeProcessing = MoleculeProcessing.STOCK,
) -> EncodedBatch[WlToken]:
    """Encode ``<= 64``-atom SMILES to WL keys and circular fingerprints on Apple Metal."""
    if not smiles:
        return empty_encoded(config.n_bits)
    fp_fn = partial(metal_circular_fingerprints, config=config)
    encoded_chunks = (
        encode_chunk(
            parsed,
            key=metal_short_ring_wl_key,
            fingerprint=fp_fn,
            n_bits=config.n_bits,
        )
        for parsed in metal_parse_smiles_batches(
            smiles, processing=processing, n_jobs=n_jobs
        )
    )
    return merge_encoded(encoded_chunks, n_bits=config.n_bits)
