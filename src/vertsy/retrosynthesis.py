"""Retrosynthesis search assembly with Paper 2 defaults.

Binds execution backends (Metal, CUDA, CPU, RDKit) to AO* search with Paper 2 defaults
(bottleneck fold, extensive stock-distance heuristic, two-rung anytime schedule,
yield-based selectivity pricing, algebraic veto walls, route replay, pot mixtures,
and alternatives reporting).
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, Protocol

import numpy as np

from vesma import cmol_from_smiles, reaction_patterns_from_smarts
from vesma.circularfp import CircularFingerprintConfig
from vesma.cmol import CMol
from vesma.keyer import (
    batch_keyer,
    cmol_rdkit_smiles_keyer,
    cmol_smiles_keyer,
    short_ring_wl_keyer,
)
from vesma.limits import GPU_MATCH_ATOM_CAP
from vesma.matcher import HitArray, Pair, keyed_match
from vesma.reaction import ReactionPattern
from vesma.rejection import ChemistryRejection

from .aostar import (
    Fold,
    anytime_step,
    aostar,
    bottleneck_fold,
    committed_application_leaves,
    global_leaves,
)
from .costs import (
    Factors,
    StepPrice,
    Substrate,
    application_price,
    banded,
    by_rule,
    compose_substrate,
    compounded,
    constant_step,
    cost_of_factor,
    forbidden,
    rule_price,
    shared,
    zero_based,
)
from .expansions import Expansions
from .filters import Veto, host_screen, refusal_wins, vetoed
from .interner import DictInterner
from .metrics import (
    minimum_route_depth,
    precursor_route_counts_by_first_disconnection,
    prepare_graph,
)
from .mixture import ExpectedPeak, expected_mixture
from .replay import (
    alternative_names,
    molecule_name,
    replayed_names,
    step_precursor_names,
    template_replay_routes,
)
from .route_alternatives import (
    route_report,
    stored_veto_validator,
    target_exploration_status,
)
from .route_reports import archive_route
from .route_selection import select_solved_routes
from .routes import Route, SidRoute, decode_route
from .rules import DEFAULT_FORWARD_YIELD, ForwardRules, RetroRules, VetoRules
from .search import concat_object_batches, expansion, measured, object_mol_array
from .search import step as expansion_step
from .selectivity import (
    Competes,
    Reduce,
    competitor_probe,
    conditions_allow,
    different_site,
    distinct_outcomes,
    object_combine,
    same_site,
    severity_outcomes,
    site_probe,
    unmeasured,
)
from .similarity import (
    AtomsFromStock,
    HostNearestScan,
    batch_fingerprint,
    cmol_stock,
    packed_nearest_stock,
    packed_stock,
)
from .stock import (
    StockSlice,
    encode_vesma_stock_cpu,
    encode_vesma_stock_metal,
    prepare_stock_slices,
    rdkit_stock_preparer,
    vesma_stock_preparer,
)
from .store.numpy_store import NumpyExpansionStore

__all__ = [
    "Backend",
    "BackendBuilder",
    "PAPER2_FINGERPRINT",
    "TargetResult",
    "build_step_mixture",
    "cpu_backend",
    "cuda_available",
    "cuda_backend",
    "detect_backend_builder",
    "measure_layer",
    "metal_available",
    "metal_backend",
    "paper2_pricing",
    "rdkit_available",
    "rdkit_backend",
    "run_target",
]

# Paper 2 defaults (vesma-retrosynthesis).
PAPER2_FINGERPRINT = CircularFingerprintConfig(n_bits=256, radius=2)
GREEDY_STEP = 0.001
RELAXED_STEP = 1.0
YIELD_SITES = shared(0.85, floor=0.5)
YIELD_CONSTRUCTIVE = zero_based(shared(0.80, floor=0.45))
SEVERITY_EDGES = (0.56, 0.49, 0.41)
SEVERITY_SURVIVALS = (1.0, 0.60, 0.52, 0.44, 0.37)
ROUTE_STEP_FACTOR = 0.9
ROUTE_DEPTH_SLACK = 2
ROUTE_COST_SLACK = 3.0
ROUTE_CANDIDATE_LIMIT = 400
ROUTE_STATE_LIMIT = 20_000
ROUTE_COUNT_CAP = 10**100

FULL_FORWARD_CHANNELS = (
    "sites",
    "competitors",
    "competitors:constructive",
    "competitors:destructive",
    "competitors:severity",
)


# --------------------------------------------------------------------------- chemistry layers


def competes_predicate(channel: str, forward: ForwardRules) -> Competes:
    runs_here = conditions_allow(forward.conditions, forward.requires)
    if channel == "competitors":
        return runs_here
    destructive = frozenset(
        rule for rule, band in enumerate(forward.severity) if band == "destructive"
    )
    if channel in ("competitors:destructive", "competitors:severity"):
        return lambda intended, candidate: (
            runs_here(intended, candidate) and candidate in destructive
        )
    if channel == "competitors:constructive":
        return lambda intended, candidate: (
            runs_here(intended, candidate) and candidate not in destructive
        )
    raise ValueError(f"unsupported competitor channel {channel!r}.")


def measure_layer(
    lifted: Any,
    *,
    forward: ForwardRules | None,
    forward_matcher: Any = None,
    channels: Sequence[str] = (),
    vetoes: VetoRules | None = None,
    key_batch: Callable[[Any], Sequence[Any]],
    combine: Any = None,
    make_screen: Callable[[Sequence[Veto]], Any] | None = None,
) -> Any:
    """Attach forward-selectivity probes and structural veto verdicts onto a lifted match."""
    reactions: dict[str, Any] = {}
    if forward is not None and channels:
        if "sites" in channels:
            reactions["sites"] = site_probe(
                forward_matcher, forward.index, key=key_batch, combine=combine
            )
        severity_reducer = severity_outcomes(
            forward.efficiency,
            lambda rule: forward.yields.get(rule, DEFAULT_FORWARD_YIELD),
            SEVERITY_EDGES,
        )
        reducers: dict[str, Reduce] = {"competitors:severity": severity_reducer}
        for channel in channels:
            if not channel.startswith("competitors"):
                continue
            reactions[channel] = competitor_probe(
                forward_matcher,
                forward.declared,
                key=key_batch,
                combine=combine,
                index=forward.index,
                competes=competes_predicate(channel, forward),
                admit_unimolecular=False,
                channel=channel,
                reduce=reducers.get(channel, distinct_outcomes),
            )

    if vetoes is not None:
        if make_screen is None:
            raise ValueError(
                "this backend has no VeSMA SMARTS veto screen; run vetoes with "
                "--backend metal or --backend cpu, or omit --vetoes."
            )
        reactions["vetoed"] = vetoed(
            vetoes.rules,
            vetoes.in_scope,
            screen=make_screen(vetoes.rules),
            cost="pattern",
            force="refuse",
            combine=combine,
        )
        reactions["discouraged"] = vetoed(
            vetoes.rules,
            vetoes.in_scope,
            screen=make_screen(vetoes.rules),
            cost="pattern",
            force="price",
            combine=combine,
        )
        for index, veto in enumerate(vetoes.rules):
            reactions[f"vetoed:{veto.code}"] = vetoed(
                (veto,),
                tuple((0,) if index in indices else () for indices in vetoes.in_scope),
                screen=make_screen((veto,)),
                cost="pattern",
                combine=combine,
            )

    if not reactions:
        return lifted
    reduce = {
        name: (
            refusal_wins
            if name.split(":")[0] in ("vetoed", "discouraged")
            else unmeasured
        )
        for name in reactions
    }
    return measured(lifted, reactions=reactions, reduce=reduce)


def build_step_mixture(
    forward: ForwardRules,
    *,
    key: Callable[[CMol], Any],
    render: Callable[[CMol], str],
) -> Callable[[str, tuple[str, ...], int], tuple[ExpectedPeak, ...]]:
    patterns = reaction_patterns_from_smarts(forward.smarts, cache=True)
    same = same_site(patterns, forward.intended_centres)
    different = different_site(patterns, forward.intended_centres)
    runs_here = conditions_allow(forward.conditions, forward.requires)

    def mixture(
        product: str, precursors: tuple[str, ...], rule: int
    ) -> tuple[ExpectedPeak, ...]:
        paired = set(forward.index.get(rule, ()))
        groups: dict[str, list[tuple[str, ReactionPattern]]] = {
            "same_reaction": [],
            "same_site": [],
            "different_site": [],
            "unknown_site": [],
        }
        for candidate, stated in enumerate(forward.declared):
            entry = (forward.codes[candidate], patterns[candidate])
            if candidate in paired:
                groups["same_reaction"].append(entry)
            elif stated >= 2 and runs_here(rule, candidate):
                bucket = (
                    "same_site"
                    if same(rule, candidate)
                    else (
                        "different_site"
                        if different(rule, candidate)
                        else "unknown_site"
                    )
                )
                groups[bucket].append(entry)
        try:
            return expected_mixture(
                product,
                precursors,
                same_reaction=tuple(groups["same_reaction"]),
                same_site=tuple(groups["same_site"]),
                different_site=tuple(groups["different_site"]),
                unknown_site=tuple(groups["unknown_site"]),
                key=key,
                render=render,
            )
        except Exception as exc:
            warnings.warn(
                f"no expected mixture for {product}: {type(exc).__name__}: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            return ()

    return mixture


def paper2_pricing(
    rule_yields: Mapping[int, float],
    *,
    has_forward: bool,
    has_competitors: bool,
    has_vetoes: bool,
) -> tuple[StepPrice, Substrate | None]:
    """Paper 2 base route price and substrate modifier (selectivity + infinite veto wall)."""
    base_price = (
        by_rule(
            lambda rule: cost_of_factor(rule_yields.get(rule, DEFAULT_FORWARD_YIELD)),
            uniform=False,
        )
        if has_forward
        else constant_step(cost_of_factor(ROUTE_STEP_FACTOR))
    )
    selectivity: Substrate | None = None
    if has_forward:
        factors: Factors = {"sites": YIELD_SITES}
        if has_competitors:
            factors["competitors:constructive"] = YIELD_CONSTRUCTIVE
            factors["competitors:severity"] = banded(SEVERITY_SURVIVALS)
        selectivity = partial(compounded, factors=factors)
    veto_wall: Substrate | None = (
        partial(forbidden, channels=("vetoed",)) if has_vetoes else None
    )
    return base_price, compose_substrate(selectivity, veto_wall)


# --------------------------------------------------------------------------- backends


def cuda_available() -> bool:
    try:
        from vesma.cuda_matcher import import_cupy

        return bool(import_cupy().cuda.is_available())
    except Exception:
        return False


def metal_available() -> bool:
    try:
        from vesma.metal_circularfp import metal_circularfp_available

        return bool(metal_circularfp_available())
    except Exception:
        return False


def rdkit_available() -> bool:
    try:
        import rdkit  # noqa: F401

        return True
    except Exception:
        return False


def preferred_cmol_smiles() -> Callable[[CMol], str]:
    """Use RDKit canonical SMILES when RDKit is installed, else pure-VeSMA SMILES."""
    return (
        cmol_rdkit_smiles_keyer.encode
        if rdkit_available()
        else cmol_smiles_keyer.encode
    )


def cmol_atom_counts(molecules: Any) -> np.ndarray:
    return np.fromiter(
        (molecule.atom_count for molecule in molecules),
        dtype=np.float32,
        count=len(molecules),
    )


def rdkit_atom_counts(molecules: Any) -> np.ndarray:
    return np.fromiter(
        (molecule.GetNumHeavyAtoms() for molecule in molecules),
        dtype=np.float32,
        count=len(molecules),
    )


def packed_atom_counts(molecules: Any) -> np.ndarray:
    return np.asarray(molecules.atom_counts, dtype=np.float32)


@dataclass(frozen=True)
class Backend:
    """Execution substrate binding a matcher, stock, heuristic, and batch representation."""

    name: str
    stock: frozenset[Any]
    stock_slices: tuple[StockSlice[Any], ...]
    heuristic: AtomsFromStock
    match: Any
    stack_mols: Callable[[Sequence[Any]], Any]
    concat_mols: Callable[[Sequence[Any]], Any]
    key_of: Callable[[str], Any]
    mol_of: Callable[[str], Any]
    channels: tuple[str, ...] = ()
    needs_replay: bool = True
    close: Callable[[], None] = field(default=lambda: None)


class BackendBuilder(Protocol):
    def __call__(
        self,
        retro: RetroRules,
        stock_paths: Sequence[Path],
        *,
        forward: ForwardRules | None = None,
        vetoes: VetoRules | None = None,
        n_jobs: int | None = None,
        log: Callable[[str], None] | None = None,
    ) -> Backend: ...


def detect_backend_builder() -> BackendBuilder:
    """Auto-select the fastest full-featured backend available: CUDA -> Metal -> CPU."""
    if cuda_available():
        return cuda_backend
    if metal_available():
        return metal_backend
    return cpu_backend


@dataclass(frozen=True)
class ParallelCpuAdapter:
    matcher: Any
    n_jobs: int | None

    def match(
        self, mols: Sequence[CMol], pairs: Sequence[Pair] | None = None
    ) -> tuple[np.ndarray, HitArray]:
        return self.matcher.match(mols, pairs, n_jobs=self.n_jobs)


def metal_backend(
    retro: RetroRules,
    stock_paths: Sequence[Path],
    *,
    forward: ForwardRules | None = None,
    vetoes: VetoRules | None = None,
    n_jobs: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Backend:
    from vertsy.metal_similarity import metal_scan
    from vesma.metal_circularfp import compute_circular_fingerprints_metal
    from vesma.metal_reaction_matcher import (
        MetalFoldedPrefilteredReactionMatcher,
        MetalReactionMatcher,
        metal_combine,
        metal_concat_batches,
        metal_screen,
        metal_short_ring_wl_key,
        metal_stack_mols,
    )

    def compile_metal(smarts: Sequence[str]) -> MetalFoldedPrefilteredReactionMatcher:
        return MetalFoldedPrefilteredReactionMatcher(
            MetalReactionMatcher(
                reaction_patterns_from_smarts(smarts, cache=True),
                assignment_probe_cap=8,
            )
        )

    matcher = compile_metal(retro.smarts)
    if log is not None:
        log(f"[vertsy] loading stock ({len(stock_paths)} file(s))...")
    stock, slices = prepare_stock_slices(
        stock_paths,
        vesma_stock_preparer(
            encode_vesma_stock_metal,
            fingerprint=PAPER2_FINGERPRINT,
            atom_cap=GPU_MATCH_ATOM_CAP,
            n_jobs=n_jobs,
        ),
    )
    heuristic = AtomsFromStock(
        packed_stock(
            stock.fingerprints,
            weight=1.0,
            config=PAPER2_FINGERPRINT,
            scan=metal_scan(stock.fingerprints),
            words=compute_circular_fingerprints_metal,
        ),
        packed_atom_counts,
    )
    channels = FULL_FORWARD_CHANNELS if forward is not None else ()
    lifted = expansion(
        keyed_match(lambda mols: matcher.match(mols), metal_short_ring_wl_key)
    )
    match = measure_layer(
        lifted,
        forward=forward,
        forward_matcher=compile_metal(forward.smarts) if forward is not None else None,
        channels=channels,
        vetoes=vetoes,
        key_batch=metal_short_ring_wl_key,
        combine=metal_combine,
        make_screen=lambda table: metal_screen([veto.pattern for veto in table]),
    )
    return Backend(
        name="metal",
        stock=frozenset(stock.keys),
        stock_slices=slices,
        heuristic=heuristic,
        match=match,
        stack_mols=metal_stack_mols,
        concat_mols=metal_concat_batches,
        key_of=short_ring_wl_keyer.from_smiles,
        mol_of=lambda smiles: cmol_from_smiles(smiles)[0],
        channels=channels,
    )


def cuda_backend(
    retro: RetroRules,
    stock_paths: Sequence[Path],
    *,
    forward: ForwardRules | None = None,
    vetoes: VetoRules | None = None,
    n_jobs: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Backend:
    if forward is not None or vetoes is not None:
        raise NotImplementedError(
            "CUDA search-time forward selectivity (--forward) and structural vetoes (--vetoes) "
            "are not yet implemented (cuda_combine / cuda_screen are pending). "
            "Use --backend metal or --backend cpu, or omit --forward and --vetoes."
        )

    from vertsy.cuda_similarity import cuda_stock_similarity_from_fingerprints
    from vesma.cuda_matcher import (
        CudaFoldedPrefilteredReactionMatcher,
        CudaReactionMatcher,
        cuda_concat_host_mols,
        cuda_short_ring_wl_key,
        cuda_stack_mols,
    )

    matcher = CudaFoldedPrefilteredReactionMatcher(
        CudaReactionMatcher(
            reaction_patterns_from_smarts(retro.smarts, cache=True),
            frontier_mode="host",
        )
    )
    if log is not None:
        log(f"[vertsy] loading stock ({len(stock_paths)} file(s))...")
    stock, slices = prepare_stock_slices(
        stock_paths,
        vesma_stock_preparer(
            encode_vesma_stock_cpu, fingerprint=PAPER2_FINGERPRINT, n_jobs=n_jobs
        ),
    )
    heuristic = AtomsFromStock(
        cuda_stock_similarity_from_fingerprints(
            stock.fingerprints, weight=1.0, config=PAPER2_FINGERPRINT
        ),
        packed_atom_counts,
    )
    lifted = expansion(
        keyed_match(lambda mols: matcher.match(mols), cuda_short_ring_wl_key)
    )
    return Backend(
        name="cuda",
        stock=frozenset(stock.keys),
        stock_slices=slices,
        heuristic=heuristic,
        match=lifted,
        stack_mols=cuda_stack_mols,
        concat_mols=cuda_concat_host_mols,
        key_of=short_ring_wl_keyer.from_smiles,
        mol_of=lambda smiles: cmol_from_smiles(smiles)[0],
    )


def cpu_backend(
    retro: RetroRules,
    stock_paths: Sequence[Path],
    *,
    forward: ForwardRules | None = None,
    vetoes: VetoRules | None = None,
    n_jobs: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Backend:
    from vesma.cmol import cmol_union
    from vesma.cpu_matcher import CpuReactionMatcher

    def compile_cpu(smarts: Sequence[str]) -> ParallelCpuAdapter:
        return ParallelCpuAdapter(
            CpuReactionMatcher(reaction_patterns_from_smarts(smarts, cache=True)),
            n_jobs=n_jobs,
        )

    matcher = compile_cpu(retro.smarts)
    # CPU encoder keeps Metal uninitialized so multiprocessing fork stays safe.
    if log is not None:
        log(f"[vertsy] loading stock ({len(stock_paths)} file(s))...")
    stock, slices = prepare_stock_slices(
        stock_paths,
        vesma_stock_preparer(
            encode_vesma_stock_cpu, fingerprint=PAPER2_FINGERPRINT, n_jobs=n_jobs
        ),
    )
    heuristic = AtomsFromStock(
        cmol_stock(
            stock.fingerprints,
            weight=1.0,
            config=PAPER2_FINGERPRINT,
            scan=HostNearestScan(),
        ),
        cmol_atom_counts,
    )

    wl_keys = batch_keyer(short_ring_wl_keyer)

    channels = FULL_FORWARD_CHANNELS if forward is not None else ()
    lifted = expansion(keyed_match(lambda mols: matcher.match(mols), wl_keys))
    match = measure_layer(
        lifted,
        forward=forward,
        forward_matcher=compile_cpu(forward.smarts) if forward is not None else None,
        channels=channels,
        vetoes=vetoes,
        key_batch=wl_keys,
        combine=object_combine(cmol_union),
        make_screen=host_screen,
    )
    return Backend(
        name="cpu",
        stock=frozenset(stock.keys),
        stock_slices=slices,
        heuristic=heuristic,
        match=match,
        stack_mols=object_mol_array,
        concat_mols=concat_object_batches,
        key_of=short_ring_wl_keyer.from_smiles,
        mol_of=lambda smiles: cmol_from_smiles(smiles)[0],
        channels=channels,
    )


def rdkit_backend(
    retro: RetroRules,
    stock_paths: Sequence[Path],
    *,
    forward: ForwardRules | None = None,
    vetoes: VetoRules | None = None,
    n_jobs: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Backend:
    if vetoes is not None:
        raise ValueError(
            "rdkit backend has no VeSMA SMARTS veto screen; run vetoes with "
            "--backend metal or --backend cpu, or omit --vetoes."
        )

    from rdkit import Chem, RDLogger

    if (disable := getattr(RDLogger, "DisableLog", None)) is not None:
        disable("rdApp.*")

    from vesma.keyer import rdkit_smiles_keyer
    from vesma.rdkit_fingerprints import packed_ecfp4_words
    from vesma.rdkit_matcher import (
        RdkitFilterCatalogReactionMatcher,
        RdkitReactionMatcher,
        rdkit_reactions_from_smarts,
    )

    matcher = RdkitFilterCatalogReactionMatcher(
        rdkit_reactions_from_smarts(retro.smarts),
        [text.split(">>")[0] for text in retro.smarts],
        n_jobs=n_jobs,
    )
    if log is not None:
        log(f"[vertsy] loading stock ({len(stock_paths)} file(s))...")
    stock, slices = prepare_stock_slices(
        stock_paths,
        rdkit_stock_preparer(n_bits=PAPER2_FINGERPRINT.n_bits, n_jobs=n_jobs),
    )
    heuristic = AtomsFromStock(
        packed_nearest_stock(
            stock.fingerprints,
            weight=1.0,
            fingerprint=batch_fingerprint(
                partial(packed_ecfp4_words, n_bits=PAPER2_FINGERPRINT.n_bits)
            ),
            n_bits=PAPER2_FINGERPRINT.n_bits,
            scan=HostNearestScan(),
        ),
        rdkit_atom_counts,
    )

    rdkit_keys = batch_keyer(rdkit_smiles_keyer)

    fwd_matcher: RdkitReactionMatcher | None = None
    active_forward = forward
    channels: tuple[str, ...] = ()
    if forward is not None:
        channels = ("sites",)
        unimolecular = frozenset(
            rule for rule, arity in enumerate(forward.arities) if arity == 1
        )
        narrowed = {
            retro_id: tuple(rule for rule in found if rule in unimolecular)
            for retro_id, found in forward.index.items()
        }
        dropped = sum(
            len(forward.index[retro_id]) - len(found)
            for retro_id, found in narrowed.items()
        )
        if dropped and log is not None:
            log(
                f"[forward] rdkit runs unimolecular rules only; skipping {dropped} "
                f"multi-component pairings ({len(unimolecular)}/{len(forward.smarts)} unimolecular)"
            )
        active_forward = replace(
            forward, index={r: f for r, f in narrowed.items() if f}
        )
        fwd_matcher = RdkitReactionMatcher(
            rdkit_reactions_from_smarts(forward.smarts), n_jobs=n_jobs
        )

    lifted = expansion(keyed_match(lambda mols: matcher.match(mols), rdkit_keys))
    match = measure_layer(
        lifted,
        forward=active_forward,
        forward_matcher=fwd_matcher,
        channels=channels,
        key_batch=rdkit_keys,
    )

    def mol_of(smiles: str) -> Any:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"invalid SMILES for RDKit: {smiles!r}")
        return mol

    def close() -> None:
        matcher.close()
        if fwd_matcher is not None:
            fwd_matcher.close()

    return Backend(
        name="rdkit",
        stock=frozenset(stock.keys),
        stock_slices=slices,
        heuristic=heuristic,
        match=match,
        stack_mols=object_mol_array,
        concat_mols=concat_object_batches,
        key_of=rdkit_smiles_keyer.from_smiles,
        mol_of=mol_of,
        channels=channels,
        needs_replay=False,
        close=close,
    )


# --------------------------------------------------------------------------- search & target planning


@dataclass(frozen=True)
class TargetResult:
    """Completed search, route extraction, replay, and alternatives for one target."""

    backend: str
    target: str
    solved: bool
    seconds: float
    width: int
    pass_limit: int
    route_records: tuple[dict[str, Any], ...]
    unique_route_count: int
    unique_route_count_capped: bool
    alternatives: Mapping[str, Any] | None
    target_status: str
    target_exploration: Mapping[str, Any] | None
    error: str | None = None


def vesma_replay_match(
    retro: RetroRules,
) -> Callable[[Any, Any], tuple[Any, Sequence[Any], Any]]:
    from vesma.cpu_matcher import CpuReactionMatcher

    replay_matcher = CpuReactionMatcher(
        reaction_patterns_from_smarts(retro.smarts, cache=True)
    )

    def replay_match(molecules: Any, pairs: Any) -> tuple[Any, Sequence[Any], Any]:
        precursors, hits = replay_matcher.match(molecules, pairs, n_jobs=1)
        return (
            precursors,
            [short_ring_wl_keyer.encode(molecule) for molecule in precursors],
            hits,
        )

    return replay_match


def run_target(
    backend: Backend,
    smiles: str,
    *,
    retro: RetroRules,
    forward: ForwardRules | None = None,
    vetoes: VetoRules | None = None,
    width: int = 16,
    passes: int = 8,
    route_cap: int = 3,
    stop_when_solved: bool = False,
    include_alternatives: bool = True,
    name_alternatives: bool = True,
    fold: Fold = bottleneck_fold,
) -> TargetResult:
    """Run Paper 2 AO* search and optionally extract top routes, mixtures, and alternatives."""
    expansions: Expansions[Any] = Expansions(NumpyExpansionStore(), DictInterner())
    base_select = committed_application_leaves(fill=global_leaves)
    if stop_when_solved:
        price = constant_step(GREEDY_STEP)
        select = base_select
    else:
        price, select = anytime_step(
            greedy=GREEDY_STEP,
            relaxed=RELAXED_STEP,
            select=base_select,
        )
    route_base, substrate = paper2_pricing(
        {} if forward is None else forward.yields,
        has_forward=forward is not None,
        has_competitors=any(ch.startswith("competitors") for ch in backend.channels),
        has_vetoes=vetoes is not None,
    )

    started = perf_counter()
    try:
        target_key = backend.key_of(smiles)
        target_mol = backend.mol_of(smiles)
        aostar(
            target_key,
            target_mol=target_mol,
            stock=backend.stock,
            expansions=expansions,
            heuristic=backend.heuristic,
            match=backend.match,
            stack_mols=backend.stack_mols,
            concat_mols=backend.concat_mols,
            width=width,
            passes=passes,
            max_depth=passes,
            select=select,
            fold=fold,
            prepare=prepare_graph,
            expand=expansion_step,
            price=price,
            substrate=substrate,
            max_routes=0,
            stop_when_solved=stop_when_solved,
        )
    except (ChemistryRejection, ValueError) as exc:
        return TargetResult(
            backend=backend.name,
            target=smiles,
            solved=False,
            seconds=perf_counter() - started,
            width=width,
            pass_limit=passes,
            route_records=(),
            unique_route_count=0,
            unique_route_count_capped=False,
            alternatives=None,
            target_status="unexplored",
            target_exploration=None,
            error=f"{type(exc).__name__}: {exc}",
        )

    elapsed = perf_counter() - started
    state = prepare_graph(
        expansions,
        backend.stock,
        step_keyed=[
            channel
            for channel in expansions.channels()
            if channel.startswith("vetoed:")
        ],
    )
    target_sid = int(expansions.lookup([target_key])[0])
    route_price = (
        substrate(route_base, state.outcomes) if substrate is not None else route_base
    )
    solved = (
        minimum_route_depth(
            target_sid, state, step_cost=partial(application_price, route_price)
        )
        is not None
    )
    if route_cap <= 0:
        return TargetResult(
            backend=backend.name,
            target=smiles,
            solved=solved,
            seconds=elapsed,
            width=width,
            pass_limit=passes,
            route_records=(),
            unique_route_count=0,
            unique_route_count_capped=False,
            alternatives=None,
            target_status="solved" if solved else "unsolved",
            target_exploration=None,
        )

    validate = stored_veto_validator(state) if vetoes is not None else None

    selected = (
        select_solved_routes(
            target_sid,
            state,
            limit=route_cap,
            depth_slack=ROUTE_DEPTH_SLACK,
            cost_slack=ROUTE_COST_SLACK,
            price=route_price,
            candidate_limit=ROUTE_CANDIDATE_LIMIT,
            state_limit=ROUTE_STATE_LIMIT,
            validate=validate,
        )
        if state.is_solved(target_sid)
        else None
    )
    chosen = selected.routes if selected is not None else ()
    decoded = tuple(decode_route(item.route, expansions) for item in chosen)

    first_disconnections = precursor_route_counts_by_first_disconnection(
        target_key, ROUTE_COUNT_CAP, passes
    )(state)
    unique_route_count = (
        1
        if target_sid in state.stock_sids
        else min(ROUTE_COUNT_CAP, sum(count for _, count in first_disconnections))
    )

    output_smiles = preferred_cmol_smiles()
    replay_match = (
        vesma_replay_match(retro) if (backend.needs_replay and chosen) else None
    )

    readable_routes: list[tuple[Route[str], dict[str, Any]]] = []
    replayed_pairs: list[tuple[SidRoute, Route[Any]]] = []
    for item, route in zip(chosen, decoded):
        sel_dict = asdict(item.score) | {
            "first_distinct_decision": item.first_distinct_decision
        }
        if replay_match is None:
            readable_routes.append((route, sel_dict))
        elif replayed := template_replay_routes(
            route,
            cmol_from_smiles(smiles)[0],
            match=replay_match,
            stack_mols=object_mol_array,
            output_key=output_smiles,
            cap=1,
        ):
            readable_routes.append((replayed[0], sel_dict))
            replayed_pairs.append((item.route, replayed[0]))

    alternatives: Mapping[str, Any] | None = None
    if include_alternatives and selected is not None:
        names = replayed_names([route for route, _ in readable_routes], backend.key_of)
        if replay_match is not None and name_alternatives:
            names = (
                alternative_names(
                    replayed_pairs,
                    state,
                    cost=partial(rule_price, route_price),
                    key_of=backend.key_of,
                    name_precursors=lambda prod, rules: step_precursor_names(
                        cmol_from_smiles(prod)[0],
                        rules,
                        match=replay_match,
                        stack_mols=object_mol_array,
                        output_key=output_smiles,
                    ),
                )
                | names
            )

        mixture = (
            build_step_mixture(
                forward,
                key=(
                    short_ring_wl_keyer.encode
                    if backend.needs_replay
                    else cmol_rdkit_smiles_keyer.encode
                ),
                render=(
                    output_smiles
                    if backend.needs_replay
                    else cmol_rdkit_smiles_keyer.encode
                ),
            )
            if forward is not None
            else None
        )
        codes = retro.codes
        alternatives = asdict(
            route_report(
                target_sid,
                state,
                selected,
                price=route_price,
                channels=backend.channels,
                rule_label=lambda r: (
                    codes[r] if 0 <= r < len(codes) and codes[r] else str(r)
                ),
                name=molecule_name(names),
                mixture=mixture,
                veto_rationale={} if vetoes is None else vetoes.rationales,
                rule_yield={} if forward is None else forward.yields,
                rule_name=retro.names_map(),
                forward_templates={} if forward is None else forward.templates_by_retro,
                max_depth=passes,
            )
        ) | {"input_smiles": smiles}

    target_status, target_exploration = target_exploration_status(
        target_sid, state, max_depth=passes
    )
    return TargetResult(
        backend=backend.name,
        target=smiles,
        solved=solved,
        seconds=elapsed,
        width=width,
        pass_limit=passes,
        route_records=tuple(
            archive_route(route, retro.smarts) | {"selection": selection}
            for route, selection in readable_routes
        ),
        unique_route_count=unique_route_count,
        unique_route_count_capped=unique_route_count == ROUTE_COUNT_CAP,
        alternatives=alternatives,
        target_status=target_status,
        target_exploration=asdict(target_exploration),
    )
