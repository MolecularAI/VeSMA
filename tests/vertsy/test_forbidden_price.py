"""Algebraic wall semantics: pricing vetoed disconnections at ``TROPICAL.zero`` (``math.inf``).

Verifies that composing :func:`vertsy.costs.forbidden` onto a :class:`vertsy.costs.StepPrice`:
1. Never expands precursors reached *only* through vetoed disconnections during AO*.
2. Still expands shared precursors that also arrive through a clean disconnection.
3. Keeps co-canonical clean templates alive when a sibling template for the same disconnection is vetoed.
4. Matches scalar :func:`vertsy.metrics.outside_valuation` under both ``sum`` and ``max`` folds.
5. Never prematurely trips ``anytime_step`` or ``stop_when_solved`` on a vetoed shortcut to stock.
6. Excludes vetoed disconnections in :func:`vertsy.route_selection.select_solved_routes` while
   reporting them as ``standing == "vetoed"`` in :func:`vertsy.route_alternatives.route_report`
   even when their precursors were never expanded.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import partial

import numpy as np
import pytest

from vertsy.aostar import (
    anytime_step,
    aostar,
    bottleneck_fold,
    global_leaves,
)
from vertsy.costs import (
    application_price,
    compose_substrate,
    constant_step,
    forbidden,
    rule_price,
    selective,
    steps_equivalent,
)
from vertsy.expansions import Expansions
from vertsy.filters import CLEAR, refusal_wins
from vertsy.interner import DictInterner
from vertsy.metrics import (
    TROPICAL,
    minimum_route_depth,
    outside_valuation,
    prepare_graph,
    valuation,
)
from vertsy.route_alternatives import render_report_markdown, route_report
from vertsy.route_selection import DEFAULT_PRICE, select_solved_routes
from vertsy.search import expansion, measured, object_mol_array
from vertsy.store.numpy_store import NumpyExpansionStore
from vertsy.tropical import open_leaf_totals, tropical_valuation


def synthetic_matcher(
    rules_by_product: Mapping[str, tuple[tuple[int, tuple[str, ...], int, str], ...]],
    expanded_log: list[str],
):
    """Build a Match[str, str] from ``product -> ((rule_id, precursors, veto_count, veto_code), ...)``."""

    def raw_match(mols: np.ndarray):
        precursor_mols: list[str] = []
        precursor_keys: list[str] = []
        hits: list[tuple[int, int, int, int]] = []
        for p_idx, product in enumerate(mols.tolist()):
            expanded_log.append(product)
            for app_idx, (rule_id, precs, _vcount, _vcode) in enumerate(
                rules_by_product.get(product, ())
            ):
                for prec in precs:
                    prec_idx = len(precursor_mols)
                    precursor_mols.append(prec)
                    precursor_keys.append(prec)
                    hits.append((p_idx, rule_id, app_idx, prec_idx))
        hit_arr = (
            np.array(hits, dtype=np.int64).reshape(-1, 4)
            if hits
            else np.zeros((0, 4), dtype=np.int64)
        )
        return object_mol_array(precursor_mols), precursor_keys, hit_arr

    def veto_score(products: np.ndarray, _precursors: np.ndarray, hits: np.ndarray):
        rows = np.asarray(hits, dtype=np.int64).reshape(-1, 4)
        out = np.full(rows.shape[0], CLEAR, dtype=np.int64)
        for idx, (p_idx, rule_id, app_idx, _prec_idx) in enumerate(rows.tolist()):
            product = products[p_idx]
            entries = rules_by_product.get(product, ())
            if app_idx < len(entries) and entries[app_idx][0] == rule_id:
                out[idx] = entries[app_idx][2]
        return out

    def per_code_score(code: str):
        def score(products: np.ndarray, _precursors: np.ndarray, hits: np.ndarray):
            rows = np.asarray(hits, dtype=np.int64).reshape(-1, 4)
            out = np.full(rows.shape[0], CLEAR, dtype=np.int64)
            for idx, (p_idx, rule_id, app_idx, _prec_idx) in enumerate(rows.tolist()):
                product = products[p_idx]
                entries = rules_by_product.get(product, ())
                if (
                    app_idx < len(entries)
                    and entries[app_idx][0] == rule_id
                    and entries[app_idx][3] == code
                ):
                    out[idx] = 1
            return out

        return score

    codes = sorted(
        {
            vcode
            for entries in rules_by_product.values()
            for _, _, vcount, vcode in entries
            if vcount > 0 and vcode
        }
    )
    reactions = {"vetoed": veto_score} | {
        f"vetoed:{code}": per_code_score(code) for code in codes
    }
    reduce = dict.fromkeys(reactions, refusal_wins)
    return measured(expansion(raw_match), reactions=reactions, reduce=reduce)


def test_forbidden_prunes_exclusively_vetoed_precursors_and_expands_shared_ones() -> (
    None
):
    """Veto-only precursors are never expanded; shared precursors still expand normally."""
    # T has two disconnections:
    #   rule 1 (vetoed by B 27): T -> V_ONLY + SHARED
    #   rule 2 (clean):          T -> CLEAN + SHARED
    # Both CLEAN and SHARED resolve cleanly to stock S; V_ONLY would explode if expanded.
    rules = {
        "T": (
            (1, ("V_ONLY", "SHARED"), 1, "B 27"),
            (2, ("CLEAN", "SHARED"), 0, ""),
        ),
        "V_ONLY": ((3, ("S",), 0, ""),),
        "CLEAN": ((4, ("S",), 0, ""),),
        "SHARED": ((5, ("S",), 0, ""),),
    }
    expanded: list[str] = []
    match = synthetic_matcher(rules, expanded)
    expansions: Expansions[str] = Expansions(NumpyExpansionStore(), DictInterner())
    substrate = partial(forbidden, channels=("vetoed",))

    routes = aostar(
        "T",
        target_mol="T",
        stock={"S"},
        expansions=expansions,
        heuristic=lambda batch: np.ones(len(batch), dtype=np.float64),
        match=match,
        stack_mols=object_mol_array,
        concat_mols=lambda batches: np.concatenate(batches),
        width=8,
        passes=4,
        price=constant_step(1.0),
        substrate=substrate,
        fold=bottleneck_fold,
        select=global_leaves,
        max_routes=5,
    )

    assert len(routes) == 1
    assert routes[0].rule == 2
    assert "V_ONLY" not in expanded
    assert "CLEAN" in expanded
    assert "SHARED" in expanded

    # The vetoed disconnection stays in the hypergraph and is reported as `vetoed` (not `unexplored`).
    state = prepare_graph(expansions, {"S"}, step_keyed=["vetoed:B 27"])
    target_sid = int(expansions.lookup(["T"])[0])
    report_price = forbidden(DEFAULT_PRICE, state.outcomes, ("vetoed",))
    selection = select_solved_routes(target_sid, state, limit=5, price=report_price)
    report = route_report(
        target_sid,
        state,
        selection,
        price=report_price,
        rule_label=lambda r: f"R{r}",
        veto_rationale={"B 27": "free beta-haloamine"},
    )
    assert len(report.routes) == 1
    final_step = report.routes[0].steps[-1]
    assert final_step.chosen.rule == 2
    assert len(final_step.alternatives) == 1
    blocked = final_step.alternatives[0]
    assert blocked.rule == 1
    assert blocked.standing == "vetoed"
    assert blocked.vetoes_fired == ("B 27",)
    assert math.isinf(blocked.log_cost)

    md = render_report_markdown(report)
    assert "B 27" in md
    assert "+inf" not in md


@pytest.mark.parametrize("conjoin", [np.add, max])
def test_tropical_and_scalar_outside_valuation_agree_with_infinite_step_costs(
    conjoin,
) -> None:
    """Vectorized ``outside_table`` and scalar ``outside_valuation`` agree with ``+inf`` walls."""
    import operator

    py_conjoin = operator.add if conjoin is np.add else max
    expansions: Expansions[str] = Expansions(NumpyExpansionStore(), DictInterner())
    t, v_only, shared, clean, s = expansions.intern(
        ["T", "V_ONLY", "SHARED", "CLEAN", "S"]
    ).tolist()
    expansions.add_layer(
        np.array([t]),
        [
            (0, 1, 0, 0),
            (0, 1, 0, 1),
            (0, 2, 1, 2),
            (0, 2, 1, 1),
        ],
        np.array([v_only, shared, clean]),
        outcomes={"vetoed": np.array([1, 1, 0, 0])},
        reduce={"vetoed": refusal_wins},
    )
    # Co-canonical rule 99 clean vs rule 1 vetoed on CLEAN -> S
    expansions.add_layer(
        np.array([clean]),
        [(0, 1, 0, 0), (0, 99, 1, 0)],
        np.array([s]),
        outcomes={"vetoed": np.array([1, 0])},
        reduce={"vetoed": refusal_wins},
    )

    state = prepare_graph(expansions, {"S"})
    price = forbidden(constant_step(1.0), state.outcomes, ("vetoed",))
    leaf_arr = np.array([0.0, 0.2, 0.5, 0.3, 0.0], dtype=np.float64)

    vec_val = tropical_valuation(
        state,
        leaf_value=leaf_arr,
        price=price,
        max_depth=3,
        conjoin=py_conjoin,
    )
    vec_leaves = open_leaf_totals(t, state, vec_val, max_depth=3)

    scalar_val = valuation(
        state,
        TROPICAL,
        leaf_value=lambda sid: float(leaf_arr[sid]),
        step_cost=partial(application_price, price),
        conjoin=py_conjoin,
    )
    scalar_outside = outside_valuation(
        t,
        state,
        scalar_val,
        max_depth=3,
        step_cost=partial(application_price, price),
    )

    assert v_only not in vec_leaves
    assert v_only not in scalar_outside.leaves
    assert shared in vec_leaves
    assert set(vec_leaves) == set(scalar_outside.leaves)
    for sid in vec_leaves:
        assert vec_leaves[sid][0] == pytest.approx(scalar_outside.leaves[sid][0])
        assert vec_leaves[sid][1] == pytest.approx(scalar_outside.leaves[sid][1])
    # Co-canonical clean rule 99 rescued CLEAN -> S despite rule 1 being vetoed.
    assert vec_val.node(clean, 2) == pytest.approx(1.0)
    assert scalar_val.node(clean, 2) == pytest.approx(1.0)


def test_vetoed_shortcut_does_not_trip_anytime_step_or_stop_when_solved_or_depth_slack() -> (
    None
):
    """A 1-step vetoed shortcut to stock must not fool stop_when_solved, anytime_step, or selection."""
    # T -> S (rule 1, vetoed!) is depth 1.
    # T -> M1 -> M2 -> M3 -> S (clean) is depth 4 (> 1 + default depth_slack=2!).
    rules = {
        "T": (
            (1, ("S",), 1, "B 1"),
            (2, ("M1",), 0, ""),
        ),
        "M1": ((3, ("M2",), 0, ""),),
        "M2": ((4, ("M3",), 0, ""),),
        "M3": ((5, ("S",), 0, ""),),
    }
    expanded: list[str] = []
    match = synthetic_matcher(rules, expanded)
    expansions: Expansions[str] = Expansions(NumpyExpansionStore(), DictInterner())
    price, scheduled = anytime_step(greedy=0.001, relaxed=1.0, select=global_leaves)
    substrate = partial(forbidden, channels=("vetoed",))

    # Even with stop_when_solved=True, the 1-step vetoed shortcut must NOT stop search early!
    routes = aostar(
        "T",
        target_mol="T",
        stock={"S"},
        expansions=expansions,
        heuristic=lambda batch: np.ones(len(batch), dtype=np.float64),
        match=match,
        stack_mols=object_mol_array,
        concat_mols=lambda batches: np.concatenate(batches),
        width=4,
        passes=5,
        price=price,
        substrate=substrate,
        select=scheduled,
        fold=bottleneck_fold,
        stop_when_solved=True,
        max_routes=5,
    )
    assert len(routes) == 1
    assert routes[0].rule == 2

    state = prepare_graph(expansions, {"S"}, step_keyed=["vetoed:B 1"])
    target_sid = int(expansions.lookup(["T"])[0])
    report_price = forbidden(DEFAULT_PRICE, state.outcomes, ("vetoed",))

    # Raw unpriced shortest depth is 1 (the vetoed shortcut), priced shortest depth is 4.
    assert minimum_route_depth(target_sid, state) == 1
    assert (
        minimum_route_depth(
            target_sid, state, step_cost=partial(application_price, report_price)
        )
        == 4
    )

    # With depth_slack=1, select_solved_routes must still find the depth-4 clean route.
    selection = select_solved_routes(
        target_sid, state, limit=5, depth_slack=1, price=report_price
    )
    assert len(selection.routes) == 1
    assert selection.shortest_depth == 4
    assert selection.routes[0].route.rule == 2


def test_compose_substrate_combines_selectivity_and_forbidden() -> None:
    """``compose_substrate`` composes selectivity pricing with a veto wall cleanly."""
    tables = {
        "sites": {((1,), 10): 3, ((2,), 10): 1, ((3,), 10): 3},
        "vetoed": {((1,), 10): 0, ((2,), 10): 1, ((3,), 10): 1},
    }
    sub = compose_substrate(
        partial(selective, penalties={"sites": steps_equivalent}),
        partial(forbidden, channels=("vetoed",)),
    )
    assert sub is not None
    priced = sub(constant_step(1.0), tables)

    assert rule_price(priced, 10, (1,)) == pytest.approx(4.0)
    assert math.isinf(rule_price(priced, 10, (2,)))
    assert math.isinf(rule_price(priced, 10, (3,)))
    assert rule_price(priced, 10, (99,)) == pytest.approx(1.0)
