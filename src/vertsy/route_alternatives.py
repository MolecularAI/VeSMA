"""What else the engine could have done at each step of a reported route, and what it knew.

A route report that shows only the chosen steps cannot be acted on. The interesting question a
chemist asks of a proposed synthesis is not "what did you pick" but **"what else was there, and
why not that?"** -- and the engine already knows: every disconnection of every molecule in the
graph, its cost, how many products the forward probe says it makes, how many other reactions its
starting materials could undergo, and which veto rows fired on it. All of it is thrown away when
the route is emitted. This module keeps it.

Three-valued branch status
--------------------------
"No route found" conflates two opposite facts:

- ``dead-end``: fully explored and proven unsolvable with the current templates and stock (every
  branch either hit a molecule with zero matching rules or cycled strictly inside already-expanded
  dead nodes). More search budget cannot rescue it, so human reports omit these rows and report
  only their count.
- ``unexplored``: partly explored with open (unexpanded) leaves still reachable. No route to stock
  was found within the explored portion of the graph, and :class:`ExplorationSummary` records how
  many expansions were spent there and whether the open leaves sit within the depth budget (more
  width may help) or at the depth horizon (more depth may help).

``UNPROBED`` is ``None`` here, and never ``0``. The stored relation is sparse on purpose -- an
absent row means nobody looked, while a stored zero means the probe ran and the reaction made
nothing. Collapsing those would make an unexamined rule read as a clean one, which is the one
confusion the whole measurement layer is built to prevent.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from .core import K
from .costs import UNPROBED, StepPrice, rule_price
from .metrics import GraphState
from .mixture import ExpectedPeak
from .route_selection import RouteScore, RouteSelection, disconnections
from .routes import SidRoute, dead_end_sids
from .store import SidMask

__all__ = [
    "ROUTE_STANDINGS",
    "STANDINGS",
    "TARGET_STATUSES",
    "Alternative",
    "ExplorationSummary",
    "ForwardTemplateInfo",
    "ReportedRoute",
    "RouteReport",
    "RouteStanding",
    "Standing",
    "SynthesisStep",
    "TargetStatus",
    "VETO_CHANNEL",
    "branch_has_open_leaves",
    "explore_unsolved_branches",
    "fired_vetoes",
    "render_report_markdown",
    "report_from_json",
    "route_report",
    "stored_veto_validator",
    "target_exploration_status",
]

VETO_CHANNEL = "vetoed"
"""The aggregate verdict channel. Per-row verdicts are ``vetoed:<code>``, when a run measured them."""

type TargetStatus = Literal["solved", "unexplored", "dead-end"]
"""Whether a target reached stock, still has open branches, or is a proven dead end."""

TARGET_STATUSES: frozenset[str] = frozenset(("solved", "unexplored", "dead-end"))

type Standing = Literal[
    "chosen",
    "dead-end",
    "unexplored",
    "vetoed",
    "competing-sites",
    "competing-reaction",
    "costlier",
    "tie",
]
"""Why one alternative stands where it does *relative to the step that was taken*.

A closed vocabulary, declared in one place the way :class:`vesma.rejection.RejectionReason` is, so
every row names one of these and a report can be summarised without parsing prose.

Comparative on purpose. Labelling an alternative ``competing-sites`` when the chosen step makes
just as many products would be misleading, so these say how an alternative *differs* from the step
taken, and the raw counts travel alongside in :attr:`Alternative.measurements` for a reader who
wants to check.

``dead-end`` and ``unexplored`` split what used to be a single ``unsolved`` bucket:
``dead-end`` means at least one required precursor is fully explored with no path to stock or to
any open leaf; ``unexplored`` means no precursor is dead, but at least one still sits above
unexpanded leaves so no route to stock has been found yet within the explored graph.
"""

STANDINGS: frozenset[str] = frozenset(
    (
        "chosen",
        "dead-end",
        "unexplored",
        "vetoed",
        "competing-sites",
        "competing-reaction",
        "costlier",
        "tie",
    )
)

type RouteStanding = Literal["best", "diverse", "too-similar", "censored"]
"""Why a whole route is where it is, which is a different question from any one step.

``best`` is the first route, the only one that strives to be cheapest. ``diverse`` is a route that
earned its place by differing early -- the decision index is on the record. ``too-similar`` is a
candidate the diversity floor rejected: good enough to report, too much like one already reported.
``censored`` is a candidate a validator refused -- a step that would not replay, or one a refusing
veto row condemned -- which is a statement about that route and about no other.
"""

ROUTE_STANDINGS: frozenset[str] = frozenset(
    ("best", "diverse", "too-similar", "censored")
)

StepKey = tuple[str, int, tuple[str, ...]]
"""One disconnection of a molecule: product name, rule, and its precursors by name.

Keyed by product rather than step index so two convergent routes making the same intermediate at
different forward step positions still cross-reference cleanly.
"""


@dataclass(frozen=True)
class ForwardTemplateInfo:
    """Curated forward template metadata paired with a retro rule."""

    code: str
    classification: str
    smarts: str
    requires: tuple[str, ...] = ()
    typical_yield: float | None = None


@dataclass(frozen=True)
class ExplorationSummary:
    """Effort spent in partly explored (non-dead) branches, and what frontier remains."""

    partly_explored: int = 0
    """Disconnections with no route yet that still have open (unexpanded) leaves."""
    never_opened: int = 0
    """Subset of ``partly_explored`` whose unsolved precursors were never expanded."""
    expansions: int = 0
    """Distinct unsolved molecules expanded while exploring these branches."""
    open_leaves_within_depth: int = 0
    """Distinct open leaves shallower than ``max_depth`` (more width may open them)."""
    open_leaves_at_horizon: int = 0
    """Distinct open leaves at or beyond ``max_depth`` (more depth / passes needed)."""


@dataclass(frozen=True)
class Alternative:
    """One disconnection of one molecule, with everything the graph knows about it."""

    rule: int
    rule_label: str
    """A chemist-readable name where the rule set gave one, else the template code, else the id."""
    precursors: tuple[str, ...]
    also_by: tuple[int, ...]
    """Other rules reaching these same precursors, cheapest-first after the credited one.

    Co-canonical templates are collapsed before anything is chosen, so these are never separate
    alternatives -- but a reader comparing a report against a rule table needs to know the
    disconnection was reachable more than one way and which one was credited.
    """
    log_cost: float
    cost_delta: float
    """Step cost minus the chosen step's, in step-equivalents. Zero for the chosen step."""
    measurements: Mapping[str, int | None]
    """Per channel, what the forward probe measured. ``None`` means **nobody looked**, not zero."""
    vetoes_fired: tuple[str, ...]
    standing: Standing
    also_reported_in: tuple[int, ...] = ()
    """Ranks of other reported routes that take this disconnection."""


@dataclass(frozen=True)
class SynthesisStep:
    """One step of a reported route, numbered in **forward synthesis order** (1..N).

    Matches :func:`vertsy.routes.forward_steps`: every precursor-producing step appears before the
    step that consumes it, so the synthesis plan and its alternatives share one numbering.
    """

    index: int
    product: str
    chosen: Alternative
    alternatives: tuple[Alternative, ...]
    mixture: tuple[ExpectedPeak, ...] = ()
    """What to expect in the pot for the step **taken**, with a mass for each."""
    unexplored: ExplorationSummary = field(default_factory=ExplorationSummary)
    """Summary of partly explored alternatives at this step and the effort spent in them."""
    dead_end_count: int = 0
    """Number of fully explored alternatives at this step that are verified dead ends."""
    solved_fully_explored: int = 0
    """Disconnections of this product (including chosen) with a solved route and no open leaves."""
    solved_partly_explored: int = 0
    """Disconnections of this product (including chosen) with a solved route and open leaves left."""


@dataclass(frozen=True)
class ReportedRoute:
    rank: int
    standing: RouteStanding
    score: RouteScore
    first_distinct_decision: int | None
    differing_decisions: int | None
    """How many decisions differ from the nearest reported route -- evidence, not the floor's knob."""
    resembled: int | None
    steps: tuple[SynthesisStep, ...]
    reason: str | None = None
    """Why a ``censored`` route was refused, verbatim from the validator. ``None`` otherwise."""


@dataclass(frozen=True)
class RouteReport:
    target: str
    routes: tuple[ReportedRoute, ...]
    rejected: tuple[ReportedRoute, ...]
    """Candidates that were not reported: the diversity floor's, then a validator's."""
    truncated: bool
    stopped_after_limit: bool
    status: TargetStatus = "solved"
    target_exploration: ExplorationSummary = field(default_factory=ExplorationSummary)
    channels: tuple[str, ...] = ()
    """Measurement channels this run actually carried, so an empty column reads as "not measured"."""
    diversity_cutoff: int | None = None
    rule_yields: Mapping[int, float] = field(default_factory=dict)
    """Rule id -> the curated yield the price charged it, for the rules this report cites."""
    rule_names: Mapping[int, str] = field(default_factory=dict)
    """Rule id -> human-readable reaction name, for the rules this report cites."""
    veto_rationales: Mapping[str, str] = field(default_factory=dict)
    """Veto code -> the chemistry it states, for the rows this report cites."""
    forward_templates: Mapping[int, tuple[ForwardTemplateInfo, ...]] = field(
        default_factory=dict
    )
    """Retro rule id -> paired forward template(s) describing the forward synthesis reaction."""


def tokens_of(route: SidRoute) -> tuple[tuple[int, tuple[int, ...]], ...]:
    from .route_selection import route_tokens

    return route_tokens(route)


def differing_from_nearest(
    route: SidRoute, others: Sequence[SidRoute]
) -> tuple[int | None, int | None]:
    """How many decisions differ from the nearest other route, and that route's position."""
    if not others:
        return None, None
    mine = tokens_of(route)
    scored = [
        (
            sum(1 for left, right in zip(mine, tokens_of(other)) if left != right)
            + abs(len(mine) - len(tokens_of(other))),
            position,
        )
        for position, other in enumerate(others)
    ]
    count, nearest = min(scored)
    return count, nearest + 1


def step_measurements(
    state: GraphState[K],
    channels: Sequence[str],
    precursors: tuple[int, ...],
    rule: int,
) -> dict[str, int | None]:
    return {
        channel: state.outcomes.get(channel, {}).get((precursors, rule))
        for channel in channels
    }


def fired_vetoes(
    state: GraphState[K], product: int, precursors: tuple[int, ...], rule: int
) -> tuple[str, ...]:
    """Which veto rows fired, by code, from the per-row columns when a run measured them.

    Read from the **step-keyed** index where a run built one, which is the exact answer: a verdict
    about a product belongs to one ``(product, rule, precursors)``, that key cannot collide, and
    nothing has to be inferred. See :func:`vertsy.expansions.sid_step_selectivity`.

    Falls back to the chemistry-keyed per-row columns, disputed ``?`` rows, and finally the
    aggregate count for runs written without step-keyed columns.
    """
    if state.step_outcomes:
        step = (product, rule, tuple(sorted(precursors)))
        return tuple(
            sorted(
                channel.split(":", 1)[1]
                for channel, table in state.step_outcomes.items()
                if channel.startswith(f"{VETO_CHANNEL}:") and (table.get(step) or 0) > 0
            )
        )
    fired = tuple(
        sorted(
            channel.split(":", 1)[1]
            for channel, table in state.outcomes.items()
            if channel.startswith(f"{VETO_CHANNEL}:")
            and (table.get((precursors, rule)) or 0) > 0
        )
    )
    if fired:
        return fired
    aggregate = state.outcomes.get(VETO_CHANNEL, {}).get((precursors, rule)) or 0
    if aggregate <= 0:
        return ()
    disputed = tuple(
        sorted(
            f"{channel.split(':', 1)[1]}?"
            for channel, table in state.outcomes.items()
            if channel.startswith(f"{VETO_CHANNEL}:")
            and table.get((precursors, rule)) == UNPROBED
        )
    )
    return disputed or ("(unnamed)",)


def is_dead_sid(dead_ends: SidMask, sid: int) -> bool:
    return 0 <= sid < len(dead_ends) and bool(dead_ends[sid])


def explore_unsolved_branches(
    state: GraphState[K],
    dead_ends: SidMask,
    seeds: Sequence[int],
    *,
    start_depth: int,
    max_depth: int | None = None,
    partly_explored: int = 0,
    never_opened: int = 0,
) -> ExplorationSummary:
    """Measure search effort spent in partly explored (non-dead) subgraphs and their open frontier.

    Walks outward from ``seeds`` by BFS, staying inside unsolved, non-dead nodes so every node is
    counted once at its shortest distance from the target. Open leaves shallower than ``max_depth``
    could be expanded with more width; open leaves at or beyond ``max_depth`` need more depth.
    """
    queue: deque[tuple[int, int]] = deque()
    visited: set[int] = set()
    for sid in seeds:
        if (
            sid not in visited
            and not state.is_solved(sid)
            and not is_dead_sid(dead_ends, sid)
        ):
            visited.add(sid)
            queue.append((sid, start_depth))

    expansions = 0
    within_depth = 0
    at_horizon = 0
    while queue:
        sid, depth = queue.popleft()
        if not state.is_expanded(sid):
            if max_depth is not None and depth >= max_depth:
                at_horizon += 1
            else:
                within_depth += 1
            continue
        expansions += 1
        for _rules, precursors in state.applications(sid):
            if any(is_dead_sid(dead_ends, precursor) for precursor in precursors):
                continue
            for precursor in precursors:
                if (
                    precursor not in visited
                    and not state.is_solved(precursor)
                    and not is_dead_sid(dead_ends, precursor)
                ):
                    visited.add(precursor)
                    queue.append((precursor, depth + 1))

    return ExplorationSummary(
        partly_explored=partly_explored,
        never_opened=never_opened,
        expansions=expansions,
        open_leaves_within_depth=within_depth,
        open_leaves_at_horizon=at_horizon,
    )


def branch_has_open_leaves(
    state: GraphState[K],
    dead_ends: SidMask,
    precursors: Sequence[int],
) -> bool:
    """Whether any non-vetoed, non-dead branch below ``precursors`` still has an open leaf."""
    queue: deque[int] = deque()
    visited: set[int] = set()
    for sid in precursors:
        if (
            sid not in visited
            and sid not in state.stock_sids
            and not is_dead_sid(dead_ends, sid)
        ):
            visited.add(sid)
            queue.append(sid)

    while queue:
        sid = queue.popleft()
        if not state.is_expanded(sid):
            return True
        for rules, group in state.applications(sid):
            if any(is_dead_sid(dead_ends, child) for child in group):
                continue
            if all(fired_vetoes(state, sid, group, rule) for rule in rules):
                continue
            for child in group:
                if (
                    child not in visited
                    and child not in state.stock_sids
                    and not is_dead_sid(dead_ends, child)
                ):
                    visited.add(child)
                    queue.append(child)
    return False


def count_reachable_expansions(state: GraphState[K], root: int) -> int:
    """Count distinct expanded molecules reachable from ``root``."""
    queue: deque[int] = deque([root])
    visited: set[int] = {root}
    expansions = 0
    while queue:
        sid = queue.popleft()
        if not state.is_expanded(sid):
            continue
        expansions += 1
        for _rules, precursors in state.applications(sid):
            for precursor in precursors:
                if precursor not in visited:
                    visited.add(precursor)
                    queue.append(precursor)
    return expansions


def target_exploration_status(
    target: int,
    state: GraphState[K],
    *,
    dead_ends: SidMask | None = None,
    max_depth: int | None = None,
) -> tuple[TargetStatus, ExplorationSummary]:
    """Classify one target as ``solved``, ``dead-end``, or ``unexplored`` with effort summary."""
    if state.is_solved(target):
        return "solved", ExplorationSummary()
    mask = (
        dead_ends
        if dead_ends is not None
        else dead_end_sids(
            state.expansions, np.array(sorted(state.stock_sids), dtype=np.int64)
        )
    )
    if is_dead_sid(mask, target):
        return (
            "dead-end",
            ExplorationSummary(expansions=count_reachable_expansions(state, target)),
        )
    return (
        "unexplored",
        explore_unsolved_branches(
            state,
            mask,
            (target,),
            start_depth=0,
            max_depth=max_depth,
            partly_explored=1,
            never_opened=int(not state.is_expanded(target)),
        ),
    )


def classify_standing(
    state: GraphState[K],
    dead_ends: SidMask,
    measurements: Mapping[str, int | None],
    chosen: Mapping[str, int | None],
    vetoes: tuple[str, ...],
    precursors: tuple[int, ...],
    cost_delta: float,
) -> Standing:
    """Classify one alternative against the step that was taken. Order is the precedence.

    ``vetoed`` takes precedence over ``unexplored`` and ``dead-end``: when vetoes are priced at
    ``TROPICAL.zero`` (``math.inf``) during search, a condemned step's precursors are intentionally
    never expanded, so the veto — not lack of exploration — is why that step was skipped.
    """
    if vetoes:
        return "vetoed"
    if any(is_dead_sid(dead_ends, precursor) for precursor in precursors):
        return "dead-end"
    if any(not state.is_solved(precursor) for precursor in precursors):
        return "unexplored"
    for channel, label in (
        ("sites", "competing-sites"),
        ("competitors", "competing-reaction"),
    ):
        mine, theirs = measurements.get(channel), chosen.get(channel)
        if mine is not None and theirs is not None and mine > theirs:
            return label  # type: ignore[return-value]
    if cost_delta > 0.0:
        return "costlier"
    return "tie"


def stored_veto_validator(
    state: GraphState[K],
) -> Callable[[SidRoute], str | None]:
    """Refuse a candidate route whose steps a veto row already condemned, by lookup."""

    def validate(route: SidRoute) -> str | None:
        condemned: list[str] = []

        def walk(node: SidRoute) -> None:
            if node.rule is None:
                return
            precursors = tuple(sorted(child.product for child in node.precursors))
            fired = fired_vetoes(state, node.product, precursors, node.rule)
            if fired:
                condemned.extend(fired)
            for child in node.precursors:
                walk(child)

        walk(route)
        if not condemned:
            return None
        return "vetoed: " + ", ".join(sorted(set(condemned)))

    return validate


def route_report(
    target: int,
    state: GraphState[K],
    selection: RouteSelection,
    *,
    price: StepPrice,
    rule_label: Callable[[int], str],
    name: Callable[[K], str] = str,
    channels: Sequence[str] = ("sites", "competitors"),
    mixture: (
        Callable[[str, tuple[str, ...], int], tuple[ExpectedPeak, ...]] | None
    ) = None,
    diversity_cutoff: int | None = None,
    veto_rationale: Mapping[str, str] | None = None,
    rule_yield: Mapping[int, float] | None = None,
    rule_name: Mapping[int, str] | None = None,
    forward_templates: Mapping[int, Sequence[ForwardTemplateInfo]] | None = None,
    max_depth: int | None = None,
) -> RouteReport:
    """Build the forward-ordered synthesis and alternatives report for one target.

    Steps follow :func:`vertsy.routes.forward_steps` (postorder: precursor-producing steps before
    their use), so synthesis instructions, mixtures, and alternatives share one step numbering.
    Dead ends and partly explored branches are separated via :func:`vertsy.routes.dead_end_sids`.
    """
    molecule: dict[int, str] = {}

    def named(sid: int) -> str:
        if sid not in molecule:
            molecule[sid] = name(state.expansions.decode([sid])[0])
        return molecule[sid]

    def cost(rule: int, precursors: tuple[int, ...]) -> float:
        return rule_price(price, rule, precursors)

    dead_ends = dead_end_sids(
        state.expansions, np.array(sorted(state.stock_sids), dtype=np.int64)
    )
    status, target_exploration = target_exploration_status(
        target, state, dead_ends=dead_ends, max_depth=max_depth
    )

    def alternative(
        rule: int,
        precursors: tuple[int, ...],
        chosen_cost: float,
        chosen_measurements: Mapping[str, int | None],
        *,
        product: int,
        is_chosen: bool,
        rules_here: Mapping[tuple[int, ...], tuple[int, ...]],
    ) -> Alternative:
        measurements = step_measurements(state, channels, precursors, rule)
        vetoes = fired_vetoes(state, product, precursors, rule)
        delta = cost(rule, precursors) - chosen_cost
        return Alternative(
            rule=rule,
            rule_label=rule_label(rule),
            precursors=tuple(named(sid) for sid in precursors),
            also_by=tuple(
                other for other in rules_here.get(precursors, ()) if other != rule
            ),
            log_cost=cost(rule, precursors),
            cost_delta=0.0 if is_chosen else delta,
            measurements=measurements,
            vetoes_fired=vetoes,
            standing=(
                "chosen"
                if is_chosen
                else classify_standing(
                    state,
                    dead_ends,
                    measurements,
                    chosen_measurements,
                    vetoes,
                    precursors,
                    delta,
                )
            ),
        )

    def steps_of(
        route: SidRoute,
        elsewhere: Mapping[StepKey, tuple[int, ...]],
    ) -> tuple[SynthesisStep, ...]:
        found: list[SynthesisStep] = []

        def walk(node: SidRoute, depth: int) -> None:
            if node.rule is None:
                return
            for child in node.precursors:
                walk(child, depth + 1)
            taken = tuple(sorted(child.product for child in node.precursors))
            here = disconnections(state, cost, node.product)
            rules_here = {
                precursors: tuple(
                    sorted(
                        {
                            rule
                            for rules, group in state.applications(node.product)
                            if tuple(sorted(group)) == precursors
                            for rule in rules
                        }
                    )
                )
                for _rule, precursors in here
            }
            chosen_cost = cost(node.rule, taken)
            chosen_measurements = step_measurements(state, channels, taken, node.rule)
            chosen = alternative(
                node.rule,
                taken,
                chosen_cost,
                chosen_measurements,
                product=node.product,
                is_chosen=True,
                rules_here=rules_here,
            )
            others: list[Alternative] = []
            unexplored_groups: list[tuple[int, ...]] = []
            dead_count = 0
            solved_fully = 0
            solved_partly = 0
            if branch_has_open_leaves(state, dead_ends, taken):
                solved_partly += 1
            else:
                solved_fully += 1

            for rule, precursors in here:
                if precursors == taken:
                    continue
                option = alternative(
                    rule,
                    precursors,
                    chosen_cost,
                    chosen_measurements,
                    product=node.product,
                    is_chosen=False,
                    rules_here=rules_here,
                )
                others.append(option)
                if option.standing == "dead-end":
                    dead_count += 1
                elif option.standing == "unexplored":
                    unexplored_groups.append(precursors)
                elif option.standing != "vetoed":
                    if branch_has_open_leaves(state, dead_ends, precursors):
                        solved_partly += 1
                    else:
                        solved_fully += 1

            never_opened = sum(
                1
                for group in unexplored_groups
                if all(
                    not state.is_expanded(sid)
                    for sid in group
                    if not state.is_solved(sid)
                )
            )
            unexplored_seeds = [
                sid
                for group in unexplored_groups
                for sid in group
                if not state.is_solved(sid) and not is_dead_sid(dead_ends, sid)
            ]
            unexplored_summary = (
                explore_unsolved_branches(
                    state,
                    dead_ends,
                    unexplored_seeds,
                    start_depth=depth + 1,
                    max_depth=max_depth,
                    partly_explored=len(unexplored_groups),
                    never_opened=never_opened,
                )
                if unexplored_groups
                else ExplorationSummary()
            )
            product_name = named(node.product)
            found.append(
                SynthesisStep(
                    index=len(found) + 1,
                    product=product_name,
                    chosen=chosen,
                    alternatives=tuple(others),
                    mixture=(
                        mixture(product_name, chosen.precursors, chosen.rule)
                        if mixture is not None
                        else ()
                    ),
                    unexplored=unexplored_summary,
                    dead_end_count=dead_count,
                    solved_fully_explored=solved_fully,
                    solved_partly_explored=solved_partly,
                )
            )

        walk(route, 0)
        return tuple(
            replace(
                step,
                alternatives=tuple(
                    replace(
                        option,
                        also_reported_in=elsewhere.get(
                            (step.product, option.rule, option.precursors), ()
                        ),
                    )
                    for option in step.alternatives
                ),
            )
            for step in found
        )

    taken_by: dict[StepKey, list[int]] = {}
    for rank, item in enumerate(selection.routes, start=1):

        def collect(node: SidRoute, rank: int = rank) -> None:
            if node.rule is None:
                return
            for child in node.precursors:
                collect(child, rank)
            key = (
                named(node.product),
                node.rule,
                tuple(
                    named(sid)
                    for sid in sorted(child.product for child in node.precursors)
                ),
            )
            ranks = taken_by.setdefault(key, [])
            if rank not in ranks:
                ranks.append(rank)

        collect(item.route)
    elsewhere = {key: tuple(ranks) for key, ranks in taken_by.items()}

    reported = []
    for rank, item in enumerate(selection.routes, start=1):
        others = [other.route for other in selection.routes[: rank - 1]]
        count, nearest = differing_from_nearest(item.route, others)
        reported.append(
            ReportedRoute(
                rank=rank,
                standing="best" if rank == 1 else "diverse",
                score=item.score,
                first_distinct_decision=item.first_distinct_decision,
                differing_decisions=count,
                resembled=nearest,
                steps=steps_of(
                    item.route,
                    {
                        key: tuple(r for r in ranks if r != rank)
                        for key, ranks in elsewhere.items()
                    },
                ),
            )
        )

    dropped = tuple(
        ReportedRoute(
            rank=0,
            standing="too-similar",
            score=item.score,
            first_distinct_decision=item.first_distinct_decision,
            differing_decisions=None,
            resembled=item.resembled,
            steps=(),
        )
        for item in selection.too_similar
    ) + tuple(
        ReportedRoute(
            rank=0,
            standing="censored",
            score=item.score,
            first_distinct_decision=None,
            differing_decisions=None,
            resembled=None,
            steps=(),
            reason=item.reason,
        )
        for item in selection.censored
    )
    cited_rules = {
        option.rule
        for route in reported
        for step in route.steps
        for option in (step.chosen, *step.alternatives)
    }
    cited = {
        code.rstrip("?")
        for route in reported
        for step in route.steps
        for option in (step.chosen, *step.alternatives)
        for code in option.vetoes_fired
    }
    return RouteReport(
        target=named(target),
        routes=tuple(reported),
        rejected=dropped,
        truncated=selection.truncated,
        stopped_after_limit=selection.stopped_after_limit,
        status=status,
        target_exploration=target_exploration,
        channels=tuple(channels),
        diversity_cutoff=diversity_cutoff,
        veto_rationales={
            code: text for code, text in (veto_rationale or {}).items() if code in cited
        },
        rule_yields={
            rule: value
            for rule, value in (rule_yield or {}).items()
            if rule in cited_rules
        },
        rule_names={
            rule: label
            for rule, label in (rule_name or {}).items()
            if rule in cited_rules
        },
        forward_templates={
            rule: tuple(entries)
            for rule, entries in (forward_templates or {}).items()
            if rule in cited_rules
        },
    )


def report_from_json(data: Mapping[str, Any]) -> RouteReport:
    """Rebuild a report from the JSON it was written as (the inverse of ``asdict``).

    Remains readable on older JSONL files written before ``steps`` replaced ``retro_steps``,
    before ``unsolved`` split into ``dead-end`` and ``unexplored``, and before ``coincidence``
    replaced ``isobaric``.
    """

    def option(row: Mapping[str, Any]) -> Alternative:
        raw_standing = row["standing"]
        standing: Standing = (
            "unexplored" if raw_standing == "unsolved" else raw_standing
        )
        return Alternative(
            rule=row["rule"],
            rule_label=row["rule_label"],
            precursors=tuple(row["precursors"]),
            also_by=tuple(row["also_by"]),
            log_cost=row["log_cost"],
            cost_delta=row["cost_delta"],
            measurements=dict(row["measurements"]),
            vetoes_fired=tuple(row["vetoes_fired"]),
            standing=standing,
            also_reported_in=tuple(row["also_reported_in"]),
        )

    def peak_of(row: Mapping[str, Any]) -> ExpectedPeak:
        if "coincidence" not in row and "isobaric" in row:
            fields = dict(row)
            fields["coincidence"] = (
                "same formula" if fields.pop("isobaric") else "resolved"
            )
            return ExpectedPeak(**fields)
        return ExpectedPeak(**row)

    def exploration_of(row: Mapping[str, Any] | None) -> ExplorationSummary:
        if not row:
            return ExplorationSummary()
        return ExplorationSummary(**row)

    def forward_of(row: Mapping[str, Any]) -> ForwardTemplateInfo:
        return ForwardTemplateInfo(
            code=row["code"],
            classification=row["classification"],
            smarts=row["smarts"],
            requires=tuple(row.get("requires", ())),
            typical_yield=row.get("typical_yield"),
        )

    def step(row: Mapping[str, Any]) -> SynthesisStep:
        alternatives = tuple(option(one) for one in row["alternatives"])
        unexplored_raw = row.get("unexplored")
        unexplored = (
            exploration_of(unexplored_raw)
            if unexplored_raw is not None
            else ExplorationSummary(
                partly_explored=sum(
                    1 for one in alternatives if one.standing == "unexplored"
                )
            )
        )
        dead_end_count = (
            int(row["dead_end_count"])
            if "dead_end_count" in row
            else sum(1 for one in alternatives if one.standing == "dead-end")
        )
        return SynthesisStep(
            index=row["index"],
            product=row["product"],
            chosen=option(row["chosen"]),
            alternatives=alternatives,
            mixture=tuple(peak_of(one) for one in row.get("mixture", ())),
            unexplored=unexplored,
            dead_end_count=dead_end_count,
            solved_fully_explored=int(row.get("solved_fully_explored", 0)),
            solved_partly_explored=int(row.get("solved_partly_explored", 0)),
        )

    def route(row: Mapping[str, Any]) -> ReportedRoute:
        raw_steps = row.get("steps")
        if raw_steps is None:
            raw_steps = row.get("retro_steps", ())
        return ReportedRoute(
            rank=row["rank"],
            standing=row["standing"],
            score=RouteScore(**row["score"]),
            first_distinct_decision=row["first_distinct_decision"],
            differing_decisions=row["differing_decisions"],
            resembled=row["resembled"],
            steps=tuple(step(one) for one in raw_steps),
            reason=row.get("reason"),
        )

    routes = tuple(route(one) for one in data["routes"])
    default_status: TargetStatus = "solved" if routes else "unexplored"
    return RouteReport(
        target=data["target"],
        routes=routes,
        rejected=tuple(route(one) for one in data["rejected"]),
        truncated=data["truncated"],
        stopped_after_limit=data["stopped_after_limit"],
        status=data.get("status", default_status),
        target_exploration=exploration_of(data.get("target_exploration")),
        channels=tuple(data["channels"]),
        diversity_cutoff=data["diversity_cutoff"],
        veto_rationales=dict(data.get("veto_rationales", {})),
        rule_yields={int(k): v for k, v in data.get("rule_yields", {}).items()},
        rule_names={int(k): v for k, v in data.get("rule_names", {}).items()},
        forward_templates={
            int(k): tuple(forward_of(entry) for entry in entries)
            for k, entries in data.get("forward_templates", {}).items()
        },
    )


def render_report_markdown(
    report: RouteReport,
    *,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
) -> str:
    """Render one target's unified synthesis, mixture, and alternatives report as Markdown."""
    from .route_reports import render_alternatives_markdown

    return render_alternatives_markdown(
        report,
        include_dead_ends=include_dead_ends,
        include_unexplored=include_unexplored,
    )
