"""Pure, Jinja2-driven Markdown rendering of synthesis routes, mixtures, and alternatives.

Produces plain, self-contained Markdown (``.md``) with fenced ``smiles`` blocks so reports are
directly readable without Quarto or Python execution. Quarto renders the same ``.md`` files to
Typst PDFs via ``src/vertsy/quarto/smiles.lua``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict
from typing import Any

from .mixture import ExpectedPeak
from .route_alternatives import (
    Alternative,
    ExplorationSummary,
    ForwardTemplateInfo,
    RouteReport,
    SynthesisStep,
    report_from_json,
)
from .routes import Route, forward_steps, leaves, reaction_depth
from .stock import StockSlice, catalogues_for_leaves, notes_for

__all__ = [
    "AlternativesFormatter",
    "NAME_COLUMNS",
    "UNRECOGNIZED",
    "archive_route",
    "build_run_archives",
    "diversity_summary",
    "format_dead_ends_line",
    "format_option_facts",
    "format_step_disconnection_summary",
    "format_unexplored_line",
    "no_alternatives",
    "plan_key",
    "render_alternatives_markdown",
    "render_route_steps",
    "render_run_markdown",
    "render_target_markdown",
    "route_from_archive",
    "route_leaves",
    "rule_display_name",
    "standard_alternatives",
    "summary_alternatives",
    "template_tables",
]

type AlternativesFormatter = Callable[[Sequence[Mapping[str, Any]], str], str]


def join_prose_clauses(clauses: Sequence[str]) -> str:
    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0]
    if len(clauses) == 2:
        return f"{clauses[0]} and {clauses[1]}"
    return ", ".join(clauses[:-1]) + f", and {clauses[-1]}"


def format_step_disconnection_summary(step: SynthesisStep) -> str:
    """Concise, exhaustive partition of every disconnection considered for one step's product."""
    total = 1 + len(step.alternatives)
    solved_total = 1 + sum(
        1
        for option in step.alternatives
        if option.standing not in ("vetoed", "dead-end", "unexplored")
    )
    solved_fully = step.solved_fully_explored
    solved_partly = step.solved_partly_explored
    has_split = solved_fully + solved_partly == solved_total

    if total == 1:
        if has_split and solved_partly == 1:
            return (
                "1 disconnection in the graph "
                "(the chosen step, partly explored — open leaves remain)."
            )
        if has_split and solved_fully == 1:
            return "1 disconnection in the graph (the chosen step, fully explored)."
        return "1 disconnection in the graph (the chosen step)."

    clauses: list[str] = []
    if has_split:
        if solved_partly == 0:
            qualifier = "fully explored" if solved_total == 1 else "all fully explored"
        elif solved_fully == 0:
            qualifier = (
                "partly explored" if solved_total == 1 else "all partly explored"
            )
        else:
            qualifier = (
                f"{solved_fully} fully explored, {solved_partly} partly explored"
            )
        clauses.append(f"{solved_total} solved ({qualifier})")
    else:
        clauses.append(f"{solved_total} solved")

    unexplored = step.unexplored
    if unexplored.partly_explored > 0:
        hints: list[str] = []
        if unexplored.open_leaves_within_depth > 0:
            hints.append(
                f"{unexplored.open_leaves_within_depth} open leaf(ves) within depth "
                "— more width may help"
            )
        if unexplored.open_leaves_at_horizon > 0:
            hints.append(
                f"{unexplored.open_leaves_at_horizon} at the depth horizon "
                "— more depth may help"
            )
        hint_text = "; ".join(hints) if hints else "more width or depth may help"
        clauses.append(
            f"{unexplored.partly_explored} partly explored with no route yet ({hint_text})"
        )

    if step.dead_end_count > 0:
        noun = "proven dead end" if step.dead_end_count == 1 else "proven dead ends"
        clauses.append(
            f"{step.dead_end_count} {noun} under current templates and stock"
        )

    vetoed_count = sum(1 for option in step.alternatives if option.standing == "vetoed")
    if vetoed_count > 0:
        clauses.append(f"{vetoed_count} vetoed (not explored further)")

    return f"{total} disconnections considered: {join_prose_clauses(clauses)}."


def format_yield(value: float | None) -> str:
    return "--" if value is None else f"{value:.2f}"


def format_unexplored_line(summary: ExplorationSummary) -> str | None:
    """Human-readable effort summary for partly explored alternatives at one step."""
    if summary.partly_explored <= 0:
        return None
    base = (
        f"No routes found yet in {summary.partly_explored} partly explored "
        f"alternative(s) across {summary.expansions} expansion(s)"
    )
    details: list[str] = []
    if summary.never_opened > 0:
        details.append(f"{summary.never_opened} never opened")
    if summary.open_leaves_within_depth > 0:
        details.append(
            f"{summary.open_leaves_within_depth} open leaf/leaves within depth limit — "
            "more width may help"
        )
    if summary.open_leaves_at_horizon > 0:
        details.append(
            f"{summary.open_leaves_at_horizon} open leaf/leaves at depth horizon — "
            "more depth may help"
        )
    if details:
        return f"{base} ({'; '.join(details)})."
    return f"{base}."


def format_dead_ends_line(count: int) -> str | None:
    if count <= 0:
        return None
    return (
        f"No routes exist in {count} fully explored alternative(s) "
        "(verified dead ends)."
    )


def format_target_unsolved_line(status: str, exploration: ExplorationSummary) -> str:
    """Distinguish a proven dead-end target from one with unexplored branches remaining."""
    if status == "dead-end":
        if exploration.expansions > 0:
            return (
                f"No route exists (fully explored across {exploration.expansions} "
                "expansion(s), verified dead end)."
            )
        return "No route exists (verified dead end)."
    details: list[str] = []
    if exploration.open_leaves_within_depth > 0:
        details.append(
            f"{exploration.open_leaves_within_depth} open leaf/leaves within depth limit — "
            "more width may help"
        )
    if exploration.open_leaves_at_horizon > 0:
        details.append(
            f"{exploration.open_leaves_at_horizon} open leaf/leaves at depth horizon — "
            "more depth may help"
        )
    if exploration.expansions > 0 or details:
        suffix = f" ({'; '.join(details)})" if details else ""
        return (
            f"No route found yet across {exploration.expansions} expansion(s){suffix}."
        )
    return "No solved route was found in this run."


def mixture_context(peaks: Sequence[ExpectedPeak]) -> dict[str, Any]:
    """Prepare one step's expected mixture for Jinja rendering."""
    rows = []
    for one in peaks:
        mass = "--" if one.exact_mass is None else f"{one.exact_mass:.4f}"
        if one.coincidence == "same formula":
            mass += " (isobaric)"
        elif one.coincidence == "same nominal mass":
            mass += " (same nominal mass)"
        source_suffix = f", {one.source}" if one.source else ""
        rows.append(
            {
                "structure": f"`{one.smiles}`" if one.smiles else "_composition only_",
                "mass": mass,
                "formula": one.formula,
                "origin": f"{one.kind}{source_suffix}",
            }
        )
    return {
        "rows": rows,
        "has_atoms_lost": any(one.kind == "atoms lost" for one in peaks),
        "isobaric_count": sum(1 for one in peaks if one.isobaric),
        "nominal_count": sum(
            1 for one in peaks if one.coincidence == "same nominal mass"
        ),
    }


def forward_template_context(
    entries: Sequence[ForwardTemplateInfo],
) -> list[dict[str, Any]]:
    return [
        {
            "code": entry.code,
            "classification": entry.classification,
            "smarts": entry.smarts,
            "requires": ", ".join(entry.requires),
            "typical_yield": format_yield(entry.typical_yield),
        }
        for entry in entries
    ]


def step_title(
    forward_entries: Sequence[ForwardTemplateInfo],
    fallback_name: str,
) -> str:
    """Prefer the paired forward template's name; degrade gracefully to the retro name."""
    for entry in forward_entries:
        if entry.classification:
            return entry.classification
    return fallback_name


STANDING_PRIORITY: Mapping[str, int] = {
    "chosen": -1,
    "tie": 0,
    "costlier": 1,
    "competing-sites": 2,
    "competing-reaction": 3,
    "vetoed": 4,
    "unexplored": 5,
    "dead-end": 6,
}


def alternative_sort_key(
    option: Alternative,
) -> tuple[int, int, int, float, str]:
    """Order alternatives most informative first: used in another route, then closest to chosen."""
    used_elsewhere = 0 if option.also_reported_in else 1
    first_rank = option.also_reported_in[0] if option.also_reported_in else 0
    return (
        used_elsewhere,
        first_rank,
        STANDING_PRIORITY.get(option.standing, 99),
        option.cost_delta,
        option.rule_label,
    )


def format_option_facts(
    option: Alternative,
    *,
    rule_yield: float | None,
    channels: Sequence[str],
    is_chosen: bool,
) -> list[str]:
    """Compact list of only the non-trivial facts for one disconnection.

    Skips zeros and unmeasured dashes that clutter sparse tables, while keeping the honest
    distinction between ``sites unprobed`` (nobody looked) and ``0 sites (silent)`` (probe ran
    and produced nothing).
    """
    facts: list[str] = []
    if option.also_reported_in:
        label = "route" if len(option.also_reported_in) == 1 else "routes"
        ranks = ", ".join(str(rank) for rank in option.also_reported_in)
        facts.append(f"in {label} {ranks}")
    if option.vetoes_fired:
        label = "veto" if len(option.vetoes_fired) == 1 else "vetoes"
        facts.append(f"{label} {', '.join(option.vetoes_fired)}")
    if rule_yield is not None:
        facts.append(f"yield {rule_yield:.2f}")
    if not is_chosen and option.cost_delta != 0.0 and math.isfinite(option.cost_delta):
        facts.append(f"{option.cost_delta:+.3f}")

    channel_set = set(channels)
    if "sites" in channel_set:
        sites = option.measurements.get("sites")
        if sites is None:
            facts.append("sites unprobed")
        elif sites == 0:
            facts.append("0 sites (silent)")
        elif sites == 1:
            if is_chosen:
                facts.append("1 site")
        else:
            facts.append(f"{sites} sites")

    competitors = (
        option.measurements.get("competitors") if "competitors" in channel_set else None
    )
    if competitors is not None and competitors > 0:
        word = "competitor" if competitors == 1 else "competitors"
        facts.append(f"{competitors} {word}")

    if "competitors:constructive" in channel_set:
        constructive = option.measurements.get("competitors:constructive")
        if (
            constructive is not None
            and constructive > 0
            and constructive != competitors
        ):
            facts.append(f"{constructive} constructive")

    if "competitors:destructive" in channel_set:
        destructive = option.measurements.get("competitors:destructive")
        if destructive is not None and destructive > 0:
            facts.append(f"{destructive} destructive")

    if "competitors:severity" in channel_set:
        severity = option.measurements.get("competitors:severity")
        if severity is not None and severity > 0:
            facts.append(f"severity {severity}")

    known = {
        "sites",
        "competitors",
        "competitors:constructive",
        "competitors:destructive",
        "competitors:severity",
    }
    for channel in channels:
        if channel in known:
            continue
        value = option.measurements.get(channel)
        if value is not None and value != 0:
            facts.append(f"{channel}={value}")

    return facts


def standing_summary_line(alternatives: Sequence[Alternative]) -> str | None:
    """One-line tally of visible alternatives by standing, e.g. ``5 solved: 3 tie, 2 costlier.``"""
    if not alternatives:
        return None
    counts = Counter(option.standing for option in alternatives)
    ordered = sorted(
        counts.items(), key=lambda pair: STANDING_PRIORITY.get(pair[0], 99)
    )
    breakdown = ", ".join(f"{count} {standing}" for standing, count in ordered)
    return f"{len(alternatives)} alternative(s): {breakdown}."


def resolve_rule_name(
    rule: int,
    rule_label: str,
    *,
    report: RouteReport,
    extra_names: Mapping[int, str] | None = None,
    code_names: Mapping[str, str] | None = None,
) -> str | None:
    """Find a readable reaction name: paired forward classification, then retro name."""
    for entry in report.forward_templates.get(rule, ()):
        if entry.classification:
            return entry.classification
    if rule in report.rule_names and report.rule_names[rule]:
        return report.rule_names[rule]
    if extra_names and rule in extra_names and extra_names[rule]:
        return extra_names[rule]
    if code_names and rule_label in code_names and code_names[rule_label]:
        return code_names[rule_label]
    return None


def format_rule_display(rule_label: str, name: str | None) -> str:
    """Format a rule code alongside its readable reaction name when available."""
    if name and name != rule_label:
        return f"`{rule_label}` — {name}"
    return f"`{rule_label}`"


def step_context(
    step: SynthesisStep,
    *,
    report: RouteReport,
    retro_name: str | None = None,
    retro_smarts: str = "",
    extra_names: Mapping[int, str] | None = None,
    code_names: Mapping[str, str] | None = None,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
) -> dict[str, Any]:
    """Build the JSON-safe context for one forward synthesis step and its alternatives."""
    chosen = step.chosen
    forward_entries = report.forward_templates.get(chosen.rule, ())
    chosen_name = resolve_rule_name(
        chosen.rule,
        chosen.rule_label,
        report=report,
        extra_names=extra_names,
        code_names=code_names,
    )
    fallback = retro_name or chosen_name or chosen.rule_label
    visible_alternatives = sorted(
        (
            option
            for option in step.alternatives
            if (include_dead_ends or option.standing != "dead-end")
            and (include_unexplored or option.standing != "unexplored")
        ),
        key=alternative_sort_key,
    )
    taken_facts = format_option_facts(
        chosen,
        rule_yield=report.rule_yields.get(chosen.rule),
        channels=report.channels,
        is_chosen=True,
    )
    alternative_items = [
        {
            "standing": option.standing,
            "rule": option.rule_label,
            "rule_display": format_rule_display(
                option.rule_label,
                resolve_rule_name(
                    option.rule,
                    option.rule_label,
                    report=report,
                    extra_names=extra_names,
                    code_names=code_names,
                ),
            ),
            "facts": format_option_facts(
                option,
                rule_yield=report.rule_yields.get(option.rule),
                channels=report.channels,
                is_chosen=False,
            ),
            "precursors_smiles": " + ".join(option.precursors),
        }
        for option in visible_alternatives
    ]
    fired_codes = sorted(
        {
            code.rstrip("?")
            for option in (chosen, *visible_alternatives)
            for code in option.vetoes_fired
        }
    )
    veto_notes = [
        {"code": code, "rationale": report.veto_rationales[code]}
        for code in fired_codes
        if code in report.veto_rationales
    ]
    chosen_veto_notes = [
        {"code": code, "rationale": report.veto_rationales.get(code, "")}
        for code in sorted({c.rstrip("?") for c in chosen.vetoes_fired})
    ]
    reaction_smiles = ".".join(chosen.precursors) + ">>" + step.product
    return {
        "index": step.index,
        "title": step_title(forward_entries, fallback),
        "product": step.product,
        "precursors": list(chosen.precursors),
        "reaction_smiles": reaction_smiles,
        "taken_rule_id": chosen.rule,
        "taken_rule_label": chosen.rule_label,
        "taken_display": format_rule_display(
            chosen.rule_label, chosen_name or retro_name
        ),
        "taken_facts": taken_facts,
        "taken_also_by": [str(rule) for rule in chosen.also_by],
        "retro_smarts": retro_smarts,
        "forward_templates": forward_template_context(forward_entries),
        "silent_forward": (
            bool(forward_entries) and chosen.measurements.get("sites") == 0
        ),
        "chosen_vetoes": chosen_veto_notes,
        "mixture": mixture_context(step.mixture),
        "alternatives_summary": standing_summary_line(visible_alternatives),
        "disconnection_summary": format_step_disconnection_summary(step),
        "alternative_items": alternative_items,
        "has_any_alternatives": bool(step.alternatives),
        "veto_notes": veto_notes,
        "unexplored_line": (
            None if include_unexplored else format_unexplored_line(step.unexplored)
        ),
        "dead_ends_line": (
            None if include_dead_ends else format_dead_ends_line(step.dead_end_count)
        ),
    }


def route_leaves_from_steps(steps: Sequence[SynthesisStep]) -> list[str]:
    """Starting materials of a route represented as forward steps."""
    intermediates = {step.product for step in steps}
    return sorted(
        {
            precursor
            for step in steps
            for precursor in step.chosen.precursors
            if precursor not in intermediates
        }
    )


def jinja_environment():
    from jinja2 import StrictUndefined
    from jinja2.sandbox import SandboxedEnvironment

    return SandboxedEnvironment(
        undefined=StrictUndefined,
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )


def render_route_steps(
    route: Route[str],
    step_template: str,
    metadata_for_step: Callable[[int, Route[str]], Mapping[str, Any]] | None = None,
) -> str:
    """Render each reaction after its precursor-producing steps.

    Only JSON-compatible values reach Jinja. Its sandbox has no file loader, and
    missing template fields fail fast. File I/O and report assembly belong to callers.
    """
    environment = jinja_environment()
    template = environment.from_string(step_template)
    snippets = []
    for index, step in enumerate(forward_steps(route), 1):
        if step.rule is None:
            raise ValueError("forward step has no template ID")
        metadata = metadata_for_step(index, step) if metadata_for_step else {}
        context = json.loads(
            json.dumps(
                {
                    "step_index": index,
                    "product_smiles": step.product,
                    "precursor_smiles": [child.product for child in step.precursors],
                    "template_id": step.rule,
                    "metadata": metadata,
                }
            )
        )
        snippets.append(template.render(context))
    return "\n\n".join(snippets)


ALTERNATIVES_REPORT_TEMPLATE = """# {{ target }}

{{ summary_line }}
{% if diversity_note %}
{{ diversity_note }}
{% endif %}
{% if truncated %}
Candidate discovery reached a resource limit, so other eligible plans may exist.
{% endif %}

```smiles
{{ target }}
```
{% if not routes %}

{{ unsolved_line }}
{% endif %}
{% for route in routes %}

## Route {{ route.rank }} — {{ route.standing }}

{{ route.score_line }}
{% if route.diversity_line %}
{{ route.diversity_line }}
{% endif %}
{% if route.starting_materials %}

### Starting materials

```
{% for smiles in route.starting_materials %}
{{ smiles }}
{% endfor %}
```
{% endif %}
{% for step in route.steps %}

### Step {{ step.index }}: {{ step.title }}

```smiles
{{ step.reaction_smiles }}
```
{% if step.forward_templates %}
{% for fwd in step.forward_templates %}
**Forward template:** `{{ fwd.code }}` — {{ fwd.classification }} (yield {{ fwd.typical_yield }}{% if fwd.requires %}; requires {{ fwd.requires }}{% endif %})  
{% endfor %}
{% else %}
**Template:** {{ step.taken_display }} _(retro only — no paired forward template)_  
{% endif %}
{% if step.silent_forward %}
**Note:** paired forward probe produced 0 outcomes on these precursors.  
{% endif %}
{% if step.chosen_vetoes %}
**Veto warning:** {% for v in step.chosen_vetoes %}`{{ v.code }}`{% if v.rationale %} ({{ v.rationale }}){% endif %}{% if not loop.last %}; {% endif %}{% endfor %}  
{% endif %}
{% if step.mixture.rows %}

**Expect in the pot:**

| compound | exact mass | formula | from |
|---|---|---|---|
{% for peak in step.mixture.rows %}
| {{ peak.structure }} | {{ peak.mass }} | {{ peak.formula }} | {{ peak.origin }} |
{% endfor %}
{% if step.mixture.has_atoms_lost %}

`atoms lost` is the step's atom balance and not a compound to look for: those atoms left the pot as *something*, and only a template that declares its by-product says what. A Negishi's balance reads `Br2`, where the bromides in fact leave with the zinc.
{% endif %}
{% if step.mixture.isobaric_count %}

{{ step.mixture.isobaric_count }} of these share the product's formula, so no mass separates them from it: a single product peak is not evidence of a clean step.
{% endif %}
{% if step.mixture.nominal_count %}

{{ step.mixture.nominal_count }} more sit at the product's nominal mass with a different formula, so they separate on high resolution and not on unit resolution. Reported, not charged: no part of a route's price reads these counts yet.
{% endif %}
{% endif %}
{% endfor %}

### Alternatives considered

Only non-trivial measurements are shown (clean 1-site, zero-competitor, and unmeasured channels are omitted; `sites unprobed` marks rules with no forward probe and `0 sites (silent)` marks a probe that produced nothing). Full precursor SMILES appear at the end of each line for debugging.
{% for step in route.steps %}

#### Step {{ step.index }}: {{ step.title }}

**Taken:** {{ step.taken_display }}{% if step.taken_facts %} ({{ step.taken_facts | join(', ') }}){% endif %} — `{{ step.precursors | join(' + ') }} -> {{ step.product }}`
{% if step.taken_also_by %}
Same disconnection also reachable by rule(s) {{ step.taken_also_by | join(', ') }}; the cheapest was credited.
{% endif %}
{% if step.alternatives_summary %}

{{ step.alternatives_summary }}

{% for item in step.alternative_items %}
- **{{ item.standing }}** · {{ item.rule_display }}{% if item.facts %} ({{ item.facts | join(', ') }}){% endif %} — `{{ item.precursors_smiles }}`
{% endfor %}
{% endif %}
{% if not step.has_any_alternatives %}

No other disconnection of this molecule is in the graph.
{% endif %}
{% if step.unexplored_line %}

- {{ step.unexplored_line }}
{% endif %}
{% if step.dead_ends_line %}
{% if not step.unexplored_line %}

{% endif %}
- {{ step.dead_ends_line }}
{% endif %}
{% if step.veto_notes %}

Vetoes cited above:

{% for note in step.veto_notes %}
- `{{ note.code }}` — {{ note.rationale }}
{% endfor %}
{% endif %}
{% endfor %}
{% endfor %}
{% if similar %}

## Rejected as too similar

These were good enough to report and too much like a route already reported. Widen the diversity floor to see them.

| resembled | first differed at | reactions | utility |
|---|---|---|---|
{% for dropped in similar %}
| route {{ dropped.resembled }} | decision {{ dropped.first_distinct_decision }} | {{ dropped.reactions }} | {{ dropped.utility }} |
{% endfor %}
{% endif %}
{% if censored %}

## Refused at validation

These were costed and ranked, then refused when the plan was replayed against real molecules. Each was replaced by the next route, so nothing below was crowded out.

| refused because | reactions | utility |
|---|---|---|
{% for lost in censored %}
| {{ lost.reason }} | {{ lost.reactions }} | {{ lost.utility }} |
{% endfor %}
{% endif %}
"""


def render_alternatives_markdown(
    report: RouteReport,
    *,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
) -> str:
    """Render one ``RouteReport`` as unified forward-ordered Markdown via Jinja2."""
    similar = [one for one in report.rejected if one.standing == "too-similar"]
    censored = [one for one in report.rejected if one.standing == "censored"]
    measured = ", ".join(report.channels) or "none"
    note = f"{len(report.routes)} route(s) reported"
    if similar:
        note += f", {len(similar)} too similar to report"
    if censored:
        note += f", {len(censored)} refused at validation"
    summary_line = f"{note}. Channels measured: {measured}."
    diversity_note = (
        f"Diversity floor: every route after the first must differ by decision "
        f"{report.diversity_cutoff}."
        if report.diversity_cutoff is not None
        else ""
    )

    routes_ctx = []
    for route in report.routes:
        score = route.score
        score_line = (
            f"{score.reactions} reaction(s), depth {score.depth}, utility "
            f"{score.utility:.3f} (templates {score.base_step_factor:.3f} x stock "
            f"{score.stock_factor_product:.3f} x selectivity "
            f"{score.reaction_factor_product:.3f})"
        )
        diversity_line = ""
        if route.first_distinct_decision is not None:
            tail = (
                f", in {route.differing_decisions} decision(s) overall."
                if route.differing_decisions is not None
                else "."
            )
            diversity_line = (
                f"Differs from route {route.resembled} at decision "
                f"{route.first_distinct_decision}{tail}"
            )
        routes_ctx.append(
            {
                "rank": route.rank,
                "standing": route.standing,
                "score_line": score_line,
                "diversity_line": diversity_line,
                "starting_materials": route_leaves_from_steps(route.steps),
                "steps": [
                    step_context(
                        step,
                        report=report,
                        include_dead_ends=include_dead_ends,
                        include_unexplored=include_unexplored,
                    )
                    for step in route.steps
                ],
            }
        )

    context = json.loads(
        json.dumps(
            {
                "target": report.target,
                "summary_line": summary_line,
                "diversity_note": diversity_note,
                "truncated": report.truncated,
                "unsolved_line": format_target_unsolved_line(
                    report.status, report.target_exploration
                ),
                "channels": list(report.channels),
                "routes": routes_ctx,
                "similar": [
                    {
                        "resembled": one.resembled,
                        "first_distinct_decision": one.first_distinct_decision,
                        "reactions": one.score.reactions,
                        "utility": f"{one.score.utility:.3f}",
                    }
                    for one in similar
                ],
                "censored": [
                    {
                        "reason": one.reason,
                        "reactions": one.score.reactions,
                        "utility": f"{one.score.utility:.3f}",
                    }
                    for one in censored
                ],
            }
        )
    )
    template = jinja_environment().from_string(ALTERNATIVES_REPORT_TEMPLATE)
    return template.render(context).strip() + "\n"


def route_from_archive_node(node: Mapping[str, Any]) -> Route[str]:
    return Route(
        node["smiles"],
        node["template_id"],
        tuple(route_from_archive_node(child) for child in node["precursors"]),
    )


def align_alternatives_route(
    route: Route[str],
    route_index: int,
    report: RouteReport | None,
) -> tuple[Any | None, Sequence[SynthesisStep]]:
    """Find the ``ReportedRoute`` matching ``route`` even if replay dropped an earlier candidate."""
    if report is None or not report.routes:
        return None, ()
    signature = tuple((step.product, step.rule) for step in forward_steps(route))
    for candidate in report.routes:
        if (
            tuple((step.product, step.chosen.rule) for step in candidate.steps)
            == signature
        ):
            return candidate, candidate.steps
    if route_index <= len(report.routes):
        candidate = report.routes[route_index - 1]
        if len(candidate.steps) == len(signature):
            return candidate, candidate.steps
    return None, ()


def no_alternatives(
    steps: Sequence[Mapping[str, Any]],
    heading: str,
) -> str:
    """Omit the per-route alternatives section completely."""
    return ""


def summary_alternatives(
    steps: Sequence[Mapping[str, Any]],
    heading: str,
) -> str:
    """Render a compact one-bullet-per-step disconnection breakdown."""
    if not steps:
        return ""
    lines = [f"{heading}# Alternatives summary", ""]
    for step in steps:
        summary = step.get("disconnection_summary")
        if summary:
            lines.append(f"- **Step {step['index']} ({step['title']}):** {summary}")
    return "\n".join(lines) if len(lines) > 2 else ""


STANDARD_ALTERNATIVES_TEMPLATE = """{{ h }}# Alternatives considered

Only non-trivial measurements are shown (clean 1-site, zero-competitor, and unmeasured channels are omitted; `sites unprobed` marks rules with no forward probe and `0 sites (silent)` marks a probe that produced nothing). Full precursor SMILES appear at the end of each line for debugging.
{% for step in steps %}

{{ h }}## Step {{ step.index }}: {{ step.title }}

**Taken:** {{ step.taken_display }}{% if step.taken_facts %} ({{ step.taken_facts | join(', ') }}){% endif %} — `{{ step.precursors | join(' + ') }} -> {{ step.product }}`
{% if step.taken_also_by %}
Same disconnection also reachable by rule(s) {{ step.taken_also_by | join(', ') }}; the cheapest was credited.
{% endif %}
{% if step.alternatives_summary %}

{{ step.alternatives_summary }}

{% for item in step.alternative_items %}
- **{{ item.standing }}** · {{ item.rule_display }}{% if item.facts %} ({{ item.facts | join(', ') }}){% endif %} — `{{ item.precursors_smiles }}`
{% endfor %}
{% endif %}
{% if not step.has_any_alternatives %}

No other disconnection of this molecule is in the graph.
{% endif %}
{% if step.unexplored_line %}

- {{ step.unexplored_line }}
{% endif %}
{% if step.dead_ends_line %}
{% if not step.unexplored_line %}

{% endif %}
- {{ step.dead_ends_line }}
{% endif %}
{% if step.veto_notes %}

Vetoes cited above:

{% for note in step.veto_notes %}
- `{{ note.code }}` — {{ note.rationale }}
{% endfor %}
{% endif %}
{% endfor %}"""


def standard_alternatives(
    steps: Sequence[Mapping[str, Any]],
    heading: str,
) -> str:
    """Render the standard per-step alternatives breakdown with measurements and vetoes."""
    if not steps:
        return ""
    context = json.loads(json.dumps({"h": heading, "steps": list(steps)}))
    template = jinja_environment().from_string(STANDARD_ALTERNATIVES_TEMPLATE)
    return template.render(context).strip()


def build_target_context(
    archive: Mapping[str, Any],
    names: Mapping[int, str] | None = None,
    *,
    concise: bool = True,
    standalone: bool = True,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
    alternatives: AlternativesFormatter = standard_alternatives,
) -> dict[str, Any]:
    """Assemble the pure JSON-compatible Jinja context for one target archive."""
    resolved_names = (
        {int(rule): name for rule, name in archive.get("template_names", {}).items()}
        if names is None
        else dict(names)
    )
    smarts_table = archive.get("template_smarts", {})
    code_names = archive.get("template_code_names", {})
    routes = tuple(route_from_archive_node(node) for node in archive["routes"])
    raw_alt = archive.get("alternatives")
    alt_report = report_from_json(raw_alt) if raw_alt else None

    default_status = (
        alt_report.status
        if alt_report is not None
        else ("solved" if archive["solved"] else "unexplored")
    )
    target_status = archive.get("target_status", default_status)
    raw_exploration = archive.get("target_exploration")
    target_exploration = (
        ExplorationSummary(**raw_exploration)
        if raw_exploration
        else (
            alt_report.target_exploration
            if alt_report is not None
            else ExplorationSummary()
        )
    )

    if archive["solved"]:
        headline = "**Solved**"
    elif target_status == "dead-end":
        headline = "**Dead end**"
    else:
        headline = "**Unexplored**"
    counted = archive.get("unique_route_count")
    if counted is not None:
        capped = (
            " (at the count cap)" if archive.get("unique_route_count_capped") else ""
        )
        headline += f" · {counted:,} routes in the graph{capped}"
    headline += f" · {len(routes)} shown"

    unsolved_message = (
        "No route was extracted for display."
        if archive["solved"]
        else format_target_unsolved_line(target_status, target_exploration)
    )

    stock_sources = archive.get("stock_sources", {})
    route_items = []
    for route_index, route in enumerate(routes, 1):
        selected = archive["routes"][route_index - 1].get("selection")
        alt_route, alt_steps = align_alternatives_route(route, route_index, alt_report)
        heading_suffix = ""
        if alt_route is not None:
            heading_suffix = f" — {alt_route.standing}"
        if selected is not None:
            heading_suffix += (
                f" ({selected['reactions']} reaction(s), "
                f"longest sequence {selected['depth']})"
            )
        elif alt_route is not None:
            heading_suffix += (
                f" ({alt_route.score.reactions} reaction(s), "
                f"longest sequence {alt_route.score.depth})"
            )

        score_summary = None
        if selected is not None:
            distinct = selected.get("first_distinct_decision")
            score_summary = {
                "depth": selected["depth"],
                "reactions": selected["reactions"],
                "utility": f"{selected['utility']:.4g}",
                "base_step_factor": f"{selected['base_step_factor']:.4g}",
                "stock_factor_product": f"{selected['stock_factor_product']:.4g}",
                "reaction_factor_product": f"{selected['reaction_factor_product']:.4g}",
                "diversity": (
                    "highest-ranked representative"
                    if distinct is None
                    else f"differs from a previous route at decision {distinct}"
                ),
            }
        elif alt_route is not None:
            score = alt_route.score
            score_summary = {
                "depth": score.depth,
                "reactions": score.reactions,
                "utility": f"{score.utility:.3f}",
                "base_step_factor": f"{score.base_step_factor:.3f}",
                "stock_factor_product": f"{score.stock_factor_product:.3f}",
                "reaction_factor_product": f"{score.reaction_factor_product:.3f}",
                "diversity": (
                    "highest-ranked representative"
                    if alt_route.first_distinct_decision is None
                    else f"differs from route {alt_route.resembled} at decision "
                    f"{alt_route.first_distinct_decision}"
                ),
            }

        materials = []
        for smiles in sorted(leaves(route)):
            found = stock_sources.get(smiles) or []
            notes = "; ".join(found) if isinstance(found, list) else str(found)
            materials.append(f"{smiles}\t{notes}" if notes else smiles)

        steps_ctx = []
        for step_idx, node in enumerate(forward_steps(route), 1):
            assert node.rule is not None
            retro_name = resolved_names.get(node.rule, f"Template {node.rule}")
            retro_smarts = smarts_table.get(str(node.rule), "")
            if alt_report is not None and step_idx <= len(alt_steps):
                steps_ctx.append(
                    step_context(
                        alt_steps[step_idx - 1],
                        report=alt_report,
                        retro_name=retro_name,
                        retro_smarts=retro_smarts,
                        extra_names=resolved_names,
                        code_names=code_names,
                        include_dead_ends=include_dead_ends,
                        include_unexplored=include_unexplored,
                    )
                )
            else:
                precursors = [child.product for child in node.precursors]
                steps_ctx.append(
                    {
                        "index": step_idx,
                        "title": retro_name,
                        "product": node.product,
                        "precursors": precursors,
                        "reaction_smiles": ".".join(precursors) + ">>" + node.product,
                        "taken_rule_id": node.rule,
                        "taken_rule_label": retro_name,
                        "taken_display": format_rule_display(retro_name, None),
                        "taken_facts": [],
                        "taken_also_by": [],
                        "retro_smarts": retro_smarts,
                        "forward_templates": [],
                        "silent_forward": False,
                        "chosen_vetoes": [],
                        "mixture": mixture_context(()),
                        "alternatives_summary": None,
                        "disconnection_summary": None,
                        "alternative_items": [],
                        "has_any_alternatives": False,
                        "veto_notes": [],
                        "unexplored_line": None,
                        "dead_ends_line": None,
                    }
                )

        heading = "#" if standalone else "##"
        has_alt_data = alt_report is not None and bool(alt_steps)
        alternatives_block = alternatives(steps_ctx, heading) if has_alt_data else ""
        route_items.append(
            {
                "index": route_index,
                "heading_suffix": heading_suffix,
                "score": score_summary,
                "materials": materials,
                "steps": steps_ctx,
                "has_alternatives": bool(alternatives_block),
                "alternatives_block": alternatives_block,
            }
        )

    selection = archive.get("route_selection")
    selection_ctx = None
    if selection is not None:
        if selection["truncated"]:
            coverage = (
                "Candidate discovery reached a resource limit, so other "
                "eligible plans may exist."
            )
        elif selection.get("stopped_after_limit"):
            coverage = (
                "Selection stopped after enough representatives; other "
                "eligible plans may exist."
            )
        else:
            coverage = "All eligible candidate routes were considered."
        work = (
            f"{selection['candidates_considered']:,} candidate routes considered; "
            f"{selection['partial_states_explored']:,} partial states explored"
        )
        if selection.get("seconds") is not None:
            work += f" in {selection['seconds']:.2f} s"
        selection_ctx = {"work": work, "coverage": coverage}

    include_rejected = alt_report is not None and alternatives is not no_alternatives
    similar = (
        [
            {
                "resembled": one.resembled,
                "first_distinct_decision": one.first_distinct_decision,
                "reactions": one.score.reactions,
                "utility": f"{one.score.utility:.3f}",
            }
            for one in alt_report.rejected
            if one.standing == "too-similar"
        ]
        if include_rejected and alt_report is not None
        else []
    )
    censored = (
        [
            {
                "reason": one.reason,
                "reactions": one.score.reactions,
                "utility": f"{one.score.utility:.3f}",
            }
            for one in alt_report.rejected
            if one.standing == "censored"
        ]
        if include_rejected and alt_report is not None
        else []
    )

    diversity = archive.get("diversity", {})
    depth_profile = archive.get("depth_route_profile")
    first_disconnections = archive.get("first_disconnection_counts", [])
    return {
        "target_index": archive["target_index"],
        "concise": concise,
        "headline": headline,
        "input_target": archive["input_target"],
        "searched_target": archive["searched_target"],
        "solved": archive["solved"],
        "target_status": target_status,
        "backend": archive["backend"],
        "width": archive["width"],
        "pass_limit": archive["pass_limit"],
        "stock": archive["stock"],
        "templates": archive["templates"],
        "source": archive["source"],
        "preprocessing": archive["preprocessing"],
        "replay_status": archive["replay_status"],
        "unsolved_message": unsolved_message,
        "selection": selection_ctx,
        "diversity": {
            "sampled_routes": diversity.get("sampled_routes", len(routes)),
            "sampled_plans": diversity.get("sampled_plans", "unknown"),
            "sampled_stock_sets": diversity.get("sampled_stock_sets", "unknown"),
            "sampled_first_disconnections": diversity.get(
                "sampled_first_disconnections", "unknown"
            ),
        },
        "unique_route_count": archive.get("unique_route_count"),
        "unique_route_count_capped": archive.get("unique_route_count_capped", False),
        "depth_profile": depth_profile,
        "sampled_route_depths": archive.get("sampled_route_depths", []),
        "first_disconnections": first_disconnections[:12],
        "first_disconnections_total": len(first_disconnections),
        "route_count_cap": archive.get("route_count_cap", "recorded"),
        "channels": list(alt_report.channels) if alt_report is not None else [],
        "diversity_cutoff": (
            alt_report.diversity_cutoff if alt_report is not None else None
        ),
        "routes": route_items,
        "similar": similar,
        "censored": censored,
        "target_exploration": asdict(target_exploration),
    }


TARGET_BODY_TEMPLATE = """{% set h = '#' if standalone else '##' %}
{% if standalone %}
---
title: {{ title | tojson }}
---

{% endif %}
{% if concise %}
{{ target.headline }}

```smiles
{{ target.searched_target }}
```
{% else %}
**Input target SMILES:** `{{ target.input_target }}`  
**Searched target SMILES:** `{{ target.searched_target }}`  
**Result:** {{ target.headline }}  
**Backend and effort:** {{ target.backend }}, {{ target.width }}×{{ target.pass_limit }}  
**Stock:** {{ target.stock }}  
**Template library:** {{ target.templates }}  
**Source:** `{{ target.source }}`  
**Preprocessing:** {{ target.preprocessing }}  
**Replay:** {{ target.replay_status }}

```smiles
{{ target.searched_target }}
```
{% if target.routes %}
{% if target.selection %}

{{ h }}# Route selection

Routes are selected by shortest longest sequence, then total reactions; distinct disconnection plans share the report slots.

{{ target.selection.work }}. {{ target.selection.coverage }}
{% endif %}

{{ h }}# Diversity of the reported sample

{{ target.diversity.sampled_routes }} sampled routes; {{ target.diversity.sampled_plans }} intermediate plans; {{ target.diversity.sampled_stock_sets }} stock sets; {{ target.diversity.sampled_first_disconnections }} first disconnections.
{% if target.unique_route_count is not none %}

The full search graph contains {{ '{:,}'.format(target.unique_route_count) }} depth-bounded precursor-choice trees{% if target.unique_route_count_capped %} or more{% endif %}. This count combines independent branch choices and is not a count of distinct chemical plans.
{% endif %}
{% endif %}
{% endif %}
{% if not target.routes %}

{{ target.unsolved_message }}
{% endif %}
{% for route in target.routes %}

{{ h }} Route {{ route.index }}{{ route.heading_suffix }}
{% if not concise and route.score %}

**Longest sequence:** {{ route.score.depth }} reaction(s)  
**Total reactions:** {{ route.score.reactions }}  
**Relative utility:** {{ route.score.utility }} (step {{ route.score.base_step_factor }} × stock {{ route.score.stock_factor_product }} × reaction quality {{ route.score.reaction_factor_product }})  
**Diversity:** {{ route.score.diversity }}
{% endif %}

{{ h }}# Starting materials

```
{% for line in route.materials %}
{{ line }}
{% endfor %}
```
{% for step in route.steps %}

{{ h }}# Step {{ step.index }}: {{ step.title }}

```smiles
{{ step.reaction_smiles }}
```
{% if step.forward_templates %}
{% for fwd in step.forward_templates %}
**Forward template:** `{{ fwd.code }}` — {{ fwd.classification }} (yield {{ fwd.typical_yield }}{% if fwd.requires %}; requires {{ fwd.requires }}{% endif %}){% if not concise %} · `{{ fwd.smarts }}`{% endif %}  
{% endfor %}
{% else %}
**Template:** {{ step.taken_display }} _(retro only — no paired forward template)_{% if not concise and step.retro_smarts %} · `{{ step.retro_smarts }}`{% endif %}  
{% endif %}
{% if not concise %}
**Template ID:** {{ step.taken_rule_id }}{% if step.retro_smarts %} · **Retro SMARTS:** `{{ step.retro_smarts }}`{% endif %}  
{% endif %}
{% if step.silent_forward %}
**Note:** paired forward probe produced 0 outcomes on these precursors.  
{% endif %}
{% if step.chosen_vetoes %}
**Veto warning:** {% for v in step.chosen_vetoes %}`{{ v.code }}`{% if v.rationale %} ({{ v.rationale }}){% endif %}{% if not loop.last %}; {% endif %}{% endfor %}  
{% endif %}
{% if step.mixture.rows %}

**Expect in the pot:**

| compound | exact mass | formula | from |
|---|---|---|---|
{% for peak in step.mixture.rows %}
| {{ peak.structure }} | {{ peak.mass }} | {{ peak.formula }} | {{ peak.origin }} |
{% endfor %}
{% if step.mixture.has_atoms_lost %}

`atoms lost` is the step's atom balance and not a compound to look for: those atoms left the pot as *something*, and only a template that declares its by-product says what. A Negishi's balance reads `Br2`, where the bromides in fact leave with the zinc.
{% endif %}
{% if step.mixture.isobaric_count %}

{{ step.mixture.isobaric_count }} of these share the product's formula, so no mass separates them from it: a single product peak is not evidence of a clean step.
{% endif %}
{% if step.mixture.nominal_count %}

{{ step.mixture.nominal_count }} more sit at the product's nominal mass with a different formula, so they separate on high resolution and not on unit resolution. Reported, not charged: no part of a route's price reads these counts yet.
{% endif %}
{% endif %}
{% endfor %}
{% if route.alternatives_block %}

{{ route.alternatives_block }}
{% endif %}
{% endfor %}
{% if target.similar %}

{{ h }} Rejected as too similar

These were good enough to report and too much like a route already reported. Widen the diversity floor to see them.

| resembled | first differed at | reactions | utility |
|---|---|---|---|
{% for dropped in target.similar %}
| route {{ dropped.resembled }} | decision {{ dropped.first_distinct_decision }} | {{ dropped.reactions }} | {{ dropped.utility }} |
{% endfor %}
{% endif %}
{% if target.censored %}

{{ h }} Refused at validation

Costed and ranked, then refused when the plan was replayed against real molecules. Each was replaced by the next route, so nothing reported above was crowded out.

| refused because | reactions | utility |
|---|---|---|
{% for lost in target.censored %}
| {{ lost.reason }} | {{ lost.reactions }} | {{ lost.utility }} |
{% endfor %}
{% endif %}
"""


RUN_REPORT_TEMPLATE = """---
title: {{ title | tojson }}
---
{% for section in sections %}

# Target {{ section.target_index }}

{{ section.body }}
{% endfor %}
"""


def render_target_markdown(
    archive: Mapping[str, Any],
    names: Mapping[int, str] | None = None,
    *,
    concise: bool = True,
    standalone: bool = True,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
    alternatives: AlternativesFormatter = standard_alternatives,
) -> str:
    """Render one target archive as pure, readable Markdown via Jinja2."""
    target = build_target_context(
        archive,
        names=names,
        concise=concise,
        standalone=standalone,
        include_dead_ends=include_dead_ends,
        include_unexplored=include_unexplored,
        alternatives=alternatives,
    )
    title = f"Target {archive['target_index']} — routes"
    context = json.loads(
        json.dumps(
            {
                "title": title,
                "standalone": standalone,
                "concise": concise,
                "target": target,
            }
        )
    )
    template = jinja_environment().from_string(TARGET_BODY_TEMPLATE)
    return template.render(context).strip() + "\n"


def render_run_markdown(
    archives: Sequence[Mapping[str, Any]],
    names: Mapping[int, str] | None = None,
    *,
    title: str = "Route review",
    concise: bool = True,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
    alternatives: AlternativesFormatter = standard_alternatives,
) -> str:
    """Render every target of a run into one unified Markdown document via Jinja2."""
    sections = [
        {
            "target_index": archive["target_index"],
            "body": render_target_markdown(
                archive,
                names=names,
                concise=concise,
                standalone=False,
                include_dead_ends=include_dead_ends,
                include_unexplored=include_unexplored,
                alternatives=alternatives,
            ).strip(),
        }
        for archive in archives
    ]
    context = json.loads(json.dumps({"title": title, "sections": sections}))
    template = jinja_environment().from_string(RUN_REPORT_TEMPLATE)
    return template.render(context).strip() + "\n"


#: Column names a template source may use for a human-readable reaction class, best first.
NAME_COLUMNS = ("classification", "ri_name", "mapped_ri_name")

#: Placeholder label meaning "no class" in AiZynthFinder / USPTO tables.
UNRECOGNIZED = "0.0 Unrecognized"


def archive_route(route: Route[str], smarts: Sequence[str]) -> dict[str, Any]:
    """Serialize a SMILES-labelled :class:`Route` to a JSON-friendly archive tree."""
    return {
        "smiles": route.product,
        "template_id": route.rule,
        "template_smarts": smarts[route.rule] if route.rule is not None else None,
        "precursors": [archive_route(child, smarts) for child in route.precursors],
    }


def route_from_archive(node: Mapping[str, Any]) -> Route[str]:
    """Reconstruct a :class:`Route` from an archived route dictionary."""
    return Route(
        node["smiles"],
        node["template_id"],
        tuple(route_from_archive(child) for child in node["precursors"]),
    )


def walk_route(route: Route[str]) -> Iterator[Route[str]]:
    yield route
    for child in route.precursors:
        yield from walk_route(child)


def route_leaves(route: Route[str]) -> frozenset[str]:
    return frozenset(node.product for node in walk_route(route) if node.rule is None)


def plan_key(route: Route[str]) -> tuple[str, ...]:
    """Purchased-reagent-blind intermediate multiset for a sampled route."""
    return tuple(
        sorted(node.product for node in walk_route(route) if node.rule is not None)
    )


def diversity_summary(routes: Sequence[Route[str]]) -> dict[str, Any]:
    """Describe only the supplied route sample; do not extrapolate to the search graph."""
    if not routes:
        return {
            "sampled_routes": 0,
            "sampled_plans": 0,
            "sampled_stock_sets": 0,
            "sampled_first_disconnections": 0,
            "plan_groups": [],
            "stock_set_groups": [],
            "first_disconnection_groups": [],
            "common_steps": [],
            "varying_steps": [],
        }
    step_sets = [
        frozenset(
            (node.product, frozenset(child.product for child in node.precursors))
            for node in walk_route(route)
            if node.rule is not None
        )
        for route in routes
    ]
    common = set.intersection(*(set(steps) for steps in step_sets))
    all_steps = set.union(*(set(steps) for steps in step_sets))

    def describe(step: tuple[str, frozenset[str]]) -> dict[str, Any]:
        return {
            "product": step[0],
            "precursors": sorted(step[1]),
            "routes": sum(step in steps for steps in step_sets),
            "template_ids": sorted(
                {
                    node.rule
                    for route in routes
                    for node in walk_route(route)
                    if node.rule is not None
                    and (
                        node.product,
                        frozenset(child.product for child in node.precursors),
                    )
                    == step
                }
            ),
        }

    def groups(keys: Sequence[Any]) -> list[dict[str, Any]]:
        indexed: dict[Any, list[int]] = {}
        for index, key in enumerate(keys, 1):
            indexed.setdefault(key, []).append(index)
        return [
            {
                "routes": indices,
                "key": sorted(key) if isinstance(key, frozenset) else key,
            }
            for key, indices in indexed.items()
        ]

    plan_groups = groups([plan_key(route) for route in routes])
    stock_groups = groups([route_leaves(route) for route in routes])
    first_groups = groups(
        [frozenset(child.product for child in route.precursors) for route in routes]
    )

    return {
        "sampled_routes": len(routes),
        "sampled_plans": len(plan_groups),
        "sampled_stock_sets": len(stock_groups),
        "sampled_first_disconnections": len(first_groups),
        "plan_groups": plan_groups,
        "stock_set_groups": stock_groups,
        "first_disconnection_groups": first_groups,
        "common_steps": [describe(step) for step in sorted(common)],
        "varying_steps": [describe(step) for step in sorted(all_steps - common)],
    }


def rule_display_name(row: Mapping[str, Any]) -> str | None:
    """A readable reaction class for one template row mapping, or ``None``."""
    columns = row.get("columns", {})
    for column in NAME_COLUMNS:
        value = columns.get(column)
        if value and value != UNRECOGNIZED:
            return value
    return None


def template_tables(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[int, str]]:
    """Template rows as the two lookups the renderer wants: SMARTS by id, names by id."""
    smarts = {str(row["rule_id"]): row["retro_template"] for row in rows}
    names = {
        int(row["rule_id"]): name
        for row in rows
        if (name := rule_display_name(row)) is not None
    }
    return smarts, names


def sampled_route_depths(routes: Sequence[Route[str]]) -> list[int]:
    return sorted({reaction_depth(route) for route in routes})


def build_run_archives(
    results: Sequence[Any],
    *,
    template_smarts: Mapping[str, str],
    template_names: Mapping[str, str],
    template_code_names: Mapping[str, str],
    templates_label: str,
    stock_label: str,
    stock_slices: Sequence[StockSlice[Any]],
    key_of: Callable[[str], Any],
) -> tuple[dict[str, Any], ...]:
    """Assemble concise target archives consumed by :func:`render_run_markdown`."""
    per_result_leaves = [
        {
            leaf: key_of(leaf)
            for node in result.route_records
            for leaf in route_leaves(route_from_archive(node))
        }
        for result in results
    ]
    catalogues = catalogues_for_leaves(
        stock_slices,
        {key for leaves in per_result_leaves for key in leaves.values()},
    )
    return tuple(
        {
            "schema_version": 2,
            "target_index": index,
            "input_target": result.target,
            "searched_target": result.target,
            "solved": result.solved,
            "target_status": result.target_status,
            "target_exploration": result.target_exploration,
            "backend": result.backend,
            "width": result.width,
            "pass_limit": result.pass_limit,
            "stock": stock_label,
            "templates": templates_label,
            "source": "vertsy",
            "preprocessing": "none",
            "replay_status": (
                f"error: {result.error}"
                if result.error
                else f"{len(result.route_records)} route(s)"
            ),
            "routes": list(result.route_records),
            "unique_route_count": result.unique_route_count,
            "unique_route_count_capped": result.unique_route_count_capped,
            "template_smarts": dict(template_smarts),
            "template_names": dict(template_names),
            "template_code_names": dict(template_code_names),
            "stock_sources": notes_for(catalogues, leaves),
            "alternatives": result.alternatives,
        }
        for index, (result, leaves) in enumerate(
            zip(results, per_result_leaves), start=1
        )
    )
