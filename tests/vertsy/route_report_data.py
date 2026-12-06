"""Experiment JSON records and archive assembly for unified Markdown route reports."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from vertsy.route_reports import render_run_markdown, render_target_markdown
from vertsy.routes import Route, reaction_depth

__all__ = [
    "archive_route",
    "benchmark_target_archive",
    "diversity_summary",
    "render_report_markdown",
    "render_target_markdown",
    "route_from_archive",
    "route_leaves",
    "rule_display_name",
    "template_tables",
]


def archive_route(route: Route[str], smarts: Sequence[str]) -> dict[str, Any]:
    return {
        "smiles": route.product,
        "template_id": route.rule,
        "template_smarts": smarts[route.rule] if route.rule is not None else None,
        "precursors": [archive_route(child, smarts) for child in route.precursors],
    }


def route_from_archive(node: Mapping[str, Any]) -> Route[str]:
    return Route(
        node["smiles"],
        node["template_id"],
        tuple(route_from_archive(child) for child in node["precursors"]),
    )


def benchmark_target_archive(
    record: Mapping[str, Any],
    metadata: Mapping[str, Any],
    alternatives: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Adapt a completed host benchmark record without rerunning search or replay."""
    routes = tuple(route_from_archive(node) for node in record["route_records"])
    selection = record.get("route_selection")
    if not record["solved"]:
        replay_status = "not applicable: no solved routes"
    elif record["backend"] == "metal":
        replay_status = (
            f"{len(routes)}/{record['routes']} selected routes replayed through Vesma CPU; "
            f"{record['replay_failures']} failed. "
            "Replay confirms graph consistency; chemical feasibility is unreviewed."
        )
    else:
        replay_status = (
            f"{len(routes)} native readable routes; chemical feasibility is unreviewed"
        )
    default_status = "solved" if record["solved"] else "unexplored"
    return dict(metadata) | {
        "schema_version": 2,
        "searched_target": record["target"],
        "solved": record["solved"],
        "target_status": record.get("target_status", default_status),
        "target_exploration": record.get("target_exploration"),
        "backend": record["backend"],
        "width": record["width"],
        "pass_limit": record["pass_limit"],
        "seconds": record["seconds"],
        "replay_status": replay_status,
        "routes": record["route_records"],
        "unique_route_count": record.get("unique_route_count"),
        "unique_route_count_capped": record.get("unique_route_count_capped", False),
        "route_count_cap": (
            "10^100" if record.get("first_disconnection_counts") else None
        ),
        "first_disconnection_counts": record.get("first_disconnection_counts", []),
        "depth_route_profile": record.get("depth_route_profile"),
        "route_selection": (
            selection | {"seconds": record.get("route_selection_seconds")}
            if selection is not None
            else None
        ),
        "sampled_route_depths": sorted({reaction_depth(route) for route in routes}),
        "diversity": diversity_summary(routes),
        "stock_sources": metadata.get("stock_sources", {}),
        "alternatives": alternatives,
    }


def walk(route: Route[str]) -> Iterator[Route[str]]:
    yield route
    for child in route.precursors:
        yield from walk(child)


def route_leaves(route: Route[str]) -> frozenset[str]:
    return frozenset(node.product for node in walk(route) if node.rule is None)


def plan_key(route: Route[str]) -> tuple[str, ...]:
    """Purchased-reagent-blind intermediate multiset for a sampled route."""
    return tuple(sorted(node.product for node in walk(route) if node.rule is not None))


def diversity_summary(routes: Sequence[Route[str]]) -> dict[str, Any]:
    """Describe only the supplied sample; do not extrapolate to the search graph."""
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
            for node in walk(route)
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
                    for node in walk(route)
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


#: Column names a source may use for a human-readable reaction class, best first.
NAME_COLUMNS = ("classification", "ri_name", "mapped_ri_name")

#: What AiZynthFinder ships in `classification` when it means "no label".
UNRECOGNIZED = "0.0 Unrecognized"


def rule_display_name(row: Mapping[str, Any]) -> str | None:
    """A readable reaction class for one `templates.json` row, or ``None``."""
    columns = row.get("columns", {})
    for column in NAME_COLUMNS:
        value = columns.get(column)
        if value and value != UNRECOGNIZED:
            return value
    return None


def template_tables(
    rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, str], dict[int, str]]:
    """``templates.json`` as the two lookups the renderer wants: SMARTS by id, names by id."""
    smarts = {str(row["rule_id"]): row["retro_template"] for row in rows}
    names = {
        int(row["rule_id"]): name
        for row in rows
        if (name := rule_display_name(row)) is not None
    }
    return smarts, names


def render_report_markdown(
    archives: Sequence[Mapping[str, Any]],
    names: Mapping[int, str] | None = None,
    *,
    title: str = "Route review",
    concise: bool = True,
    include_dead_ends: bool = False,
    include_unexplored: bool = False,
) -> str:
    """Every target of a run in one unified Markdown document via Jinja2."""
    return render_run_markdown(
        archives,
        names=names,
        title=title,
        concise=concise,
        include_dead_ends=include_dead_ends,
        include_unexplored=include_unexplored,
    )
