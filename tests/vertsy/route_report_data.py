"""Experiment JSON records and archive assembly for unified Markdown route reports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from vertsy.route_reports import (
    NAME_COLUMNS,
    UNRECOGNIZED,
    archive_route,
    diversity_summary,
    plan_key,
    render_run_markdown,
    render_target_markdown,
    route_from_archive,
    route_leaves,
    rule_display_name,
    template_tables,
)
from vertsy.routes import reaction_depth

__all__ = [
    "NAME_COLUMNS",
    "UNRECOGNIZED",
    "archive_route",
    "benchmark_target_archive",
    "diversity_summary",
    "plan_key",
    "render_report_markdown",
    "render_target_markdown",
    "route_from_archive",
    "route_leaves",
    "rule_display_name",
    "template_tables",
]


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
