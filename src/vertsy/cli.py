"""Command-line interface for Vertsy retrosynthesis search.

Thin outer I/O boundary: parses CLI switches and paths, maps ``--backend`` to a typed
backend builder, reads target SMILES from ``stdin`` (first whitespace-delimited column per
non-empty line), streams ``SMILES\\tSolved`` / ``SMILES\\tUnsolved`` lines to ``stdout``
(throttled flush), and optionally writes ``--to-markdown`` and/or ``--to-json``
(AiZynthFinder ``orient="table"`` format). When neither output file is requested, search
stops as soon as the first solved route is found (no anytime repair schedule).
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from importlib.resources import files as resource_files
from pathlib import Path
from time import monotonic
from typing import Any, TextIO

from .interop import aizynth_row, aizynth_table_dict, write_aizynth_json
from .retrosynthesis import (
    Backend,
    BackendBuilder,
    TargetResult,
    cpu_backend,
    cuda_backend,
    detect_backend_builder,
    metal_backend,
    rdkit_backend,
    run_target,
)
from .route_reports import (
    AlternativesFormatter,
    build_run_archives,
    no_alternatives,
    render_run_markdown,
    route_from_archive,
    route_leaves,
    standard_alternatives,
    summary_alternatives,
)
from .rules import (
    RetroRules,
    load_forward_rules,
    load_retro_rules,
    load_veto_and_tag_files,
    resolve_veto_rules,
)
from .stock import catalogues_for_leaves, notes_for, smiles_rows

__all__ = [
    "ALTERNATIVES_CHOICES",
    "BACKEND_CHOICES",
    "build_aizynth_table",
    "build_parser",
    "main",
    "parse_effort",
    "parse_path_list",
    "resolve_alternatives_formatter",
    "resolve_backend_builder",
    "smiles_lua_filter",
]

ALTERNATIVES_CHOICES = ("none", "summary", "standard")
BACKEND_CHOICES = ("auto", "metal", "cuda", "cpu", "rdkit")
STDOUT_FLUSH_INTERVAL_SECONDS = 1.0


def smiles_lua_filter() -> Path:
    """Return the path to the packaged Quarto Lua filter for ``smiles`` fenced blocks."""
    return Path(str(resource_files("vertsy") / "quarto" / "smiles.lua"))


def parse_effort(text: str) -> tuple[int, int]:
    """Parse ``WIDTHxPASSES`` into positive ``(width, passes)`` integers."""
    parts = text.strip().lower().split("x")
    if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
        raise ValueError(
            f"--effort must have the form WIDTHxPASSES (e.g. '16x8'), got {text!r}."
        )
    width, passes = int(parts[0].strip()), int(parts[1].strip())
    if width <= 0 or passes <= 0:
        raise ValueError(f"--effort width and passes must be positive, got {text!r}.")
    return width, passes


def parse_path_list(
    values: Sequence[str] | None,
    *,
    flag: str,
    required: bool = False,
) -> tuple[Path, ...]:
    """Split repeated ``os.pathsep``-delimited CLI path arguments, preserving order."""
    paths: list[Path] = []
    for raw in values or ():
        for entry in raw.split(os.pathsep):
            cleaned = entry.strip()
            if not cleaned:
                continue
            path = Path(cleaned).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"{flag}: file not found: {path}")
            paths.append(path)
    if required and not paths:
        raise ValueError(f"{flag}: at least one existing file is required.")
    return tuple(dict.fromkeys(paths))


def resolve_alternatives_formatter(name: str) -> AlternativesFormatter:
    """Map the outer ``--alternatives`` CLI string to a typed Markdown formatter."""
    formatters: dict[str, AlternativesFormatter] = {
        "none": no_alternatives,
        "summary": summary_alternatives,
        "standard": standard_alternatives,
    }
    if name not in formatters:
        raise ValueError(
            f"--alternatives must be one of {ALTERNATIVES_CHOICES}, got {name!r}."
        )
    return formatters[name]


def resolve_backend_builder(name: str) -> BackendBuilder:
    """Map the outer ``--backend`` CLI string to a typed backend builder."""
    if name == "auto":
        return detect_backend_builder()
    builders: dict[str, BackendBuilder] = {
        "metal": metal_backend,
        "cuda": cuda_backend,
        "cpu": cpu_backend,
        "rdkit": rdkit_backend,
    }
    if name not in builders:
        raise ValueError(f"--backend must be one of {BACKEND_CHOICES}, got {name!r}.")
    return builders[name]


def build_aizynth_table(
    results: Sequence[TargetResult],
    *,
    retro: RetroRules,
    backend: Backend,
) -> dict[str, Any]:
    """Assemble lean AiZynthFinder ``orient='table'`` JSON data for finished targets."""
    codes = retro.codes
    names = retro.names_map()

    def reaction_metadata(rule_id: int) -> dict[str, Any]:
        meta: dict[str, Any] = {
            "template_code": (
                codes[rule_id]
                if 0 <= rule_id < len(codes) and codes[rule_id]
                else rule_id
            )
        }
        if (classification := names.get(rule_id)) is not None:
            meta["classification"] = classification
        return meta

    decoded_by_target = [
        tuple(route_from_archive(record) for record in result.route_records)
        for result in results
    ]

    key_cache: dict[str, Any] = {}

    def key_of(smiles: str) -> Any:
        if smiles not in key_cache:
            key_cache[smiles] = backend.key_of(smiles)
        return key_cache[smiles]

    def in_stock(smiles: str) -> bool:
        try:
            return key_of(smiles) in backend.stock
        except ValueError:
            return False

    all_leaf_smiles = sorted(
        {
            leaf
            for routes in decoded_by_target
            for route in routes
            for leaf in route_leaves(route)
        }
    )
    leaf_keys: dict[str, Any] = {}
    for smiles in all_leaf_smiles:
        try:
            leaf_keys[smiles] = key_of(smiles)
        except ValueError:
            continue
    catalogues = catalogues_for_leaves(backend.stock_slices, leaf_keys.values())

    rows: list[dict[str, Any]] = []
    for index, (result, routes) in enumerate(zip(results, decoded_by_target)):
        target_leaves = {
            leaf: leaf_keys[leaf]
            for route in routes
            for leaf in route_leaves(route)
            if leaf in leaf_keys
        }
        rows.append(
            aizynth_row(
                index,
                target=result.target,
                search_time=result.seconds,
                is_solved=result.solved,
                routes=routes,
                reaction_metadata=reaction_metadata,
                in_stock=in_stock,
                stock_info=notes_for(catalogues, target_leaves),
            )
        )
    return aizynth_table_dict(rows)


def build_parser() -> argparse.ArgumentParser:
    sep = repr(os.pathsep)
    parser = argparse.ArgumentParser(
        prog="vertsy",
        description=(
            "Run VeSMA-Retrosynthesis (AO*) over target SMILES read from stdin "
            "(one target per line, first whitespace-delimited column) and write "
            "Markdown and/or AiZynthFinder-compatible JSON reports."
        ),
    )
    parser.add_argument(
        "--retro",
        action="append",
        required=True,
        metavar="PATH",
        help=(
            "Retro rule CSV/TSV file (optionally .gz/.bz2) with a 'retro_template' "
            f"column. Repeatable or {sep}-separated; order sets first-wins precedence."
        ),
    )
    parser.add_argument(
        "--stock",
        action="append",
        required=True,
        metavar="PATH",
        help=(
            "Building-block SMILES file (.smi, optionally .gz/.bz2). "
            f"Repeatable or {sep}-separated."
        ),
    )
    parser.add_argument(
        "--forward",
        action="append",
        metavar="PATH",
        help=(
            "Forward rule CSV/TSV file(s) for selectivity pricing and pot mixtures. "
            f"Repeatable or {sep}-separated."
        ),
    )
    parser.add_argument(
        "--vetoes",
        action="append",
        metavar="PATH",
        help=(
            "Structural veto CSV/TSV file(s) (and optional condition-tag CSV/TSV file(s)). "
            f"Repeatable or {sep}-separated."
        ),
    )
    parser.add_argument(
        "--effort",
        default="16x8",
        metavar="WIDTHxPASSES",
        help="Search effort as width x passes (e.g. '16x8'; default: 16x8).",
    )
    parser.add_argument(
        "--routes",
        type=int,
        default=3,
        metavar="N",
        help="Maximum number of routes per target to include in reports (default: 3).",
    )
    parser.add_argument(
        "--alternatives",
        choices=ALTERNATIVES_CHOICES,
        default="standard",
        help=(
            "Detail level for per-step alternatives in --to-markdown reports: "
            "'none' (omit alternatives), 'summary' (one-line disconnection counts per step), "
            "or 'standard' (full per-step breakdown; default: standard)."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default="auto",
        help="Execution backend (default: auto).",
    )
    parser.add_argument(
        "--to-markdown",
        metavar="PATH",
        help="Write a Markdown route report (with fenced smiles blocks) to PATH.",
    )
    parser.add_argument(
        "--to-json",
        metavar="PATH",
        help=(
            "Write AiZynthFinder-compatible orient='table' JSON routes to PATH "
            "(auto-compressed for .gz or .bz2)."
        ),
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    def log(message: str) -> None:
        print(message, file=err_stream, flush=True)

    args = build_parser().parse_args(argv)
    if args.routes <= 0:
        raise ValueError(f"--routes must be positive, got {args.routes!r}.")

    width, passes = parse_effort(args.effort)
    want_reports = bool(args.to_markdown or args.to_json)
    alternatives_formatter = resolve_alternatives_formatter(args.alternatives)

    retro_paths = parse_path_list(args.retro, flag="--retro", required=True)
    stock_paths = parse_path_list(args.stock, flag="--stock", required=True)
    forward_paths = parse_path_list(args.forward, flag="--forward")
    veto_paths = parse_path_list(args.vetoes, flag="--vetoes")

    targets = tuple(smiles for smiles, _ in smiles_rows(in_stream))
    if not targets:
        raise ValueError(
            "no target SMILES supplied on stdin (expected one SMILES per line)."
        )

    log("[vertsy] loading templates...")
    retro = load_retro_rules(retro_paths)
    raw_vetoes, extra_tags = (
        load_veto_and_tag_files(veto_paths) if veto_paths else ((), {})
    )
    forward = (
        load_forward_rules(forward_paths, retro, extra_tags=extra_tags)
        if forward_paths
        else None
    )
    tags = forward.tags if forward is not None else extra_tags
    vetoes = resolve_veto_rules(raw_vetoes, retro, tags=tags) if raw_vetoes else None

    builder = resolve_backend_builder(args.backend)
    backend = builder(
        retro,
        stock_paths,
        forward=forward,
        vetoes=vetoes,
        log=log,
    )
    try:
        log(
            f"[vertsy] backend={backend.name} effort={width}x{passes} "
            f"retro={len(retro.smarts)} stock={len(backend.stock)} "
            f"targets={len(targets)} — solving..."
        )
        results: list[TargetResult] = []
        last_flush = float("-inf")
        for index, smiles in enumerate(targets, start=1):
            result = run_target(
                backend,
                smiles,
                retro=retro,
                forward=forward,
                vetoes=vetoes,
                width=width,
                passes=passes,
                route_cap=args.routes if want_reports else 0,
                stop_when_solved=not want_reports,
                include_alternatives=bool(args.to_markdown),
                name_alternatives=(args.alternatives == "standard"),
            )
            verdict = "Solved" if result.solved else "Unsolved"
            out_stream.write(f"{smiles}\t{verdict}\n")
            now = monotonic()
            if now - last_flush >= STDOUT_FLUSH_INTERVAL_SECONDS:
                out_stream.flush()
                last_flush = now

            if result.solved:
                status = (
                    f"solved ({len(result.route_records)} route(s))"
                    if want_reports
                    else "solved"
                )
            elif result.error:
                status = f"error ({result.error})"
            else:
                status = result.target_status
            log(
                f"[vertsy] target {index}/{len(targets)}: {status} in {result.seconds:.2f}s"
            )
            results.append(result)
        out_stream.flush()

        if args.to_markdown:
            archives = build_run_archives(
                results,
                template_smarts=retro.smarts_map(),
                template_names={str(r): name for r, name in retro.names_map().items()},
                template_code_names=retro.code_names(),
                templates_label=", ".join(str(path) for path in retro.paths),
                stock_label=", ".join(str(path) for path in stock_paths),
                stock_slices=backend.stock_slices,
                key_of=backend.key_of,
            )
            markdown = render_run_markdown(
                archives,
                title="Vertsy retrosynthesis report",
                alternatives=alternatives_formatter,
            )
            md_path = Path(args.to_markdown).expanduser()
            md_path.parent.mkdir(parents=True, exist_ok=True)
            md_path.write_text(markdown, encoding="utf-8")
            log(f"[vertsy] markdown report written to {md_path}")

        if args.to_json:
            table = build_aizynth_table(results, retro=retro, backend=backend)
            json_path = Path(args.to_json).expanduser()
            write_aizynth_json(json_path, table)
            log(f"[vertsy] JSON routes written to {json_path}")
    finally:
        backend.close()

    return 0
