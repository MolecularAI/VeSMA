"""Generate a unified Markdown route report from a finished benchmark run directory.

Produces ``report.md`` via Jinja2 with fenced ``smiles`` blocks and no Quarto subprocess calls.
PDF compilation is handled separately by the Makefile via Quarto + ``src/vertsy/quarto/smiles.lua``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from vesma.keyer import rdkit_smiles_keyer

from .bench_host_aostar import catalogues_of, open_smiles, read_template_rows
from .catalogue import NOTHING, notes_for
from .route_report_data import (
    benchmark_target_archive,
    render_report_markdown,
    route_from_archive,
    route_leaves,
    rule_display_name,
    template_tables,
)

pytestmark = [pytest.mark.perf, pytest.mark.external_data, pytest.mark.very_slow]


def preferred_catalogue_path(path: Path) -> Path:
    """Use the annotated Enamine sibling when present beside the stripped catalogue.

    Both files carry the exact same SMILES and share one prepared-stock cache; the annotated
    sibling adds the Enamine catalogue IDs so starting materials list orderable IDs.
    """
    if path.name == "chemdots_enamine_bbs.smi.bz2":
        annotated = path.with_name("chemdots_enamine_bbs_annotated.smi.bz2")
        if annotated.exists():
            return annotated
    return path


def report_catalogues(manifest: Mapping[str, Any]):
    """The run's own stock files, reloaded for provenance, or nothing if they are gone."""
    paths = [
        preferred_catalogue_path(Path(entry["path"]))
        for entry in manifest["inputs"]["stock"]
    ]
    if not all(path.exists() for path in paths):
        print(
            "stock files are not where the run left them; skipping provenance",
            flush=True,
        )
        return NOTHING
    return catalogues_of(paths, rdkit_smiles_keyer.from_smiles, n_jobs=1)


def template_code_names(manifest: Mapping[str, Any]) -> dict[str, str]:
    """Read ``template_code -> readable name`` from the run's template tables for alternatives."""
    found: dict[str, str] = {}
    for entry in manifest["inputs"].get("templates", ()):
        path = Path(entry["path"])
        if not path.exists():
            continue
        for row in read_template_rows(path):
            code = (row.get("template_code") or "").strip()
            name = rule_display_name({"columns": row})
            if code and name and code not in found:
                found[code] = name
    return found


def write_report(
    archives: Sequence[Mapping[str, Any]],
    destination: Path,
    *,
    concise: bool = True,
) -> Path:
    """Write one unified Markdown document for the whole run."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        render_report_markdown(archives, concise=concise),
        encoding="utf-8",
    )
    return destination


def run_archives(root: Path) -> tuple[Path, tuple[dict[str, Any], ...]]:
    """Turn a run directory into per-target archives, without re-searching or re-replaying."""
    manifest = json.loads((root / "manifest.json").read_text())
    templates = json.loads((root / "templates.json").read_text())
    records = [
        json.loads(line) for line in (root / "targets.jsonl").read_text().splitlines()
    ]
    alternatives_file = root / "alternatives.jsonl"
    alternatives = (
        {
            entry["input_smiles"]: entry
            for entry in (
                json.loads(line)
                for line in alternatives_file.read_text().splitlines()
                if line.strip()
            )
        }
        if alternatives_file.exists()
        else {}
    )
    smarts, names = template_tables(templates)
    code_names = template_code_names(manifest)
    catalogues = report_catalogues(manifest)
    supplied = list(open_smiles(Path(manifest["inputs"]["targets"]["path"])))
    archive_dir = root / "route-archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    archives = []

    for index, record in enumerate(records, start=1):
        metadata = {
            "target_index": index,
            "input_target": (
                supplied[index - 1] if index <= len(supplied) else record["target"]
            ),
            "stock": ", ".join(entry["path"] for entry in manifest["inputs"]["stock"]),
            "templates": manifest["template_library"],
            "source": str(root / "targets.jsonl"),
            "preprocessing": manifest["target_preprocessing"],
            "template_smarts": smarts,
            "template_names": {str(rule): name for rule, name in names.items()},
            "template_code_names": code_names,
        }
        leaves = {
            smiles: rdkit_smiles_keyer.from_smiles(smiles)
            for node in record["route_records"]
            for smiles in route_leaves(route_from_archive(node))
        }
        archive = benchmark_target_archive(
            record,
            metadata | {"stock_sources": notes_for(catalogues, leaves)},
            alternatives.get(metadata["input_target"]),
        )
        (archive_dir / f"target-{index:02d}.json").write_text(
            json.dumps(archive, indent=2) + "\n"
        )
        archives.append(archive)

    return archive_dir, tuple(archives)


def test_saved_host_route_reports() -> None:
    """Render a finished run directory into one unified Markdown report (``report.md``)."""
    configured = os.environ.get("HOST_ROUTE_RUN_DIR")

    if not configured:
        pytest.skip("set HOST_ROUTE_RUN_DIR to a finished host benchmark run")

    root = Path(configured).resolve()
    _, archives = run_archives(root)
    selected = os.environ.get("HOST_ROUTE_TARGETS")

    if selected:
        wanted = frozenset(map(int, selected.split(",")))
        archives = tuple(a for a in archives if a["target_index"] in wanted)

    assert archives, "the run directory holds no target records"

    report = write_report(archives, root / "report.md")
    print(f"report ready: {report}", flush=True)
