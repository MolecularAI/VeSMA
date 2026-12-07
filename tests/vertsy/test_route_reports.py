import ast
import inspect
import re
from pathlib import Path

import pytest
from jinja2.exceptions import SecurityError, UndefinedError

from vertsy.route_reports import render_route_steps
from vertsy.routes import Route, forward_steps
from vertsy.smiles_svg import render_smiles_batch, smiles_to_svg

from . import bench_route_reports
from .bench_route_reports import write_report
from .route_report_data import (
    archive_route,
    benchmark_target_archive,
    diversity_summary,
    render_report_markdown,
    render_target_markdown,
    route_from_archive,
    rule_display_name,
    template_tables,
)


def sample_route() -> Route[str]:
    return Route(
        "CCO",
        7,
        (Route("CC", 8, (Route("C", None),)), Route("O", None)),
    )


def sample_archive() -> dict:
    route = sample_route()
    return {
        "target_index": 2,
        "input_target": "CCO",
        "searched_target": "CCO",
        "solved": True,
        "target_status": "solved",
        "backend": "metal",
        "width": 32,
        "pass_limit": 8,
        "stock": "test stock",
        "templates": "test rules",
        "source": "run.jsonl",
        "preprocessing": "none",
        "replay_status": "verified",
        "unique_route_count": 2,
        "routes": [archive_route(route, ("",) * 7 + ("CO>>C.O", "C>>CC"))],
        "template_smarts": {"7": "CO>>C.O", "8": "C>>CC"},
        "diversity": diversity_summary((route,)),
    }


def test_structured_route_round_trip_and_forward_order() -> None:
    route = sample_route()
    record = archive_route(route, ("",) * 7 + ("CO>>C.O", "C>>CC"))
    assert route_from_archive(record) == route
    assert tuple(node.rule for node in forward_steps(route)) == (8, 7)


def test_report_uses_pure_markdown_with_smiles_blocks_and_no_python_or_typst() -> None:
    """Reports are readable plain Markdown; Quarto adds SVG drawings and Typst paging via Lua."""
    archive = sample_archive()
    archive["routes"].append(archive["routes"][0])
    md = render_target_markdown(archive, concise=False)
    assert "```smiles\nCCO\n```" in md
    assert "```smiles\nC>>CC\n```" in md
    assert "```smiles\nCC.O>>CCO\n```" in md
    assert "```{python}" not in md
    assert "```{=typst}" not in md
    assert "show_step" not in md


def test_report_preserves_route_selection_provenance() -> None:
    archive = sample_archive()
    archive["route_selection"] = {
        "candidates_considered": 10,
        "partial_states_explored": 40,
        "truncated": True,
    }
    archive["routes"][0]["selection"] = {
        "depth": 2,
        "reactions": 2,
        "utility": 0.81,
        "base_step_factor": 0.81,
        "stock_factor_product": 1.0,
        "reaction_factor_product": 1.0,
        "first_distinct_decision": None,
    }
    md = render_target_markdown(archive, concise=False)
    assert "Candidate discovery reached a resource limit" in md
    assert "**Longest sequence:** 2 reaction(s)" in md
    assert "**Relative utility:** 0.81" in md


@pytest.mark.parametrize("solved", [True, False])
def test_saved_benchmark_report_keeps_replay_and_template_provenance(solved) -> None:
    original = sample_archive()
    metadata = original | {
        "input_target": "C[OH2+]",
        "template_names": {"7": "Hartenfeller test reaction"},
        "templates": "Hartenfeller v2",
        "preprocessing": "free-base probe",
    }
    record = {
        "target": "CCO",
        "solved": solved,
        "backend": "metal",
        "width": 128,
        "pass_limit": 16,
        "seconds": 1.0,
        "routes": 2 if solved else 0,
        "replay_failures": 1 if solved else 0,
        "route_records": original["routes"] if solved else [],
    }
    archive = benchmark_target_archive(record, metadata)
    md = render_target_markdown(archive, concise=False)
    assert "**Input target SMILES:** `C[OH2+]`" in md
    assert "**Searched target SMILES:** `CCO`" in md
    assert "**Template library:** Hartenfeller v2" in md
    assert archive["diversity"]["sampled_routes"] == (1 if solved else 0)
    if solved:
        assert "1/2 selected routes replayed through Vesma CPU; 1 failed" in md
        assert "Step 2: Hartenfeller test reaction" in md
    else:
        assert "No solved route was found" in md


def test_unsolved_target_distinguishes_dead_end_from_unexplored() -> None:
    dead_archive = sample_archive() | {
        "solved": False,
        "target_status": "dead-end",
        "target_exploration": {"expansions": 14},
        "routes": [],
        "diversity": diversity_summary(()),
    }
    dead_md = render_target_markdown(dead_archive)
    assert "**Dead end**" in dead_md
    assert (
        "No route exists (fully explored across 14 expansion(s), verified dead end)."
        in dead_md
    )
    assert "# Route 1" not in dead_md

    open_archive = sample_archive() | {
        "solved": False,
        "target_status": "unexplored",
        "target_exploration": {
            "partly_explored": 1,
            "never_opened": 0,
            "expansions": 25,
            "open_leaves_within_depth": 4,
            "open_leaves_at_horizon": 2,
        },
        "routes": [],
        "diversity": diversity_summary(()),
    }
    open_md = render_target_markdown(open_archive)
    assert "**Unexplored**" in open_md
    assert "No route found yet across 25 expansion(s)" in open_md
    assert "more width may help" in open_md
    assert "more depth may help" in open_md


def test_step_template_uses_forward_order_and_plain_metadata() -> None:
    route = sample_route()
    result = render_route_steps(
        route,
        "{{ step_index }}:{{ precursor_smiles | join('+') }}>{{ product_smiles }} "
        "({{ metadata.name }})",
        lambda index, step: {"name": f"rule-{step.rule}"},
    )
    assert result.splitlines() == ["1:C>CC (rule-8)", "", "2:CC+O>CCO (rule-7)"]


def test_step_template_blocks_python_introspection_and_missing_fields() -> None:
    with pytest.raises((SecurityError, UndefinedError)):
        render_route_steps(sample_route(), "{{ product_smiles.__class__.__mro__ }}")
    with pytest.raises(UndefinedError):
        render_route_steps(sample_route(), "{{ metadata.missing }}")
    with pytest.raises(TypeError):
        render_route_steps(
            sample_route(), "{{ metadata.value }}", lambda i, s: {"value": object()}
        )


@pytest.mark.parametrize(
    "columns,expected,why",
    [
        (
            {"classification": "Heck terminal vinyl"},
            "Heck terminal vinyl",
            "hartenfeller",
        ),
        (
            {"rc_code": "3.11.30.1", "ri_name": "C-C Coupling"},
            "C-C Coupling",
            "curated",
        ),
        ({"classification": "0.0 Unrecognized"}, None, "the placeholder is not a name"),
        ({}, None, "used14k carries no columns"),
        ({"template_code": "7"}, None, "an id is not a name"),
    ],
)
def test_a_rule_is_named_from_whichever_column_its_source_uses(
    columns: dict[str, str], expected: str | None, why: str
) -> None:
    assert rule_display_name({"columns": columns}) == expected


def test_unnamed_rules_are_absent_rather_than_placeheld() -> None:
    rows = [
        {"rule_id": 1, "retro_template": "A>>B", "columns": {"ri_name": "Acylation"}},
        {"rule_id": 2, "retro_template": "C>>D", "columns": {}},
    ]

    smarts, names = template_tables(rows)

    assert smarts == {"1": "A>>B", "2": "C>>D"}
    assert names == {1: "Acylation"}


def test_one_document_holds_every_target_under_one_yaml_front_matter() -> None:
    first = sample_archive() | {"target_index": 1}
    second = sample_archive() | {"target_index": 2}

    report = render_report_markdown((first, second))

    assert report.count("---") == 2, "one YAML front-matter block"
    assert re.findall(r"^# Target \d+$", report, re.MULTILINE) == [
        "# Target 1",
        "# Target 2",
    ]
    assert "## Route 1" in report
    assert "\n# Route 1" not in report


def test_standalone_target_keeps_routes_at_level_one() -> None:
    md = render_target_markdown(sample_archive())

    assert md.startswith("---")
    assert "\n# Route 1" in md


def test_write_report_regenerates_single_markdown_file(tmp_path: Path) -> None:
    report = tmp_path / "report.md"
    report.write_text("stale")

    write_report((sample_archive(),), report)

    assert report.read_text() != "stale"
    assert not (tmp_path / "report-annotated.qmd").exists()
    assert not (tmp_path / "report-annotated.md").exists()


def test_bench_route_reports_does_not_invoke_quarto() -> None:
    """Quarto lives in the Makefile, not in Python (it is not in pyproject.toml)."""
    tree = ast.parse(inspect.getsource(bench_route_reports))
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert "subprocess" not in imported
    assert "shutil" not in imported
    assert not hasattr(bench_route_reports, "render_pdfs")


def alternatives_report() -> dict:
    """One target's unified alternatives report, in the shape `alternatives.jsonl` carries."""
    step1_chosen = {
        "rule": 8,
        "rule_label": "MC 8",
        "precursors": ["C"],
        "also_by": [],
        "log_cost": 0.1,
        "cost_delta": 0.0,
        "measurements": {"sites": 1, "competitors": None},
        "vetoes_fired": [],
        "standing": "chosen",
        "also_reported_in": [],
    }
    step2_chosen = {
        "rule": 7,
        "rule_label": "MC 62",
        "precursors": ["CC", "O"],
        "also_by": [],
        "log_cost": 0.105,
        "cost_delta": 0.0,
        "measurements": {"sites": 1, "competitors": None},
        "vetoes_fired": ["B 30"],
        "standing": "chosen",
        "also_reported_in": [],
    }
    return {
        "target": "CCO",
        "status": "solved",
        "routes": [
            {
                "rank": 1,
                "standing": "best",
                "score": {
                    "depth": 2,
                    "reactions": 2,
                    "utility": 0.72,
                    "base_step_factor": 0.72,
                    "stock_factor_product": 1.0,
                    "reaction_factor_product": 1.0,
                },
                "first_distinct_decision": None,
                "differing_decisions": None,
                "resembled": None,
                "steps": [
                    {
                        "index": 1,
                        "product": "CC",
                        "chosen": step1_chosen,
                        "alternatives": [],
                        "mixture": [],
                        "unexplored": {
                            "partly_explored": 0,
                            "never_opened": 0,
                            "expansions": 0,
                            "open_leaves_within_depth": 0,
                            "open_leaves_at_horizon": 0,
                        },
                        "dead_end_count": 0,
                    },
                    {
                        "index": 2,
                        "product": "CCO",
                        "chosen": step2_chosen,
                        "alternatives": [
                            step2_chosen
                            | {
                                "standing": "competing-sites",
                                "rule": 9,
                                "rule_label": "Hartenfeller 45a",
                                "precursors": ["CC=O"],
                                "cost_delta": 0.021,
                                "measurements": {"sites": 3, "competitors": None},
                                "vetoes_fired": [],
                            },
                            step2_chosen
                            | {
                                "standing": "dead-end",
                                "rule": 10,
                                "rule_label": "Dead rule",
                                "precursors": ["C#C"],
                                "cost_delta": 0.0,
                                "measurements": {"sites": None, "competitors": None},
                                "vetoes_fired": [],
                            },
                        ],
                        "mixture": [
                            {
                                "kind": "product",
                                "formula": "C2H6O",
                                "exact_mass": 46.0419,
                                "smiles": "CCO",
                                "source": "",
                                "coincidence": "resolved",
                            }
                        ],
                        "unexplored": {
                            "partly_explored": 2,
                            "never_opened": 1,
                            "expansions": 5,
                            "open_leaves_within_depth": 3,
                            "open_leaves_at_horizon": 0,
                        },
                        "dead_end_count": 1,
                    },
                ],
            }
        ],
        "rejected": [
            {
                "rank": 0,
                "standing": "censored",
                "score": {
                    "depth": 2,
                    "reactions": 2,
                    "utility": 0.5,
                    "base_step_factor": 0.5,
                    "stock_factor_product": 1.0,
                    "reaction_factor_product": 1.0,
                },
                "first_distinct_decision": None,
                "differing_decisions": None,
                "resembled": None,
                "steps": [],
                "reason": "rule 338: replay emitted 0 application(s)",
            }
        ],
        "truncated": False,
        "stopped_after_limit": False,
        "channels": ["sites", "competitors"],
        "diversity_cutoff": None,
        "rule_yields": {"7": 0.8},
        "rule_names": {"9": "Grignard addition to carbonyl"},
        "veto_rationales": {"B 30": "Grignard attacks epoxide"},
        "forward_templates": {
            "7": [
                {
                    "code": "FWD MC 62",
                    "classification": "Hydration of ethane",
                    "smarts": "CC.O>>CCO",
                    "requires": ["acidic"],
                    "typical_yield": 0.8,
                }
            ]
        },
    }


def test_unified_report_puts_forward_steps_and_mixtures_before_alternatives() -> None:
    archive = sample_archive() | {"alternatives": alternatives_report()}

    md = render_target_markdown(archive)

    # Forward template used on Step 2; retro fallback on Step 1 (unprobed).
    assert "## Step 1: Template 8" in md
    assert "no paired forward template" in md
    assert "## Step 2: Hydration of ethane" in md
    assert "**Forward template:** `FWD MC 62`" in md
    # Mixture lives under the synthesis step, before Alternatives considered.
    step2_pos = md.index("## Step 2: Hydration of ethane")
    mixture_pos = md.index("**Expect in the pot:**")
    alts_pos = md.index("## Alternatives considered")
    assert step2_pos < mixture_pos < alts_pos
    # Alternatives follow forward Step 1 / Step 2 numbering as a compact, un-truncated list.
    assert "### Step 2: Hydration of ethane" in md
    assert "1 alternative(s): 1 competing-sites." in md
    alt_line = next(
        line for line in md.splitlines() if line.startswith("- **competing-sites**")
    )
    # Readable reason & rule + name come first; full un-truncated SMILES come last; no 0/-- noise.
    assert "`Hartenfeller 45a` — Grignard addition to carbonyl" in alt_line
    assert alt_line.index("competing-sites") < alt_line.index("Hartenfeller 45a")
    assert alt_line.index("3 sites") < alt_line.index("`CC=O`")
    assert "…" not in alt_line
    assert "--" not in alt_line
    assert "Dead rule" not in md
    assert (
        "No routes exist in 1 fully explored alternative(s) (verified dead ends)." in md
    )
    assert (
        "No routes found yet in 2 partly explored alternative(s) across 5 expansion(s)"
        in md
    )
    assert "more width may help" in md
    assert "Grignard attacks epoxide" in md
    taken_line = next(
        line
        for line in md.splitlines()
        if line.startswith("**Taken:**") and "MC 62" in line
    )
    assert "`MC 62` — Hydration of ethane" in taken_line
    assert "veto B 30" in taken_line
    assert "1 site" in taken_line
    assert "competitor" not in taken_line, "unmeasured competitors never prints as zero"
    assert "rule 338: replay emitted 0 application(s)" in md


def test_preferred_catalogue_path_uses_annotated_enamine_when_present(
    tmp_path: Path,
) -> None:
    bare = tmp_path / "chemdots_enamine_bbs.smi.bz2"
    bare.write_bytes(b"")
    assert bench_route_reports.preferred_catalogue_path(bare) == bare

    annotated = tmp_path / "chemdots_enamine_bbs_annotated.smi.bz2"
    annotated.write_bytes(b"")
    assert bench_route_reports.preferred_catalogue_path(bare) == annotated


def test_a_report_without_alternatives_says_nothing_about_them() -> None:
    md = render_target_markdown(sample_archive())

    assert "Alternatives considered" not in md


def test_smiles_svg_renders_molecules_and_reactions(tmp_path: Path) -> None:
    mol_svg = smiles_to_svg("CCO")
    rxn_svg = smiles_to_svg("CC(=O)Cl.CCN>>CCNC(C)=O")
    assert "<svg" in mol_svg
    assert "<svg" in rxn_svg

    mapping = render_smiles_batch(
        ["CCO", "CC(=O)Cl.CCN>>CCNC(C)=O", "CCO"], tmp_path / "svgs", ".smiles-rendered"
    )
    assert len(mapping) == 2
    for rel in mapping.values():
        assert rel.startswith(".smiles-rendered/")
        assert (tmp_path / "svgs" / Path(rel).name).exists()

    with pytest.raises(ValueError, match="Invalid SMILES"):
        smiles_to_svg("not-a-valid-smiles")
