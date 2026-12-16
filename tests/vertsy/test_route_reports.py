import ast
import inspect
import io
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from jinja2.exceptions import SecurityError, UndefinedError

from vertsy.route_reports import render_route_steps
from vertsy.routes import Route, forward_steps
from vertsy.smiles_svg import (
    DEFAULT_STYLE,
    DepictionStyle,
    compose_reaction_svg,
    draw_molecule_fragment,
    path_bounds,
    render_smiles_batch,
    smiles_to_svg,
)
from vertsy.smiles_svg import main as smiles_svg_main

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


def svg_pt_dimensions(svg_text: str) -> tuple[float, float, float, float]:
    """Return (width_pt, height_pt, viewbox_w, viewbox_h) from a rendered SVG."""
    root = ET.fromstring(svg_text)
    width = root.attrib["width"]
    height = root.attrib["height"]
    assert width.endswith("pt")
    assert height.endswith("pt")
    _, _, vb_w, vb_h = (float(v) for v in root.attrib["viewBox"].split())
    return float(width[:-2]), float(height[:-2]), vb_w, vb_h


def svg_bond_lengths_pt(svg_text: str) -> list[float]:
    """Measure straight two-point bond path lengths in physical typographic points."""
    root = ET.fromstring(svg_text)
    width_pt, _, vb_w, _ = svg_pt_dimensions(svg_text)
    pt_per_unit = width_pt / vb_w
    lengths: list[float] = []
    for el in root.iter():
        if not el.tag.endswith("path"):
            continue
        cls = el.attrib.get("class", "")
        if not cls.startswith("bond-"):
            continue
        match = re.fullmatch(
            r"M\s+([-0-9.]+),([-0-9.]+)\s+L\s+([-0-9.]+),([-0-9.]+)",
            el.attrib.get("d", "").strip(),
        )
        if match:
            x1, y1, x2, y2 = (float(v) for v in match.groups())
            lengths.append(math.hypot(x2 - x1, y2 - y1) * pt_per_unit)
    return lengths


def test_smiles_svg_renders_molecules_and_reactions(tmp_path: Path) -> None:
    mol_svg = smiles_to_svg("CCO")
    rxn_svg = smiles_to_svg("CC(=O)Cl.CCN>>CCNC(C)=O")
    assert "<svg" in mol_svg
    assert "<svg" in rxn_svg
    mol_w, mol_h, _, _ = svg_pt_dimensions(mol_svg)
    rxn_w, rxn_h, _, _ = svg_pt_dimensions(rxn_svg)
    assert mol_w > 0 and mol_h > 0
    assert rxn_w > mol_w and rxn_h > 0

    mapping = render_smiles_batch(
        ["CCO", "CC(=O)Cl.CCN>>CCNC(C)=O", "CCO"], tmp_path / "svgs", ".smiles-rendered"
    )
    assert len(mapping) == 2
    for rel in mapping.values():
        assert rel.startswith(".smiles-rendered/")
        assert (tmp_path / "svgs" / Path(rel).name).exists()

    with pytest.raises(ValueError, match="Invalid SMILES"):
        smiles_to_svg("not-a-valid-smiles")


def test_smiles_svg_uses_uniform_bond_scale_across_molecules_and_reactions() -> None:
    propane_bonds = svg_bond_lengths_pt(smiles_to_svg("CCC"))
    benzene_bonds = svg_bond_lengths_pt(smiles_to_svg("c1ccccc1"))
    naphthalene_bonds = svg_bond_lengths_pt(smiles_to_svg("c1ccc2ccccc2c1"))
    reaction_bonds = svg_bond_lengths_pt(smiles_to_svg("CCC.c1ccccc1>>CCCc1ccccc1"))

    expected = DEFAULT_STYLE.bond_pt
    assert propane_bonds == pytest.approx([expected, expected], abs=0.1)
    assert max(benzene_bonds) == pytest.approx(expected, abs=0.1)
    assert max(naphthalene_bonds) == pytest.approx(expected, abs=0.1)
    assert max(reaction_bonds) == pytest.approx(expected, abs=0.1)

    larger_style = DepictionStyle(bond_pt=14.4)
    w_default, h_default, _, _ = svg_pt_dimensions(smiles_to_svg("c1ccccc1"))
    w_larger, h_larger, _, _ = svg_pt_dimensions(
        smiles_to_svg("c1ccccc1", style=larger_style)
    )
    ratio = larger_style.bond_pt / DEFAULT_STYLE.bond_pt
    assert w_larger == pytest.approx(w_default * ratio, rel=1e-3)
    assert h_larger == pytest.approx(h_default * ratio, rel=1e-3)


def test_smiles_svg_is_monochrome_and_draws_small_reagents() -> None:
    svg = smiles_to_svg("CC(=O)Cl.CCN>>CCNC(C)=O")
    colors = {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}", svg)}
    assert colors <= {"#000000", "#FFFFFF"}

    methane_svg = smiles_to_svg("C")
    methane_root = ET.fromstring(methane_svg)
    glyph_paths = [
        el
        for el in methane_root.iter()
        if el.tag.endswith("path") and el.attrib.get("class", "").startswith("atom-")
    ]
    assert len(glyph_paths) >= 3  # C, H, and subscript 4


def test_smiles_svg_supports_reaction_agents_and_validates_inputs() -> None:
    rxn_with_agent = smiles_to_svg("CC(=O)Cl.CCN>O>CCNC(C)=O")
    root = ET.fromstring(rxn_with_agent)
    assert any(el.tag.endswith("polygon") for el in root.iter())
    assert sum(1 for el in root.iter() if el.tag.endswith("line")) >= 3

    for bad in ("", "   ", "CC>CCO", ">>CCO", "CC>>", "CC..O>>CCO"):
        with pytest.raises(ValueError):
            smiles_to_svg(bad)


def test_render_smiles_batch_separates_cache_by_style_and_cli_forwards_bond_pt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "svgs"
    default_map = render_smiles_batch(["CCO"], out_dir, ".smiles-rendered")
    larger_map = render_smiles_batch(
        ["CCO"],
        out_dir,
        ".smiles-rendered",
        style=DepictionStyle(bond_pt=14.4),
    )
    assert default_map["CCO"] != larger_map["CCO"]

    stdin = io.StringIO(
        json.dumps(
            {
                "items": ["c1ccccc1"],
                "out_dir": str(out_dir),
                "rel_dir": ".smiles-rendered",
                "bond_pt": 14.4,
            }
        )
    )
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    smiles_svg_main()

    cli_map = json.loads(stdout.getvalue())
    cli_svg = (out_dir / Path(cli_map["c1ccccc1"]).name).read_text(encoding="utf-8")
    assert max(svg_bond_lengths_pt(cli_svg)) == pytest.approx(14.4, abs=0.1)


def test_smiles_svg_validates_style_bounds_arcs_and_copies_fragments() -> None:
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="bond_pt"):
            DepictionStyle(bond_pt=bad)

    # Arc bounding covers both start and end extrema so semicircles never clip.
    arc_box = path_bounds("M 0,0 A 10,10 0 0 1 20,0")
    assert arc_box is not None
    assert arc_box[0] <= -10.0 and arc_box[2] >= 30.0
    assert arc_box[1] <= -10.0 and arc_box[3] >= 10.0

    # Reusing one SvgFragment twice in a reaction must produce independent XML groups.
    frag = draw_molecule_fragment("CCO")
    dimer_svg = compose_reaction_svg([frag, frag], [frag])
    root = ET.fromstring(dimer_svg)
    groups = [el for el in root if el.tag.endswith("g")]
    assert len(groups) == 3
    assert len(list(groups[0])) == len(list(groups[1])) == len(frag.elements)
    assert list(groups[0])[0] is not list(groups[1])[0]


def test_disconnection_summary_partitions_all_five_buckets_and_modes() -> None:
    """B = C + D + E + F + G: solved(partly/fully), unsolved(partly/dead-end), vetoed."""
    import numpy as np

    from vertsy.costs import constant_step
    from vertsy.expansions import Expansions
    from vertsy.interner import DictInterner
    from vertsy.metrics import prepare_graph
    from vertsy.route_alternatives import route_report
    from vertsy.route_reports import (
        format_step_disconnection_summary,
        no_alternatives,
        render_target_markdown,
        standard_alternatives,
        summary_alternatives,
    )
    from vertsy.route_selection import select_solved_routes
    from vertsy.store.numpy_store import NumpyExpansionStore

    # Build a synthetic expansion graph around target T with 5 distinct disconnections:
    #   rule 0: T -> S_stock                (D: solved, fully explored)
    #   rule 1: T -> M_partly               (C: solved, partly explored: M_partly -> S_stock AND M_partly -> U_open)
    #   rule 2: T -> U_unsolved             (E: partly explored, no solved route yet; U_unsolved never expanded)
    #   rule 3: T -> D_dead                 (F: fully explored dead end; D_dead expanded with 0 rules)
    #   rule 4: T -> V_vetoed               (G: vetoed, not explored further)
    exp = Expansions(NumpyExpansionStore(), DictInterner())
    t_sid, s_sid, m_sid, u_open, u_unsolved, d_dead, v_vetoed = exp.intern(
        ["T", "S_stock", "M_partly", "U_open", "U_unsolved", "D_dead", "V_vetoed"]
    )
    exp.add_layer(
        np.array([t_sid], dtype=np.int64),
        np.array(
            [
                [0, 0, 0, 0],
                [0, 1, 1, 1],
                [0, 2, 2, 2],
                [0, 3, 3, 3],
                [0, 4, 4, 4],
            ],
            dtype=np.int64,
        ),
        np.array([s_sid, m_sid, u_unsolved, d_dead, v_vetoed], dtype=np.int64),
        outcomes={"vetoed:V1": np.array([0, 0, 0, 0, 1], dtype=np.int64)},
    )
    exp.add_layer(
        np.array([m_sid], dtype=np.int64),
        np.array([[0, 10, 0, 0], [0, 11, 1, 1]], dtype=np.int64),
        np.array([s_sid, u_open], dtype=np.int64),
    )
    # D_dead was expanded and matched zero templates -> proven dead end.
    exp.mark_expanded(np.array([d_dead], dtype=np.int64))

    state = prepare_graph(exp, frozenset({"S_stock"}), step_keyed=["vetoed:V1"])
    price = constant_step(1.0)
    selection = select_solved_routes(int(t_sid), state, limit=1, price=price)
    report = route_report(
        int(t_sid),
        state,
        selection,
        price=price,
        rule_label=lambda r: f"R{r}",
        channels=(),
        max_depth=4,
    )
    assert len(report.routes) == 1
    step = report.routes[0].steps[0]

    assert 1 + len(step.alternatives) == 5
    assert step.solved_fully_explored == 1  # D (rule 0 -> S_stock)
    assert step.solved_partly_explored == 1  # C (rule 1 -> M_partly)
    assert step.unexplored.partly_explored == 1  # E (rule 2 -> U_unsolved)
    assert step.dead_end_count == 1  # F (rule 3 -> D_dead)
    assert sum(1 for a in step.alternatives if a.standing == "vetoed") == 1  # G

    line = format_step_disconnection_summary(step)
    assert line.startswith("5 disconnections considered:")
    assert "2 solved (1 fully explored, 1 partly explored)" in line
    assert "1 partly explored with no route yet" in line
    assert "more width may help" in line
    assert "1 proven dead end under current templates and stock" in line
    assert "1 vetoed (not explored further)" in line

    # Verify all three formatters produce the expected Markdown sections.
    from dataclasses import asdict

    archive = {
        "target_index": 1,
        "input_target": "T",
        "searched_target": "T",
        "solved": True,
        "backend": "cpu",
        "width": 4,
        "pass_limit": 4,
        "stock": "mini",
        "templates": "mini",
        "source": "test",
        "preprocessing": "test",
        "replay_status": "not required",
        "routes": [
            {
                "smiles": "T",
                "template_id": 0,
                "template_smarts": "",
                "precursors": [
                    {
                        "smiles": "S_stock",
                        "template_id": None,
                        "template_smarts": None,
                        "precursors": [],
                    }
                ],
            }
        ],
        "alternatives": asdict(report),
    }

    md_none = render_target_markdown(archive, alternatives=no_alternatives)
    assert "Alternatives" not in md_none
    assert "## Step 1:" in md_none

    md_summary = render_target_markdown(archive, alternatives=summary_alternatives)
    assert "## Alternatives summary" in md_summary
    assert "Alternatives considered" not in md_summary
    assert "5 disconnections considered:" in md_summary

    md_standard = render_target_markdown(archive, alternatives=standard_alternatives)
    assert "## Alternatives considered" in md_standard
    assert "**Taken:**" in md_standard
