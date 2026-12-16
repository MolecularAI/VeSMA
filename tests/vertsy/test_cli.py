"""Tests for the ``vertsy`` CLI, :mod:`vertsy.rules`, and :mod:`vertsy.retrosynthesis`."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path

import pandas as pd
import pytest

import vertsy.cli as cli_mod
import vertsy.retrosynthesis as retro_mod
from vertsy.cli import (
    main,
    parse_effort,
    parse_path_list,
    resolve_backend_builder,
    smiles_lua_filter,
)
from vertsy.interop import (
    aizynth_depth,
    aizynth_reaction_metadata,
    aizynth_starting_smiles,
    route_from_aizynth_dict,
)
from vertsy.retrosynthesis import (
    cpu_backend,
    cuda_backend,
    detect_backend_builder,
    metal_available,
    metal_backend,
    rdkit_available,
    rdkit_backend,
)
from vertsy.rules import (
    load_forward_rules,
    load_retro_rules,
    load_veto_and_tag_files,
    resolve_veto_rules,
)
from vertsy.stock import smiles_rows


def write_sample_chemistry(tmp_path: Path) -> dict[str, Path]:
    """Minimal self-contained chemistry fixture: amide coupling + vetoed alternative."""
    retro_primary = tmp_path / "retro-1.csv"
    retro_primary.write_text(
        "template_code,retro_template,classification\n"
        "AMIDE 1,[C:1](=[O:2])-[NH:3]-[C:4]>>([C:1](=[O:2])-[OH]).([NH2:3]-[C:4]),Amide coupling\n"
        "AMIDE_BAD,[C:1](=[O:2])-[NH:3]-[C:4]>>([C:1](=[O:2])-[Cl]).([NH2:3]-[C:4]),Acid chloride amide\n",
        encoding="utf-8",
    )
    retro_extra = tmp_path / "retro-2.tsv"
    retro_extra.write_text(
        "template_code\tretro_template\tclassification\n"
        "DUP\t[C:1](=[O:2])-[NH:3]-[C:4]>>([C:1](=[O:2])-[OH]).([NH2:3]-[C:4])\tDuplicate amide\n"
        "LOSS\t[C:1]-[O:2]-[C:3]>>[C:1]-[O:2]\tMass losing\n",
        encoding="utf-8",
    )
    forward = tmp_path / "forward.csv"
    forward.write_text(
        "forward_code,forward_template,probes,classification,scope,requires,typical_yield,severity\n"
        "FWD AMIDE 1,([C:1](=[O:2])-[OH]).([NH2:3]-[C:4])>>([C:1](=[O:2])-[NH:3]-[C:4]).([OH2]),"
        "AMIDE 1,Amide formation,,coupling-agent,0.85,\n"
        "FWD AMIDE BAD,([C:1](=[O:2])-[Cl]).([NH2:3]-[C:4])>>([C:1](=[O:2])-[NH:3]-[C:4]).([ClH]),"
        "AMIDE_BAD,Acid chloride acylation,,acylating,0.80,\n",
        encoding="utf-8",
    )
    vetoes = tmp_path / "vetoes.csv"
    vetoes.write_text(
        "veto_code,cost,scope,on,force,sense,pattern,rationale\n"
        "V 1,pattern,tag:acylating,precursors,refuse,forbid,[C](=O)Cl,Avoid acyl chloride route in test.\n",
        encoding="utf-8",
    )
    tags = tmp_path / "tags.csv"
    tags.write_text(
        "tag,template_code,classification\nacylating,AMIDE_BAD,Acid chloride amide\n",
        encoding="utf-8",
    )
    stock_main = tmp_path / "stock-main.smi"
    stock_main.write_text(
        "CC(=O)O\tAcetic acid (CAT-001)\nCC(=O)Cl\tAcetyl chloride (CAT-002)\n",
        encoding="utf-8",
    )
    stock_extra = tmp_path / "stock-extra.smi.gz"
    with gzip.open(stock_extra, "wt", encoding="utf-8") as handle:
        handle.write("CN\tMethylamine (REAG-01)\n")
    return {
        "retro1": retro_primary,
        "retro2": retro_extra,
        "forward": forward,
        "vetoes": vetoes,
        "tags": tags,
        "stock1": stock_main,
        "stock2": stock_extra,
    }


def test_parse_path_list_supports_repeated_and_pathsep(tmp_path: Path) -> None:
    a = tmp_path / "a.smi"
    b = tmp_path / "b.smi"
    c = tmp_path / "c.smi"
    for p in (a, b, c):
        p.write_text("C\n", encoding="utf-8")

    joined = f"{a}{os.pathsep}{b}"
    parsed = parse_path_list([joined, str(c), str(a)], flag="--stock", required=True)
    assert parsed == (a, b, c)


def test_parse_path_list_fails_fast_on_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.smi"
    with pytest.raises(FileNotFoundError, match="--stock"):
        parse_path_list([str(missing)], flag="--stock", required=True)


def test_parse_effort() -> None:
    assert parse_effort("16x8") == (16, 8)
    assert parse_effort(" 32X4 ") == (32, 4)
    for bad in ("16", "4nx8", "0x8", "16x0", "-2x4"):
        with pytest.raises(ValueError):
            parse_effort(bad)


def test_smiles_rows_skips_blanks_and_splits_annotations() -> None:
    lines = [
        "",
        "  CC(=O)NC   N-methylacetamide  extra ",
        "CCO\tethanol\tCAT-1",
        "   ",
        "c1ccccc1",
    ]
    assert list(smiles_rows(lines)) == [
        ("CC(=O)NC", "N-methylacetamide extra"),
        ("CCO", "ethanol CAT-1"),
        ("c1ccccc1", ""),
    ]


def test_load_retro_rules_merges_dedups_and_lints(tmp_path: Path) -> None:
    files = write_sample_chemistry(tmp_path)
    retro = load_retro_rules([files["retro1"], files["retro2"]])
    assert len(retro.smarts) == 2
    assert retro.duplicate_count == 1
    assert retro.rejected_count == 1
    assert retro.sources[0].columns["template_code"] == "AMIDE 1"
    assert retro.sources[0].columns["classification"] == "Amide coupling"


def test_load_retro_rules_refuses_non_csv_tsv(tmp_path: Path) -> None:
    smarts = tmp_path / "rules.smarts"
    smarts.write_text("[C:1][C:2]>>[C:1].[C:2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.csv or \.tsv"):
        load_retro_rules([smarts])


def test_veto_tags_auto_extracted_from_forward_and_merged_from_tag_csv(
    tmp_path: Path,
) -> None:
    files = write_sample_chemistry(tmp_path)
    retro = load_retro_rules([files["retro1"]])

    forward = load_forward_rules([files["forward"]], retro)
    raw_vetoes, extra_tags = load_veto_and_tag_files([files["vetoes"]])
    assert extra_tags == {}
    resolved = resolve_veto_rules(raw_vetoes, retro, tags=forward.tags)
    assert resolved.in_scope == ((), (0,))

    raw_vetoes2, extra_tags2 = load_veto_and_tag_files([files["vetoes"], files["tags"]])
    resolved2 = resolve_veto_rules(raw_vetoes2, retro, tags=extra_tags2)
    assert resolved2.in_scope == ((), (0,))

    with pytest.raises(ValueError, match="Pass --forward"):
        resolve_veto_rules(raw_vetoes, retro, tags={})


def test_detect_backend_builder_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(retro_mod, "cuda_available", lambda: True)
    monkeypatch.setattr(retro_mod, "metal_available", lambda: True)
    assert detect_backend_builder() is cuda_backend

    monkeypatch.setattr(retro_mod, "cuda_available", lambda: False)
    monkeypatch.setattr(retro_mod, "metal_available", lambda: True)
    assert detect_backend_builder() is metal_backend

    monkeypatch.setattr(retro_mod, "cuda_available", lambda: False)
    monkeypatch.setattr(retro_mod, "metal_available", lambda: False)
    assert detect_backend_builder() is cpu_backend

    assert resolve_backend_builder("cpu") is cpu_backend
    assert resolve_backend_builder("rdkit") is rdkit_backend
    assert resolve_backend_builder("metal") is metal_backend
    assert resolve_backend_builder("cuda") is cuda_backend


def test_cuda_backend_fails_fast_with_forward_or_vetoes(tmp_path: Path) -> None:
    files = write_sample_chemistry(tmp_path)
    retro = load_retro_rules([files["retro1"]])
    forward = load_forward_rules([files["forward"]], retro)
    with pytest.raises(NotImplementedError, match="CUDA"):
        cuda_backend(retro, [files["stock1"]], forward=forward)

    raw_vetoes, tags = load_veto_and_tag_files([files["vetoes"], files["tags"]])
    vetoes = resolve_veto_rules(raw_vetoes, retro, tags=tags)
    with pytest.raises(NotImplementedError, match="CUDA"):
        cuda_backend(retro, [files["stock1"]], vetoes=vetoes)


def test_cli_cpu_end_to_end_markdown_and_aizynth_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("VESMA_N_JOBS", "1")
    files = write_sample_chemistry(tmp_path)

    md_file = tmp_path / "out" / "report.md"
    json_gz = tmp_path / "out" / "routes.json.gz"
    stdout = io.StringIO()
    stderr = io.StringIO()
    stdin = io.StringIO("CC(=O)NC  N-methylacetamide\nCCCCCCCC  unsolved_alkane\n")
    stock_arg = f"{files['stock1']}{os.pathsep}{files['stock2']}"

    code = main(
        [
            "--effort=4x2",
            "--backend=cpu",
            f"--retro={files['retro1']}",
            f"--retro={files['retro2']}",
            f"--forward={files['forward']}",
            f"--vetoes={files['vetoes']}",
            f"--stock={stock_arg}",
            f"--to-markdown={md_file}",
            f"--to-json={json_gz}",
        ],
        stdin=stdin,
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == "CC(=O)NC\tSolved\nCCCCCCCC\tUnsolved\n"
    assert md_file.exists()
    assert json_gz.exists()

    md = md_file.read_text(encoding="utf-8")
    assert "# Target 1" in md
    assert "```smiles" in md
    assert "Amide formation" in md
    assert "CAT-001" in md
    assert "REAG-01" in md
    assert "V 1" in md
    assert "Avoid acyl chloride route in test." in md
    err = stderr.getvalue()
    assert "[vertsy] loading templates..." in err
    assert "[vertsy] loading stock (2 file(s))..." in err
    assert "[vertsy] backend=cpu" in err
    assert "— solving..." in err

    # Raw JSON has no bloated template SMARTS / reaction SMILES fields.
    with gzip.open(json_gz, "rt", encoding="utf-8") as handle:
        raw = json.load(handle)
    assert set(raw.keys()) == {"schema", "data"}
    assert len(raw["data"]) == 2

    # Readable directly by pandas.read_json(..., orient="table") just like AiZynthFinder.
    df = pd.read_json(json_gz, orient="table")
    assert len(df) == 2

    solved_row = df.iloc[0]
    assert solved_row["target"] == "CC(=O)NC"
    assert bool(solved_row["is_solved"]) is True
    assert int(solved_row["number_of_routes"]) == 1
    assert int(solved_row["number_of_solved_routes"]) == 1
    assert int(solved_row["number_of_steps"]) == 1
    assert int(solved_row["number_of_precursors"]) == 2
    assert int(solved_row["number_of_precursors_in_stock"]) == 2
    assert float(solved_row["top_score"]) == 0.0
    assert solved_row["precursors_not_in_stock"] == ""
    assert len(solved_row["stock_info"]) == 2

    trees = solved_row["trees"]
    assert len(trees) == 1
    tree = trees[0]
    assert aizynth_depth(tree) == 1
    assert len(aizynth_starting_smiles(tree)) == 2
    rxn_meta = aizynth_reaction_metadata(tree)
    assert len(rxn_meta) == 1
    assert rxn_meta[0] == {
        "template_code": "AMIDE 1",
        "classification": "Amide coupling",
    }
    # Round-trips cleanly through vertsy.interop.route_from_aizynth_dict.
    roundtripped = route_from_aizynth_dict(tree, lambda meta: 0)
    assert roundtripped.rule == 0
    assert len(roundtripped.precursors) == 2

    unsolved_row = df.iloc[1]
    assert unsolved_row["target"] == "CCCCCCCC"
    assert bool(unsolved_row["is_solved"]) is False
    assert int(unsolved_row["number_of_routes"]) == 0
    assert int(unsolved_row["number_of_steps"]) == 0
    assert int(unsolved_row["number_of_precursors"]) == 0
    assert unsolved_row["precursors_not_in_stock"] == "CCCCCCCC"
    assert unsolved_row["trees"] == []

    # Plain uncompressed .json works without --to-markdown and honors --routes.
    plain_json_2 = tmp_path / "plain-2.json"
    stdout2 = io.StringIO()
    code2 = main(
        [
            "--effort",
            "4x2",
            "--routes",
            "2",
            "--backend",
            "cpu",
            "--retro",
            str(files["retro1"]),
            "--stock",
            str(files["stock1"]),
            "--stock",
            str(files["stock2"]),
            "--to-json",
            str(plain_json_2),
        ],
        stdin=io.StringIO("CC(=O)NC\n"),
        stdout=stdout2,
        stderr=io.StringIO(),
    )
    assert code2 == 0
    assert stdout2.getvalue() == "CC(=O)NC\tSolved\n"
    df2 = pd.read_json(plain_json_2, orient="table")
    assert bool(df2.iloc[0]["is_solved"]) is True
    assert int(df2.iloc[0]["number_of_routes"]) == 2

    plain_json_1 = tmp_path / "plain-1.json"
    code3 = main(
        [
            "--effort=4x2",
            "--routes=1",
            "--backend=cpu",
            f"--retro={files['retro1']}",
            f"--stock={files['stock1']}",
            f"--stock={files['stock2']}",
            f"--to-json={plain_json_1}",
        ],
        stdin=io.StringIO("CC(=O)NC\n"),
        stdout=io.StringIO(),
        stderr=io.StringIO(),
    )
    assert code3 == 0
    df1 = pd.read_json(plain_json_1, orient="table")
    assert int(df1.iloc[0]["number_of_routes"]) == 1


def test_cli_solve_only_mode_stops_on_first_solution_and_throttles_stdout_flush(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("VESMA_N_JOBS", "1")
    files = write_sample_chemistry(tmp_path)

    seen_calls: list[tuple[int, bool, bool]] = []
    real_run_target = cli_mod.run_target

    def spy_run_target(*args, **kwargs):
        seen_calls.append(
            (
                kwargs["route_cap"],
                kwargs["stop_when_solved"],
                kwargs["include_alternatives"],
            )
        )
        return real_run_target(*args, **kwargs)

    monkeypatch.setattr(cli_mod, "run_target", spy_run_target)

    # Simulate 3 fast targets: t=10.0 (immediate first flush), t=10.2 (buffered), t=11.1 (>=1s flush).
    ticks = iter([10.0, 10.2, 11.1])
    monkeypatch.setattr(cli_mod, "monotonic", lambda: next(ticks))

    class CountingStringIO(io.StringIO):
        def __init__(self) -> None:
            super().__init__()
            self.flush_points: list[int] = []

        def flush(self) -> None:
            self.flush_points.append(self.getvalue().count("\n"))
            super().flush()

    stdout = CountingStringIO()
    stderr = io.StringIO()
    code = main(
        [
            "--effort=4x2",
            "--backend=cpu",
            f"--retro={files['retro1']}",
            f"--stock={files['stock1']}",
            f"--stock={files['stock2']}",
        ],
        stdin=io.StringIO("CC(=O)NC\nCCCCCCCC\nCC(=O)NC\n"),
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == (
        "CC(=O)NC\tSolved\nCCCCCCCC\tUnsolved\nCC(=O)NC\tSolved\n"
    )
    assert seen_calls == [
        (0, True, False),
        (0, True, False),
        (0, True, False),
    ]
    # Target 1 flushed immediately (1 line), target 2 buffered (0.2s < 1s),
    # target 3 flushed (1.1s >= 1s), plus final flush after loop.
    assert stdout.flush_points == [1, 3, 3]


def test_cli_fails_fast_on_non_positive_routes(tmp_path: Path) -> None:
    files = write_sample_chemistry(tmp_path)
    with pytest.raises(ValueError, match="--routes must be positive"):
        main(
            [
                "--backend=cpu",
                "--routes=0",
                f"--retro={files['retro1']}",
                f"--stock={files['stock1']}",
            ],
            stdin=io.StringIO("CC(=O)NC\n"),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )


def test_cli_fails_fast_on_empty_stdin(tmp_path: Path) -> None:
    files = write_sample_chemistry(tmp_path)
    with pytest.raises(ValueError, match="no target SMILES"):
        main(
            [
                "--backend=cpu",
                f"--retro={files['retro1']}",
                f"--stock={files['stock1']}",
            ],
            stdin=io.StringIO("\n   \n"),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )


@pytest.mark.skipif(not rdkit_available(), reason="RDKit extra is not installed")
def test_cli_rdkit_backend_and_veto_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("VESMA_N_JOBS", "1")
    files = write_sample_chemistry(tmp_path)

    with pytest.raises(ValueError, match="no VeSMA SMARTS veto screen"):
        main(
            [
                "--effort=4x2",
                "--backend=rdkit",
                f"--retro={files['retro1']}",
                f"--forward={files['forward']}",
                f"--vetoes={files['vetoes']}",
                f"--stock={files['stock1']}",
                f"--stock={files['stock2']}",
                f"--to-markdown={tmp_path / 'veto.md'}",
            ],
            stdin=io.StringIO("CC(=O)NC\n"),
            stderr=io.StringIO(),
        )

    md_file = tmp_path / "rdkit.md"
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = main(
        [
            "--effort=4x2",
            "--backend=rdkit",
            f"--retro={files['retro1']}",
            f"--forward={files['forward']}",
            f"--stock={files['stock1']}",
            f"--stock={files['stock2']}",
            f"--to-markdown={md_file}",
        ],
        stdin=io.StringIO("CC(=O)NC\n"),
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == "CC(=O)NC\tSolved\n"
    assert "# Target 1" in md_file.read_text(encoding="utf-8")
    assert "unimolecular rules only" in stderr.getvalue()


@pytest.mark.metal
def test_cli_metal_backend_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if not metal_available():
        pytest.skip("Metal device is not reachable in this environment")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    files = write_sample_chemistry(tmp_path)

    md_file = tmp_path / "metal.md"
    json_file = tmp_path / "metal.json.gz"
    stdout = io.StringIO()
    stderr = io.StringIO()
    code = main(
        [
            "--effort=4x2",
            "--backend=metal",
            f"--retro={files['retro1']}",
            f"--forward={files['forward']}",
            f"--vetoes={files['vetoes']}",
            f"--stock={files['stock1']}",
            f"--stock={files['stock2']}",
            f"--to-markdown={md_file}",
            f"--to-json={json_file}",
        ],
        stdin=io.StringIO("CC(=O)NC\n"),
        stdout=stdout,
        stderr=stderr,
    )
    assert code == 0
    assert stdout.getvalue() == "CC(=O)NC\tSolved\n"
    md = md_file.read_text(encoding="utf-8")
    assert "# Target 1" in md
    assert "V 1" in md
    assert "[vertsy] backend=metal" in stderr.getvalue()
    df = pd.read_json(json_file, orient="table")
    assert bool(df.iloc[0]["is_solved"]) is True


def test_cli_alternatives_modes_none_summary_and_standard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("VESMA_N_JOBS", "1")
    files = write_sample_chemistry(tmp_path)

    base_args = [
        "--effort=4x2",
        "--backend=cpu",
        f"--retro={files['retro1']}",
        f"--forward={files['forward']}",
        f"--vetoes={files['vetoes']}",
        f"--stock={files['stock1']}",
        f"--stock={files['stock2']}",
    ]

    md_none_path = tmp_path / "none.md"
    assert (
        main(
            [*base_args, "--alternatives=none", f"--to-markdown={md_none_path}"],
            stdin=io.StringIO("CC(=O)NC\n"),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    md_none = md_none_path.read_text(encoding="utf-8")
    assert "Amide formation" in md_none
    assert "Expect in the pot" in md_none
    assert "Alternatives considered" not in md_none
    assert "Alternatives summary" not in md_none

    md_summary_path = tmp_path / "summary.md"
    assert (
        main(
            [*base_args, "--alternatives=summary", f"--to-markdown={md_summary_path}"],
            stdin=io.StringIO("CC(=O)NC\n"),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    md_summary = md_summary_path.read_text(encoding="utf-8")
    assert "Alternatives summary" in md_summary
    assert "Alternatives considered" not in md_summary
    assert "2 disconnections considered:" in md_summary
    assert "1 solved (fully explored)" in md_summary
    assert "1 vetoed (not explored further)" in md_summary

    md_standard_path = tmp_path / "standard.md"
    assert (
        main(
            [
                *base_args,
                "--alternatives=standard",
                f"--to-markdown={md_standard_path}",
            ],
            stdin=io.StringIO("CC(=O)NC\n"),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
        )
        == 0
    )
    md_standard = md_standard_path.read_text(encoding="utf-8")
    assert "Alternatives considered" in md_standard
    assert "Avoid acyl chloride route in test." in md_standard


def test_smiles_lua_filter_path_exists() -> None:
    lua = smiles_lua_filter()
    assert lua.name == "smiles.lua"
    assert lua.exists()
