"""CSV/TSV reaction rule tables and string-code to sequential-index pairing.

All three rule families in Vertsy share the sequential integer index convention ``0..N-1``:

* :class:`RetroRules` — ``retro_id: int`` for :mod:`vesma.matcher`, :mod:`vertsy.expansions`,
  and :mod:`vertsy.costs`;
* :class:`ForwardRules` — ``forward_id: int`` paired via ``retro_id -> tuple[forward_id, ...]``
  for :mod:`vertsy.selectivity`;
* :class:`VetoRules` — ``veto_id: int`` scoped via ``retro_id -> tuple[veto_id, ...]`` for
  :mod:`vertsy.filters`.

This module is the single boundary that reads CSV/TSV tables and resolves string codes
(``template_code``, ``forward_code``, ``veto_code``, ``tag:<name>``) into those integer indices.
"""

from __future__ import annotations

import csv
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from vesma import reaction_patterns_from_smarts

from .filters import Veto, read_tags, read_vetoes, vetoes_in_scope
from .route_alternatives import ForwardTemplateInfo
from .route_reports import rule_display_name
from .selectivity import (
    CentreAtom,
    declared_molecularity,
    forward_index,
    reaction_centre,
    template_arities,
)
from .stock import open_text_file
from .template_lint import duplicates, lint

__all__ = [
    "ForwardRules",
    "RetroRules",
    "RuleSource",
    "VetoRules",
    "load_forward_rules",
    "load_retro_rules",
    "load_veto_and_tag_files",
    "merge_tags",
    "read_table_rows",
    "resolve_veto_rules",
    "split_semi",
    "table_delimiter",
    "tags_from_forward_rows",
]

DEFAULT_FORWARD_YIELD = 0.65


def table_delimiter(path: Path) -> str:
    """Return ``','`` for CSV or ``'\\t'`` for TSV (supporting ``.gz`` / ``.bz2``)."""
    inner = path.with_suffix("") if path.suffix in (".gz", ".bz2") else path
    if inner.suffix == ".csv":
        return ","
    if inner.suffix == ".tsv":
        return "\t"
    raise ValueError(f"{path}: expected a .csv or .tsv table (optionally .gz or .bz2).")


def read_table_rows(path: Path) -> tuple[dict[str, str], ...]:
    """Read a CSV/TSV rule table (plain, ``.gz``, or ``.bz2``) as string-valued dicts."""
    with open_text_file(path) as handle:
        return tuple(csv.DictReader(handle, delimiter=table_delimiter(path)))


def split_semi(text: str | None) -> tuple[str, ...]:
    return tuple(item.strip() for item in (text or "").split(";") if item.strip())


def merge_tags(*tables: Mapping[str, frozenset[str]]) -> dict[str, frozenset[str]]:
    merged: dict[str, set[str]] = {}
    for table in tables:
        for tag, codes in table.items():
            merged.setdefault(tag, set()).update(codes)
    return {tag: frozenset(codes) for tag, codes in merged.items()}


@dataclass(frozen=True)
class RuleSource:
    """Origin and preserved metadata columns of one compiled retro rule."""

    source: str
    row: int
    columns: Mapping[str, str]


@dataclass(frozen=True)
class RetroRules:
    """Merged, linted, and deduplicated retro reaction rules indexed ``0..N-1``."""

    smarts: tuple[str, ...]
    sources: tuple[RuleSource, ...]
    paths: tuple[Path, ...]
    input_count: int
    rejected_count: int
    duplicate_count: int

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(source.columns.get("template_code", "") for source in self.sources)

    def smarts_map(self) -> dict[str, str]:
        return {str(index): text for index, text in enumerate(self.smarts)}

    def names_map(self) -> dict[int, str]:
        return {
            index: name
            for index, source in enumerate(self.sources)
            if (name := rule_display_name({"columns": source.columns})) is not None
        }

    def code_names(self) -> dict[str, str]:
        found: dict[str, str] = {}
        for source in self.sources:
            code = (source.columns.get("template_code") or "").strip()
            name = rule_display_name({"columns": source.columns})
            if code and name and code not in found:
                found[code] = name
        return found


def load_retro_rules(paths: Sequence[Path]) -> RetroRules:
    """Load, merge (first-wins order), deduplicate, and lint CSV/TSV retro rule tables."""
    if not paths:
        raise ValueError("at least one retro rule file is required.")

    templates: list[str] = []
    sources: list[RuleSource] = []
    for path in paths:
        rows = read_table_rows(path)
        if rows and "retro_template" not in rows[0]:
            raise ValueError(
                f"{path}: expected a 'retro_template' column, found {sorted(rows[0])}."
            )
        for index, row in enumerate(rows):
            smarts = (row.get("retro_template") or "").strip()
            if not smarts:
                continue
            templates.append(smarts)
            sources.append(
                RuleSource(
                    source=path.name,
                    row=index,
                    columns={
                        key: value
                        for key, value in row.items()
                        if key != "retro_template" and value not in (None, "")
                    },
                )
            )

    if not templates:
        raise ValueError("retro rule files contained no templates.")

    rejected = frozenset(index for index, _, _ in lint(templates))
    duplicated = frozenset(duplicates(templates))
    dropped = rejected | duplicated
    retained_smarts = tuple(
        text for index, text in enumerate(templates) if index not in dropped
    )
    retained_sources = tuple(
        source for index, source in enumerate(sources) if index not in dropped
    )
    if not retained_smarts:
        raise ValueError("all retro rules were rejected by mass-loss linting.")

    return RetroRules(
        smarts=retained_smarts,
        sources=retained_sources,
        paths=tuple(paths),
        input_count=len(templates),
        rejected_count=len(rejected),
        duplicate_count=len(duplicated),
    )


@dataclass(frozen=True)
class ForwardRules:
    """Forward reaction rules indexed ``0..M-1`` and paired against :class:`RetroRules`."""

    smarts: tuple[str, ...]
    codes: tuple[str, ...]
    requires: tuple[frozenset[str], ...]
    conditions: Mapping[int, frozenset[str]]
    tags: Mapping[str, frozenset[str]]
    severity: tuple[str, ...]
    efficiency: tuple[float, ...]
    row_yields: tuple[float, ...]
    classifications: tuple[str, ...]
    templates_by_retro: Mapping[int, tuple[ForwardTemplateInfo, ...]]
    arities: tuple[int, ...]
    declared: tuple[int, ...]
    yields: Mapping[int, float]
    index: Mapping[int, tuple[int, ...]]
    describes: Mapping[int, tuple[int, ...]]
    intended_centres: Mapping[int, tuple[CentreAtom, ...]]


def read_unique_forward_rows(paths: Sequence[Path]) -> tuple[dict[str, str], ...]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        file_rows = read_table_rows(path)
        if file_rows and not {"forward_code", "forward_template"} <= set(file_rows[0]):
            raise ValueError(
                f"{path}: expected 'forward_code' and 'forward_template' columns."
            )
        for row in file_rows:
            code = (row.get("forward_code") or "").strip()
            if code and code not in seen:
                seen.add(code)
                rows.append(row)
    if not rows:
        raise ValueError("forward rule files contained no rows.")
    return tuple(rows)


def tags_from_forward_rows(
    rows: Sequence[Mapping[str, str]],
    requires: Sequence[frozenset[str]],
) -> tuple[dict[str, frozenset[str]], dict[str, set[str]]]:
    by_tag: dict[str, set[str]] = {}
    supplied_by_code: dict[str, set[str]] = {}
    for row, needs in zip(rows, requires):
        for retro_code in split_semi(row.get("probes")):
            supplied_by_code.setdefault(retro_code, set()).update(needs)
            for tag in needs:
                by_tag.setdefault(tag, set()).add(retro_code)
    return {tag: frozenset(codes) for tag, codes in by_tag.items()}, supplied_by_code


def load_forward_rules(
    paths: Sequence[Path],
    retro: RetroRules,
    *,
    extra_tags: Mapping[str, frozenset[str]] = {},
    default_yield: float = DEFAULT_FORWARD_YIELD,
) -> ForwardRules:
    """Load forward rule CSV/TSV tables and pair them against compiled :class:`RetroRules`."""
    rows = read_unique_forward_rows(paths)
    codes = tuple(row["forward_code"].strip() for row in rows)
    smarts = tuple(row["forward_template"].strip() for row in rows)
    classifications = tuple((row.get("classification") or "").strip() for row in rows)
    requires = tuple(frozenset(split_semi(row.get("requires"))) for row in rows)
    row_yield = tuple(
        (
            float(raw)
            if (raw := (row.get("typical_yield") or "").strip())
            else default_yield
        )
        for row in rows
    )
    severity = tuple((row.get("severity") or "").strip() for row in rows)
    efficiency = tuple(
        value if band == "destructive" else 0.0
        for value, band in zip(row_yield, severity, strict=True)
    )

    derived_tags, supplied = tags_from_forward_rows(rows, requires)
    all_tags = merge_tags(extra_tags, derived_tags)
    tags_of: dict[str, set[str]] = {}
    for tag, tagged in all_tags.items():
        for code in tagged:
            tags_of.setdefault(code, set()).add(tag)

    retro_ids = {
        source.columns["template_code"]: rule_id
        for rule_id, source in enumerate(retro.sources)
        if "template_code" in source.columns
    }
    conditions = {
        rule_id: frozenset(tags_of.get(code, set()) | supplied.get(code, set()))
        for code, rule_id in retro_ids.items()
    }

    best_yield: dict[int, float] = {}
    for fwd_id, row in enumerate(rows):
        for retro_code in split_semi(row.get("probes")):
            if (retro_id := retro_ids.get(retro_code)) is not None:
                best_yield[retro_id] = max(
                    best_yield.get(retro_id, 0.0), row_yield[fwd_id]
                )

    fwd_by_code = {code: pos for pos, code in enumerate(codes)}
    describes = forward_index(
        {code: split_semi(row.get("probes")) for code, row in zip(codes, rows)},
        retro_ids,
        fwd_by_code,
    )
    index = forward_index(
        {
            code: (*split_semi(row.get("probes")), *split_semi(row.get("scope")))
            for code, row in zip(codes, rows)
        },
        retro_ids,
        fwd_by_code,
    )
    forward_patterns = reaction_patterns_from_smarts(smarts, cache=True)
    intended_centres = {
        retro_id: described
        for retro_id, fwd_rules in describes.items()
        if (
            described := tuple(
                atom
                for rule in fwd_rules
                if 0 <= rule < len(forward_patterns)
                for atom in reaction_centre(forward_patterns[rule])
            )
        )
    }
    templates_by_retro = {
        retro_id: tuple(
            ForwardTemplateInfo(
                code=codes[fwd_id],
                classification=classifications[fwd_id],
                smarts=smarts[fwd_id],
                requires=tuple(sorted(requires[fwd_id])),
                typical_yield=row_yield[fwd_id],
            )
            for fwd_id in fwd_rules
        )
        for retro_id, fwd_rules in describes.items()
    }
    return ForwardRules(
        smarts=smarts,
        codes=codes,
        requires=requires,
        conditions=conditions,
        tags=all_tags,
        severity=severity,
        efficiency=efficiency,
        row_yields=row_yield,
        classifications=classifications,
        templates_by_retro=templates_by_retro,
        arities=template_arities(smarts),
        declared=declared_molecularity(smarts),
        yields=best_yield,
        index=index,
        describes=describes,
        intended_centres=intended_centres,
    )


@dataclass(frozen=True)
class VetoRules:
    """Structural veto rules indexed ``0..V-1`` and scoped against :class:`RetroRules`."""

    rules: tuple[Veto, ...]
    in_scope: tuple[tuple[int, ...], ...]

    @property
    def rationales(self) -> dict[str, str]:
        return {veto.code: veto.rationale for veto in self.rules}


def load_veto_and_tag_files(
    paths: Sequence[Path],
) -> tuple[tuple[Veto, ...], dict[str, frozenset[str]]]:
    """Read veto tables and optional condition-tag tables (distinguished by CSV header)."""
    vetoes: list[Veto] = []
    seen_codes: set[str] = set()
    tag_tables: list[Mapping[str, frozenset[str]]] = []

    for path in paths:
        with open_text_file(path) as handle:
            header = set(
                csv.DictReader(handle, delimiter=table_delimiter(path)).fieldnames or ()
            )
        if "veto_code" in header:
            for veto in read_vetoes(path):
                if veto.code in seen_codes:
                    raise ValueError(
                        f"{path.name}: duplicate veto_code {veto.code!r} across veto files."
                    )
                seen_codes.add(veto.code)
                vetoes.append(veto)
        elif {"tag", "template_code"} <= header:
            tag_tables.append(read_tags(path))
        else:
            raise ValueError(
                f"{path}: expected a veto table ('veto_code', ...) or tag table "
                f"('tag', 'template_code'), got columns {sorted(header)}."
            )
    return tuple(vetoes), merge_tags(*tag_tables)


def resolve_veto_rules(
    vetoes: Sequence[Veto],
    retro: RetroRules,
    *,
    tags: Mapping[str, frozenset[str]] = {},
) -> VetoRules:
    """Resolve veto scopes (including ``tag:<name>``) against compiled :class:`RetroRules`."""
    try:
        in_scope = vetoes_in_scope(vetoes, retro.codes, tags)
    except ValueError as exc:
        raise ValueError(
            f"{exc} Pass --forward (which provides condition tags) or include a tag table "
            "(e.g. template-tags.csv) in --vetoes."
        ) from exc
    return VetoRules(rules=tuple(vetoes), in_scope=in_scope)
