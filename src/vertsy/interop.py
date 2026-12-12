from __future__ import annotations

import bz2
import gzip
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO, cast

from .core import K
from .routes import Route, forward_steps, route_root

__all__ = [
    "AIZYNTH_TABLE_SCHEMA",
    "aizynth_depth",
    "aizynth_reaction_metadata",
    "aizynth_row",
    "aizynth_starting_smiles",
    "aizynth_table_dict",
    "route_from_aizynth_dict",
    "route_to_aizynth_dict",
    "write_aizynth_json",
]

AIZYNTH_TABLE_SCHEMA: dict[str, Any] = {
    "fields": [
        {"name": "index", "type": "integer"},
        {"name": "target", "type": "string"},
        {"name": "search_time", "type": "number"},
        {"name": "is_solved", "type": "boolean"},
        {"name": "number_of_routes", "type": "integer"},
        {"name": "number_of_solved_routes", "type": "integer"},
        {"name": "top_score", "type": "number"},
        {"name": "number_of_steps", "type": "integer"},
        {"name": "number_of_precursors", "type": "integer"},
        {"name": "number_of_precursors_in_stock", "type": "integer"},
        {"name": "precursors_in_stock", "type": "string"},
        {"name": "precursors_not_in_stock", "type": "string"},
        {"name": "stock_info", "type": "string"},
        {"name": "trees", "type": "string"},
    ],
    "primaryKey": ["index"],
    "pandas_version": "1.4.0",
}


def aizynth_depth(node: Mapping[str, Any]) -> int:
    """Return reaction depth of an AiZynthFinder route node."""

    if node["type"] == "reaction":
        return 1 + max(
            (aizynth_depth(child) for child in node.get("children", [])),
            default=0,
        )
    if node["type"] == "mol" and "children" in node:
        return max(
            (aizynth_depth(child) for child in node["children"]),
            default=0,
        )
    return 0


def aizynth_starting_smiles(node: Mapping[str, Any]) -> tuple[str, ...]:
    """Return starting-material SMILES from an AiZynthFinder route node."""

    if node["type"] == "mol" and "children" not in node:
        smiles = node["smiles"]
        if not isinstance(smiles, str):
            raise TypeError("AiZynthFinder molecule SMILES must be a string.")
        return (smiles,)

    starting: list[str] = []
    for child in node["children"]:
        starting.extend(aizynth_starting_smiles(child))
    return tuple(starting)


def aizynth_reaction_metadata(node: Mapping[str, Any]) -> tuple[dict[str, Any], ...]:
    """Return reaction metadata records in depth-first route order."""

    if node["type"] == "reaction":
        metadata = node["metadata"]
        if not isinstance(metadata, Mapping):
            raise TypeError("AiZynthFinder reaction metadata must be a mapping.")
        records = [dict(metadata)]
    else:
        records = []

    for child in node.get("children", []):
        records.extend(aizynth_reaction_metadata(child))
    return tuple(records)


def route_from_aizynth_dict(
    node: Mapping[str, Any],
    rule_id_from_reaction_metadata: Callable[[dict[str, Any]], int],
) -> Route:
    """Convert an AiZynthFinder route dict to a Vertsy route.

    Molecules are returned as their SMILES strings. Map the resulting route with
    a codec when a different molecule identity is needed.
    """

    if node["type"] != "mol":
        raise ValueError("AiZynthFinder route root must be a molecule node.")
    return route_from_aizynth_mol(node, rule_id_from_reaction_metadata)


def route_from_aizynth_mol(
    node: Mapping[str, Any],
    rule_id_from_reaction_metadata: Callable[[dict[str, Any]], int],
) -> Route:
    if node["type"] != "mol":
        raise ValueError("AiZynthFinder molecule route node must have type 'mol'.")

    product = node["smiles"]
    if not isinstance(product, str):
        raise TypeError("AiZynthFinder molecule SMILES must be a string.")

    children = tuple(node.get("children", ()))
    if not children:
        return Route(product, None)
    if len(children) != 1 or children[0]["type"] != "reaction":
        raise ValueError(
            "AiZynthFinder molecule route node must have one reaction child."
        )

    reaction = children[0]
    precursor_nodes = tuple(reaction.get("children", ()))
    if any(child["type"] != "mol" for child in precursor_nodes):
        raise ValueError("AiZynthFinder reaction children must be molecule nodes.")

    metadata = reaction["metadata"]
    if not isinstance(metadata, Mapping):
        raise TypeError("AiZynthFinder reaction metadata must be a mapping.")

    rule_id = rule_id_from_reaction_metadata(dict(metadata))
    children = tuple(
        route_from_aizynth_mol(child, rule_id_from_reaction_metadata)
        for child in precursor_nodes
    )
    return Route(product, rule_id, children)


def route_to_aizynth_dict(
    route: Route,
    mol_to_smiles: Callable[[K], str],
    reaction_metadata_from_rule_id: Callable[[int], Mapping[str, Any]],
    target: K | None = None,
    *,
    in_stock: Callable[[K], bool] | None = None,
) -> dict[str, Any]:
    """Convert a Vertsy route to an AiZynthFinder-compatible route dict."""
    if target is not None and target != route_root(route):
        raise ValueError("Tree routes can only be exported from their root product.")
    return aizynth_mol_from_route(
        route,
        mol_to_smiles,
        reaction_metadata_from_rule_id,
        in_stock=in_stock,
    )


def aizynth_mol_from_route(
    route: Route,
    mol_to_smiles: Callable[[K], str],
    reaction_metadata_from_rule_id: Callable[[int], Mapping[str, Any]],
    *,
    in_stock: Callable[[K], bool] | None = None,
) -> dict[str, Any]:
    node: dict[str, Any] = {
        "type": "mol",
        "smiles": mol_to_smiles(route.product),
    }
    if in_stock is not None:
        node["in_stock"] = bool(in_stock(route.product))
    if route.rule is None:
        return node

    node["children"] = [
        {
            "type": "reaction",
            "metadata": dict(reaction_metadata_from_rule_id(route.rule)),
            "children": [
                aizynth_mol_from_route(
                    child,
                    mol_to_smiles,
                    reaction_metadata_from_rule_id,
                    in_stock=in_stock,
                )
                for child in route.precursors
            ],
        }
    ]
    return node


def aizynth_row(
    index: int,
    *,
    target: str,
    search_time: float,
    is_solved: bool,
    routes: Sequence[Route[str]],
    reaction_metadata: Callable[[int], Mapping[str, Any]],
    in_stock: Callable[[str], bool],
    stock_info: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Build one AiZynthFinder ``orient='table'`` row from solved Vertsy routes."""
    trees = [
        route_to_aizynth_dict(
            route,
            lambda smiles: smiles,
            reaction_metadata,
            in_stock=in_stock,
        )
        for route in routes
    ]
    if routes:
        top = routes[0]
        steps = len(forward_steps(top))
        unique_leaves = tuple(dict.fromkeys(aizynth_starting_smiles(trees[0])))
        stocked = [smi for smi in unique_leaves if in_stock(smi)]
        unstocked = [smi for smi in unique_leaves if not in_stock(smi)]
    else:
        steps = 0
        unique_leaves = ()
        stocked = []
        unstocked = [] if is_solved else [target]

    return {
        "index": index,
        "target": target,
        "search_time": float(search_time),
        "is_solved": bool(is_solved),
        "number_of_routes": len(trees),
        "number_of_solved_routes": len(trees) if is_solved else 0,
        "top_score": 0.0,
        "number_of_steps": steps,
        "number_of_precursors": len(unique_leaves),
        "number_of_precursors_in_stock": len(stocked),
        "precursors_in_stock": ", ".join(stocked),
        "precursors_not_in_stock": ", ".join(unstocked),
        "stock_info": (
            {smi: list(notes) for smi, notes in stock_info.items()}
            if stock_info is not None
            else {}
        ),
        "trees": trees,
    }


def aizynth_table_dict(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Wrap AiZynthFinder rows in a ``pandas.read_json(..., orient='table')`` payload."""
    return {
        "schema": AIZYNTH_TABLE_SCHEMA,
        "data": [dict(row) for row in rows],
    }


def open_output_text(path: Path) -> TextIO:
    """Open plain, ``.gz``, or ``.bz2`` UTF-8 output file, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        return cast(TextIO, gzip.open(path, "wt", encoding="utf-8"))
    if path.suffix == ".bz2":
        return cast(TextIO, bz2.open(path, "wt", encoding="utf-8"))
    return path.open("wt", encoding="utf-8")


def write_aizynth_json(path: Path, table: Mapping[str, Any]) -> None:
    """Write an AiZynthFinder ``orient='table'`` JSON file (plain, ``.gz``, or ``.bz2``)."""
    with open_output_text(path) as handle:
        json.dump(table, handle, allow_nan=False)
