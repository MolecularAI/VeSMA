"""Render molecule and reaction SMILES to vector SVG via RDKit.

Used by the Quarto Lua filter (``src/vertsy/quarto/smiles.lua``) to turn plain Markdown
````smiles```` blocks into crisp vector drawings without embedding Python code or starting a
Jupyter kernel inside reports. Requires the optional ``vesma[rdkit]`` dependency.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

__all__ = ["render_smiles_batch", "smiles_to_svg"]


def smiles_to_svg(
    text: str,
    *,
    mol_size: tuple[int, int] = (700, 420),
    rxn_sub_size: tuple[int, int] = (500, 340),
) -> str:
    """Render one molecule SMILES or reaction SMILES (containing ``>>``) to an SVG document."""
    from rdkit import Chem
    from rdkit.Chem import Draw, rdChemReactions

    cleaned = text.strip()
    if not cleaned:
        raise ValueError("empty SMILES string")
    if ">>" in cleaned:
        reaction = rdChemReactions.ReactionFromSmarts(cleaned, useSmiles=True)
        return str(Draw.ReactionToImage(reaction, subImgSize=rxn_sub_size, useSVG=True))
    molecule = Chem.MolFromSmiles(cleaned)
    if molecule is None:
        raise ValueError(f"Invalid SMILES: {cleaned}")
    drawer = Draw.MolDraw2DSVG(*mol_size)
    drawer.DrawMolecule(molecule)
    drawer.FinishDrawing()
    return str(drawer.GetDrawingText())


def render_smiles_batch(
    items: Sequence[str],
    out_dir: Path,
    rel_dir: str,
    *,
    mol_size: tuple[int, int] = (700, 420),
    rxn_sub_size: tuple[int, int] = (500, 340),
) -> dict[str, str]:
    """Render each unique SMILES to a content-hashed SVG file and return relative paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, str] = {}
    for item in items:
        cleaned = item.strip()
        if not cleaned or cleaned in rendered:
            continue
        digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]
        name = f"{digest}.svg"
        target = out_dir / name
        if not target.exists():
            target.write_text(
                smiles_to_svg(cleaned, mol_size=mol_size, rxn_sub_size=rxn_sub_size),
                encoding="utf-8",
            )
        rendered[cleaned] = f"{rel_dir}/{name}"
    return rendered


def main() -> None:
    """Batch JSON protocol on stdin/stdout for the Quarto Lua filter."""
    request = json.loads(sys.stdin.read())
    mapping = render_smiles_batch(
        request["items"],
        Path(request["out_dir"]),
        request["rel_dir"],
    )
    sys.stdout.write(json.dumps(mapping))


if __name__ == "__main__":
    main()
