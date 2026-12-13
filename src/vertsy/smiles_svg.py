"""Render molecule and reaction SMILES to publication-style vector SVG via RDKit.

Produces monochrome ACS-inspired depictions with CoordGen 2D coordinates and a uniform C-C
bond length across all molecules and reactions. Used by the Quarto Lua filter
(``src/vertsy/quarto/smiles.lua``) to turn plain Markdown ````smiles```` blocks into crisp
vector drawings without embedding Python code or starting a Jupyter kernel inside reports.
Requires the optional ``vesma[rdkit]`` dependency.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "DEFAULT_STYLE",
    "DepictionStyle",
    "SvgFragment",
    "compose_molecule_svg",
    "compose_reaction_svg",
    "draw_molecule_fragment",
    "parse_reaction_smiles",
    "render_smiles_batch",
    "smiles_to_svg",
]

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

# Internal RDKit drawing geometry matching the publication figures (paper2):
# draw in a high-precision internal coordinate space (48 units per C-C bond) so RDKit's
# integer fixedFontSize and 0.1-unit SVG rounding stay crisp, then scale to physical points
# on the outer <svg width="...pt" height="...pt"> element.
INTERNAL_BOND_PX = 48.0
ACS_BOND_PT = 14.4
INTERNAL_SCALE = INTERNAL_BOND_PX / ACS_BOND_PT
INTERNAL_FONT_PX = max(12, int(round(10.0 * INTERNAL_SCALE)))
INTERNAL_BOND_WIDTH_PX = round(0.95 * INTERNAL_SCALE, 2)
MULTIPLE_BOND_OFFSET = 0.18
MOL_PAD_PX = 8.0
PLUS_WIDTH_PX = 64.0
PLUS_ARM_PX = 13.0
ARROW_WIDTH_PX = 124.0
ARROW_INSET_PX = 18.0
ARROW_HEAD_LEN_PX = 14.0
ARROW_HEAD_HALF_PX = 7.0
AGENT_GAP_PX = 12.0
MARGIN_X_PX = 14.0
MARGIN_Y_PX = 10.0

CACHE_VERSION = "v2-acs-bw"

PATH_TOKEN_RE = re.compile(r"[A-Za-z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
STROKE_WIDTH_RE = re.compile(r"stroke-width\s*:\s*([0-9.]+)")


@dataclass(frozen=True)
class DepictionStyle:
    """Publication-style depiction parameters at a uniform physical C-C bond length."""

    bond_pt: float = 10.8
    monochrome: bool = True
    prefer_coordgen: bool = True
    explicit_methyl_max_heavy: int = 2

    def __post_init__(self) -> None:
        if not math.isfinite(self.bond_pt) or self.bond_pt <= 0.0:
            raise ValueError(
                f"bond_pt must be a finite positive number, got {self.bond_pt!r}."
            )


DEFAULT_STYLE = DepictionStyle()


@dataclass(frozen=True)
class SvgFragment:
    """Tightly bounded vector primitives in internal RDKit SVG coordinate space."""

    elements: tuple[ET.Element, ...]
    min_x: float
    min_y: float
    width: float
    height: float


def svg_tag(name: str) -> str:
    return f"{{{SVG_NS}}}{name}"


def local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def element_stroke_pad(element: ET.Element) -> float:
    """Half the stroke width if stroked, so tight crops never clip bond caps."""
    style = element.attrib.get("style", "")
    match = STROKE_WIDTH_RE.search(style)
    if match:
        return 0.5 * float(match.group(1))
    width_attr = element.attrib.get("stroke-width")
    if width_attr:
        return 0.5 * float(width_attr.removesuffix("px"))
    return 0.0


def path_bounds(d: str) -> tuple[float, float, float, float] | None:
    """Compute a tight bounding box (min_x, min_y, max_x, max_y) for an SVG path."""
    tokens = PATH_TOKEN_RE.findall(d)
    if not tokens:
        return None

    xs: list[float] = []
    ys: list[float] = []
    cx = cy = sx = sy = 0.0
    cmd = ""
    i = 0

    def record(x: float, y: float) -> None:
        xs.append(x)
        ys.append(y)

    while i < len(tokens):
        token = tokens[i]
        if token.isalpha():
            cmd = token
            i += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
            continue

        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "m":
                x, y = cx + x, cy + y
            cx, cy = sx, sy = x, y
            record(cx, cy)
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l", "T", "t"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd.islower():
                x, y = cx + x, cy + y
            cx, cy = x, y
            record(cx, cy)
        elif cmd in ("H", "h"):
            x = float(tokens[i])
            i += 1
            cx = cx + x if cmd == "h" else x
            record(cx, cy)
        elif cmd in ("V", "v"):
            y = float(tokens[i])
            i += 1
            cy = cy + y if cmd == "v" else y
            record(cx, cy)
        elif cmd in ("Q", "q", "S", "s"):
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x, y = float(tokens[i + 2]), float(tokens[i + 3])
            i += 4
            if cmd.islower():
                x1, y1 = cx + x1, cy + y1
                x, y = cx + x, cy + y
            record(x1, y1)
            cx, cy = x, y
            record(cx, cy)
        elif cmd in ("C", "c"):
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x, y = float(tokens[i + 4]), float(tokens[i + 5])
            i += 6
            if cmd == "c":
                x1, y1 = cx + x1, cy + y1
                x2, y2 = cx + x2, cy + y2
                x, y = cx + x, cy + y
            record(x1, y1)
            record(x2, y2)
            cx, cy = x, y
            record(cx, cy)
        elif cmd in ("A", "a"):
            rx, ry = abs(float(tokens[i])), abs(float(tokens[i + 1]))
            x, y = float(tokens[i + 5]), float(tokens[i + 6])
            i += 7
            if cmd == "a":
                x, y = cx + x, cy + y
            record(cx - rx, cy - ry)
            record(cx + rx, cy + ry)
            record(x - rx, y - ry)
            record(x + rx, y + ry)
            cx, cy = x, y
            record(cx, cy)
        else:
            raise ValueError(f"Unsupported SVG path command: {cmd!r}")

    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def element_bounds(element: ET.Element) -> tuple[float, float, float, float] | None:
    """Return (min_x, min_y, max_x, max_y) for one SVG primitive element."""
    tag = local_tag(element.tag)
    pad = element_stroke_pad(element)
    bounds: tuple[float, float, float, float] | None = None

    if tag == "path":
        bounds = path_bounds(element.attrib.get("d", ""))
    elif tag == "line":
        x1 = float(element.attrib["x1"])
        y1 = float(element.attrib["y1"])
        x2 = float(element.attrib["x2"])
        y2 = float(element.attrib["y2"])
        bounds = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
    elif tag == "rect":
        x = float(element.attrib.get("x", 0.0))
        y = float(element.attrib.get("y", 0.0))
        w = float(element.attrib["width"])
        h = float(element.attrib["height"])
        bounds = (x, y, x + w, y + h)
    elif tag == "circle":
        cx = float(element.attrib["cx"])
        cy = float(element.attrib["cy"])
        r = float(element.attrib["r"])
        bounds = (cx - r, cy - r, cx + r, cy + r)
    elif tag == "ellipse":
        cx = float(element.attrib["cx"])
        cy = float(element.attrib["cy"])
        rx = float(element.attrib["rx"])
        ry = float(element.attrib["ry"])
        bounds = (cx - rx, cy - ry, cx + rx, cy + ry)
    elif tag in ("polygon", "polyline"):
        nums = [float(v) for v in NUMBER_RE.findall(element.attrib.get("points", ""))]
        if nums:
            xs = nums[0::2]
            ys = nums[1::2]
            bounds = (min(xs), min(ys), max(xs), max(ys))
    elif tag == "g":
        child_boxes = [
            box for child in element if (box := element_bounds(child)) is not None
        ]
        if child_boxes:
            return (
                min(b[0] for b in child_boxes),
                min(b[1] for b in child_boxes),
                max(b[2] for b in child_boxes),
                max(b[3] for b in child_boxes),
            )

    if bounds is None:
        return None
    x0, y0, x1, y1 = bounds
    return x0 - pad, y0 - pad, x1 + pad, y1 + pad


def draw_molecule_fragment(
    smiles: str,
    style: DepictionStyle = DEFAULT_STYLE,
) -> SvgFragment:
    """Render one molecule SMILES to a tightly cropped SVG fragment at fixed bond scale."""
    from rdkit import Chem
    from rdkit.Chem import rdDepictor
    from rdkit.Chem.Draw import rdMolDraw2D

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid SMILES: {smiles}")

    previous_coordgen = rdDepictor.GetPreferCoordGen()
    try:
        rdDepictor.SetPreferCoordGen(style.prefer_coordgen)
        rdDepictor.Compute2DCoords(mol)
    finally:
        rdDepictor.SetPreferCoordGen(previous_coordgen)

    mol = rdMolDraw2D.PrepareMolForDrawing(mol)
    conformer = mol.GetConformer()
    positions = [conformer.GetAtomPosition(i) for i in range(mol.GetNumAtoms())]
    span_x = max(p.x for p in positions) - min(p.x for p in positions)
    span_y = max(p.y for p in positions) - min(p.y for p in positions)
    canvas_w = max(1400, int(math.ceil((span_x + 10.0) * INTERNAL_BOND_PX)))
    canvas_h = max(900, int(math.ceil((span_y + 10.0) * INTERNAL_BOND_PX)))

    drawer = rdMolDraw2D.MolDraw2DSVG(canvas_w, canvas_h)
    opts = drawer.drawOptions()
    if style.monochrome:
        opts.useBWAtomPalette()
    opts.clearBackground = False
    opts.fixedBondLength = INTERNAL_BOND_PX
    opts.fixedFontSize = INTERNAL_FONT_PX
    opts.bondLineWidth = INTERNAL_BOND_WIDTH_PX
    opts.multipleBondOffset = MULTIPLE_BOND_OFFSET
    opts.padding = 0.04
    opts.comicMode = False
    if mol.GetNumHeavyAtoms() <= style.explicit_methyl_max_heavy:
        opts.explicitMethyl = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()

    root = ET.fromstring(drawer.GetDrawingText())
    elements = tuple(root)
    boxes = [box for el in elements if (box := element_bounds(el)) is not None]
    if not boxes:
        raise ValueError(f"RDKit produced no drawable SVG primitives for {smiles!r}.")

    min_x = min(b[0] for b in boxes) - MOL_PAD_PX
    min_y = min(b[1] for b in boxes) - MOL_PAD_PX
    max_x = max(b[2] for b in boxes) + MOL_PAD_PX
    max_y = max(b[3] for b in boxes) + MOL_PAD_PX
    return SvgFragment(
        elements=elements,
        min_x=min_x,
        min_y=min_y,
        width=max_x - min_x,
        height=max_y - min_y,
    )


def place_fragment(
    parent: ET.Element,
    fragment: SvgFragment,
    x: float,
    y: float,
) -> None:
    """Append a copy of ``fragment`` into ``parent`` with its top-left corner at ``(x, y)``."""
    dx = x - fragment.min_x
    dy = y - fragment.min_y
    group = ET.SubElement(
        parent,
        svg_tag("g"),
        {"transform": f"translate({dx:.2f},{dy:.2f})"},
    )
    for child in fragment.elements:
        group.append(copy.deepcopy(child))


def place_row(
    parent: ET.Element,
    fragments: Sequence[SvgFragment],
    start_x: float,
    mid_y: float,
) -> float:
    """Place ``fragments`` left-to-right centered on ``mid_y`` with ``+`` signs; return right x."""
    cursor_x = start_x
    for idx, frag in enumerate(fragments):
        if idx > 0:
            add_plus(parent, cursor_x + 0.5 * PLUS_WIDTH_PX, mid_y)
            cursor_x += PLUS_WIDTH_PX
        place_fragment(parent, frag, cursor_x, mid_y - 0.5 * frag.height)
        cursor_x += frag.width
    return cursor_x


def add_plus(parent: ET.Element, cx: float, cy: float) -> None:
    stroke = f"{INTERNAL_BOND_WIDTH_PX:.2f}"
    ET.SubElement(
        parent,
        svg_tag("line"),
        {
            "x1": f"{cx - PLUS_ARM_PX:.2f}",
            "y1": f"{cy:.2f}",
            "x2": f"{cx + PLUS_ARM_PX:.2f}",
            "y2": f"{cy:.2f}",
            "stroke": "#000000",
            "stroke-width": stroke,
            "stroke-linecap": "butt",
        },
    )
    ET.SubElement(
        parent,
        svg_tag("line"),
        {
            "x1": f"{cx:.2f}",
            "y1": f"{cy - PLUS_ARM_PX:.2f}",
            "x2": f"{cx:.2f}",
            "y2": f"{cy + PLUS_ARM_PX:.2f}",
            "stroke": "#000000",
            "stroke-width": stroke,
            "stroke-linecap": "butt",
        },
    )


def add_arrow(parent: ET.Element, x0: float, x1: float, cy: float) -> None:
    shaft_end = x1 - ARROW_HEAD_LEN_PX
    ET.SubElement(
        parent,
        svg_tag("line"),
        {
            "x1": f"{x0:.2f}",
            "y1": f"{cy:.2f}",
            "x2": f"{shaft_end:.2f}",
            "y2": f"{cy:.2f}",
            "stroke": "#000000",
            "stroke-width": f"{INTERNAL_BOND_WIDTH_PX:.2f}",
            "stroke-linecap": "butt",
        },
    )
    ET.SubElement(
        parent,
        svg_tag("polygon"),
        {
            "points": (
                f"{x1:.2f},{cy:.2f} "
                f"{shaft_end:.2f},{cy - ARROW_HEAD_HALF_PX:.2f} "
                f"{shaft_end:.2f},{cy + ARROW_HEAD_HALF_PX:.2f}"
            ),
            "fill": "#000000",
        },
    )


def svg_canvas(
    canvas_w: float,
    canvas_h: float,
    style: DepictionStyle,
) -> ET.Element:
    """Create the root ``<svg>`` sized in physical points so C-C bond length equals ``style.bond_pt``."""
    pt_per_unit = style.bond_pt / INTERNAL_BOND_PX
    width_pt = canvas_w * pt_per_unit
    height_pt = canvas_h * pt_per_unit
    root = ET.Element(
        svg_tag("svg"),
        {
            "version": "1.1",
            "width": f"{width_pt:.2f}pt",
            "height": f"{height_pt:.2f}pt",
            "viewBox": f"0 0 {canvas_w:.1f} {canvas_h:.1f}",
        },
    )
    ET.SubElement(
        root,
        svg_tag("rect"),
        {
            "x": "0",
            "y": "0",
            "width": f"{canvas_w:.1f}",
            "height": f"{canvas_h:.1f}",
            "fill": "#FFFFFF",
        },
    )
    return root


def compose_molecule_svg(
    fragment: SvgFragment,
    style: DepictionStyle = DEFAULT_STYLE,
) -> str:
    """Wrap one molecule fragment into a standalone SVG sized in physical points."""
    canvas_w = fragment.width + 2.0 * MARGIN_X_PX
    canvas_h = fragment.height + 2.0 * MARGIN_Y_PX
    root = svg_canvas(canvas_w, canvas_h, style)
    place_fragment(root, fragment, MARGIN_X_PX, MARGIN_Y_PX)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def row_width(fragments: Sequence[SvgFragment]) -> float:
    return (
        sum(frag.width for frag in fragments)
        + max(0, len(fragments) - 1) * PLUS_WIDTH_PX
    )


def compose_reaction_svg(
    reactants: Sequence[SvgFragment],
    products: Sequence[SvgFragment],
    agents: Sequence[SvgFragment] = (),
    style: DepictionStyle = DEFAULT_STYLE,
) -> str:
    """Compose reactants, optional agents above the arrow, and products at uniform bond scale."""
    reactants_w = row_width(reactants)
    products_w = row_width(products)
    agents_w = row_width(agents) if agents else 0.0
    arrow_span = max(
        ARROW_WIDTH_PX,
        agents_w + 2.0 * ARROW_INSET_PX + 24.0 if agents else ARROW_WIDTH_PX,
    )

    main_h = max(
        [
            *(frag.height for frag in reactants),
            *(frag.height for frag in products),
            2.0 * ARROW_HEAD_HALF_PX + 12.0,
        ]
    )
    main_half_h = 0.5 * main_h
    if agents:
        agents_h = max(frag.height for frag in agents)
        top_half_h = max(
            main_half_h,
            ARROW_HEAD_HALF_PX + AGENT_GAP_PX + agents_h,
        )
    else:
        agents_h = 0.0
        top_half_h = main_half_h

    canvas_w = reactants_w + arrow_span + products_w + 2.0 * MARGIN_X_PX
    mid_y = MARGIN_Y_PX + top_half_h
    canvas_h = mid_y + main_half_h + MARGIN_Y_PX

    root = svg_canvas(canvas_w, canvas_h, style)
    cursor_x = place_row(root, reactants, MARGIN_X_PX, mid_y)

    arrow_x0 = cursor_x + ARROW_INSET_PX
    arrow_x1 = cursor_x + arrow_span - ARROW_INSET_PX
    add_arrow(root, arrow_x0, arrow_x1, mid_y)

    if agents:
        agent_x = cursor_x + 0.5 * (arrow_span - agents_w)
        agent_mid_y = mid_y - ARROW_HEAD_HALF_PX - AGENT_GAP_PX - 0.5 * agents_h
        place_row(root, agents, agent_x, agent_mid_y)

    place_row(root, products, cursor_x + arrow_span, mid_y)
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def parse_reaction_smiles(
    text: str,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Split a Daylight reaction SMILES (``reactants>agents>products``) into component SMILES."""
    parts = text.split(">")
    if len(parts) != 3:
        raise ValueError(f"Invalid reaction SMILES: {text}")
    reactant_str, agent_str, product_str = (part.strip() for part in parts)
    if not reactant_str or not product_str:
        raise ValueError(f"Invalid reaction SMILES: {text}")

    reactants = tuple(reactant_str.split("."))
    products = tuple(product_str.split("."))
    agents = tuple(agent_str.split(".")) if agent_str else ()
    if any(not piece for piece in (*reactants, *agents, *products)):
        raise ValueError(f"Invalid reaction SMILES: {text}")
    return reactants, agents, products


def smiles_to_svg(
    text: str,
    *,
    style: DepictionStyle = DEFAULT_STYLE,
) -> str:
    """Render one molecule SMILES or reaction SMILES to a publication-style vector SVG."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("empty SMILES string")
    if ">" in cleaned:
        reactants, agents, products = parse_reaction_smiles(cleaned)
        return compose_reaction_svg(
            tuple(draw_molecule_fragment(smi, style) for smi in reactants),
            tuple(draw_molecule_fragment(smi, style) for smi in products),
            tuple(draw_molecule_fragment(smi, style) for smi in agents),
            style=style,
        )
    return compose_molecule_svg(draw_molecule_fragment(cleaned, style), style=style)


def cache_digest(cleaned: str, style: DepictionStyle) -> str:
    """Content-and-style hash so style changes never reuse stale cached SVGs."""
    payload = (
        f"{CACHE_VERSION}:{style.bond_pt:.4f}:{int(style.monochrome)}:"
        f"{int(style.prefer_coordgen)}:{style.explicit_methyl_max_heavy}:{cleaned}"
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def render_smiles_batch(
    items: Sequence[str],
    out_dir: Path,
    rel_dir: str,
    *,
    style: DepictionStyle = DEFAULT_STYLE,
) -> dict[str, str]:
    """Render each unique SMILES to a content-hashed SVG file and return relative paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: dict[str, str] = {}
    for item in items:
        cleaned = item.strip()
        if not cleaned or cleaned in rendered:
            continue
        name = f"{cache_digest(cleaned, style)}.svg"
        target = out_dir / name
        if not target.exists():
            target.write_text(smiles_to_svg(cleaned, style=style), encoding="utf-8")
        rendered[cleaned] = f"{rel_dir}/{name}"
    return rendered


def main() -> None:
    """Batch JSON protocol on stdin/stdout for the Quarto Lua filter."""
    request = json.loads(sys.stdin.read())
    bond_pt = request.get("bond_pt")
    style = (
        DepictionStyle(bond_pt=float(bond_pt)) if bond_pt is not None else DEFAULT_STYLE
    )
    mapping = render_smiles_batch(
        request["items"],
        Path(request["out_dir"]),
        request["rel_dir"],
        style=style,
    )
    sys.stdout.write(json.dumps(mapping))


if __name__ == "__main__":
    main()
