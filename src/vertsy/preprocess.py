"""Prepare search targets: find duplicates, and run optional probes that change the molecule.

**This module no longer exists to make targets parseable.** It was written because campaign
target 16 -- a protonated ring nitrogen writing its hydrogen as its own atom node -- was refused
by the matcher, and the standing fix was a hand-made normalised copy of the targets outside the
repository. That case now belongs to ``vesma.parsing.reading.fold_explicit_hydrogens``, which
folds a terminal ``[H]`` into its neighbour's hydrogen count during the SMILES reading. The raw
targets file parses in full, with no preprocessing and no RDKit.

What is left here is the work that genuinely does not belong in a matcher, because it is a
judgement about a campaign rather than about a molecule:

* **Duplicates.** Two targets can be written differently and be the same molecule. Worth saying
  before spending a search on each. Identity is decided by the injected :class:`vesma.keyer.Keyer`
  (defaulting to :data:`vesma.keyer.cmol_smiles_keyer`, which needs no RDKit).
* **The free-base probe.** Neutralising a charged target is a different question, not a fix: a
  route to the free base is not a route to the salt. Off by default, and reported when used.

**Targets are not rewritten by default.** ``searched`` is the string the caller supplied unless a
probe was asked for. The keyer is used to *compare* targets, never to replace them -- rewriting a
target for cosmetic reasons would put a molecule in the report that nobody asked about.

This module is not imported by :mod:`vertsy` itself; the optional RDKit helpers
(:func:`canonical_smiles`, :func:`neutralized`) import RDKit lazily when called.
"""

from __future__ import annotations

__all__ = [
    "UNCHANGED",
    "PreparedTarget",
    "canonical_smiles",
    "neutralized",
    "prepare_target",
    "prepare_targets",
]

from dataclasses import dataclass
from typing import Any

from vesma.keyer import Keyer, cmol_smiles_keyer

#: The target was searched exactly as supplied.
UNCHANGED = "none"


@dataclass(frozen=True)
class PreparedTarget:
    """One target as supplied, as searched, and what happened in between.

    :param original: exactly the string the caller provided, never rewritten.
    :param searched: what the search runs on.
    :param note: provenance for the report.
    :param duplicate_of: 1-based index of the earlier target this one became identical to after
        preparation, or ``None``. Two inputs can be written differently and prepare to the same
        molecule, which is worth saying rather than searching twice.
    """

    original: str
    searched: str
    note: str
    duplicate_of: int | None = None

    @property
    def changed(self) -> bool:
        return self.searched != self.original


def canonical_smiles(smiles: str) -> str:
    """``smiles`` in RDKit's canonical isomeric form (requires the ``rdkit`` extra).

    Isomeric deliberately: ``vesma.keyer.rdkit_token_from_smiles`` writes
    ``isomericSmiles=False`` because it builds identity keys, and dropping stereochemistry from a
    *target* would search for a different molecule.

    Raises on unparseable input rather than passing it through, so a bad target is named here
    instead of surfacing as an empty result after a long search.
    """
    from rdkit import Chem

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"target is not parseable as SMILES: {smiles!r}")

    return Chem.MolToSmiles(molecule)


def neutralized(smiles: str) -> str:
    """``smiles`` with chargeable atoms returned to their neutral form (requires ``rdkit``).

    Separate from :func:`prepare_target`'s default path and never applied automatically, because
    unlike keying this *changes the molecule*: a route to the free base is not a route to the
    salt. It is offered as a probe worth running deliberately, and its result has to be reported
    as the different question it is.

    It also cannot rescue every charged target: a quaternary ammonium and a dissociated salt have
    no neutral form and come back unchanged.
    """
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize

    molecule = Chem.MolFromSmiles(smiles)

    if molecule is None:
        raise ValueError(f"target is not parseable as SMILES: {smiles!r}")

    return Chem.MolToSmiles(rdMolStandardize.Uncharger().uncharge(molecule))


def prepare_target(
    smiles: str,
    *,
    keyer: Keyer[Any, Any] = cmol_smiles_keyer,
    neutralize: bool = False,
) -> PreparedTarget:
    """One target prepared for search, carrying a note about what was done.

    Returns the target untouched unless a probe was asked for. ``keyer.from_smiles`` is still
    called on the unchanged path, so an unparseable target is named here rather than after a
    long search -- and its result is discarded.

    :param keyer: identity codec used to validate parseability and detect whether a probe changed
        the molecule. Defaults to :data:`vesma.keyer.cmol_smiles_keyer` (no RDKit required).
    :param neutralize: run the RDKit free-base probe. Off by default; see :func:`neutralized`.
    """
    original_key = keyer.from_smiles(smiles)

    if not neutralize:
        return PreparedTarget(original=smiles, searched=smiles, note=UNCHANGED)

    searched = neutralized(smiles)

    if keyer.from_smiles(searched) == original_key:
        return PreparedTarget(original=smiles, searched=smiles, note=UNCHANGED)

    return PreparedTarget(
        original=smiles,
        searched=searched,
        note="RDKit Uncharger free-base probe; routes are to the neutral form",
    )


def prepare_targets(
    smiles: tuple[str, ...],
    *,
    keyer: Keyer[Any, Any] = cmol_smiles_keyer,
    neutralize: bool = False,
) -> tuple[PreparedTarget, ...]:
    """Prepare a target list, flagging any that collapse onto an earlier one under ``keyer``.

    Duplicates are reported rather than removed. The caller decides whether to reuse the earlier
    result, and a silently shortened list would make every downstream index -- report filenames,
    ``targets.jsonl`` line numbers -- disagree with the input file.
    """
    prepared: list[PreparedTarget] = []
    first_seen: dict[Any, int] = {}

    for index, text in enumerate(smiles, start=1):
        target = prepare_target(text, keyer=keyer, neutralize=neutralize)
        # Compared by key and kept verbatim: two targets are duplicates when they are the
        # same molecule under the chosen keyer, not when they are the same string.
        target_key = keyer.from_smiles(target.searched)
        earlier = first_seen.get(target_key)

        if earlier is None:
            first_seen[target_key] = index
            prepared.append(target)
            continue

        duplicate = f"duplicate of target {earlier}"
        prepared.append(
            PreparedTarget(
                original=target.original,
                searched=target.searched,
                note=(
                    duplicate
                    if target.note == UNCHANGED
                    else f"{target.note}; {duplicate}"
                ),
                duplicate_of=earlier,
            )
        )

    return tuple(prepared)
