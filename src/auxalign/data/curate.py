# Ported from ../MolTTT/molttt/data/preprocessing.py (MoleculeStandardizer, the FAILURE_* reason
# vocabulary, resolve_duplicates) and ../chembl_curation/ChEMBL_MTL/src/data_utils.py
# (ChargeParent -> RemoveStereochemistry -> one canonical key per structure) @ 2026-08-15.
# Divergences:
#   1. The try/except is per row. Both sources wrap a whole list comprehension, so a single bad
#      molecule silently voids the entire output column.
#   2. A fragment audit runs BEFORE any standardizer. `ChargeParent` does not reject inorganics or
#      organometallics — it turns [Cr].[F].[F].[F] into [Cr], O.[K].[Li].[Ti] into water, cisplatin
#      into ammonia and ferrocene into cyclopentadiene, each still carrying its measured label.
#   3. `LargestFragmentChooser` is never relied on to pick the parent (its `preferOrganic` default
#      is False, and it breaks ties by internal ordering).
#   4. Duplicate groups are mean-collapsed only when they agree within the endpoint's noise floor;
#      MolTTT averages unconditionally, which manufactures a label for a 6-log-unit disagreement.
#   5. The dedup key is the canonical SMILES, not the InChIKey. Stereo is already stripped, so the
#      SMILES is exactly as discriminating, and it is literally the string the featurizer consumes.
"""Molecular structure curation: the step between a raw source file and a featurized endpoint.

Nothing upstream of this module guarantees that two rows describing the same molecule look the same,
or that a row describes a molecule at all. AqSolDB ships 367 rows with no organic fragment, 158
whose metal *is* the substance, and enough salt/stereoisomer pairs that **9% of its random-split
test fold is a structure already present in train** (11% on Caco-2) — invisible to a featurizer that
sees neither counterions nor chirality.

Curation is a recorded axis, not a silent default: ``version="raw"`` reproduces the historical
behaviour exactly (and makes no RDKit call), ``version="v1"`` is the pipeline below. Every dropped
row carries one reason from :data:`REASONS`, and :func:`curate_arrays` accounts for every input row
in its ``stats`` — a hole in a dataset must be as visible as a hole in a ladder table.

The v1 pipeline, in an order that is load-bearing:

1. parse; reject ``unparseable``
2. split into fragments. An *organic parent* has >=1 carbon and all elements in
   :data:`ORGANIC_ELEMENTS`. No organic parent -> ``no_organic_parent``.
3. parent = largest organic fragment, ties broken on canonical SMILES so the choice is deterministic
4. every discarded fragment must lie in :data:`COUNTERION_ELEMENTS`, else
   ``metal_or_exotic_counterion``. This is what separates sodium acetate (keep, strip the Na) from
   ferrocene (reject — the iron is the compound, not a spectator ion).
5. ``rdMolStandardize.ChargeParent`` on the parent, where the fragment chooser is now a no-op
6. ``RemoveStereochemistry`` — our featurizers are chirality-blind (``GetMorganGenerator`` defaults
   to ``includeChirality=False``, ``MurckoScaffoldSmiles`` is called with it False), so enantiomers
   are duplicate *inputs* carrying different labels. Stripping makes that visible to the dedup step
   instead of leaving it as noise plus leakage.
7. canonical SMILES; group on it; collapse to the mean when the group agrees within ``spread_max``,
   drop the whole group otherwise (``label_conflict``).

Tautomers are deliberately *not* canonicalized: neither reference pipeline does it, and RDKit's
``TautomerEnumerator`` has documented chirality-loss and non-idempotency problems. That is a ``v2``
question, and the version axis is exactly the mechanism for asking it.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
import rdkit
from rdkit import Chem, RDLogger
from rdkit.Chem import GetPeriodicTable
from rdkit.Chem.MolStandardize import rdMolStandardize

from ..models.graph import ELEMENTS as _GRAPH_ELEMENTS
from .featurize import CACHE_DIR

RDLogger.DisableLog("rdApp.*")  # failures are reported through `reasons`, not the C++ logger

CURATIONS = ("raw", "v1")
CURATION_DEFAULT = "v1"

_PT = GetPeriodicTable()

# The D-MPNN's own element vocabulary (models/graph.py) plus hydrogen. **Derived, never retyped.**
# Anything outside this set collapses into that encoder's single "other" one-hot slot, so the graph
# model cannot tell a chromium from a platinum. Deriving the filter from the vocabulary keeps the
# fingerprint path and the graph path on the same molecule set — in a repo whose subject is
# comparing encoders, an endpoint whose membership depends on the encoder would be a confound.
ORGANIC_ELEMENTS = frozenset({"H"} | {_PT.GetElementSymbol(z) for z in _GRAPH_ELEMENTS})

# Counterions whose salts are conventionally treated as interchangeable with the free acid.
# Zn/Ba/Al are deliberately absent: AqSolDB holds the same carboxylate as both its zinc and its
# barium salt with logS differing by 1.84 log units, so those are different substances, not a salt
# to be stripped. Admitting them would retain 72 more AqSolDB rows at the cost of that distinction.
COUNTERION_ELEMENTS = ORGANIC_ELEMENTS | frozenset({"Li", "Na", "K", "Mg", "Ca"})

# Max within-group range (max - min) tolerated before the group is dropped, in the endpoint's OWN
# label units. Every registered endpoint is a log quantity — logS, logD, log Papp, log(1/LD50),
# log10 clearance — so 1.0 is one log unit throughout, roughly the cross-source noise floor Landrum
# & Riniker measured for ChEMBL activities. A future non-log target must set its own.
DUP_SPREAD_MAX = 1.0

# Two, not three, and the difference is not cosmetic. This filter originally guarded against
# `ChargeParent` returning a single atom (`[Cr]`, or the `Cl` of NaCl) — but the fragment audit in
# `standardize_one` now rejects those upstream as `no_organic_parent`, so everything reaching here
# is already a carbon-bearing organic molecule. At 3 the filter only truncated the small end of the
# distribution, which for solubility is the *most soluble* end: it removed methanol (logS +1.57, the
# highest-solubility compound in ESOL) along with ethane, ethylene, acetylene and the methyl halides.
# 2 keeps those and excludes only lone atoms, for which the D-MPNN has no bond to pass a message
# along — the one case where the graph encoder's representation is genuinely degenerate.
MIN_HEAVY_ATOMS = 2

# Controlled vocabulary. Every dropped row carries exactly one of these, and `stats` reports all of
# them with a zero count when unused, so a table over endpoints has a stable column set.
REASON_UNPARSEABLE = "unparseable"
REASON_NONFINITE_LABEL = "nonfinite_label"
REASON_NO_ORGANIC_PARENT = "no_organic_parent"
REASON_METAL_COUNTERION = "metal_or_exotic_counterion"
REASON_STANDARDIZATION_ERROR = "standardization_error"
REASON_EMPTY_AFTER_STANDARDIZE = "empty_after_standardize"
REASON_TOO_SMALL = "too_small"
REASON_LABEL_CONFLICT = "label_conflict"

REASONS = (
    REASON_UNPARSEABLE,
    REASON_NONFINITE_LABEL,
    REASON_NO_ORGANIC_PARENT,
    REASON_METAL_COUNTERION,
    REASON_STANDARDIZATION_ERROR,
    REASON_EMPTY_AFTER_STANDARDIZE,
    REASON_TOO_SMALL,
    REASON_LABEL_CONFLICT,
)


# --------------------------------------------------------------------------- #
# Single-molecule standardization
# --------------------------------------------------------------------------- #
def _elements(mol) -> set[str]:
    return {a.GetSymbol() for a in mol.GetAtoms()}


def _is_organic_parent(frag) -> bool:
    """A fragment that could be the compound of interest: carbon-bearing and fully whitelisted."""
    els = _elements(frag)
    return "C" in els and els <= ORGANIC_ELEMENTS


def standardize_one(smiles: str, *, min_heavy: int = MIN_HEAVY_ATOMS):
    """Standardize one SMILES. Returns ``(canonical_smiles, None)`` or ``(None, reason)``.

    Never raises: every RDKit failure mode is mapped to a :data:`REASONS` entry, because one
    malformed row in a 10k-molecule file must not take the other 9999 down with it.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None, REASON_UNPARSEABLE
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, REASON_UNPARSEABLE

    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception:  # noqa: BLE001 — RDKit raises several concrete types here
        return None, REASON_STANDARDIZATION_ERROR

    parents = [f for f in frags if _is_organic_parent(f)]
    if not parents:
        # No organic fragment at all: inorganic salts, cisplatin, tetrabutyltin (its Sn is bonded,
        # so the whole molecule is one non-whitelisted fragment).
        return None, REASON_NO_ORGANIC_PARENT

    # Tie-break on canonical SMILES, not fragment order, so the choice does not depend on how the
    # source file happened to write the molecule.
    parent = max(parents, key=lambda f: (f.GetNumHeavyAtoms(), Chem.MolToSmiles(f)))
    parent_smiles = Chem.MolToSmiles(parent)

    # Everything we are about to discard must be a spectator ion. A bond-based metal test is not
    # enough here: ferrocene's Fe(2+) carries no bonds at all, so it would pass and the molecule
    # would be silently reduced to cyclopentadiene.
    seen_parent = False
    for frag in frags:
        if not seen_parent and Chem.MolToSmiles(frag) == parent_smiles:
            seen_parent = True
            continue
        if not _elements(frag) <= COUNTERION_ELEMENTS:
            return None, REASON_METAL_COUNTERION

    try:
        std = rdMolStandardize.ChargeParent(parent)
    except Exception:  # noqa: BLE001
        return None, REASON_STANDARDIZATION_ERROR
    if std is None or std.GetNumHeavyAtoms() == 0:
        return None, REASON_EMPTY_AFTER_STANDARDIZE

    Chem.RemoveStereochemistry(std)
    if std.GetNumHeavyAtoms() < min_heavy:
        return None, REASON_TOO_SMALL

    try:
        return Chem.MolToSmiles(std), None
    except Exception:  # noqa: BLE001
        return None, REASON_STANDARDIZATION_ERROR


def curate_smiles(
    smiles_list, *, version: str = CURATION_DEFAULT, min_heavy: int = MIN_HEAVY_ATOMS
):
    """Structure-only pass. Returns ``(curated_or_None per row, reason_or_None per row)``.

    Used by `esol_delaney_exact`, whose target is *computed from* the structure and so must be
    computed from the curated one — otherwise the target describes a molecule that is no longer in
    the dataset and Gate 0a fails for a reason unrelated to the instrument.
    """
    _check_version(version)
    smiles_list = list(smiles_list)
    if version == "raw":
        return list(smiles_list), [None] * len(smiles_list)
    out, reasons = [], []
    for smi in smiles_list:
        curated, why = standardize_one(smi, min_heavy=min_heavy)
        out.append(curated)
        reasons.append(why)
    return out, reasons


# --------------------------------------------------------------------------- #
# Whole-dataset curation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CurationResult:
    """Curated molecules plus the full account of what happened to the rows that are gone."""

    smiles: list[str]  # (M,) canonical, stereo-free — exactly what the featurizer sees
    y: np.ndarray  # (M,) float64, group means where merged
    keep: np.ndarray  # (M,) representative raw row index per output row
    n_members: np.ndarray  # (M,) int, rows merged into each output row
    spread: np.ndarray  # (M,) float, max-min within group (0.0 for singletons)
    was_multicomponent: np.ndarray  # (M,) bool, input had >1 fragment
    reasons: list  # (N,) per RAW row; None where the row survived
    version: str
    stats: dict = field(compare=False)


def _check_version(version: str) -> None:
    if version not in CURATIONS:
        raise ValueError(f"unknown curation {version!r}; have {list(CURATIONS)}")


def _empty_stats(version: str, n_raw: int) -> dict:
    return {
        "curation": version,
        "rdkit": rdkit.__version__,
        "n_raw": n_raw,
        "n_rejected": 0,
        "rejected_by_reason": dict.fromkeys(REASONS, 0),
        "n_groups": n_raw,
        "n_duplicate_groups": 0,
        "n_merged_rows": 0,
        "n_conflict_groups": 0,
        "n_dropped_conflict": 0,
        "n_multicomponent": 0,
        "median_spread": 0.0,
        "max_spread_kept": 0.0,
        "spread_max": DUP_SPREAD_MAX,
        "n_out": n_raw,
    }


def _raw_result(smiles_list: list[str], y: np.ndarray) -> CurationResult:
    n = len(smiles_list)
    return CurationResult(
        smiles=list(smiles_list),
        y=np.asarray(y, dtype=np.float64),
        keep=np.arange(n),
        n_members=np.ones(n, dtype=int),
        spread=np.zeros(n, dtype=float),
        was_multicomponent=np.zeros(n, dtype=bool),
        reasons=[None] * n,
        version="raw",
        stats=_empty_stats("raw", n),
    )


def curate_arrays(
    name: str,
    smiles_list,
    y,
    *,
    version: str = CURATION_DEFAULT,
    spread_max: float = DUP_SPREAD_MAX,
    min_heavy: int = MIN_HEAVY_ATOMS,
    cache: bool = True,
) -> CurationResult:
    """Standardize, reject, and resolve duplicate labels for a whole endpoint.

    ``version="raw"`` is a pure identity path and touches RDKit not at all, so an endpoint pinned to
    it is bitwise what it was before this module existed.
    """
    _check_version(version)
    smiles_list = list(smiles_list)
    y = np.asarray(y, dtype=np.float64)
    if len(y) != len(smiles_list):
        raise ValueError(f"{name!r}: {len(smiles_list)} smiles but {len(y)} targets")

    if version == "raw":
        return _raw_result(smiles_list, y)

    key = _cache_key(name, smiles_list, version, spread_max, min_heavy)
    path = os.path.join(CACHE_DIR, f"curate_{name}_{key}.npz")
    if cache and os.path.exists(path):
        cached = _load_cache(path)
        if cached is not None:
            return cached

    res = _curate_v1(smiles_list, y, spread_max=spread_max, min_heavy=min_heavy)
    if cache:
        _save_cache(path, res)
    return res


def _curate_v1(
    smiles_list: list[str], y: np.ndarray, *, spread_max: float, min_heavy: int
) -> CurationResult:
    n_raw = len(smiles_list)
    reasons: list = [None] * n_raw
    by_reason = dict.fromkeys(REASONS, 0)

    # Insertion-ordered so the output follows input order; no set/dict-iteration dependence.
    groups: dict[str, dict] = {}
    for i, (smi, yi) in enumerate(zip(smiles_list, y, strict=True)):
        if not np.isfinite(yi):
            reasons[i] = REASON_NONFINITE_LABEL
            by_reason[REASON_NONFINITE_LABEL] += 1
            continue
        curated, why = standardize_one(smi, min_heavy=min_heavy)
        if why is not None:
            reasons[i] = why
            by_reason[why] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        multi = mol is not None and len(Chem.GetMolFrags(mol)) > 1
        g = groups.setdefault(curated, {"idx": [], "y": [], "multi": False})
        g["idx"].append(i)
        g["y"].append(float(yi))
        g["multi"] = g["multi"] or multi

    out_smiles, out_y, out_keep, out_n, out_spread, out_multi = [], [], [], [], [], []
    n_dup_groups = n_conflict_groups = n_dropped_conflict = 0
    for curated, g in groups.items():
        vals = np.asarray(g["y"], dtype=np.float64)
        spread = float(vals.max() - vals.min()) if len(vals) > 1 else 0.0
        if len(vals) > 1:
            n_dup_groups += 1
            # Range, not std: "no two measurements of this structure disagree by more than one log
            # unit" is the statement that means something. std shrinks with group size and is
            # barely defined at n=2.
            if spread > spread_max:
                n_conflict_groups += 1
                n_dropped_conflict += len(vals)
                for i in g["idx"]:
                    reasons[i] = REASON_LABEL_CONFLICT
                by_reason[REASON_LABEL_CONFLICT] += len(vals)
                continue
        out_smiles.append(curated)
        out_y.append(float(vals.mean()))
        out_keep.append(g["idx"][0])
        out_n.append(len(vals))
        out_spread.append(spread)
        out_multi.append(bool(g["multi"]))

    spread_arr = np.asarray(out_spread, dtype=float)
    n_members = np.asarray(out_n, dtype=int)
    was_multi = np.asarray(out_multi, dtype=bool)
    n_rejected = sum(by_reason[r] for r in REASONS if r != REASON_LABEL_CONFLICT)
    stats = {
        "curation": "v1",
        "rdkit": rdkit.__version__,
        "n_raw": n_raw,
        "n_rejected": int(n_rejected),
        "rejected_by_reason": by_reason,
        "n_groups": len(groups),
        "n_duplicate_groups": int(n_dup_groups),
        "n_merged_rows": int((n_members - 1).sum()),
        "n_conflict_groups": int(n_conflict_groups),
        "n_dropped_conflict": int(n_dropped_conflict),
        "n_multicomponent": int(was_multi.sum()),
        "median_spread": float(np.median(spread_arr)) if len(spread_arr) else 0.0,
        "max_spread_kept": float(spread_arr.max()) if len(spread_arr) else 0.0,
        "spread_max": float(spread_max),
        "n_out": len(out_smiles),
    }
    return CurationResult(
        smiles=out_smiles,
        y=np.asarray(out_y, dtype=np.float64),
        keep=np.asarray(out_keep, dtype=int),
        n_members=n_members,
        spread=spread_arr,
        was_multicomponent=was_multi,
        reasons=reasons,
        version="v1",
        stats=stats,
    )


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
def _cache_key(
    name: str, smiles_list: list[str], version: str, spread_max: float, min_heavy: int
) -> str:
    # The RDKit version is part of the key: standardization output is version-sensitive, and a
    # cache entry that silently survives a toolchain upgrade is the same class of bug this module
    # exists to remove.
    content = hashlib.md5("\x01".join(smiles_list).encode()).hexdigest()[:8]
    sig = f"{name}|{version}|rdkit{rdkit.__version__}|s{spread_max}|h{min_heavy}|{content}"
    return hashlib.md5(sig.encode()).hexdigest()[:12]


def _save_cache(path: str, res: CurationResult) -> None:
    tmp = f"{path}.tmp{os.getpid()}.npz"  # atomic: parallel sweeps share this directory
    np.savez_compressed(
        tmp,
        smiles=np.array(res.smiles, dtype=object),
        y=res.y,
        keep=res.keep,
        n_members=res.n_members,
        spread=res.spread,
        was_multicomponent=res.was_multicomponent,
        reasons=np.array(["" if r is None else r for r in res.reasons], dtype=object),
        version=res.version,
        stats=json.dumps(res.stats),
    )
    os.replace(tmp, path)


def _load_cache(path: str) -> CurationResult | None:
    try:
        d = np.load(path, allow_pickle=True)
        return CurationResult(
            smiles=d["smiles"].tolist(),
            y=d["y"],
            keep=d["keep"],
            n_members=d["n_members"],
            spread=d["spread"],
            was_multicomponent=d["was_multicomponent"],
            reasons=[r if r else None for r in d["reasons"].tolist()],
            version=str(d["version"]),
            stats=json.loads(str(d["stats"])),
        )
    except Exception:  # noqa: BLE001 — a corrupt cache entry must cost CPU, not correctness
        return None


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #
def curation_report(res: CurationResult) -> str:
    """Human-readable account of one endpoint's curation, for the CLI and the notebooks."""
    st = res.stats
    lines = [
        f"curation={st['curation']}  rdkit={st['rdkit']}",
        f"  {st['n_raw']} raw -> {st['n_out']} curated "
        f"({100.0 * st['n_out'] / max(st['n_raw'], 1):.1f}% kept)",
        f"  rejected: {st['n_rejected']}",
    ]
    lines += [
        f"      {reason:<28} {count}"
        for reason, count in st["rejected_by_reason"].items()
        if count and reason != REASON_LABEL_CONFLICT
    ]
    lines += [
        f"  duplicate groups: {st['n_duplicate_groups']} "
        f"({st['n_merged_rows']} rows merged, median spread {st['median_spread']:.3f})",
        f"  conflict groups dropped (spread > {st['spread_max']}): "
        f"{st['n_conflict_groups']} ({st['n_dropped_conflict']} rows)",
        f"  flagged multicomponent: {st['n_multicomponent']}",
    ]
    return "\n".join(lines)
