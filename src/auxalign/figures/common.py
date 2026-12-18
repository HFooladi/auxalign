"""Names, constants and record selectors every figure shares."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..stats.pooled import divergent
from ..viz import CATEGORICAL_COLORS, NEUTRAL

# One colour per ENTITY, in every figure of the paper. Until 2026-12-16 each figure picked its own
# pair off the palette, so cLogP was blue in fig:health, vermillion in fig:si:steps and orange in
# fig:si:distributions, and the selected configuration was vermillion in fig:recipe and blue in
# fig:loeo -- a reader who learned the code in one figure was misled by the next. Splits have
# their own map (`chemical_space.SPLIT_COLOR`) and are never drawn beside these.
#: cLogP as the auxiliary task, and anything measured at the selected configuration with it.
C_AUX = CATEGORICAL_COLORS[0]
#: The random auxiliary target when it is a SERIES beside cLogP's. As a reference level (the
#: random-target floor) it is a dotted `NEUTRAL` rule instead, which reads as "not a series".
C_NULL = CATEGORICAL_COLORS[1]
#: Alternatives to the selected configuration: neutral, and drawn open.
C_ALT = NEUTRAL

SHIFTED = ("scaffold", "umap", "mw", "logp")
# The in-distribution control. `headline_cells` drops it because every other figure is about the
# shifted condition; fig_shift re-admits it, since "benefit rises with shift" is unreadable without
# the point that has no shift.
ID_SPLIT = "random"

# |corr(clogp, y)| over the **whole dataset** — the axis the argument is ordered by. Pinned here so a
# figure cannot silently reorder itself if a loader changes; `compute_clogp_dominance` derives them
# and `test_clogp_dominance_matches_data` (slow) holds the two together.
#
# **Whole dataset, deliberately, and NOT the train fold.** This is a per-endpoint descriptor and the
# headline figure has one point per endpoint, but the train fold differs per split — and the
# train-fold correlation varies enormously across splits, because a property split removes the very
# relationship being measured. Measured on Caco-2: 0.419 on the `mw` split against **0.012** on the
# `logp` split, which holds out the most lipophilic molecules and so strips cLogP's association with
# the label out of the training data almost entirely. There is no single "training fold" value to
# quote, so the axis uses all molecules.
#
# That means the axis reads test labels. It is used only to *describe and order* the endpoints —
# never to fit, select or gate anything — so it cannot leak into a result. The paper must say
# "across the dataset" rather than "on the training fold"; an earlier draft said the latter and was
# wrong. The **design rule** in §3.2 is a genuinely different quantity, computed per cell on the
# train fold alone by `measure.design.target_stats`, and that wording is correct as it stands.
# Measured on the curated endpoints, and to be regenerated from `compute_clogp_dominance()` rather
# than edited by hand. The ordering is the only property the design argument rests on; the values
# span a factor of 7.8.
CLOGP_DOMINANCE = {
    "aqsoldb": 0.720,  # 0.720162
    "hlm_fang": 0.476,  # 0.475819
    "rlm_fang": 0.424,  # 0.423789
    "lipophilicity": 0.416,  # 0.415787
    "solubility_fang": 0.346,  # 0.345629
    "caco2_wang": 0.333,  # 0.332534
    "ld50_zhu": 0.221,  # 0.220640
    "clearance_microsome": 0.092,  # 0.091792
    "mdr1_er_fang": 0.036,  # 0.036226
}

# The same axis measured with no structure curation at all — every result produced before
# 2026-08-15 sits on these. Kept so the raw-vs-v1 comparison has a reference, not for new work.
# Note the order is not the same as the v1 dict's: curation moves `caco2_wang` (0.354 -> 0.333)
# past `solubility_fang` (0.345 -> 0.346), which barely moves. Each dict is written in its own
# measured descending order, which is what `test_dominance_axis` checks.
CLOGP_DOMINANCE_RAW = {
    "aqsoldb": 0.609,
    "hlm_fang": 0.476,
    "rlm_fang": 0.424,
    "lipophilicity": 0.415,
    "caco2_wang": 0.354,
    "solubility_fang": 0.345,
    "ld50_zhu": 0.221,
    "clearance_microsome": 0.090,
    "mdr1_er_fang": 0.036,
}


def compute_clogp_dominance(
    names=None, *, split: str = "random", seed: int = 0, curation: str | None = None
) -> dict:
    """Recompute :data:`CLOGP_DOMINANCE` from the endpoints.

    `split` and `seed` only decide which molecules get *loaded* and in what order — the correlation
    is taken over every molecule in the endpoint, so the result is split-invariant. `random` is the
    default purely because it is the cheapest to construct (no UMAP, no RDKit descriptor pass).

    `curation` is **not** split-invariant: it changes which molecules exist. Left at None it uses the
    loader's default, which is what :data:`CLOGP_DOMINANCE` records; pass `"raw"` to reproduce
    :data:`CLOGP_DOMINANCE_RAW`.
    """
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import Crippen

    from ..data.loaders import load_endpoint

    kw = {} if curation is None else {"curation": curation}
    out = {}
    for name in names or CLOGP_DOMINANCE:
        ep = load_endpoint(name, split=split, seed=seed, **kw)
        lp = np.full(len(ep.smiles), np.nan)
        for i, s in enumerate(ep.smiles):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                lp[i] = Crippen.MolLogP(m)
        ok = np.isfinite(lp)
        out[name] = abs(float(np.corrcoef(lp[ok], np.asarray(ep.y)[ok])[0, 1]))
    return out


# Auxiliary task names as they appear in figures and prose. Values reach LaTeX in TEXT mode from
# build_artifacts, so an underscore is a fatal "Missing $ inserted" there rather than a cosmetic
# problem -- `atom_count` shipped that way once.
PRETTY_AUX = {
    "clogp": "cLogP",
    "tpsa": "TPSA",
    "hbd": "H-bond donors",
    "hba": "H-bond acceptors",
    "mw": "molecular weight",
    "rotb": "rotatable bonds",
    "fcsp3": "Fsp$^3$",
    "aromprop": "aromatic proportion",
    "atom_count": "atom count",
    "delaney4": "Delaney-4",
    "rdkit2d_pca8": "RDKit-2D PCA8",
    "ecfp1024": "ECFP-1024",
    "ecfp2048": "ECFP-2048",
    "denoise_feat": "denoising (SSL)",
    "mask_atom": "atom masking (SSL)",
    "contrastive": "contrastive (SSL)",
    "null_random": "random target",
    "oracle_residual": "oracle residual",
}


# Single-line endpoint names for tight axes. Deriving these by splitting PRETTY on its newline
# works for four of the five and silently truncates "Microsomal clearance" to "Microsomal".
PRETTY_SHORT = {
    "aqsoldb": "AqSolDB",
    "hlm_fang": "HLM",
    "rlm_fang": "RLM",
    "lipophilicity": "Lipophilicity",
    "solubility_fang": "Kinetic sol.",
    "caco2_wang": "Caco-2",
    "ld50_zhu": "LD$_{50}$",
    # "HLM-AZ" and "MDR1-MDCK" are tab:endpoints' labels verbatim. A bare "Clearance" hid that
    # this is the SAME property as hlm_fang measured in another laboratory, and "MDR1 efflux"
    # was a third spelling of an endpoint the text calls MDR1-MDCK. Changing either here without
    # changing `_ENDPOINT_ROWS` in scripts/paper_journal/build_artifacts.py fails the build.
    "clearance_microsome": "HLM-AZ",
    "mdr1_er_fang": "MDR1-MDCK",
}

# Both maps stay in dominance order, and the four Biogen endpoints are marked as one dataset in
# their second line -- they share a molecule set, which is the whole point of including them.
PRETTY = {
    "aqsoldb": "AqSolDB\n(logS)",
    "hlm_fang": "HLM\n(Biogen)",
    "rlm_fang": "RLM\n(Biogen)",
    "lipophilicity": "Lipophilicity\n(logD)",
    "solubility_fang": "Kinetic sol.\n(Biogen)",
    "caco2_wang": "Caco-2\n(log Papp)",
    "ld50_zhu": "LD$_{50}$\n(toxicity)",
    "clearance_microsome": "HLM-AZ\n(clearance)",
    "mdr1_er_fang": "MDR1-MDCK\n(Biogen)",
}


def load(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def select_arm(records, curation: str | None):
    """One curation arm, refusing to pool two.

    `results/phase3_ttt.jsonl` has held both arms since the v1 TTT run landed — 15,480 raw rows and
    32,400 v1 ones. Pooling them draws a figure over two different molecule sets and nothing in the
    output would say so, which is the same rule `cli._load_arm` enforces for the tables. A figure is
    a claim; it does not get a laxer rule than a table.
    """
    present = {r.get("curation") for r in records}
    if curation is None:
        if len(present) > 1:
            raise ValueError(
                f"{sorted(map(str, present))} curation arms in these records and pooling them would "
                "describe two molecule sets as one dataset. Pass curation=..."
            )
        return records
    out = [r for r in records if r.get("curation") == curation]
    if not out:
        raise ValueError(
            f"no rows with curation={curation!r}; present: {sorted(map(str, present))}"
        )
    return out


def headline_cells(records, *, arm="instance", steps=10, lr=1e-3, drop_divergent=True):
    """The headline configuration, with the divergence rule applied and counted."""
    out = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("arm") == arm
        and r.get("steps") == steps
        and r.get("lr") == lr
        and r.get("split") in SHIFTED
    ]
    n_before = len(out)
    if drop_divergent:
        out = [r for r in out if not divergent(r)]
    return out, n_before - len(out)


# The endpoint whose capture label survives into the compact panel. Caco-2 is the cell the argument
# turns on -- the val-selected task captures a third of the ceiling there and cLogP captures none --
# and at panel width there is room for exactly one. The caption names this endpoint too, so the
# annotated point and the sentence beside it are the same endpoint by construction.
HEADLINE_ENDPOINT = "caco2_wang"


def _endpoint_baseline(cells, endpoint: str) -> float:
    """The one unadapted MAE that every series for an endpoint is a percentage of.

    Read off the cLogP cells rather than pooled over tasks, because the divergence rule drops
    different cells for different tasks: a per-task denominator would let two series differ by
    their baselines rather than by their effect. `ceiling_rows` and `task_spread_rows` share this
    so Figure 1(c), Figure 2 and Table 1 cannot print three oracle heights for one endpoint --
    they did differ by 0.23 points on Caco-2 while this was computed in two places.
    """
    c = [r for r in cells if r["endpoint"] == endpoint and r["aux"] == "clogp"]
    return float(np.mean([r["base_mae"] for r in c])) if c else float("nan")
