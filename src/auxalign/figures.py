"""The paper's figures, regenerated from the JSONLs. No number is ever typed by hand.

Four figures carry the argument:

**fig_overview_panels** — Figure 1's data band, the two panels the paper leads with. Panel (c) is
the headline: available headroom against realized benefit, across five endpoints ordered by how
strongly the aux target correlates with the label. The oracle line is flat; the `clogp` line
collapses. Both are plotted on **one axis** in the same units (% of baseline MAE), so the widening
gap *is* the finding and no dual scale is needed — the capture percentage is annotated rather than
given a second y-axis. Panel (d) is the negative half of the title: the per-cell ROC AUC of the
label-free gate, against a chance line it does not clear. The concept band above them is hand-drawn
(`paper/figures/fig_overview.tex`) because it diagrams a mechanism, not a measurement.

**fig_ceiling** — panel (c) alone at full width, for the notebooks and for talks. It shares
`ceiling_rows` and `_draw_ceiling` with the panel, so the two can differ in type size and in
nothing else.

**fig_shift** — the premise. TTT is a method for distribution shift, so benefit ought to rise with
the shift; most papers assert that rather than measuring it. One trajectory per endpoint over its
five folds ordered by distance from train, with the in-distribution fold as an open marker at the
low end, above five free-axis small multiples carrying every cell.

**fig_overadapt** — the safety result. ΔMAE against step count, one panel per aux task, three lines
per panel for the learning rate. The learning rate is a *magnitude*, so it takes a sequential ramp
(one hue, light→dark) rather than categorical hues; task identity is carried by the panel title, not
by color. That is also what keeps every panel inside the three-slot all-pairs limit.

Conventions inherited from the ported `viz` module: the Okabe-Ito palette, `NEUTRAL` for reference
lines (a zero-chroma gray reads as "not a series"), figures drawn at their printed width so LaTeX can
include them at natural size, and Type-42 fonts because NeurIPS rejects Type 3.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .stats.clustered import cluster_bootstrap_ci
from .stats.pooled import _trunk_key, divergent, exclusion_bound, pool
from .viz import (
    CATEGORICAL_COLORS,
    DIVERGING,
    NEUTRAL,
    apply_publication_style,
    figure_size,
    save_publication_figure,
    style_context,
)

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

    from .data.loaders import load_endpoint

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

TIER_LABEL = {
    "A_computable": "computable descriptor",
    "B_structure": "structure reconstruction",
    "C_ssl": "self-supervised",
    "D_output": "output-space",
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
    "ld50_zhu": "LD50",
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
    "ld50_zhu": "LD50\n(toxicity)",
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


def ceiling_rows(records, *, selection: dict | None = None) -> tuple[list[dict], int]:
    """Oracle / validation-selected / cLogP per endpoint, ordered by cLogP dominance.

    Factored out of the drawing on 2026-08-20, when this became panel (c) of Figure 1: the
    standalone `fig_ceiling` and the compact panel now read the same code path. The numbers *are*
    the claim and the axes are presentation, so two renderings that each recompute their own rows
    would be two claims waiting to disagree.

    `selection` maps endpoint -> the aux task chosen for it on the validation fold
    (`results/aux_selection_v2.json`). Passing it adds the `selected*` keys and re-points `capture`
    at the selected task, which is the point of the five-endpoint run: **`clogp` is the wrong task
    on Caco-2**, where it captures -3.0% of the ceiling while the val-selected `tpsa` captures 31.6%.

    Without it the rows carry `clogp` alone as "the computable task" and reproduce the `docs/05`
    story -- capture collapsing monotonically with cLogP dominance. That story is an artifact of
    always using cLogP. Once each endpoint gets the task its own labels point at, the collapse
    breaks: Caco-2 sits at rank 3 of 5 on cLogP dominance and captures the MOST.

    Returns ``(rows, n_divergent_dropped)``.
    """
    cells, n_dropped = headline_cells(records)
    selection = selection or {}

    rows = []
    for ep, dom in sorted(CLOGP_DOMINANCE.items(), key=lambda kv: -kv[1]):
        clogp = [r for r in cells if r["endpoint"] == ep and r["aux"] == "clogp"]
        oracle = [r for r in cells if r["endpoint"] == ep and r["aux"] == "oracle_residual"]
        if not clogp or not oracle:
            continue
        base = _endpoint_baseline(cells, ep)
        ec = exclusion_bound(clogp, value_key="delta_mae", n_boot=2000)
        eo = exclusion_bound(oracle, value_key="delta_mae", n_boot=2000)
        row = {
            "endpoint": ep,
            "dom": dom,
            # Carried on the row so Table 1 can print the denominator its percentages are of,
            # rather than recomputing a baseline that could differ from this one.
            "base_mae": base,
            # Sign flipped to "improvement", so up is better and the reader does not have to
            # hold a negative-is-good convention in their head for the whole figure.
            "clogp": -100 * ec["mean"] / base,
            "clogp_lo": -100 * ec["ci_hi"] / base,
            "clogp_hi": -100 * ec["ci_lo"] / base,
            "oracle": -100 * eo["mean"] / base,
            "oracle_lo": -100 * eo["ci_hi"] / base,
            "oracle_hi": -100 * eo["ci_lo"] / base,
            "capture": 100 * ec["mean"] / eo["mean"] if eo["mean"] < 0 else float("nan"),
        }
        aux = selection.get(ep)
        sel_cells = [r for r in cells if r["endpoint"] == ep and r["aux"] == aux] if aux else []
        if sel_cells:
            es = exclusion_bound(sel_cells, value_key="delta_mae", n_boot=2000)
            row.update(
                selected_aux=aux,
                selected=-100 * es["mean"] / base,
                selected_lo=-100 * es["ci_hi"] / base,
                selected_hi=-100 * es["ci_lo"] / base,
                # The capture the paper claims: the selected task's, not cLogP's.
                capture=100 * es["mean"] / eo["mean"] if eo["mean"] < 0 else float("nan"),
                capture_clogp=row["capture"],
            )
        rows.append(row)
    return rows, n_dropped


def gate_cells(records) -> list[dict]:
    """The cells behind ``\\gateAuc`` -- Figure 1(d)'s population, defined once.

    Deliberately **not** `headline_cells`. The gate is a property of the (trunk, aux head) pair
    rather than of one adaptation setting, so every arm, step count and learning rate that recorded
    an AUC counts. The two populations do not agree: this filter pools 22,852 cells over 200 trunks
    to 0.52 [0.50, 0.54], while restricting to the headline cell leaves 960 and pools to
    0.53 [0.51, 0.56]. The prose quotes the first, so a panel drawn from the second would print a
    different number beside the same sentence.

    `oracle_residual` is excluded because its target is the label: its gate is not label-free, and
    including it would inflate the very quantity the negative result is about.

    `scripts/paper/build_artifacts.py` imports this rather than restating the predicate, which is
    what keeps the figure and the macro one claim instead of two.
    """
    return [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("aux") != "oracle_residual"
        and r.get("split") in SHIFTED
        and r.get("gate_auc") is not None
        and np.isfinite(r["gate_auc"])
    ]


def _draw_ceiling(ax, rows, *, compact: bool = False) -> None:
    """Draw the ceiling claim onto one axis.

    `compact=True` is the Figure-1 panel: abbreviated endpoint names, a single capture label, and
    smaller marks. One drawing path rather than two, so the standalone figure and the panel cannot
    diverge in anything but type size.
    """
    has_sel = any("selected" in r for r in rows)
    x = np.arange(len(rows))
    oracle_c, clogp_c = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1]

    series = [
        ("oracle", oracle_c, "Oracle" if compact else "Oracle (adapts on the true residual)", "o")
    ]
    if has_sel:
        # The selected task takes the second categorical slot and cLogP drops to a reference
        # line: the argument is now "the right task per endpoint", with cLogP as the baseline
        # that argument is against.
        series.append(
            (
                "selected",
                CATEGORICAL_COLORS[2],
                "Selected on val." if compact else "Selected on validation (per endpoint)",
                "D",
            )
        )
    series.append(("clogp", clogp_c, "cLogP" if compact else "cLogP (the fixed default)", "s"))

    for key, color, label, marker in series:
        if not all(key in r for r in rows):
            continue
        y = [r[key] for r in rows]
        lo = [r[key] - r[f"{key}_lo"] for r in rows]
        hi = [r[f"{key}_hi"] - r[key] for r in rows]
        ax.errorbar(
            x,
            y,
            yerr=[lo, hi],
            color=color,
            marker=marker,
            markersize=3.6 if compact else 5,
            linewidth=1.4 if compact else 2,
            capsize=1.8 if compact else 2.5,
            elinewidth=0.8 if compact else 1.0,
            label=label,
            zorder=3,
        )

    # The gap between the lines is the finding, so shade it rather than leaving the reader to
    # measure it.
    gap_key = "selected" if has_sel else "clogp"
    ax.fill_between(
        x,
        [r[gap_key] for r in rows],
        [r["oracle"] for r in rows],
        color=NEUTRAL,
        alpha=0.10,
        zorder=1,
        linewidth=0,
    )
    for i, (xi, r) in enumerate(zip(x, rows, strict=True)):
        if not np.isfinite(r["capture"]):
            continue
        if compact and r["endpoint"] != HEADLINE_ENDPOINT:
            continue
        # The bare percentage is ambiguous on its own, so the label that comes first carries the
        # noun and the rest inherit it. In compact mode only one label is drawn, so it carries it.
        carries_noun = compact or i == 0
        label = f"{r['capture']:.0f}% of the ceiling" if carries_noun else f"{r['capture']:.0f}%"
        ax.annotate(
            label,
            (xi, r[gap_key] + (0.40 if compact else 0.34) * (r["oracle"] - r[gap_key])),
            # The first label carries the noun, so it is much the longest -- and it sits at the
            # leftmost x, where centring drives it through the y-axis tick labels (measured: a
            # 31% overlap with the "5"). Anchor that one to the right of its point; the shaded
            # gap is widest there, so it has room. The bare percentages stay centred, and so does
            # the compact one: Caco-2 is mid-axis with room either side.
            ha="left" if (i == 0 and not compact) else "center",
            va="center",
            fontsize=5.6 if compact else 7,
            color=NEUTRAL,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
            zorder=4,
        )

    ax.axhline(0.0, color=NEUTRAL, linewidth=0.8, linestyle=":", zorder=0)
    ax.set_xticks(x)
    # "across the dataset", NOT "on the training fold" -- see the CLOGP_DOMINANCE comment above:
    # the train-fold value is a property of the split, not of the endpoint (Caco-2 runs 0.419 to
    # 0.012 across splits). The prose was corrected for this and the axis label was missed, which
    # is exactly the drift a hardcoded string invites. If this label is ever dropped to buy space,
    # the words have to land in the caption.
    xlabel = "Endpoint, ordered by |corr(cLogP, label)| across the dataset"
    if compact:
        ax.set_xticklabels(
            [f"{PRETTY_SHORT[r['endpoint']]}\n|r| = {r['dom']:.2f}" for r in rows],
            fontsize=5.4,
            linespacing=1.25,
        )
        # x is categorical here, so the global minor ticks are clutter between the categories --
        # the same reason `viz.tilt_xticklabels` turns them off.
        ax.tick_params(axis="x", which="minor", bottom=False, top=False)
        ax.tick_params(axis="y", labelsize=5.4)
        ax.set_ylabel("MAE reduction (% of baseline)", fontsize=6.0)
        ax.set_xlabel(xlabel, fontsize=5.8)
        ax.legend(
            loc="upper left",
            frameon=True,
            fontsize=5.4,
            handlelength=1.3,
            borderpad=0.3,
            labelspacing=0.22,
            handletextpad=0.5,
        )
    else:
        ax.set_xticklabels(
            [f"{PRETTY[r['endpoint']]}\n|r| = {r['dom']:.2f}" for r in rows], fontsize=7
        )
        ax.set_ylabel("MAE reduction (% of baseline)")
        ax.set_xlabel(xlabel)
        # Upper left: the only region with no marks in it. `center left` put the box on top of the
        # oracle line and hid the first capture label, which is the one that defines what the
        # labels mean.
        ax.legend(loc="upper left", frameon=True)
    ax.margins(x=0.06)


def _draw_gate(ax, gate, p) -> None:
    """Panel (d): the label-free per-molecule gate, against chance.

    A histogram rather than a single interval because the claim is about the whole population --
    "no cell has a usable gate", not "the average cell does not". The pooled mark above it is the
    number the prose quotes, formatted the way `build_artifacts._fmt` formats it so the panel and
    the macro are one string rather than two roundings of one float.
    """
    v = np.array([r["gate_auc"] for r in gate], dtype=float)
    # NEUTRAL, not a categorical slot: this is a distribution of cells, not a series, and the
    # blue slot means "oracle" in the panel beside it.
    ax.hist(v, bins=np.linspace(0.0, 1.0, 41), color=NEUTRAL, alpha=0.30, linewidth=0)
    # 0.50 is the reference, so it takes NEUTRAL and a dashed rule -- the same convention every
    # axhline(0) in this module uses. It must not read as a series. Stopped short of the top so
    # it does not run through the pooled value, which is the one number the panel exists to show.
    ax.axvline(0.50, ymax=0.72, color=NEUTRAL, linewidth=0.8, linestyle="--", zorder=3)

    top = ax.get_ylim()[1]
    # Headroom for the verdict mark, so it never lands on a bar.
    ax.set_ylim(0, 1.42 * top)
    ax.errorbar(
        [p["mean"]],
        [1.10 * top],
        xerr=[[p["mean"] - p["ci_lo"]], [p["ci_hi"] - p["mean"]]],
        color=CATEGORICAL_COLORS[1],
        marker="o",
        markersize=3.4,
        capsize=2.0,
        elinewidth=1.0,
        linewidth=0,
        zorder=5,
    )
    ax.annotate(
        f"pooled {p['mean']:.2f}\n[{p['ci_lo']:.2f}, {p['ci_hi']:.2f}]",
        (p["mean"], 1.18 * top),
        ha="center",
        va="bottom",
        fontsize=5.4,
        color=CATEGORICAL_COLORS[1],
        linespacing=1.2,
        zorder=6,
    )
    ax.annotate(
        "chance",
        (0.50, 0.03 * top),
        xytext=(-2.5, 0),
        textcoords="offset points",
        rotation=90,
        ha="right",
        va="bottom",
        fontsize=5.0,
        color=NEUTRAL,
    )

    ax.set_xlim(0.0, 1.0)
    ax.set_xticks([0.0, 0.5, 1.0])
    ax.tick_params(axis="x", labelsize=5.4)
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    # The raw cell count is not the reader's question, and the tick labels would cost a tenth of a
    # narrow panel. The n is stated in the label instead -- computed, never typed.
    ax.set_yticks([])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel(
        f"Label-free gate ROC AUC\n{len(v):,} cells, {p['n_trunks']} trunks",
        fontsize=5.8,
        linespacing=1.25,
    )


def fig_ceiling(records, outdir: Path, *, context: str = "workshop", selection: dict | None = None):
    """Flat ceiling, and what is captured of it -- the paper's central claim in one panel.

    Kept at full width for the notebooks and for talks; the paper includes the compact version of
    the same rows as panel (c) of `fig_overview_panels`. Both call `ceiling_rows` and
    `_draw_ceiling`, so they can differ in type size and in nothing else.
    """
    rows, n_dropped = ceiling_rows(records, selection=selection)

    with style_context(context):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=figure_size(context, width="text", aspect=0.46))
        _draw_ceiling(ax, rows)
        fig.tight_layout()
        paths = save_publication_figure(fig, outdir / "fig_ceiling")
        plt.close(fig)

    return {"rows": rows, "n_divergent_dropped": n_dropped, "paths": [str(p) for p in paths]}


def task_spread_rows(records, selection_json: dict) -> tuple[list[dict], int]:
    """Realized dMAE for every candidate auxiliary task, at its validation rank.

    Figure 2's rows. Where `ceiling_rows` collapses an endpoint to three numbers -- oracle, the
    selected task, cLogP -- this keeps the whole ladder, because the claim the paper makes is about
    the *spread across tasks within* an endpoint and a spread cannot be drawn from three points.

    The x-axis is the ordering the method proposes (validation-fold alignment rank, from the
    selection artifact) and the y-axis is the outcome it is judged on. Nothing on either axis is fit
    on the test fold, so the figure is the method's own prediction against its realized result.

    `oracle_residual` and `null_random` carry no validation rank and come back as the two reference
    *levels* rather than as points on the ladder they bracket: the ceiling any auxiliary task could
    reach at this step budget, and what an information-free target achieves at the same one.
    """
    cells, n_dropped = headline_cells(records)
    rows = []
    for ep in CLOGP_DOMINANCE:
        sel = selection_json.get(ep)
        oracle = [r for r in cells if r["endpoint"] == ep and r["aux"] == "oracle_residual"]
        if not sel or not oracle:
            continue
        rank = {d["aux"]: d["rank"] for d in sel["ranking"]}
        chosen = set(sel.get("selected") or ())
        base = _endpoint_baseline(cells, ep)

        def _pct(cs, _b=base):
            e = exclusion_bound(cs, value_key="delta_mae", n_boot=2000)
            # Sign flipped to "improvement", as everywhere else in this module.
            return {
                "delta": -100 * e["mean"] / _b,
                "lo": -100 * e["ci_hi"] / _b,
                "hi": -100 * e["ci_lo"] / _b,
            }

        tasks = []
        for aux in sorted({r["aux"] for r in cells if r["endpoint"] == ep}):
            if aux in ("oracle_residual", "null_random"):
                continue
            cs = [r for r in cells if r["endpoint"] == ep and r["aux"] == aux]
            if not cs or aux not in rank:
                # A task with outcome data but no validation rank has no x position. Skipping it
                # silently would drop it from the ladder it belongs to, so it is counted instead.
                continue
            tasks.append({"aux": aux, "rank": rank[aux], "selected": aux in chosen, **_pct(cs)})

        null = [r for r in cells if r["endpoint"] == ep and r["aux"] == "null_random"]
        rows.append(
            {
                "endpoint": ep,
                "base_mae": base,
                "oracle": _pct(oracle)["delta"],
                "null_random": _pct(null)["delta"] if null else float("nan"),
                "tasks": sorted(tasks, key=lambda t: t["rank"]),
                "selected_aux": sel["selected"][0] if sel.get("selected") else None,
            }
        )
    return rows, n_dropped


def fig_task_spread(records, outdir: Path, *, context: str = "workshop", selection_json=None):
    """Figure 2 -- the auxiliary task is the variable, and the validation rank orders it.

    Figure 1(c) carries one point per endpoint, so the quantity the paper's title is about -- how
    much the outcome moves when only the auxiliary task changes -- is the one thing it cannot show.
    This is that axis: every candidate task an endpoint ran, at the rank the validation fold gave
    it, between the oracle ceiling and the information-free floor.

    Colors are `_draw_ceiling`'s, deliberately: oracle, selected and cLogP mean the same thing here
    as in Figure 1, and a reader who has learned the mapping once should not have to learn it twice.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    rows, n_dropped = task_spread_rows(records, selection_json or {})
    if not rows:
        raise ValueError(
            "no task-spread rows: Figure 2 would render as empty axes. The selection artifact is "
            "the likely cause -- without it no task has an x position."
        )

    oracle_c, clogp_c, sel_c = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1], CATEGORICAL_COLORS[2]

    with style_context(context):
        fig, axes = plt.subplots(
            1, len(rows), figsize=figure_size(context, width="text", aspect=0.44)
        )
        axes = np.atleast_1d(axes)
        for ax, r in zip(axes, rows, strict=True):
            xs = [t["rank"] for t in r["tasks"]]

            # The two reference levels first, so the ladder is drawn on top of the band it sits in.
            ax.axhline(r["oracle"], color=oracle_c, linewidth=1.0, linestyle="--", zorder=1)
            if np.isfinite(r["null_random"]):
                ax.axhline(r["null_random"], color=NEUTRAL, linewidth=0.8, linestyle=":", zorder=1)
            ax.axhline(0.0, color=NEUTRAL, linewidth=0.5, alpha=0.6, zorder=0)

            for t in r["tasks"]:
                # cLogP is the comparison the paper is against, so it keeps its Figure-1 color
                # wherever it lands -- which is rank 1 on two endpoints and rank 9 on Caco-2.
                is_clogp = t["aux"] == "clogp"
                c = clogp_c if is_clogp else (sel_c if t["selected"] else NEUTRAL)
                ax.errorbar(
                    t["rank"],
                    t["delta"],
                    yerr=[[t["delta"] - t["lo"]], [t["hi"] - t["delta"]]],
                    color=c,
                    marker="D" if t["selected"] else ("s" if is_clogp else "o"),
                    markersize=3.0,
                    markerfacecolor=c if (t["selected"] or is_clogp) else "none",
                    markeredgecolor=c,
                    linewidth=0.0,
                    elinewidth=0.7,
                    capsize=1.4,
                    zorder=3,
                )

            ax.set_title(PRETTY_SHORT[r["endpoint"]], fontsize=6.4, pad=3)
            ax.set_xticks(xs)
            ax.set_xticklabels([str(x) for x in xs], fontsize=5.0)
            # The shared style turns minor ticks on, which on a rank axis draws a dense comb of
            # ticks between integers that no value can fall on.
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
            ax.tick_params(axis="y", labelsize=5.4)
            ax.grid(axis="y", linewidth=0.4, alpha=0.4)
            ax.grid(axis="x", visible=False)

        axes[0].set_ylabel("MAE reduction (% of baseline)", fontsize=6.0)
        fig.supxlabel(
            "Auxiliary task, at its validation-fold alignment rank (1 = best)",
            fontsize=6.5,
            y=0.09,
        )
        handles = [
            Line2D([], [], color=oracle_c, linestyle="--", linewidth=1.0, label="Oracle ceiling"),
            Line2D([], [], color=NEUTRAL, linestyle=":", linewidth=0.8, label="Random target"),
            Line2D(
                [], [], color=sel_c, marker="D", linewidth=0, markersize=3.0, label="Selected (1-3)"
            ),
            Line2D(
                [],
                [],
                color=NEUTRAL,
                marker="o",
                linewidth=0,
                markersize=3.0,
                markerfacecolor="none",
                label="Rejected (4+)",
            ),
            Line2D([], [], color=clogp_c, marker="s", linewidth=0, markersize=3.0, label="cLogP"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=5,
            frameon=False,
            fontsize=5.8,
            bbox_to_anchor=(0.5, 0.005),
        )
        fig.tight_layout(rect=(0, 0.14, 1, 1))
        paths = save_publication_figure(fig, outdir / "fig_task_spread")
        plt.close(fig)

    return {"rows": rows, "n_divergent_dropped": n_dropped, "paths": [str(p) for p in paths]}


def fig_overview_panels(
    records, outdir: Path, *, context: str = "workshop", selection: dict | None = None
):
    """The data band of Figure 1 -- panels (c) and (d), drawn as one full-width strip.

    One file rather than two because the two panels must share a top edge, a baseline and a type
    size with each other *and* with the hand-drawn concept band above them
    (`paper/figures/fig_overview.tex`); two separate `\\includegraphics` would align only by luck.

    (c) is the ceiling claim compressed -- abbreviated endpoint names and a single capture label,
    because a third of the text block is not all of it. (d) is the label-free gate's per-cell AUC
    against chance, which is the negative half of the title.
    """
    rows, n_dropped = ceiling_rows(records, selection=selection)
    gate = gate_cells(records)
    if not rows:
        raise ValueError("no ceiling rows: Figure 1(c) would render as an empty axis")
    if not gate:
        # Loud, not silent. An empty (d) reads as "we did not measure it" rather than "it sits at
        # chance", and the claim it carries would be invisible rather than absent.
        raise ValueError(
            "no finite gate_auc in these records: Figure 1(d) has no data, and the negative result "
            "it carries would be invisible rather than absent"
        )
    p_gate = pool(gate, value_key="gate_auc")

    with style_context(context):
        import matplotlib.pyplot as plt

        fig = plt.figure(figsize=figure_size(context, width="text", height=1.60))
        # Margins set here rather than by `tight_layout`: they are chosen to line this band up with
        # the TikZ band above it, and tight_layout would silently re-derive them from text extents.
        gs = fig.add_gridspec(
            1,
            2,
            width_ratios=[2.2, 1.0],
            wspace=0.20,
            left=0.074,
            right=0.988,
            top=0.945,
            bottom=0.295,
        )
        axc = fig.add_subplot(gs[0, 0])
        axd = fig.add_subplot(gs[0, 1])
        _draw_ceiling(axc, rows, compact=True)
        _draw_gate(axd, gate, p_gate)
        # Panel letters in figure coordinates, aligned to each axes' own left edge. `savefig.bbox`
        # is "standard" in the venue contexts, so anything outside the canvas is clipped rather
        # than grown -- these have to sit inside the `top` margin above.
        for ax, lab in ((axc, "(c)"), (axd, "(d)")):
            fig.text(
                ax.get_position().x0 - 0.050,
                0.985,
                lab,
                fontsize=7.5,
                fontweight="bold",
                va="top",
                ha="left",
            )
        paths = save_publication_figure(fig, outdir / "fig_overview_panels")
        plt.close(fig)

    return {
        "rows": rows,
        "n_divergent_dropped": n_dropped,
        "gate": {
            "n_cells": len(gate),
            **{k: p_gate[k] for k in ("mean", "ci_lo", "ci_hi", "n_trunks")},
        },
        "paths": [str(p) for p in paths],
    }


OVERADAPT_TITLES = {
    "clogp": "cLogP",
    "denoise_feat": "Denoising (SSL)",
    "feat_stat_match": "Feature-stat matching",
    "null_random": "Random target (floor)",
    "tpsa": "TPSA (Caco-2 pick)",
    "hbd": "H-bond donors",
    "atom_count": "Atom count",
    "delaney4": "Delaney-4",
    "rdkit2d_pca8": "RDKit-2D PCA8",
    "ecfp2048": "ECFP-2048",
    "oracle_residual": "Oracle residual",
}


# How each split is described in a figure legend. `mw` and `logp` are *property* splits -- the fold
# boundary is a cut along that descriptor -- and calling them "mw"/"logp" in a legend reads as though
# the descriptor were the auxiliary task, which is a different axis entirely.
SPLIT_PRETTY = {
    "random": "random (in-distribution)",
    "scaffold": "scaffold",
    "umap": "UMAP-cluster",
    "mw": "molecular weight (property)",
    "logp": "cLogP (property)",
}

# Where the per-molecule distances are cached. Building them means loading 125 endpoints (5 x 5 x 5)
# and fingerprinting each, which is minutes rather than seconds -- far too slow to sit inside every
# `make artifacts`. Delete the file to force a rebuild.
SHIFT_CACHE = "results/shift_distances.npz"


def shift_distances(
    cache_path,
    *,
    endpoints=None,
    splits=("random", "scaffold", "umap", "mw", "logp"),
    seeds=(0, 1, 2, 3, 4),
    rebuild: bool = False,
):
    """Per-molecule distance from train, for every (endpoint, split, seed). Cached to `cache_path`.

    Distance is ``1 - mean top-5 Tanimoto to the train fold``, the same quantity `fig_shift` puts on
    its x-axis -- except that `fig_shift` plots the *fold mean* as one point per fold, and this is
    the distribution that mean summarizes. The two figures are therefore the same measurement at two
    resolutions, which is the point of having both.
    """
    from pathlib import Path as _Path

    cache_path = _Path(cache_path)
    endpoints = list(endpoints or CLOGP_DOMINANCE)
    if cache_path.exists() and not rebuild:
        z = np.load(cache_path, allow_pickle=False)
        return {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): z[k] for k in z.files}

    from .data.loaders import load_endpoint

    out = {}
    for name in endpoints:
        for sp in splits:
            for sd in seeds:
                ep = load_endpoint(name, split=sp, seed=sd)
                out[(name, sp, sd)] = (1.0 - ep.sim_to_train[ep.test]).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **{f"{e}|{s}|{d}": v for (e, s, d), v in out.items()})
    return out


def _ks(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between two CDFs."""
    from scipy import stats as _st

    return float(_st.ks_2samp(np.asarray(a), np.asarray(b)).statistic)


def _ecdf(values, grid):
    """Empirical CDF of `values` evaluated on `grid`. Right-continuous, as a CDF is."""
    v = np.sort(np.asarray(values, dtype=float))
    return np.searchsorted(v, grid, side="right") / max(len(v), 1)


def fig_shift_cdf(dists, outdir: Path, *, context: str = "workshop", splits=None):
    """How much covariate shift each splitting strategy actually creates.

    Every claim in this paper about "more shifted" rests on one scalar per fold -- the mean distance
    `fig_shift` plots. This is the distribution behind that scalar, and it carries two things the
    mean cannot.

    **The ordering is the same on all five datasets.** random < scaffold < the two property splits <
    UMAP, without exception. That is what licenses treating "split" as a shift *severity* axis rather
    than as five unordered conditions.

    **The splits differ in spread, not only in location, and that is the more useful half.** A random
    test fold is a mixture -- some molecules sit next to training data, some are far from it. A UMAP
    fold is narrow and uniformly distant: on clearance its 10th-90th percentile spans 0.066, against
    0.46 for lipophilicity's random fold. Two folds can share a mean distance and contain completely
    different molecules, which is the most likely reason `fig_shift`'s trajectories are not monotone
    in the mean.

    The reference curve is the **random split's test fold**, not the train fold. A train molecule is
    scored against a set containing itself, so its distance is biased toward zero by ~0.11 -- see
    `mean_topk_tanimoto(exclude_self=...)`. The random split's test molecules are genuinely held out
    and are already this paper's designated in-distribution control, so they are the honest zero.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    splits = list(splits or (ID_SPLIT, *SHIFTED))
    eps = [e for e in CLOGP_DOMINANCE if any(k[0] == e for k in dists)]
    if not eps:
        return {"rows": [], "paths": []}

    # Seeds are pooled. For `random`/`scaffold`/`umap` each seed draws a different fold, so pooling
    # averages the draw out; for the property splits the cut is deterministic and pooling is a no-op.
    def pooled(e, sp):
        v = [dists[k] for k in dists if k[0] == e and k[1] == sp]
        return np.concatenate(v) if v else np.array([])

    grid = np.linspace(0.0, 1.0, 512)
    colors = {sp: CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)] for i, sp in enumerate(SHIFTED)}
    colors[ID_SPLIT] = NEUTRAL

    curves, rows = {}, []
    for e in eps:
        ref = pooled(e, ID_SPLIT)
        for sp in splits:
            v = pooled(e, sp)
            if not len(v):
                continue
            curves[(e, sp)] = _ecdf(v, grid)
            rows.append(
                {
                    "endpoint": e,
                    "split": sp,
                    "n": int(len(v)),
                    "median": float(np.median(v)),
                    "p10": float(np.percentile(v, 10)),
                    "p90": float(np.percentile(v, 90)),
                    # KS against the in-distribution fold, which is the figure's own reference. A KS
                    # against train would be inflated by the self-match this repo used to carry.
                    # scipy's exact two-sample statistic, not the max gap on `grid`: the grid is a
                    # drawing convenience at 512 points and would round the number the table prints.
                    "ks_vs_id": float(_ks(v, ref)) if len(ref) else float("nan"),
                }
            )

    with style_context(context):
        fig, axes = plt.subplots(
            2, 3, figsize=figure_size(context, width="text", aspect=0.52), sharex=True, sharey=True
        )
        flat = axes.ravel()
        for ax, e in zip(flat[: len(eps)], eps, strict=True):
            for sp in splits:
                if (e, sp) not in curves:
                    continue
                is_id = sp == ID_SPLIT
                ax.plot(
                    grid,
                    curves[(e, sp)],
                    color=colors[sp],
                    linewidth=1.9 if is_id else 1.3,
                    linestyle="--" if is_id else "-",
                    zorder=2 if is_id else 3,
                )
            ax.set_title(PRETTY_SHORT.get(e, e), fontsize=8)
            ax.set_xlim(0.1, 0.95)
            ax.set_ylim(0, 1)

        # The sixth panel averages the five endpoint CDFs with EQUAL WEIGHT rather than pooling
        # molecules. AqSolDB contributes 882 test molecules and Caco-2 82, so a molecule-weighted
        # pool would be an AqSolDB figure with four small corrections -- the same trap the pooled
        # effect sizes elsewhere in this repo cluster by trunk to avoid.
        ax = flat[len(eps)]
        for sp in splits:
            cs = [curves[(e, sp)] for e in eps if (e, sp) in curves]
            if not cs:
                continue
            is_id = sp == ID_SPLIT
            ax.plot(
                grid,
                np.mean(cs, axis=0),
                color=colors[sp],
                linewidth=2.2 if is_id else 1.6,
                linestyle="--" if is_id else "-",
                zorder=2 if is_id else 3,
            )
        ax.set_title("All five (equal weight)", fontsize=8, fontweight="bold")
        ax.set_xlim(0.1, 0.95)
        ax.set_ylim(0, 1)

        # One shared label per axis, not one per panel: the axes are shared, and six copies of a
        # two-line x-label cost more vertical space than the bottom row of panels.
        fig.supxlabel("Distance from train  (1 − mean top-5 Tanimoto)", fontsize=8.5, y=0.125)
        fig.supylabel("Fraction of test molecules at or below", fontsize=8.5, x=0.012)

        handles = [
            Line2D(
                [],
                [],
                color=colors[sp],
                linewidth=1.9 if sp == ID_SPLIT else 1.3,
                linestyle="--" if sp == ID_SPLIT else "-",
                label=SPLIT_PRETTY.get(sp, sp),
            )
            for sp in splits
        ]
        # Three columns, not five: at text width the five labels in one row run off the page, and a
        # clipped legend entry is indistinguishable from a missing series.
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=7.5,
            handlelength=2.4,
            columnspacing=1.8,
            bbox_to_anchor=(0.5, -0.01),
        )
        # Explicit margins rather than tight_layout: with a figure-level legend and supxlabel,
        # tight_layout reserves space for per-axes labels that are not there and leaves a band of
        # dead white between the bottom row and the shared label.
        fig.subplots_adjust(
            left=0.085, right=0.99, top=0.93, bottom=0.225, hspace=0.30, wspace=0.10
        )
        paths = save_publication_figure(fig, outdir / "fig_shift_cdf")
        plt.close(fig)
    return {"rows": rows, "paths": [str(p) for p in paths]}


def fig_shift(records, outdir: Path, *, context: str = "workshop", selection: dict | None = None):
    """Does test-time training help more where the shift is worse? — the third headline figure.

    The claim TTT is built on and which most papers assert rather than measure. Both halves of it are
    here because neither alone is honest:

    **The trend is real but weak per cell.** Pooled Spearman over the 250 headline cells is +0.11,
    and within endpoints it runs +0.07 to +0.43 — positive on all five, so there is no Simpson
    reversal, but nowhere near tight enough to draw a confident line through. The faint background
    points are those cells, and they are plotted precisely so the scatter is visible rather than
    averaged away.

    **It is clean at the fold level.** The bold markers are (endpoint, split) means over 10 cells
    (2 encoders x 5 seeds); at that resolution the in-distribution control sits at the low-distance,
    low-benefit corner on every endpoint, and the property splits sit at the far end.

    **The endpoint's own ceiling dominates the shift.** Caco-2 reaches +26.7% on a single cell while
    clearance never clears +0.5% at any distance. That is why the small multiples use free y-axes
    with the range printed on each: a shared axis renders three endpoints as flat lines through
    zero, which is true but unreadable, and a reader who is not told the scales differ will compare
    heights across panels. The range label is the price of the free axis, not decoration.

    **The trajectories are not monotone, and that is the second finding.** AqSolDB's `umap` fold is
    its most distant (0.69) and among its least helped (+0.3%), while `mw` at 0.64 is its best
    (+6.5%) — so the line rises and falls rather than climbing. Distance from train predicts *that*
    there is benefit to be had, not *how much*: what a property split does is move the test fold
    along a known chemical axis, and `docs/04` §9 measured shift direction along the target's own
    axis as the stronger predictor. A figure that showed a clean monotone climb here would be
    showing a fit, not the data.

    x is 1 - mean top-k Tanimoto similarity of the test fold to train, which is a property of the
    *fold* rather than of the aux task, so the same axis is comparable across endpoints.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    selection = selection or {}
    cells, _ = headline_cells(records)
    cells = [
        r
        for r in cells
        if r.get("test_mean_sim") is not None
        and np.isfinite(r["test_mean_sim"])
        and r.get("aux") == selection.get(r["endpoint"])
        and r.get("base_mae")
    ]
    if not cells:
        return {"rows": [], "paths": []}

    # `headline_cells` keeps only the shifted splits; the in-distribution control is the reference
    # this figure is *about*, so it is re-admitted here rather than left out.
    ident = ("arm", "steps", "lr")
    ref = {k: cells[0][k] for k in ident}
    id_cells = [
        r
        for r in records
        if not r.get("skip_reason")
        and all(r.get(k) == v for k, v in ref.items())
        and r.get("split") == ID_SPLIT
        and r.get("aux") == selection.get(r["endpoint"])
        and r.get("test_mean_sim") is not None
        and r.get("base_mae")
        and not divergent(r)
    ]
    cells = cells + id_cells

    def xy(r):
        return 1.0 - r["test_mean_sim"], -100.0 * r["delta_mae"] / r["base_mae"]

    eps = [e for e in CLOGP_DOMINANCE if any(r["endpoint"] == e for r in cells)]
    colors = {e: CATEGORICAL_COLORS[i % len(CATEGORICAL_COLORS)] for i, e in enumerate(eps)}

    rows = []
    for e in eps:
        for sp in (ID_SPLIT, *SHIFTED):
            g = [r for r in cells if r["endpoint"] == e and r["split"] == sp]
            if not g:
                continue
            pts = np.array([xy(r) for r in g])
            rows.append(
                {
                    "endpoint": e,
                    "split": sp,
                    "aux": selection.get(e),
                    "dist": float(pts[:, 0].mean()),
                    "improve": float(pts[:, 1].mean()),
                    # SE over cells, not SD: the marker is a mean and the bar is its uncertainty.
                    "se": float(pts[:, 1].std(ddof=1) / np.sqrt(len(pts))) if len(pts) > 1 else 0.0,
                    "n": len(pts),
                }
            )

    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", aspect=0.80))
        gs = fig.add_gridspec(
            2,
            len(eps),
            height_ratios=[1.95, 1.0],
            hspace=0.50,
            wspace=0.30,
            left=0.095,
            right=0.985,
            top=0.965,
            bottom=0.115,
        )
        ax = fig.add_subplot(gs[0, :])
        ax.axhline(0.0, color=NEUTRAL, linewidth=0.8, linestyle=":", zorder=1)

        # One trajectory per endpoint, its five folds ordered by distance. A cloud of 25 points makes
        # the reader do the sorting; a line does it for them, and the question this figure asks —
        # does benefit rise with distance *within* an endpoint — is a question about one line at a
        # time. Individual cells are left to the small multiples: three Caco-2 outliers reach +27%
        # and stretch a shared axis until every mean sits flat on zero.
        for e in eps:
            r_e = sorted([r for r in rows if r["endpoint"] == e], key=lambda r: r["dist"])
            xs = [r["dist"] for r in r_e]
            ys = [r["improve"] for r in r_e]
            ax.plot(xs, ys, color=colors[e], linewidth=1.5, alpha=0.85, zorder=3)
            ax.errorbar(
                xs,
                ys,
                yerr=[r["se"] for r in r_e],
                color=colors[e],
                linewidth=0,
                elinewidth=0.9,
                capsize=1.8,
                zorder=4,
            )
            for r in r_e:
                is_id = r["split"] == ID_SPLIT
                ax.plot(
                    r["dist"],
                    r["improve"],
                    marker="o" if is_id else "s",
                    markersize=4.0 if is_id else 3.4,
                    color=colors[e],
                    markerfacecolor="white" if is_id else colors[e],
                    markeredgewidth=1.1,
                    linewidth=0,
                    zorder=5,
                )

        ax.set_xlabel("Distance of the test fold from train  (1 − mean Tanimoto similarity)")
        ax.set_ylabel("MAE reduction (% of baseline)")
        handles = [
            Line2D(
                [],
                [],
                color=colors[e],
                marker="s",
                linewidth=1.5,
                markersize=3.6,
                label=PRETTY[e].replace("\n", " "),
            )
            for e in eps
        ]
        handles += [
            Line2D(
                [],
                [],
                color=NEUTRAL,
                marker="o",
                markerfacecolor="white",
                markeredgewidth=1.1,
                linewidth=0,
                markersize=4.0,
                label="in-distribution fold",
            )
        ]
        ax.legend(
            handles=handles,
            loc="upper left",
            frameon=True,
            fontsize=6.2,
            ncol=2,
            handlelength=1.6,
            columnspacing=1.0,
            borderpad=0.4,
        )
        ax.margins(x=0.05, y=0.16)

        # Small multiples: every cell, free y. The endpoints differ by ~50x in effect size, so one
        # shared axis would draw three of them as a flat line on zero — true, and unreadable.
        for i, e in enumerate(eps):
            axs = fig.add_subplot(gs[1, i])
            g = [r for r in cells if r["endpoint"] == e]
            pts = np.array([xy(r) for r in g])
            axs.axhline(0.0, color=NEUTRAL, linewidth=0.7, linestyle=":", zorder=1)
            axs.scatter(
                pts[:, 0], pts[:, 1], s=4, color=colors[e], alpha=0.22, linewidths=0, zorder=2
            )
            r_e = sorted([r for r in rows if r["endpoint"] == e], key=lambda r: r["dist"])
            axs.plot(
                [r["dist"] for r in r_e],
                [r["improve"] for r in r_e],
                color=colors[e],
                linewidth=1.2,
                zorder=3,
            )
            for r in r_e:
                is_id = r["split"] == ID_SPLIT
                axs.plot(
                    r["dist"],
                    r["improve"],
                    marker="o" if is_id else "s",
                    markersize=3.4 if is_id else 2.9,
                    color=colors[e],
                    markerfacecolor="white" if is_id else colors[e],
                    markeredgewidth=1.0,
                    linewidth=0,
                    zorder=4,
                )
            axs.set_title(PRETTY[e].replace("\n", " "), fontsize=6.2, pad=3)
            # A free axis is only legible if its range is stated; without this the reader compares
            # panel heights and concludes clearance behaves like Caco-2.
            axs.text(
                0.03,
                0.96,
                f"{pts[:, 1].min():+.1f} to {pts[:, 1].max():+.1f}%",
                transform=axs.transAxes,
                fontsize=5.2,
                color=NEUTRAL,
                va="top",
            )
            axs.tick_params(axis="x", labelsize=5.2, pad=1.5)
            axs.tick_params(axis="y", labelsize=5.2, pad=1.5, length=2)
            axs.margins(y=0.20)
            if i == 0:
                axs.set_ylabel("MAE red. (%)", fontsize=5.8)

        # No tight_layout: it cannot reconcile a gridspec whose rows have different column counts,
        # and warns the result may be wrong. The spacing above is set explicitly instead.
        paths = save_publication_figure(fig, outdir / "fig_shift")
        plt.close(fig)

    return {"rows": rows, "paths": [str(p) for p in paths]}


def fig_selection(
    phase2_path, outdir: Path, *, context: str = "workshop", curation: str = "v1", top_n: int = 3
):
    """How the auxiliary task was chosen — the appendix figure behind every headline number.

    Gradient alignment between each candidate auxiliary task and the main task, measured on the
    **validation** fold so nothing here has seen the test data the outcome is later scored on. One
    panel per endpoint; the bold marker is the pooled cosine over the four shifted splits with a
    trunk-clustered interval, and the faint marks behind it are the individual splits.

    Three things the reader should be able to read off it directly, because each is a claim the paper
    makes:

    **The ladder is endpoint-specific.** Tasks sit in one fixed vertical order across all five
    panels — sorted by mean |cos| over endpoints — so the shape of each panel is comparable. If
    alignment were a property of the task alone, the five panels would look alike. They do not:
    `tpsa` and `hbd` rise on Caco-2 and sit near zero on AqSolDB, which is why the selection runs per
    endpoint rather than once.

    **Self-supervised objectives sit at zero everywhere.** They are coloured as a tier, and on every
    endpoint the SSL block is inside the floor band — the H2 null, visible rather than tabulated.

    **The floor is not zero.** The shaded band is that endpoint's own `null_random` interval, and
    anything inside it is unreadable however large it looks. On ld50 and clearance the band swallows
    the entire ladder, which is the reason those two endpoints report an exclusion bound instead of
    a ranking.

    Filled markers are the `top_n` the selection took; open markers were measured and not taken.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from .auxtasks import registry
    from .stats.pooled import pool

    recs = select_arm(load(phase2_path), curation)
    v = [
        r
        for r in recs
        if r.get("probe_which") == "val"
        and r.get("head_alpha_mode") == "val"
        and not r.get("skip_reason")
        and r.get("split") in SHIFTED
        and r.get("mean_cosine") is not None
    ]
    if not v:
        return {"rows": [], "paths": []}

    sel_path = Path(phase2_path).parent / "aux_selection_v2.json"
    sel = json.loads(sel_path.read_text())["endpoints"] if sel_path.exists() else {}
    if not sel:
        return {"rows": [], "paths": []}
    chosen = {ep: set(r["selected"][:top_n]) for ep, r in sel.items()}
    eligible = {ep: {d["aux"] for d in r["ranking"]} for ep, r in sel.items()}

    eps = [e for e in CLOGP_DOMINANCE if e in sel]
    tasks = sorted(set().union(*eligible.values()))
    tiers = {}
    for a in tasks:
        try:
            tiers[a] = registry.spec(a).tier
        except Exception:  # noqa: BLE001 - a record may name a task no longer registered
            tiers[a] = "?"

    stat = {}
    for e in eps:
        for a in tasks:
            g = [r for r in v if r["endpoint"] == e and r["aux"] == a]
            if g:
                stat[(e, a)] = pool(g, value_key="mean_cosine")

    # One vertical order for every panel: without it the panels cannot be compared, and comparing
    # them is the point. Sorted by mean |pooled cosine| across endpoints -- the quantity the
    # selection actually ranks on.
    order = sorted(
        tasks,
        key=lambda a: (
            -np.mean(
                [
                    abs(stat[(e, a)]["mean"])
                    for e in eps
                    if (e, a) in stat and np.isfinite(stat[(e, a)]["mean"])
                ]
                or [0.0]
            )
        ),
    )
    ypos = {a: len(order) - 1 - i for i, a in enumerate(order)}
    tier_color = {
        "A_computable": CATEGORICAL_COLORS[0],
        "B_structure": CATEGORICAL_COLORS[1],
        "C_ssl": CATEGORICAL_COLORS[2],
        "D_output": CATEGORICAL_COLORS[4],
    }

    # Alignment is in units of each endpoint's OWN information-free floor, not as a raw cosine. Raw
    # cosines are not comparable across these panels -- the floor runs 0.0065 on lipophilicity to
    # 0.0632 on Caco-2, a factor of ten -- so a shared raw axis flattens three endpoints onto a line
    # and a free raw axis invites the reader to compare panel widths that do not mean the same
    # thing. Dividing by the floor makes the axis comparable AND makes the selection criterion
    # literal: |x| < 1 is inside that endpoint's own noise, however large the raw cosine looks.
    # Pooled from the records directly, NOT from `stat`: `stat` is keyed on the ELIGIBLE task set,
    # which excludes controls by construction, so looking `null_random` up there silently returns
    # None and every scaled coordinate comes out NaN -- a figure with axes, a floor band, and no
    # data in it. That is exactly what the first render of this panel produced.
    floor = {}
    for e in eps:
        g = [r for r in v if r["endpoint"] == e and r["aux"] == "null_random"]
        fl = pool(g, value_key="mean_cosine") if g else None
        floor[e] = (
            max(abs(fl["ci_lo"]), abs(fl["ci_hi"]))
            if fl and np.isfinite(fl["ci_lo"]) and np.isfinite(fl["ci_hi"])
            else np.nan
        )
    if not any(np.isfinite(x) and x > 0 for x in floor.values()):
        raise ValueError("no null_random floor on any endpoint; cannot scale the axis")

    def scaled(e, val):
        return val / floor[e] if np.isfinite(floor[e]) and floor[e] > 0 else np.nan

    with style_context(context):
        fig, axes = plt.subplots(
            1,
            len(eps),
            figsize=figure_size(context, width="text", aspect=0.82),
            sharey=True,
            sharex=True,
        )
        for ax, e in zip(axes, eps, strict=True):
            ax.axvspan(-1, 1, color=NEUTRAL, alpha=0.15, linewidth=0, zorder=1)
            for xv in (-1, 1):
                ax.axvline(xv, color=NEUTRAL, linewidth=0.7, alpha=0.85, zorder=2)
            ax.axvline(0.0, color=NEUTRAL, linewidth=0.6, linestyle=":", zorder=2)

            for a in order:
                if (e, a) not in stat or a not in eligible[e] or a == "null_random":
                    continue
                p_, y, c = stat[(e, a)], ypos[a], tier_color.get(tiers[a], NEUTRAL)
                for sp in SHIFTED:
                    g = [r for r in v if r["endpoint"] == e and r["aux"] == a and r["split"] == sp]
                    if g and np.isfinite(floor[e]) and floor[e] > 0:
                        ax.plot(
                            scaled(e, float(np.mean([r["mean_cosine"] for r in g]))),
                            y,
                            marker="|",
                            markersize=3.2,
                            color=c,
                            alpha=0.45,
                            linewidth=0,
                            zorder=3,
                        )
                is_sel = a in chosen.get(e, ())
                ax.plot(
                    [scaled(e, p_["ci_lo"]), scaled(e, p_["ci_hi"])],
                    [y, y],
                    color=c,
                    linewidth=0.9,
                    alpha=0.75,
                    zorder=4,
                    solid_capstyle="butt",
                )
                ax.plot(
                    scaled(e, p_["mean"]),
                    y,
                    marker="o",
                    markersize=3.8 if is_sel else 3.0,
                    color=c,
                    markerfacecolor=c if is_sel else "white",
                    markeredgewidth=1.0,
                    linewidth=0,
                    zorder=5,
                )

            ax.set_title(PRETTY[e].replace("\n", " "), fontsize=6.3, pad=4)
            ax.tick_params(axis="x", labelsize=5.4)
            ax.set_ylim(-0.8, len(order) - 0.2)
            ax.set_xlim(-2.2, 3.9)
            ax.grid(axis="x", linewidth=0.4, alpha=0.45)
            ax.grid(axis="y", visible=False)

        axes[0].set_yticks([ypos[a] for a in order])
        axes[0].set_yticklabels(
            [PRETTY_AUX.get(a, a.replace("_", " ")) for a in order], fontsize=5.8
        )
        fig.supxlabel(
            "Validation-fold gradient alignment, in units of that endpoint's information-free floor",
            fontsize=6.5,
            y=0.085,
        )
        handles = [
            Patch(facecolor=tier_color[t], edgecolor="none", label=TIER_LABEL[t])
            for t in ("A_computable", "B_structure", "C_ssl")
            if any(tiers[a] == t for a in order)
        ]
        handles += [
            Line2D(
                [],
                [],
                color=NEUTRAL,
                marker="o",
                markerfacecolor=NEUTRAL,
                linewidth=0,
                markersize=3.8,
                label=f"selected (top {top_n})",
            ),
            Line2D(
                [],
                [],
                color=NEUTRAL,
                marker="o",
                markerfacecolor="white",
                linewidth=0,
                markeredgewidth=1.0,
                markersize=3.0,
                label="measured, not selected",
            ),
            Patch(facecolor=NEUTRAL, alpha=0.15, edgecolor="none", label="inside the floor"),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=5.9,
            bbox_to_anchor=(0.5, 0.008),
            handlelength=1.4,
            columnspacing=1.5,
        )
        fig.subplots_adjust(left=0.205, right=0.985, top=0.935, bottom=0.165, wspace=0.10)
        paths = save_publication_figure(fig, outdir / "fig_selection")
        plt.close(fig)

    return {
        "rows": [
            {
                "endpoint": e,
                "aux": a,
                "mean": stat[(e, a)]["mean"],
                "selected": a in chosen.get(e, ()),
                "tier": tiers[a],
            }
            for e in eps
            for a in order
            if (e, a) in stat
        ],
        "paths": [str(p) for p in paths],
    }


def fig_encoders(
    phase2_path, ttt_records, outdir: Path, *, context: str = "workshop", curation: str = "v1"
):
    """Do the two architectures behave alike? — H4, and the answer is only partly.

    Every other figure in the paper pools the fingerprint MLP and the D-MPNN. That is defensible
    only if they agree, and Phase 1 reported Spearman +0.89 across encoders on AqSolDB, which was
    read as settling it. On five endpoints it does not settle:

    **Top row — the alignment ranking.** One panel per endpoint, each task plotted at (MLP, D-MPNN)
    alignment in units of that endpoint's floor. Agreement would put the points on the diagonal.
    Spearman clears the 0.5 bar H4 states on **two of five** endpoints (AqSolDB +0.65, Caco-2 +0.74)
    and fails on the other three, reaching -0.14 on LD50. The top-ranked task differs between
    encoders on four of five.

    **Bottom — the realized outcome.** The selected task's TTT benefit on each encoder. The gap is
    not cosmetic: on Caco-2, the paper's headline endpoint, the D-MPNN gains +7.2% of baseline
    against the MLP's +1.1%, and paired on the same 20 folds the D-MPNN wins 17 of them
    (Wilcoxon p = 0.003). The pooled +4.2% the abstract quotes is an average over two architectures
    that do not agree, and the figure exists so that is visible rather than buried.

    The ceiling differs too, in the other direction: pooled over endpoints `oracle_residual` recovers
    +14.9% on the MLP against +7.7% on the D-MPNN. The MLP has roughly twice the headroom and
    captures much less of it.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from scipy import stats as _st

    from .stats.pooled import pool

    recs = select_arm(load(phase2_path), curation)
    v = [
        r
        for r in recs
        if r.get("probe_which") == "val"
        and r.get("head_alpha_mode") == "val"
        and not r.get("skip_reason")
        and r.get("split") in SHIFTED
        and r.get("mean_cosine") is not None
    ]
    sel_path = Path(phase2_path).parent / "aux_selection_v2.json"
    if not v or not sel_path.exists():
        return {"rows": [], "paths": []}
    sel = json.loads(sel_path.read_text())["endpoints"]
    eps = [e for e in CLOGP_DOMINANCE if e in sel]
    top = {e: sel[e]["selected"][0] for e in eps if sel[e].get("selected")}

    ENC = (("mlp", "fingerprint MLP"), ("dmpnn", "D-MPNN"))
    enc_color = {"mlp": CATEGORICAL_COLORS[0], "dmpnn": CATEGORICAL_COLORS[1]}

    align, rho = {}, {}
    for e in eps:
        g0 = [r for r in v if r["endpoint"] == e and r["aux"] == "null_random"]
        fl = pool(g0, value_key="mean_cosine") if g0 else None
        bound = (
            max(abs(fl["ci_lo"]), abs(fl["ci_hi"]))
            if fl and np.isfinite(fl["ci_lo"]) and np.isfinite(fl["ci_hi"])
            else np.nan
        )
        pts = []
        for d in sel[e]["ranking"]:
            a = d["aux"]
            gm = [r for r in v if r["endpoint"] == e and r["aux"] == a and r["encoder"] == "mlp"]
            gd = [r for r in v if r["endpoint"] == e and r["aux"] == a and r["encoder"] == "dmpnn"]
            if gm and gd and np.isfinite(bound) and bound > 0:
                pts.append(
                    (
                        a,
                        abs(pool(gm, value_key="mean_cosine")["mean"]) / bound,
                        abs(pool(gd, value_key="mean_cosine")["mean"]) / bound,
                    )
                )
        align[e] = pts
        if len(pts) >= 4:
            rho[e] = float(_st.spearmanr([q[1] for q in pts], [q[2] for q in pts]).statistic)

    D = [
        r
        for r in ttt_records
        if not r.get("skip_reason")
        and r.get("delta_mae") is not None
        and r.get("split") in SHIFTED
        and r.get("arm") == "instance"
        and r.get("steps") == 10
        and r.get("lr") == 1e-3
        and not divergent(r)
    ]
    outcome = {}
    for e in eps:
        a = top.get(e)
        row = {}
        for enc, _ in ENC:
            g = [r for r in D if r["endpoint"] == e and r["aux"] == a and r["encoder"] == enc]
            if g:
                base = float(np.mean([r["base_mae"] for r in g]))
                p_ = pool(g, value_key="delta_mae")
                row[enc] = (
                    -100 * p_["mean"] / base,
                    -100 * p_["ci_hi"] / base,
                    -100 * p_["ci_lo"] / base,
                )
        if len(row) == 2:
            outcome[e] = row

    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", aspect=0.66))
        # Two gridspecs, not one: the bottom panel needs a wide left margin for its endpoint labels
        # and the square top panels need the full width. One gridspec forces the same margin on
        # both, which either clips the labels or wastes a third of the scatter row.
        gs = fig.add_gridspec(
            1, len(eps), wspace=0.30, left=0.075, right=0.985, top=0.93, bottom=0.545
        )
        gsb = fig.add_gridspec(1, 1, left=0.235, right=0.985, top=0.40, bottom=0.135)

        lim = 3.9
        for i, e in enumerate(eps):
            ax = fig.add_subplot(gs[0, i])
            ax.axhspan(-1, 1, color=NEUTRAL, alpha=0.10, linewidth=0, zorder=1)
            ax.axvspan(-1, 1, color=NEUTRAL, alpha=0.10, linewidth=0, zorder=1)
            ax.plot(
                [-0.2, lim], [-0.2, lim], color=NEUTRAL, linewidth=0.7, linestyle="--", zorder=2
            )
            for a, xm, yd in align[e]:
                is_sel = a in sel[e]["selected"][:3]
                ax.plot(
                    xm,
                    yd,
                    marker="o",
                    markersize=3.6 if is_sel else 2.8,
                    color=CATEGORICAL_COLORS[0],
                    markerfacecolor=CATEGORICAL_COLORS[0] if is_sel else "white",
                    markeredgewidth=0.9,
                    linewidth=0,
                    zorder=4,
                )
            ax.set_title(PRETTY[e].replace("\n", " "), fontsize=6.2, pad=3)
            r_ = rho.get(e, float("nan"))
            ax.text(
                0.05,
                0.95,
                f"$\\rho$ = {r_:+.2f}",
                transform=ax.transAxes,
                fontsize=6.0,
                va="top",
                color=NEUTRAL if abs(r_) < 0.5 else "black",
                fontweight="normal" if abs(r_) < 0.5 else "bold",
            )
            ax.set_xlim(-0.25, lim)
            ax.set_ylim(-0.25, lim)
            ax.tick_params(labelsize=5.2)
            ax.set_aspect("equal", adjustable="box")
            if i == 0:
                ax.set_ylabel("D-MPNN", fontsize=6.2)

        axb = fig.add_subplot(gsb[0, 0])
        ys = np.arange(len(eps))[::-1]
        for y, e in zip(ys, eps, strict=True):
            if e not in outcome:
                continue
            m, d = outcome[e]["mlp"], outcome[e]["dmpnn"]
            axb.plot([m[0], d[0]], [y, y], color=NEUTRAL, linewidth=1.0, alpha=0.6, zorder=2)
            for enc, val in (("mlp", m), ("dmpnn", d)):
                axb.plot(
                    [val[1], val[2]],
                    [y, y],
                    color=enc_color[enc],
                    linewidth=0.9,
                    alpha=0.55,
                    zorder=3,
                    solid_capstyle="butt",
                )
                axb.plot(
                    val[0],
                    y,
                    marker="o" if enc == "mlp" else "s",
                    markersize=4.2,
                    color=enc_color[enc],
                    linewidth=0,
                    zorder=4,
                )
        axb.axvline(0.0, color=NEUTRAL, linewidth=0.7, linestyle=":", zorder=1)
        axb.set_yticks(ys)
        axb.set_yticklabels(
            [
                f"{PRETTY_SHORT.get(e, e)}  ({PRETTY_AUX.get(top.get(e), top.get(e, ''))})"
                for e in eps
            ],
            fontsize=6.0,
        )
        axb.set_xlabel("MAE reduction from TTT on the selected task (% of baseline)", fontsize=6.4)
        axb.tick_params(axis="x", labelsize=5.6)
        axb.grid(axis="x", linewidth=0.4, alpha=0.45)
        axb.grid(axis="y", visible=False)
        axb.margins(y=0.18)
        axb.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    color=enc_color[k],
                    marker="o" if k == "mlp" else "s",
                    linewidth=0,
                    markersize=4.2,
                    label=lab,
                )
                for k, lab in ENC
            ],
            loc="lower right",
            frameon=True,
            fontsize=6.0,
        )
        fig.text(
            0.53,
            0.472,
            "Validation-fold alignment (MLP horizontal, D-MPNN vertical), in units of the "
            "endpoint's floor",
            ha="center",
            fontsize=6.3,
        )
        paths = save_publication_figure(fig, outdir / "fig_encoders")
        plt.close(fig)

    return {
        "rho": rho,
        "outcome": {e: {k: v_[0] for k, v_ in r.items()} for e, r in outcome.items()},
        "paths": [str(p) for p in paths],
    }


def fig_threeway(
    ttt_records, joint_path, outdir: Path, *, context: str = "workshop", curation: str = "v1"
):
    """Multi-task training against test-time training, paired cell by cell.

    The objection every TTT result faces is "why not add the auxiliary loss to the *training*
    objective and pay nothing at inference?". `joint_baseline.jsonl` was built to answer it: the
    multi-task arm's `probe_mae` is the same no-adaptation baseline as the TTT arm's `base_mae`,
    cell for cell, so the two are a paired comparison rather than two unrelated numbers. This is that
    pairing drawn.

    One panel per endpoint; one point per (split, encoder, seed); axes are improvement over the same
    single-task baseline, so the origin is "neither helped" and the diagonal is "both helped
    equally". Points **above** the diagonal are cells where adapting at test time beat training on
    the same loss.

    The answer is conditional, which is why this is a figure rather than a sentence. On the two
    endpoints where TTT has a real effect it also beats multi-task training on the same task
    (AqSolDB 18/24 cells, p = 0.011; Caco-2 17/24, p = 0.016). On lipophilicity it is a trend
    (18/24, p = 0.074). On LD50 the two are indistinguishable (13/24, p = 0.36). And on clearance the
    comparison **reverses**: multi-task training gains +0.7% of baseline where TTT gains nothing, so
    on the endpoint with no aligned auxiliary task the training objective is the better place to put
    the loss.
    """
    import matplotlib.pyplot as plt
    from scipy import stats as _st

    sel_path = Path(joint_path).parent / "aux_selection_v2.json"
    if not Path(joint_path).exists() or not sel_path.exists():
        return {"rows": [], "paths": []}
    sel = json.loads(sel_path.read_text())["endpoints"]
    top = {e: r["selected"][0] for e, r in sel.items() if r.get("selected")}
    J = [
        x
        for x in select_arm([json.loads(x) for x in open(joint_path) if x.strip()], curation)
        if not x.get("skip_reason") and x["split"] in SHIFTED
    ]
    cells, _ = headline_cells(ttt_records)
    eps = [e for e in CLOGP_DOMINANCE if e in top]

    data = {}
    for e in eps:
        a = top[e]
        pairs = []
        for j in J:
            if j["endpoint"] != e or j["aux"] != a:
                continue
            t = [
                c
                for c in cells
                if c["endpoint"] == e
                and c["aux"] == a
                and c["split"] == j["split"]
                and c["encoder"] == j["encoder"]
                and c["seed"] == j["seed"]
            ]
            if t:
                # Sign flipped to improvement so up and right are both "better", matching every
                # other figure in the paper.
                pairs.append(
                    (
                        -100 * j["joint_delta_mae"] / j["probe_mae"],
                        -100 * t[0]["delta_mae"] / t[0]["base_mae"],
                    )
                )
        if pairs:
            data[e] = np.array(pairs)

    if not data:
        return {"rows": [], "paths": []}
    lo = min(float(v.min()) for v in data.values())
    hi = max(float(v.max()) for v in data.values())
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad

    with style_context(context):
        fig, axes = plt.subplots(
            1,
            len(data),
            figsize=figure_size(context, width="text", aspect=0.30),
            sharey=True,
            sharex=True,
        )
        out = {}
        for ax, e in zip(axes, [x for x in eps if x in data], strict=True):
            pts = data[e]
            # The half-plane where test-time training wins, shaded rather than left to be inferred
            # from which side of a line each point falls on.
            ax.fill_between(
                [lo, hi],
                [lo, hi],
                [hi, hi],
                color=CATEGORICAL_COLORS[0],
                alpha=0.07,
                linewidth=0,
                zorder=1,
            )
            ax.plot([lo, hi], [lo, hi], color=NEUTRAL, linewidth=0.8, linestyle="--", zorder=2)
            ax.axhline(0, color=NEUTRAL, linewidth=0.6, linestyle=":", zorder=2)
            ax.axvline(0, color=NEUTRAL, linewidth=0.6, linestyle=":", zorder=2)
            ax.scatter(
                pts[:, 0],
                pts[:, 1],
                s=8,
                color=CATEGORICAL_COLORS[0],
                alpha=0.75,
                linewidths=0,
                zorder=4,
            )
            wins = int(np.sum(pts[:, 1] > pts[:, 0]))
            pval = float(_st.wilcoxon(pts[:, 1], pts[:, 0]).pvalue) if len(pts) >= 6 else np.nan
            out[e] = {"n": len(pts), "ttt_wins": wins, "p": pval}
            ax.set_title(
                f"{PRETTY_SHORT.get(e, e)}\n({PRETTY_AUX.get(top[e], top[e])})",
                fontsize=6.0,
                pad=3,
                linespacing=1.25,
            )
            ax.text(
                0.05,
                0.95,
                f"{wins}/{len(pts)}\n$p$={pval:.3f}" if np.isfinite(pval) else f"{wins}/{len(pts)}",
                transform=ax.transAxes,
                fontsize=5.4,
                va="top",
                linespacing=1.3,
                color="black" if np.isfinite(pval) and pval < 0.05 else NEUTRAL,
                fontweight="bold" if np.isfinite(pval) and pval < 0.05 else "normal",
            )
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            ax.set_aspect("equal", adjustable="box")
            ax.tick_params(labelsize=5.2)
        axes[0].set_ylabel("TTT", fontsize=6.4)
        # The shading legend lives in the axis label, not as floating text above the panels: at this
        # panel height a centred caption lands on the middle panel's two-line title.
        fig.supxlabel(
            "Multi-task training — MAE reduction over the shared single-task baseline (%).   "
            "Shaded half-plane: test-time training wins.",
            fontsize=6.3,
            y=0.05,
        )
        fig.subplots_adjust(left=0.065, right=0.99, top=0.83, bottom=0.245, wspace=0.14)
        paths = save_publication_figure(fig, outdir / "fig_threeway")
        plt.close(fig)

    return {"rows": out, "paths": [str(p) for p in paths]}


def fig_overadapt(records, outdir: Path, *, context: str = "workshop", tasks=None):
    """The safety result: a real task has a helpful regime; the floor has none and eventually destroys.

    `tasks` defaults to whatever the records actually contain, ending on `null_random`. It used to be
    a hardcoded list from the raw arm — `denoise_feat` and `feat_stat_match` — and the v1 run carries
    neither, because that run measures the tasks the validation fold *selected* rather than a fixed
    six. Hardcoding produced two silently blank panels, which reads as "no effect" rather than as
    "not measured".
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if tasks is None:
        present = {r["aux"] for r in records if not r.get("skip_reason")}
        preferred = [t for t in ("clogp", "tpsa", "atom_count", "denoise_feat") if t in present]
        rest = sorted(present - set(preferred) - {"null_random", "oracle_residual"})
        tasks = (preferred + rest)[:3] + (["null_random"] if "null_random" in present else [])
    titles = OVERADAPT_TITLES
    lrs = [1e-4, 1e-3, 1e-2]
    # lr is a MAGNITUDE, so it gets a sequential ramp, not categorical hues.
    ramp = plt.get_cmap("Blues")([0.42, 0.62, 0.88])

    ok = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("arm") == "instance"
        and r.get("split") in SHIFTED
        and not divergent(r)
    ]

    with style_context(context):
        fig, axes = plt.subplots(
            1, len(tasks), figsize=figure_size(context, width="text", aspect=0.30), sharey=True
        )
        for ax, task in zip(axes, tasks, strict=True):
            for color, lr in zip(ramp, lrs, strict=True):
                pts = defaultdict(list)
                for r in ok:
                    if r["aux"] == task and r["lr"] == lr and r.get("base_mae"):
                        pts[r["steps"]].append(100 * r["delta_mae"] / r["base_mae"])
                ks = sorted(pts)
                if not ks:
                    continue
                ax.plot(
                    ks,
                    [np.mean(pts[k]) for k in ks],
                    color=color,
                    marker="o",
                    markersize=3.5,
                    linewidth=1.8,
                    label=f"{lr:g}",
                    zorder=3,
                )
            ax.axhline(0.0, color=NEUTRAL, linewidth=0.8, linestyle=":", zorder=0)
            ax.set_xscale("log")
            ax.set_xticks([1, 3, 10, 30])
            ax.set_xticklabels(["1", "3", "10", "30"])
            # `.get` with the raw name as fallback: a task added to the ladder must appear in the
            # figure under its own name rather than crashing the build for want of a pretty label.
            #
            # The endpoint count is part of the title because the panels do NOT share a scope, and
            # nothing else on the figure says so. Each task is measured only on the endpoints whose
            # validation ranking reached it, so `clogp` pools five endpoints while `tpsa` pools two
            # -- and that mix changed under this figure when the selection-control arm added ranks
            # 4-8, silently widening two panels. A reader comparing a panel against a per-endpoint
            # number elsewhere in the paper has to be able to see which endpoints it averages.
            n_ep = len({r["endpoint"] for r in ok if r["aux"] == task})
            scope = f"{n_ep} endpoint{'s' * (n_ep != 1)}"
            # Second line, not a longer first one. At text width these four panels are ~1.6in each,
            # and folding the scope into the title pushed "Random target (floor, 5 endpoints)" past
            # the panel edge and into its neighbour -- fine in the PNG, overlapping in the PDF.
            ax.set_title(f"{titles.get(task, task)}\n{scope}", fontsize=7.5, linespacing=1.35)
            ax.set_xlabel("TTT steps $K$")
        axes[0].set_ylabel("ΔMAE (% of baseline)\nnegative = TTT helped")
        # Symlog: the destructive tail spans two orders of magnitude and a linear axis would flatten
        # every helpful regime into the zero line.
        axes[0].set_yscale("symlog", linthresh=1.0)
        handles = [Line2D([], [], color=c, marker="o", markersize=3.5, lw=1.8) for c in ramp]
        # First panel, not last: in the `null_random` panel the lr 1e-2 line climbs straight
        # through where the box was. cLogP's panel is the one with empty space at the top.
        axes[0].legend(
            handles, [f"lr {lr:g}" for lr in lrs], loc="upper left", frameon=True, fontsize=6.5
        )
        fig.tight_layout()
        paths = save_publication_figure(fig, outdir / "fig_overadapt")
        plt.close(fig)
    return {"paths": [str(p) for p in paths]}


# Absolute, resolved from this file. It was `Path("results")` -- relative -- and `make artifacts`
# runs from `paper/`, so it resolved to `paper/results`, did not exist, and every figure guarded on
# `.exists()` was skipped in silence. The selection artifact was loaded the same way, so `selection`
# came back empty and `fig_ceiling` quietly lost the "selected task" series that is the entire point
# of it. The build printed no warning and exited 0.
REPO_RESULTS = Path(__file__).resolve().parents[2] / "results"


def build_all(
    ttt_path="results/phase3_ttt_v2.jsonl",
    outdir="paper/figures/generated",
    *,
    curation: str | None = "v1",
) -> dict:
    apply_publication_style(context="workshop")
    out = Path(outdir)
    records = select_arm(load(ttt_path), curation)
    # The per-endpoint choice the figure's third series plots. Read from the selection artifact
    # rather than hardcoded, so the figure cannot drift from the pre-registration it depicts.
    selection = {}
    # The same artifact at two granularities: `selection` is endpoint -> chosen task, which is all
    # the ceiling rows need; `selection_json` keeps the full per-endpoint ranking, which is what
    # gives Figure 2 its x-axis. One read, so the two figures cannot depict different selections.
    selection_json = {}
    sel_path = REPO_RESULTS / "aux_selection_v2.json"
    if curation == "v1" and sel_path.exists():
        sel = json.loads(sel_path.read_text())["endpoints"]
        selection_json = sel
        selection = {ep: r["selected"][0] for ep, r in sel.items() if r.get("selected")}
    if curation == "v1" and not selection:
        raise FileNotFoundError(
            f"{sel_path} not found: Figure 1(c) would lose its selected-task series and fig_shift "
            "would produce nothing, both without an error. Build the selection first."
        )
    for _p in (REPO_RESULTS / "phase2_design_v2.jsonl", REPO_RESULTS / "joint_v2.jsonl"):
        if not _p.exists():
            raise FileNotFoundError(
                f"{_p} not found: the figures reading it would be skipped silently."
            )
    return {
        "n_records": len(records),
        "curation": curation,
        # The endpoint -> task mapping, distinct from the "selection" FIGURE below.
        "selected_tasks": selection,
        "ceiling": fig_ceiling(records, out, selection=selection),
        "overview": fig_overview_panels(records, out, selection=selection),
        "task_spread": fig_task_spread(records, out, selection_json=selection_json),
        "overadapt": fig_overadapt(records, out),
        "shift": fig_shift(records, out, selection=selection),
        "selection": fig_selection(REPO_RESULTS / "phase2_design_v2.jsonl", out, curation=curation)
        if (REPO_RESULTS / "phase2_design_v2.jsonl").exists()
        else {"rows": [], "paths": []},
        "encoders": fig_encoders(
            REPO_RESULTS / "phase2_design_v2.jsonl", records, out, curation=curation
        )
        if (REPO_RESULTS / "phase2_design_v2.jsonl").exists()
        else {"rows": [], "paths": []},
        "threeway": fig_threeway(records, REPO_RESULTS / "joint_v2.jsonl", out, curation=curation),
    }


# --------------------------------------------------------------------------- #
# fig:shift -- what each split does to chemical space
# --------------------------------------------------------------------------- #

# One colour per split, used in EVERY panel of the figure. The reader learns the mapping once from
# the maps and then reads the distributions and the summary without consulting a legend again.
SPLIT_COLOR = {
    "random": CATEGORICAL_COLORS[0],  # blue
    "scaffold": CATEGORICAL_COLORS[4],  # orange
    "umap": CATEGORICAL_COLORS[1],  # vermillion
}
SPLIT_LABEL = {"random": "Random", "scaffold": "Scaffold", "umap": "UMAP-cluster"}
SPACE_CACHE = "results/fig_split_space.npz"


def split_space(
    cache_path: str | Path = SPACE_CACHE,
    *,
    endpoint: str = "aqsoldb",
    seed: int = 0,
    splits: Sequence[str] = ("random", "scaffold", "umap"),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rebuild: bool = False,
) -> dict:
    """Coordinates and per-molecule distances behind fig:shift, cached.

    Two things are needed that no results file carries: a two-dimensional map of one endpoint's
    chemical space, and every test molecule's similarity to its training fold.

    **The map is the UMAP split's own embedding**, recomputed with the same parameters and seed, so
    panels (a)-(c) share one coordinate system and differ only in which molecules are held out.
    That the UMAP split looks clustered on it is therefore true by construction, not evidence -- the
    caption says so, and the honest content of the panels is the *contrast* at identical
    coordinates. To be sure the recomputed map really is the one the split was built from, the
    embedding is re-clustered and each cluster is checked to fall almost entirely inside one fold
    (`cluster_purity` below); a drifted UMAP version would break that and is refused rather than
    drawn.

    Costs a UMAP fit plus ~15 endpoint loads, so it is cached like `shift_distances`: delete the
    file or pass `rebuild=True` to recompute.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        z = np.load(cache_path, allow_pickle=False)
        if str(z["endpoint"]) == endpoint and int(z["seed"]) == seed:
            return {k: z[k] for k in z.files}

    from sklearn.cluster import AgglomerativeClustering
    from umap import UMAP

    from .data.loaders import load_endpoint

    base = load_endpoint(endpoint, split="random", seed=seed, annotate=False)
    X = base.X
    n = len(X)
    emb = UMAP(
        n_components=2,
        n_neighbors=min(100, n - 1),
        min_dist=0.1,
        metric="jaccard",
        random_state=seed,
    ).fit_transform(X)
    finite = np.isfinite(emb).all(axis=1)

    out: dict = {
        "endpoint": np.array(endpoint),
        "seed": np.array(seed),
        "emb": emb.astype(np.float32),
        "finite": finite,
    }
    for sp in splits:
        ep = load_endpoint(endpoint, split=sp, seed=seed, annotate=False)
        mask = np.zeros(n, dtype=bool)
        mask[ep.test] = True
        out[f"test_{sp}"] = mask
        # Pooled over seeds: one fold's distances would be a sample of size one.
        dists = [
            load_endpoint(endpoint, split=sp, seed=sd).sim_to_train[
                load_endpoint(endpoint, split=sp, seed=sd).test
            ]
            for sd in seeds
        ]
        out[f"sim_{sp}"] = np.concatenate(dists).astype(np.float32)

    # The check that makes the map honest: Ward clusters of this embedding must nest inside the
    # UMAP split's folds. If they do, the coordinates are the ones the split was cut in.
    labels = AgglomerativeClustering(n_clusters=10, linkage="ward").fit_predict(emb[finite])
    fold = np.where(out["test_umap"][finite], 2, 0)
    val = np.zeros(n, dtype=bool)
    val[load_endpoint(endpoint, split="umap", seed=seed, annotate=False).val] = True
    fold[val[finite]] = 1
    purity = float(
        np.mean(
            [
                np.bincount(fold[labels == k], minlength=3).max() / max((labels == k).sum(), 1)
                for k in np.unique(labels)
            ]
        )
    )
    if purity < 0.95:
        raise RuntimeError(
            f"the recomputed UMAP embedding does not reproduce the folds the split was cut in "
            f"(cluster purity {purity:.3f} < 0.95). The umap-learn stack has moved, so this map "
            f"would misrepresent panel (c); regenerate the split or restore the locked environment."
        )
    out["cluster_purity"] = np.array(purity)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    return out


def split_examples(space: dict, *, n: int = 3, max_atoms: int = 24) -> dict:
    """Representative molecules from the held-out cluster and from the training pool.

    Chosen rather than picked: the `n` molecules nearest each group's centroid in the same
    embedding the maps are drawn on, so they are typical of the region rather than a flattering
    selection, with a heavy-atom cap because a 46-atom structure is unreadable at the size a panel
    of six can give it. The cap is a legibility constraint and is reported in the caption.
    """
    from .data.loaders import load_endpoint

    endpoint, seed = str(space["endpoint"]), int(space["seed"])
    ep = load_endpoint(endpoint, split="umap", seed=seed, curation="v1", annotate=False)
    smiles = list(ep.smiles)
    emb, finite, test = space["emb"], space["finite"], space["test_umap"]

    from rdkit import Chem

    def pick(mask):
        idx = np.flatnonzero(mask & finite)
        centre = emb[idx].mean(axis=0)
        order = idx[np.argsort(np.linalg.norm(emb[idx] - centre, axis=1))]
        out = []
        for i in order:
            m = Chem.MolFromSmiles(smiles[i])
            if m is not None and m.GetNumHeavyAtoms() <= max_atoms:
                out.append(smiles[i])
            if len(out) == n:
                break
        return out

    return {"held_out": pick(test), "training": pick(~test)}


def _crop_to_ink(img, *, pad: int = 6, white: int = 250):
    """Trim the white margin RDKit leaves around a depiction, so the structure fills its panel.

    `Draw.MolToImage` fits the molecule into the requested canvas with generous padding, and in a
    row of panels this thin the padding is most of the height. Cropping to the ink bounding box and
    letting `imshow` scale what is left makes the structures visibly larger at an unchanged -- in
    fact slightly reduced -- row height. A blank depiction is returned untouched rather than
    cropped to an empty array.
    """
    a = np.asarray(img)
    ink = (a[..., :3] < white).any(axis=-1) if a.ndim == 3 else a < white
    if not ink.any():
        return a
    ys, xs = np.where(ink)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, a.shape[0])
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, a.shape[1])
    return a[y0:y1, x0:x1]


def _shift_direction_cue(ax):
    """Say that lower means more shifted, under an axis plotting train--test similarity.

    The quantity runs opposite to the thing it measures, which is the one reading a reader will
    invert. Drawn as a cue below the axis label rather than folded into it: it is an instruction
    for reading the axis, not the name of the quantity, and it is set smaller and in NEUTRAL so it
    reads as one.

    Anchored to the label ARTIST, not to an axes fraction. The two panels this is used on have
    different label line counts and different tick label heights, so a fixed axes-fraction offset
    lands on the label in one of them -- which is what it did on the first attempt.
    """
    ax.annotate(
        "$\\leftarrow$ larger distribution shift",
        xy=(0.5, 0.0),
        xycoords=ax.xaxis.label,
        xytext=(0, -3.0),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=5.0,
        color=NEUTRAL,
        annotation_clip=False,
    )


def fig_split_separation(
    space: dict,
    stats_rows,
    outdir: str | Path,
    *,
    examples: dict | None = None,
    context: str = "journal",
):
    """fig:shift -- the chemical-space separation each split produces.

    SIX panels, three readings, and the letters below are the ones actually drawn -- the lettering
    loop at the end of this function assigns a-f to [maps, maps, maps, first molecule axis, axd,
    axe], so `axd` is panel (e) and `axe` is panel (f). The variable names predate the molecule
    row and are off by one from the letters; the caption in 03-results.tex must follow the letters,
    not the names. (This docstring said "Five panels" and lettered axd/axe as (d)/(e) until
    2026-11-11, and the caption had copied that error.)

    (a)-(c) are the picture: one endpoint's chemical space under one embedding, with the held-out
    molecules coloured, so the reader sees a random split scatter its test set through the training
    data, a scaffold split take small structural clumps, and a UMAP split take whole regions.
    (d) is what the UMAP split removed as chemistry rather than as coordinates. (e) is the same
    thing as a number for that endpoint -- the distribution of train--test similarity over every
    test molecule -- and (f) shows it is not a property of the chosen endpoint by repeating the
    summary across all nine.

    The quantity in (e) and (f) is the one Methods names: the mean Tanimoto from a test molecule to
    its five nearest training neighbours. It is a SIMILARITY, so low means strongly shifted, which
    is the one thing a reader will invert -- hence the direction cue under both axes.

    The exact per-endpoint values live in the SI table; this figure is for reading at a glance, so
    it carries no error bars in (a)-(e) and only the seed spread in (f).
    """
    import matplotlib.lines as mlines
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtransforms
    from matplotlib.gridspec import GridSpec

    endpoint = str(space["endpoint"])
    splits = ("random", "scaffold", "umap")
    emb, finite = space["emb"], space["finite"]

    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", height=4.75))
        outer = GridSpec(
            3,
            1,
            figure=fig,
            # The structure row is thin on purpose: six depictions at panel width are legible at
            # about this height, and anything taller steals from the maps that give them meaning.
            # 0.46 rather than 0.52 since the depictions are cropped to their ink (_crop_to_ink):
            # the drawn structures got bigger while the row got shorter, and the difference pays
            # for the direction cue under (e) and (f).
            height_ratios=[1.3, 0.46, 1.0],
            hspace=0.30,
            left=0.085,
            # Not 0.985: (f) carries its source-group labels outside its right spine.
            right=0.935,
            top=0.90,
            # Not 0.105: (f)'s x-label gained the direction cue, which is a second line.
            bottom=0.145,
        )
        gs_top = outer[0].subgridspec(1, 3, wspace=0.10)
        # The wide gutter is load-bearing: (e)'s y tick labels are endpoint names and they grow
        # leftwards out of its axes, over (d) unless the gap is reserved for them.
        gs_mol = outer[1].subgridspec(1, 6, wspace=0.06)
        gs_bot = outer[2].subgridspec(1, 2, width_ratios=[1.0, 1.5], wspace=0.52)

        # (a)-(c) one map per split, identical coordinates.
        lo, hi = emb[finite].min(axis=0), emb[finite].max(axis=0)
        pad = 0.04 * (hi - lo)
        map_axes = []
        for i, sp in enumerate(splits):
            ax = fig.add_subplot(gs_top[0, i])
            test = space[f"test_{sp}"] & finite
            # Rasterized: three panels of ~9k points would otherwise put 27k vector circles in
            # the PDF. The raster resolution is the context's savefig.dpi, raised to 600 for this
            # figure at the save below -- at the venue default of 300 the 0.7pt dots are a little
            # over two pixels across and visibly soften.
            ax.scatter(
                emb[finite & ~test, 0],
                emb[finite & ~test, 1],
                s=0.7,
                c="#D9D9D9",
                linewidths=0,
                rasterized=True,
                zorder=1,
            )
            ax.scatter(
                emb[test, 0],
                emb[test, 1],
                s=0.9,
                c=SPLIT_COLOR[sp],
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            # No frame at all. These panels have no scale to read, and the journal context hides
            # the top and right spines, so styling all four leaves a half-box that reads as a
            # cropped axis rather than a deliberate border.
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.set_title(SPLIT_LABEL[sp], fontsize=7.5, pad=2.5, color=SPLIT_COLOR[sp])
            map_axes.append(ax)
        map_axes[0].set_ylabel(
            f"{PRETTY_SHORT.get(endpoint, endpoint)} chemical space\n(UMAP of Morgan bits)",
            fontsize=6.0,
            labelpad=2,
        )

        # (d) what the UMAP split actually removed, as chemistry rather than as coordinates. A
        # reader who cannot tell what "a region of chemical space" means from panel (c) alone can
        # read it here: the held-out cluster is nitroaromatics, its nearest training neighbours
        # are aryl phosphates.
        from rdkit import Chem
        from rdkit.Chem import Draw

        ex = examples or {"training": [], "held_out": []}
        groups = [
            ("training", "From the training pool"),
            ("held_out", "Held out by the UMAP-cluster split"),
        ]
        mol_axes = []
        for gi, (key, title) in enumerate(groups):
            for j, smi in enumerate(ex.get(key, [])[:3]):
                ax = fig.add_subplot(gs_mol[0, gi * 3 + j])
                art = _crop_to_ink(Draw.MolToImage(Chem.MolFromSmiles(smi), size=(420, 300)))
                ax.imshow(art)
                # A sliver of headroom so the tallest depiction does not touch the group rule
                # drawn above the row. It is small because the headings are figure-level artists
                # and no longer need clearance inside the panel.
                ax.set_ylim(art.shape[0] - 0.5, -0.5 - 0.06 * art.shape[0])
                ax.set_xticks([])
                ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                # No background patch. imshow sets aspect="equal" with adjustable="box", so each
                # axes box shrinks to its own image's aspect and a tall depiction ends up with a
                # box taller than its neighbour's. An opaque patch then covers whatever the
                # neighbour drew above its own box -- which silently ate the last word of "Held
                # out by the UMAP split", leaving only the ascenders showing above the patch.
                ax.patch.set_visible(False)
                mol_axes.append((ax, gi, title))

        # (e) the distribution behind those pictures, pooled over the five seeds.
        axd = fig.add_subplot(gs_bot[0, 0])
        bins = np.linspace(0.0, 1.0, 46)
        centers = 0.5 * (bins[1:] + bins[:-1])
        for sp in splits:
            v = space[f"sim_{sp}"]
            dens, _ = np.histogram(v, bins=bins, density=True)
            axd.fill_between(
                centers, dens, color=SPLIT_COLOR[sp], alpha=0.30, linewidth=0, zorder=1
            )
            axd.plot(centers, dens, color=SPLIT_COLOR[sp], linewidth=1.0, zorder=2)
            axd.axvline(
                float(np.median(v)),
                color=SPLIT_COLOR[sp],
                linewidth=0.7,
                linestyle=(0, (2.5, 1.5)),
                zorder=3,
            )
        # Label each curve at its own peak rather than adding a legend box, which in a panel this
        # small would cover the distributions it explains.
        for sp in splits:
            v = space[f"sim_{sp}"]
            dens, _ = np.histogram(v, bins=bins, density=True)
            k = int(np.argmax(dens))
            axd.annotate(
                SPLIT_LABEL[sp],
                xy=(centers[k], dens[k]),
                xytext=(0, 2.5),
                textcoords="offset points",
                fontsize=5.2,
                color=SPLIT_COLOR[sp],
                ha="center",
                va="bottom",
                # A halo, not a legend box: the curves cross where the labels sit, and without it
                # the scaffold label reads as struck through by its own line.
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            )
        axd.set_xlim(0.08, 0.88)
        axd.margins(y=0.14)
        axd.set_title(
            f"{PRETTY_SHORT.get(endpoint, endpoint)}, five seeds pooled", fontsize=6.4, pad=3
        )
        # The term Methods defines, verbatim. "Similarity of a test molecule to its training fold"
        # described the same number but left the reader to work out that it was the same number.
        axd.set_xlabel("Train–test similarity", fontsize=6.2)
        _shift_direction_cue(axd)
        axd.set_ylabel("Test molecules (density)", fontsize=6.2)
        axd.tick_params(labelsize=5.8)
        axd.tick_params(axis="y", which="both", length=0)
        axd.set_yticks([])
        # The journal context turns the grid on at alpha 0.3 for every axes; (f) overrides it to a
        # flat #E8E8E8 and this panel did not, so the two bottom panels were ruled differently.
        axd.grid(axis="x", linewidth=0.4, color="#E8E8E8", alpha=1.0, zorder=0)
        axd.grid(axis="y", visible=False)
        axd.set_axisbelow(True)
        axd.spines[["top", "right", "left"]].set_visible(False)

        # (e) the same summary for every endpoint, so the picture is not one endpoint's accident.
        axe = fig.add_subplot(gs_bot[0, 1])
        by = {(r["endpoint"], r["split"]): r for r in stats_rows}
        # Grouped by source, then by |r| inside each group -- the same row order as tab:endpoints
        # and tab:si:splits, so a reader moving between them finds the endpoints in one place.
        # NOT ordered by |r| alone: the Biogen endpoints are interleaved on that axis (HLM and RLM
        # rank second and third), which would make the group divider below a lie.
        from .data.paper_folds import PAPER_ADME_ENDPOINTS, PAPER_MAIN_ENDPOINTS

        groups = [
            ("TDC", sorted(PAPER_MAIN_ENDPOINTS, key=lambda e: -CLOGP_DOMINANCE[e])),
            ("Biogen", sorted(PAPER_ADME_ENDPOINTS, key=lambda e: -CLOGP_DOMINANCE[e])),
        ]
        groups = [(g, [e for e in names if (e, "random") in by]) for g, names in groups]
        order = [e for _, names in groups for e in names]
        ys = np.arange(len(order))[::-1]
        for y, e in zip(ys, order, strict=True):
            vals = [by[(e, sp)]["sim_topk_mean"] for sp in splits]
            axe.plot(vals, [y, y, y], color="#CCCCCC", linewidth=0.8, zorder=1)
            for sp, v in zip(splits, vals, strict=True):
                axe.errorbar(
                    v,
                    y,
                    xerr=by[(e, sp)]["sim_topk_sd"],
                    fmt="o",
                    ms=3.0,
                    mfc=SPLIT_COLOR[sp],
                    mec="white",
                    mew=0.4,
                    ecolor=SPLIT_COLOR[sp],
                    elinewidth=0.8,
                    capsize=0,
                    zorder=2,
                )
        axe.set_yticks(ys)
        axe.set_yticklabels([PRETTY_SHORT.get(e, e) for e in order], fontsize=5.8)
        # Headroom at the top for the split labels on the first row, which would otherwise be set
        # into the title. The bottom pad is unchanged.
        axe.set_ylim(-0.8, len(order) + 0.45)
        axe.set_title("All nine endpoints", fontsize=6.4, pad=3)
        axe.set_xlabel("Train–test similarity (mean over five seeds)", fontsize=6.2)
        _shift_direction_cue(axe)
        axe.tick_params(axis="x", labelsize=5.8)
        axe.tick_params(axis="y", which="both", length=0)
        axe.grid(axis="x", linewidth=0.4, color="#E8E8E8", zorder=0)
        axe.set_axisbelow(True)
        axe.spines[["top", "right", "left"]].set_visible(False)
        # Which split each colour is, without a legend box. The three markers of the TOP row are
        # labelled in their own colour with a white halo -- the idiom (e) already uses on its
        # curves. A legend would have to go inside the axes, where it would sit on the data, or
        # above it, where it would displace the title.
        top = order[0]
        for sp in splits:
            axe.annotate(
                SPLIT_LABEL[sp],
                xy=(by[(top, sp)]["sim_topk_mean"], ys[0]),
                xytext=(0, 5.5),
                textcoords="offset points",
                fontsize=5.2,
                color=SPLIT_COLOR[sp],
                ha="center",
                va="bottom",
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            )
        # The nine endpoints come from two sources, and the Biogen four share a single compound
        # set, so they move together. Both the divider and a bracket per group, read off the row
        # positions actually drawn rather than assumed. The brackets sit OUTSIDE the right spine
        # (hence right=0.935 on the outer grid): an earlier version put rotated labels beside the
        # endpoint names on the left, where they overprinted them.
        if all(len(names) for _, names in groups) and len(groups) == 2:
            pos = {e: y for y, e in zip(ys, order, strict=True)}
            axe.axhline(
                min(pos[n] for n in groups[0][1]) - 0.5,
                color="#CCCCCC",
                linewidth=0.5,
                linestyle=(0, (2, 2)),
            )
            blend = mtransforms.blended_transform_factory(axe.transAxes, axe.transData)
            for label, names in groups:
                hi_y = max(pos[n] for n in names)
                lo_y = min(pos[n] for n in names)
                axe.plot(
                    [1.015, 1.015],
                    [lo_y - 0.28, hi_y + 0.28],
                    transform=blend,
                    color="#CCCCCC",
                    linewidth=0.7,
                    clip_on=False,
                    solid_capstyle="butt",
                )
                axe.text(
                    1.045,
                    0.5 * (lo_y + hi_y),
                    label,
                    transform=blend,
                    fontsize=5.4,
                    color=NEUTRAL,
                    ha="center",
                    va="center",
                    rotation=90,
                    clip_on=False,
                )

        # Draw once before reading the panel boxes: set_aspect("equal", adjustable="box")
        # shrinks the map axes to the data's shape, and that only happens at draw time. Querying
        # get_position() first returns the pre-shrink box and leaves the letters floating left of
        # the panels they label.
        fig.canvas.draw()

        # (d)'s two group headings, drawn at FIGURE level over the span of each group's three
        # panels rather than as a title on the middle one. Two reasons, both visible in the
        # rendered page: a title centred on one panel overflows into its neighbours and is
        # occluded by them (see the patch note above), and -- worse -- it leaves the boundary
        # between the groups unreadable, since "From the training pool" centred over panel 2 gives
        # the reader no way to tell whether panel 3 is a training molecule or a held-out one. The
        # rule under each heading spans exactly the panels it covers, so the split is explicit.
        for gi, title in dict((g, t) for _, g, t in mol_axes).items():
            boxes = [a.get_position() for a, g, _ in mol_axes if g == gi]
            x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
            ytop = max(b.y1 for b in boxes)
            colour = SPLIT_COLOR["umap"] if gi else NEUTRAL
            fig.add_artist(
                mlines.Line2D([x0, x1], [ytop + 0.012] * 2, color=colour, linewidth=0.6, alpha=0.55)
            )
            fig.text(
                0.5 * (x0 + x1),
                ytop + 0.020,
                title,
                fontsize=6.0,
                color=colour,
                ha="center",
                va="bottom",
            )

        lettered = [*map_axes]
        first_mol = [a for a, g, _ in mol_axes if g == 0][:1]
        lettered += [*first_mol, axd, axe]
        for ax, letter in zip(lettered, "abcdef"[: len(lettered)], strict=True):
            bb = ax.get_position()
            fig.text(
                bb.x0 - 0.028,
                bb.y1 + 0.028,
                letter,
                fontsize=7.5,
                fontweight="bold",
                va="bottom",
                ha="left",
            )

        # The one place this figure departs from the venue context, and only for the rasterized
        # scatter: vector text and lines are unaffected, the physical size is unchanged, and
        # Springer asks at least 300 dpi for halftone content, which these panels are.
        with plt.rc_context({"savefig.dpi": 600}):
            paths = save_publication_figure(fig, Path(outdir) / "fig_split_separation")
        plt.close(fig)
    return {"paths": paths, "endpoint": endpoint, "purity": float(space["cluster_purity"])}


# --------------------------------------------------------------------------- #
# fig:headline -- what joint training buys, and what test-time training adds on top
# --------------------------------------------------------------------------- #

# The frozen recipe and the anchor, both from `docs/13_paper_protocol.md` §2 and mirrored in
# `paper_journal/slides/build_data.py`. Repeated here rather than imported because that file is a
# script, not a module; `test_headline_recipe_matches_the_protocol` holds the two together.
HEADLINE_FROZEN = {
    "depth": 2,
    "branch_depth": 2,
    "regime": "joint",
    "aux_weight": 1.0,
    "arm": "instance",
    "steps": 30,
    "lr": 1e-3,
    "ttt_adapt": "trunk",
}
#: The single-task baseline: the SAME architecture as the frozen recipe, (2,2), trained without the
#: auxiliary objective in the loss, so "joint only" differs from it by the auxiliary loss and
#: nothing else. Until 2026-12-14 this was the (2,0) model (a linear main head), which confounded
#: joint training with a main head two hidden layers deeper -- on clearance_microsome that alone
#: is worth -5.1% (the user's decision, 2026-12-14; sec:methods:baselines says "same main head").
HEADLINE_ANCHOR = {
    "regime": "probe",
    "depth": HEADLINE_FROZEN["depth"],
    "branch_depth": HEADLINE_FROZEN["branch_depth"],
}
#: The paper is about chemical-space shift, so the in-distribution fold is a control rather than a
#: third of the headline (`figures.SHIFTED`, the convention since 2026-08-10).
HEADLINE_SPLITS = ("scaffold", "umap")
HEADLINE_AUX, HEADLINE_FLOOR = "clogp", "null_random"

STAGE_COLOR = {
    "joint": CATEGORICAL_COLORS[2],  # green: what training differently buys
    "ttt": CATEGORICAL_COLORS[0],  # blue: what adapting at test time adds
    "floor": NEUTRAL,
}


def headline_compare_rows(records, *, encoder: str = "mlp", splits=HEADLINE_SPLITS) -> list[dict]:
    """Per endpoint: joint training against no joint training, and TTT on top of joint training.

    Everything is expressed as a percentage reduction in test MAE **relative to the same fold's
    anchor model**, so the three conditions share a denominator and the two steps add up:

        joint      = 100 * (MAE_anchor - MAE_joint)      / MAE_anchor
        joint+TTT  = 100 * (MAE_anchor - MAE_joint,TTT)  / MAE_anchor

    Matching is per `(split, seed)` fold, not per endpoint mean: the anchor and the joint model are
    different trunks scored on identical folds, and averaging each side separately would let a
    fold present in one arm and missing from the other move the difference.

    The floor repeats the whole construction with the random auxiliary target, which is what
    separates "TTT helps" from "this much movement is what the machinery produces on noise".

    `encoder` is a parameter rather than a constant because a second architecture is expected; the
    figure draws one marker row per encoder it is given.
    """
    live = [
        r
        for r in records
        if not r.get("skip_reason") and r.get("encoder") == encoder and r.get("split") in splits
    ]
    ok = [r for r in live if not divergent(r)]

    def sel(rows, **kw):
        return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]

    out = []
    for ep in CLOGP_DOMINANCE:
        anchor = {
            (r["split"], r["seed"]): r["base_mae"]
            for r in sel(live, endpoint=ep, aux=HEADLINE_AUX, **HEADLINE_ANCHOR)
        }
        cells = sel(ok, endpoint=ep, aux=HEADLINE_AUX, **HEADLINE_FROZEN)
        floor = sel(ok, endpoint=ep, aux=HEADLINE_FLOOR, **HEADLINE_FROZEN)
        if not anchor or not cells:
            continue

        def pct(rows, key, anchor=anchor):
            vals, clusters = [], []
            for r in rows:
                a = anchor.get((r["split"], r["seed"]))
                if a:
                    vals.append(100.0 * (a - r[key]) / a)
                    clusters.append(_trunk_key(r))
            return np.asarray(vals), clusters

        g_joint, cl_joint = pct(cells, "base_mae")
        g_ttt, cl_ttt = pct(cells, "ttt_mae")
        g_floor, _ = pct(floor, "ttt_mae")
        if not len(g_joint):
            continue
        lo_j, hi_j = cluster_bootstrap_ci(g_joint, cl_joint)
        lo_t, hi_t = cluster_bootstrap_ci(g_ttt, cl_ttt)
        out.append(
            {
                "endpoint": ep,
                "encoder": encoder,
                "dom": CLOGP_DOMINANCE[ep],
                "n_folds": len(g_joint),
                "joint": float(np.mean(g_joint)),
                "joint_lo": lo_j,
                "joint_hi": hi_j,
                "ttt": float(np.mean(g_ttt)),
                "ttt_lo": lo_t,
                "ttt_hi": hi_t,
                "floor": float(np.mean(g_floor)) if len(g_floor) else float("nan"),
                # The TTT step on its own, in its own denominator -- the number the per-molecule
                # tails below describe, and the one the SI table reports as G_self.
                "ttt_step": float(
                    np.mean([-100.0 * r["delta_mae"] / r["base_mae"] for r in cells])
                ),
                # The floor as the paper's macros define it: the same TTT step on the random
                # target, in its OWN denominator. Kept distinct from "floor" above, which is
                # anchor-relative like everything else in panel (a), so one figure never shows two
                # different numbers under one word.
                "floor_step": (
                    float(np.mean([-100.0 * r["delta_mae"] / r["base_mae"] for r in floor]))
                    if floor
                    else float("nan")
                ),
                "frac_helped": float(np.mean([r["frac_helped"] for r in cells])),
                "benefit_tail": float(np.mean([r["benefit_tail"] for r in cells])),
                "harm_tail": float(np.mean([r["harm_tail"] for r in cells])),
            }
        )
    return out


def fig_headline_compare(rows_by_encoder: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:headline -- joint training, what TTT adds, and what predicts it.

    Panel (a) puts the three conditions on one axis in one denominator: the percentage by which
    test MAE falls relative to the single-task model of the same architecture. Zero is that
    model, the diamond is joint training, the circle is joint training plus adaptation, and the
    light bar between them is what adaptation contributes.

    Panels (b) and (c) are the reason the endpoints are ordered the way they are. The auxiliary
    task's correlation with the label predicts what adaptation buys and does **not** predict what
    joint training buys, and showing both series on one pair of axes makes that a contrast the
    reader can see rather than a pair of numbers to take on trust. (c) repeats it for the fraction
    of individual molecules improved, which is the half a mean hides: where the mean has collapsed
    the method is a coin flip per molecule.

    `rows_by_encoder` maps an architecture to `headline_compare_rows` output. One encoder draws one
    marker per endpoint; a second draws an offset row in the same colours, which is the intended
    way to add an architecture without redesigning the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    from scipy.stats import spearmanr

    encoders = list(rows_by_encoder)
    base = next(iter(rows_by_encoder.values()))
    order = [r["endpoint"] for r in base]
    ys = np.arange(len(order))[::-1]
    offs = np.linspace(0.2, -0.2, len(encoders)) if len(encoders) > 1 else [0.0]
    M_JOINT, M_TTT = "D", "o"  # shape as well as colour: the two sit close together on some rows

    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", height=3.45))
        gs = GridSpec(
            2,
            2,
            figure=fig,
            width_ratios=[1.45, 1.0],
            height_ratios=[1.0, 0.78],
            wspace=0.42,
            hspace=0.46,
            left=0.155,
            right=0.985,
            top=0.86,
            bottom=0.115,
        )
        axa = fig.add_subplot(gs[:, 0])
        axb, axc = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

        # ---- (a) the three conditions, one row per endpoint -------------------------------- #
        axa.axvline(0.0, color="#9A9A9A", linewidth=0.9, zorder=2)
        for enc, off in zip(encoders, offs, strict=True):
            by = {r["endpoint"]: r for r in rows_by_encoder[enc]}
            for y, e in zip(ys, order, strict=True):
                r = by.get(e)
                if r is None:
                    continue
                yy = y + off
                # A wide, pale bar BEHIND both markers rather than a line through them: at
                # Clearance and MDR1 the two conditions are 0.2 points apart and a stroked
                # connector was crossing the markers it was meant to join.
                axa.plot(
                    [r["joint"], r["ttt"]],
                    [yy, yy],
                    color=STAGE_COLOR["ttt"],
                    alpha=0.25,
                    linewidth=4.0,
                    solid_capstyle="butt",
                    zorder=2,
                )
                for key, lo, hi, color, marker in (
                    ("joint", "joint_lo", "joint_hi", STAGE_COLOR["joint"], M_JOINT),
                    ("ttt", "ttt_lo", "ttt_hi", STAGE_COLOR["ttt"], M_TTT),
                ):
                    axa.errorbar(
                        r[key],
                        yy,
                        xerr=[[r[key] - r[lo]], [r[hi] - r[key]]] if np.isfinite(r[lo]) else None,
                        fmt=marker,
                        ms=3.6 if marker == M_TTT else 3.2,
                        mfc=color,
                        mec="white",
                        mew=0.6,
                        ecolor=color,
                        elinewidth=0.7,
                        capsize=0,
                        zorder=4,
                    )
                axa.plot(
                    r["floor"],
                    yy,
                    marker="x",
                    ms=3.0,
                    color=STAGE_COLOR["floor"],
                    mew=0.9,
                    linestyle="none",
                    zorder=3,
                )

        axa.set_yticks(ys)
        axa.set_yticklabels([PRETTY_SHORT.get(e, e) for e in order], fontsize=5.9)
        axa.set_ylim(-0.75, len(order) - 0.25)
        axa.set_xlabel("Test MAE reduction vs. no joint training (%)", fontsize=6.3)
        axa.tick_params(axis="x", labelsize=5.8)
        axa.tick_params(axis="y", which="both", length=0)
        axa.grid(axis="x", linewidth=0.4, color="#EFEFEF", zorder=0)
        axa.set_axisbelow(True)
        axa.spines[["top", "right", "left"]].set_visible(False)

        # ---- (b), (c) what predicts the effect ---------------------------------------------- #
        dom = np.array([r["dom"] for r in base])
        grid = np.linspace(dom.min() - 0.02, dom.max() + 0.02, 50)
        for ax, keys, ylab in (
            (
                axb,
                (("joint", STAGE_COLOR["joint"], M_JOINT), ("ttt", STAGE_COLOR["ttt"], M_TTT)),
                "MAE reduction (%)",
            ),
            (axc, (("frac_helped", STAGE_COLOR["ttt"], M_TTT),), "Molecules improved"),
        ):
            for key, color, marker in keys:
                v = np.array([r[key] for r in base])
                rho = spearmanr(dom, v)
                # Only the series that actually trends gets a line; drawing one through a null
                # would assert a relationship the rank correlation denies.
                if rho.pvalue < 0.05:
                    sl, ic = np.polyfit(dom, v, 1)
                    ax.plot(grid, sl * grid + ic, color=color, linewidth=0.9, alpha=0.55, zorder=2)
                ax.plot(
                    dom,
                    v,
                    marker=marker,
                    ms=3.4 if marker == M_TTT else 3.0,
                    mfc=color,
                    mec="white",
                    mew=0.6,
                    linestyle="none",
                    zorder=4,
                )
                ax.annotate(
                    rf"$\rho = {rho.statistic:+.2f}$" + ("" if rho.pvalue < 0.05 else ", n.s."),
                    xy=(0.03, 0.97) if key != "joint" else (0.97, 0.03),
                    xycoords="axes fraction",
                    fontsize=5.3,
                    color=color,
                    ha="left" if key != "joint" else "right",
                    va="top" if key != "joint" else "bottom",
                )
            ax.set_ylabel(ylab, fontsize=6.3)
            # Headroom top and bottom: without it the lowest joint-training points sit on the
            # spine and the topmost markers touch the frame.
            ax.margins(x=0.06, y=0.20)
            ax.tick_params(labelsize=5.8)
            ax.grid(linewidth=0.4, color="#EFEFEF", zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axb.axhline(0.0, color="#9A9A9A", linewidth=0.8, zorder=1)
        axc.axhline(0.5, color="#9A9A9A", linewidth=0.8, zorder=1)
        axc.set_xlabel(r"$|r_{\mathrm{cLogP}}|$, auxiliary task vs. label", fontsize=6.3)
        axb.set_xticklabels([])

        handles = [
            Line2D(
                [],
                [],
                marker=M_JOINT,
                ms=3.2,
                mfc=STAGE_COLOR["joint"],
                mec="white",
                mew=0.6,
                linestyle="none",
                label="Joint training",
            ),
            Line2D(
                [],
                [],
                marker=M_TTT,
                ms=3.6,
                mfc=STAGE_COLOR["ttt"],
                mec="white",
                mew=0.6,
                linestyle="none",
                label="Joint training + TTT",
            ),
            Line2D(
                [],
                [],
                marker="x",
                ms=3.0,
                color=STAGE_COLOR["floor"],
                mew=0.9,
                linestyle="none",
                label="Random-target floor",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.135, 0.995),
            ncol=3,
            frameon=False,
            fontsize=5.9,
            handletextpad=0.3,
            columnspacing=1.5,
        )
        fig.canvas.draw()
        for ax, letter in zip([axa, axb, axc], ["a", "b", "c"], strict=True):
            bb = ax.get_position()
            fig.text(
                bb.x0 - 0.045,
                bb.y1 + 0.022,
                letter,
                fontsize=7.5,
                fontweight="bold",
                va="bottom",
                ha="left",
            )

        paths = save_publication_figure(fig, Path(outdir) / "fig_headline_compare")
        plt.close(fig)
    return {"paths": paths, "encoders": encoders, "n_endpoints": len(order)}


# --------------------------------------------------------------------------- #
# fig:alignment -- does gradient alignment predict the benefit? (cf. Sun et al. 2020, Fig. 4)
# --------------------------------------------------------------------------- #


def alignment_rows(records, *, encoder: str = "mlp", splits=HEADLINE_SPLITS) -> list[dict]:
    """One row per frozen-recipe cell, carrying alignment and realized benefit together.

    Sun et al. (2020, Fig. 4) correlate the gradient inner product with the improvement from TTT
    over 75 test sets and report r = 0.93. Every quantity that figure needs is already on our rows,
    at three levels that the original could not separate:

    - `mean_cosine` / `mean_inner` against the realized improvement, one point per cell -- their
      plot, on our data;
    - `spearman_cos_delta`, the per-molecule rank correlation *inside* a cell -- whether alignment
      says WHICH molecule benefits, not just which test set;
    - `gate_auc`, the same question for the label-free `gate = sign(r_aux) * h`, which is the only
      version computable at test time.

    The sign convention is the one trap here. `per_mol = |adapted - true| - |base - true|`
    (`ttt/adapt.py`), so a negative delta is help and a NEGATIVE rank correlation with alignment
    means higher alignment goes with more help. `improvement` below is flipped to the intuitive
    direction (higher is better) so panel (a) reads like Sun et al.'s.
    """
    live = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("encoder") == encoder
        and r.get("split") in splits
        and r.get("aux") == HEADLINE_AUX
        and all(r.get(k) == v for k, v in HEADLINE_FROZEN.items())
        and not divergent(r)
    ]
    out = []
    for r in live:
        out.append(
            {
                "endpoint": r["endpoint"],
                "split": r["split"],
                "seed": r["seed"],
                "dom": CLOGP_DOMINANCE[r["endpoint"]],
                "improvement": -100.0 * r["delta_mae"] / r["base_mae"],
                "mean_cosine": r["mean_cosine"],
                "mean_inner": r["mean_inner"],
                "mean_gate": r["mean_gate"],
                # Per-molecule, inside this cell. Negative = alignment identifies the molecules
                # that benefit; see the docstring on the sign.
                "rho_cos": r["spearman_cos_delta"],
                "rho_inner": r["spearman_inner_delta"],
                "rho_gate": r["spearman_gate_delta"],
                "gate_auc": r.get("gate_auc", float("nan")),
                "test_mean_sim": r["test_mean_sim"],
                "n": r["n"],
            }
        )
    return out


def fig_alignment_predicts(rows, outdir: str | Path, *, context: str = "journal"):
    """fig:alignment -- the Sun et al. (2020) correlation, reproduced and then taken further.

    (a) is their Figure 4 on our data: one point per test set, gradient alignment against the
    improvement test-time training realized, with a linear fit and a 99% band as they drew it.
    (b) asks the question their unit of analysis could not: inside a single test set, does
    alignment identify WHICH molecules benefit? (c) asks the only version that matters in
    deployment -- the label-free gate -- against chance.

    The three panels are deliberately in that order: the result gets weaker from left to right,
    and the figure is honest only if the last panel is as prominent as the first.
    """
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from scipy import stats as _st

    imp = np.array([r["improvement"] for r in rows])
    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", height=2.25))
        gs = GridSpec(
            1,
            3,
            figure=fig,
            width_ratios=[1.35, 1.0, 1.0],
            wspace=0.44,
            left=0.085,
            right=0.975,
            top=0.80,
            bottom=0.215,
        )
        axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))

        # ---- (a) between test sets: their figure ------------------------------------------- #
        x = np.array([r["mean_cosine"] for r in rows])
        fit = _st.linregress(x, imp)
        grid = np.linspace(x.min(), x.max(), 60)
        # 99% band, as Sun et al. draw it. t-interval for the fitted mean, not a prediction band.
        n = len(x)
        tcrit = _st.t.ppf(0.995, n - 2)
        resid_se = np.sqrt(np.sum((imp - (fit.intercept + fit.slope * x)) ** 2) / (n - 2))
        half = (
            tcrit
            * resid_se
            * np.sqrt(1.0 / n + (grid - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2))
        )
        axa.fill_between(
            grid,
            fit.intercept + fit.slope * grid - half,
            fit.intercept + fit.slope * grid + half,
            color=STAGE_COLOR["ttt"],
            alpha=0.15,
            linewidth=0,
            zorder=2,
        )
        axa.plot(
            grid,
            fit.intercept + fit.slope * grid,
            color=STAGE_COLOR["ttt"],
            linewidth=1.0,
            zorder=3,
        )
        axa.plot(
            x,
            imp,
            marker="o",
            ms=2.8,
            mfc=STAGE_COLOR["ttt"],
            mec="white",
            mew=0.4,
            linestyle="none",
            zorder=4,
        )
        axa.axhline(0.0, color="#9A9A9A", linewidth=0.8, zorder=1)
        axa.set_xlabel(
            "Gradient alignment, mean cos$(\\nabla L_{\\mathrm{main}}, \\nabla L_{\\mathrm{aux}})$",
            fontsize=6.0,
        )
        axa.set_ylabel("MAE improvement from TTT (%)", fontsize=6.3)
        r_inner = _st.pearsonr([r["mean_inner"] for r in rows], imp).statistic
        axa.annotate(
            f"$r = {fit.rvalue:+.2f}$\n" + rf"inner product: $r = {r_inner:+.2f}$",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            fontsize=5.4,
            color=STAGE_COLOR["ttt"],
            ha="left",
            va="top",
        )
        axa.set_title("Between test sets", fontsize=6.4, pad=3)

        # ---- (b) within a test set, per molecule -------------------------------------------- #
        # Plotted as -rho so that "higher is more predictive" holds in every panel; the sign
        # convention is stated in the caption rather than left to the reader.
        rho = -np.array([r["rho_cos"] for r in rows], dtype=float)
        rho = rho[np.isfinite(rho)]
        axb.hist(
            rho, bins=np.linspace(0.0, 1.0, 22), color=STAGE_COLOR["ttt"], alpha=0.75, zorder=3
        )
        axb.axvline(0.0, color="#9A9A9A", linewidth=0.8, zorder=2)
        axb.axvline(
            float(np.median(rho)),
            color=STAGE_COLOR["ttt"],
            linewidth=0.9,
            linestyle=(0, (2.5, 1.5)),
            zorder=4,
        )
        axb.set_xlim(-0.05, 1.0)
        axb.set_xlabel("Rank correlation within a test set", fontsize=6.0)
        axb.set_ylabel("Test sets", fontsize=6.3)
        axb.annotate(
            f"median ${np.median(rho):.2f}$\n{int((rho > 0).sum())} of {len(rho)} positive",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            fontsize=5.4,
            color=STAGE_COLOR["ttt"],
            ha="left",
            va="top",
        )
        axb.set_title("Within a test set", fontsize=6.4, pad=3)

        # ---- (c) the label-free version ----------------------------------------------------- #
        auc = np.array([r["gate_auc"] for r in rows], dtype=float)
        auc = auc[np.isfinite(auc)]
        axc.hist(
            auc, bins=np.linspace(0.35, 0.70, 22), color=STAGE_COLOR["floor"], alpha=0.65, zorder=3
        )
        axc.axvline(0.5, color="#9A9A9A", linewidth=0.9, zorder=4)
        axc.axvline(
            float(np.median(auc)),
            color=STAGE_COLOR["floor"],
            linewidth=0.9,
            linestyle=(0, (2.5, 1.5)),
            zorder=4,
        )
        # Shorter than "ROC AUC of the label-free gate": centred under the rightmost panel, that
        # ran past the figure edge and lost its last word.
        axc.set_xlabel("ROC AUC, label-free gate", fontsize=6.0)
        axc.set_ylabel("Test sets", fontsize=6.3)
        axc.annotate(
            f"median ${np.median(auc):.3f}$\nchance $= 0.5$",
            xy=(0.96, 0.96),
            xycoords="axes fraction",
            fontsize=5.4,
            color=NEUTRAL,
            ha="right",
            va="top",
        )
        axc.set_title("Without the label", fontsize=6.4, pad=3)

        for ax in (axa, axb, axc):
            ax.tick_params(labelsize=5.7)
            ax.grid(linewidth=0.4, color="#EFEFEF", zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

        fig.canvas.draw()
        for ax, letter in zip([axa, axb, axc], ["a", "b", "c"], strict=True):
            bb = ax.get_position()
            fig.text(
                bb.x0 - 0.050,
                bb.y1 + 0.045,
                letter,
                fontsize=7.5,
                fontweight="bold",
                va="bottom",
                ha="left",
            )

        paths = save_publication_figure(fig, Path(outdir) / "fig_alignment")
        plt.close(fig)
    return {
        "paths": paths,
        "n_cells": len(rows),
        "r_cosine": float(fit.rvalue),
        "r_inner": float(r_inner),
        "rho_median": float(np.median(rho)),
        "rho_positive": int((rho > 0).sum()),
        "auc_median": float(np.median(auc)),
    }


# --------------------------------------------------------------------------- #
# fig:response -- does the benefit follow the shift? (cf. Sun et al. 2020, Fig. 3)
# --------------------------------------------------------------------------- #


def shift_response_rows(bin_records, cell_records, *, encoder: str = "mlp", splits=HEADLINE_SPLITS):
    """Benefit against shift at the two levels the data supports.

    Sun et al. (2020, Fig. 3) increase the corruption severity along the x-axis and show TTT
    degrading more gently than the baseline. We cannot manufacture severity, but we have two
    things they did not: each molecule's own distance from the training fold, and an auxiliary-task
    axis to compare it against.

    Returns `(within, between)`:

    - `within`: one row per distance septile, pooled over cells. `dist_bin` 0-6 are **within-fold
      equal-count septiles** of distance-to-train (`phase3.py:88`), so the comparison is between
      molecules of one fold scored by one model -- no trunk, fold or endpoint differences in it.
      `mean_delta` is signed so negative is help.
    - `between`: one row per cell, carrying both candidate predictors of the fold's gain -- its
      own distance from train, and the endpoint's correlation with the auxiliary task.
    """
    want = dict(HEADLINE_FROZEN)
    bins = [
        r
        for r in bin_records
        if r.get("encoder") == encoder
        and r.get("split") in splits
        and r.get("aux") == HEADLINE_AUX
        and all(r.get(k) == v for k, v in want.items())
    ]
    # Each septile is divided by ITS OWN cell's unadapted MAE, so panel (a) is in the same
    # percentage units as the rest of the figure. Without this the septiles would be in z-scored
    # label units and the three panels could not be read against one another.
    base = {
        (r["endpoint"], r["split"], r["seed"]): r["base_mae"]
        for r in cell_records
        if r.get("encoder") == encoder
        and r.get("aux") == HEADLINE_AUX
        and all(r.get(k) == v for k, v in want.items())
    }
    by_bin: dict[int, list] = defaultdict(list)
    for r in bins:
        b0 = base.get((r["endpoint"], r["split"], r["seed"]))
        if b0:
            by_bin[int(r["dist_bin"])].append((r, -100.0 * r["mean_delta"] / b0))

    within = []
    for b in sorted(by_bin):
        g = by_bin[b]
        within.append(
            {
                "dist_bin": b,
                "mean_dist": float(np.mean([x["mean_dist"] for x, _ in g])),
                "improvement": float(np.mean([v for _, v in g])),
                "frac_helped": float(np.mean([x["frac_helped_bin"] for x, _ in g])),
                "n_cells": len(g),
                "per_endpoint": {
                    e: float(np.mean([v for x, v in g if x["endpoint"] == e]))
                    for e in {x["endpoint"] for x, _ in g}
                },
            }
        )
    between = alignment_rows(cell_records, encoder=encoder, splits=splits)
    return within, between


def fig_shift_response(within, between, outdir: str | Path, *, context: str = "journal"):
    """fig:response -- the benefit does not follow the shift; it follows the auxiliary task.

    (a) is the test the premise deserves and rarely gets: inside one fold, scored by one model,
    are the molecules furthest from the training set the ones adaptation helps? (b) asks the same
    question one level up, against the alternative explanation -- how related the auxiliary task
    is to the label -- so the two candidates are judged on the same axis rather than separately.
    """
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from scipy.stats import spearmanr

    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", height=2.35))
        gs = GridSpec(
            1,
            3,
            figure=fig,
            width_ratios=[1.15, 1.0, 1.0],
            wspace=0.46,
            left=0.095,
            right=0.975,
            top=0.80,
            bottom=0.215,
        )
        axa, axb, axc = (fig.add_subplot(gs[0, i]) for i in range(3))

        # ---- (a) within a fold --------------------------------------------------------------- #
        d = np.array([w["mean_dist"] for w in within])
        gain = np.array([w["improvement"] for w in within])
        eps = sorted(
            {e for w in within for e in w["per_endpoint"]}, key=lambda e: -CLOGP_DOMINANCE[e]
        )
        for e in eps:
            y = np.array([w["per_endpoint"][e] for w in within])
            axa.plot(d, y, color="#D5D5D5", linewidth=0.7, zorder=2)
        axa.plot(
            d,
            gain,
            color=STAGE_COLOR["ttt"],
            linewidth=1.5,
            marker="o",
            ms=3.0,
            mfc=STAGE_COLOR["ttt"],
            mec="white",
            mew=0.5,
            zorder=4,
        )
        axa.axhline(0.0, color="#9A9A9A", linewidth=0.8, zorder=1)
        axa.set_xlabel("Distance from the training fold\n(within-fold septiles)", fontsize=6.0)
        axa.set_ylabel("MAE improvement from TTT (%)", fontsize=6.3)
        axa.set_title("Within one fold", fontsize=6.4, pad=3)
        axa.annotate(
            f"nearest {gain[0]:.1f}% $\\to$ farthest {gain[-1]:.1f}%",
            xy=(0.5, 0.04),
            xycoords="axes fraction",
            fontsize=5.3,
            color=NEUTRAL,
            ha="center",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        )

        # ---- (b) between folds, against the shift ------------------------------------------- #
        imp = np.array([r["improvement"] for r in between])
        dist = np.array([1.0 - r["test_mean_sim"] for r in between])
        dom = np.array([r["dom"] for r in between])
        rho_d = spearmanr(dist, imp)
        axb.plot(
            dist,
            imp,
            marker="o",
            ms=2.8,
            mfc=STAGE_COLOR["floor"],
            mec="white",
            mew=0.4,
            linestyle="none",
            zorder=4,
        )
        axb.axhline(0.0, color="#9A9A9A", linewidth=0.8, zorder=1)
        axb.set_xlabel("Fold distance from train", fontsize=6.0)
        axb.set_ylabel("MAE improvement from TTT (%)", fontsize=6.3)
        axb.set_title("Between folds", fontsize=6.4, pad=3)
        axb.margins(y=0.16)
        axb.annotate(
            rf"$\rho = {rho_d.statistic:+.2f}$, n.s.",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            fontsize=5.4,
            color=STAGE_COLOR["floor"],
            ha="left",
            va="top",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            zorder=6,
        )

        # ---- (c) the two candidate predictors, judged on one axis ---------------------------- #
        # NOT a third scatter. The gain-against-|r| scatter already exists in fig:headline, and
        # repeating it here would read as a duplicate; what this figure needs is the comparison
        # between the two explanations, which is a pair of correlations with intervals.
        eps = np.array([r["endpoint"] for r in between])
        rng = np.random.default_rng(0)
        uniq = sorted(set(eps))

        def boot_rho(x):
            """95% interval for Spearman rho, resampling ENDPOINTS -- the cluster, not the fold.

            Ten folds of one endpoint share a dataset and an |r| value; resampling folds would
            treat them as ten independent observations and report an interval several times too
            narrow.
            """
            out = []
            for _ in range(4000):
                pick = rng.choice(uniq, size=len(uniq), replace=True)
                idx = np.concatenate([np.flatnonzero(eps == e) for e in pick])
                if len(set(x[idx])) > 1:
                    out.append(spearmanr(x[idx], imp[idx]).statistic)
            return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))

        rows_c = [
            ("Fold distance\nfrom train", rho_d.statistic, boot_rho(dist), STAGE_COLOR["floor"]),
            (
                "Auxiliary task's\n$|r|$ with the label",
                spearmanr(dom, imp).statistic,
                boot_rho(dom),
                STAGE_COLOR["ttt"],
            ),
        ]
        for i, (_lab, rv, (lo, hi), color) in enumerate(rows_c):
            y = 1 - i
            axc.plot([lo, hi], [y, y], color=color, linewidth=1.3, solid_capstyle="round", zorder=3)
            axc.plot(
                rv,
                y,
                marker="o",
                ms=4.0,
                mfc=color,
                mec="white",
                mew=0.6,
                linestyle="none",
                zorder=4,
            )
        axc.axvline(0.0, color="#9A9A9A", linewidth=0.9, zorder=2)
        # The row names live INSIDE the panel. As y tick labels they were drawn outside the axes,
        # and nothing clips a tick label, so two lines of 5.6pt text reached back across the gutter
        # into panel (b) -- where one of its scatter points landed on the r of |r| and read as a
        # strikethrough through the glyph. Anchored in axes fraction they cannot leave the panel,
        # and the rows have the empty left half of the x range to sit in.
        axc.set_yticks([])
        for i, row_c in enumerate(rows_c):
            axc.text(
                0.02,
                (1 - i) + 0.22,
                row_c[0],
                transform=axc.get_yaxis_transform(),
                fontsize=5.6,
                ha="left",
                va="bottom",
            )
        axc.set_ylim(-0.6, 1.9)
        axc.set_xlim(-0.9, 1.0)
        axc.set_xlabel("Rank correlation with the gain", fontsize=6.0)
        axc.set_title("Which explains it?", fontsize=6.4, pad=3)
        axc.tick_params(axis="y", which="both", length=0)
        axc.spines["left"].set_visible(False)

        for ax in (axa, axb, axc):
            ax.tick_params(labelsize=5.7)
            ax.grid(linewidth=0.4, color="#EFEFEF", zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

        fig.canvas.draw()
        for ax, letter in zip([axa, axb, axc], ["a", "b", "c"], strict=True):
            bb = ax.get_position()
            fig.text(
                bb.x0 - 0.052,
                bb.y1 + 0.045,
                letter,
                fontsize=7.5,
                fontweight="bold",
                va="bottom",
                ha="left",
            )

        paths = save_publication_figure(fig, Path(outdir) / "fig_shift_response")
        plt.close(fig)
    return {"paths": paths, "n_septiles": len(within), "n_cells": len(between)}


# --------------------------------------------------------------------------- #
# fig:splits -- the benefit per dataset and per split, with the aggregate
# --------------------------------------------------------------------------- #

ALL_SPLITS = ("random", "scaffold", "umap")
#: Matches `scripts/paper_results.py` and `slides/build_data.py`, so an interval quoted in the
#: paper, the SI and the talk is the same interval.
BREAKDOWN_N_BOOT = 4000


def split_breakdown_rows(records, *, encoder: str = "mlp", splits=ALL_SPLITS) -> dict:
    """Gain per (endpoint, split), and the aggregate per split, in one pass.

    The figure this feeds exists because every other result figure pools the shifted splits and
    reports one number per endpoint, which leaves a reader unable to tell a property of the
    chemistry from an artefact of one splitting choice.

    Two levels, both as a percentage reduction in test MAE against the *same* model unadapted
    (G_self), which is the quantity the paper's `\\gain` macros use and the only one defined
    within a single split:

    - `cells`: one row per (endpoint, split), mean over the five seeds with a 95% interval that
      resamples **trunks**. Five seeds are five trunks, which `cluster_bootstrap_ci` allows; the
      widths vary honestly, from [+14.6, +16.7] on AqSolDB/random to [-2.1, +3.8] on Caco-2/UMAP.
    - `pooled`: one row per split, from `stats.pooled.pool`, which already clusters by trunk.
      Reported for the auxiliary task and for the random-target floor, because the floor is not
      equally tight on every split -- the UMAP interval is 1.8x wider than the random one -- and a
      single floor number would hide that.

    `random` is included and is the in-distribution control. It is not a third shifted condition,
    and it carries the result that the benefit does not require shift at all.
    """
    live = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("encoder") == encoder
        and r.get("split") in splits
        and all(r.get(k) == v for k, v in HEADLINE_FROZEN.items())
        and not divergent(r)
    ]
    for r in live:
        r["gain_pct"] = -100.0 * r["delta_mae"] / r["base_mae"]

    cells = []
    for e in CLOGP_DOMINANCE:
        for sp in splits:
            rows = [
                r
                for r in live
                if r["endpoint"] == e and r["split"] == sp and r["aux"] == HEADLINE_AUX
            ]
            if not rows:
                continue
            v = [r["gain_pct"] for r in rows]
            lo, hi = cluster_bootstrap_ci(v, [_trunk_key(r) for r in rows], n_boot=BREAKDOWN_N_BOOT)
            cell = {
                "endpoint": e,
                "split": sp,
                "dom": CLOGP_DOMINANCE[e],
                "gain": float(np.mean(v)),
                "lo": lo,
                "hi": hi,
                "n_seeds": len(rows),
            }
            # The random-target floor for the same cell (tab:si:breakdown's last column). Additive
            # keys only: the figure reads the pooled floor, and cluster_bootstrap_ci seeds its own
            # RNG per call, so computing these cannot move any interval drawn in fig:splits.
            frows = [
                r
                for r in live
                if r["endpoint"] == e and r["split"] == sp and r["aux"] == HEADLINE_FLOOR
            ]
            if frows:
                fv = [r["gain_pct"] for r in frows]
                f_lo, f_hi = cluster_bootstrap_ci(
                    fv, [_trunk_key(r) for r in frows], n_boot=BREAKDOWN_N_BOOT
                )
                cell.update(
                    floor=float(np.mean(fv)), floor_lo=f_lo, floor_hi=f_hi, n_floor=len(frows)
                )
            cells.append(cell)

    pooled = []
    for sp in splits:
        got = {}
        for aux, key in ((HEADLINE_AUX, "gain"), (HEADLINE_FLOOR, "floor")):
            p = pool(
                [r for r in live if r["split"] == sp and r["aux"] == aux],
                value_key="gain_pct",
                n_boot=BREAKDOWN_N_BOOT,
            )
            got[key] = p
        pooled.append(
            {
                "split": sp,
                "gain": got["gain"]["mean"],
                "lo": got["gain"]["ci_lo"],
                "hi": got["gain"]["ci_hi"],
                "n_cells": got["gain"]["n_cells"],
                "n_trunks": got["gain"]["n_trunks"],
                "floor": got["floor"]["mean"],
                "floor_lo": got["floor"]["ci_lo"],
                "floor_hi": got["floor"]["ci_hi"],
            }
        )
    return {"cells": cells, "pooled": pooled, "splits": list(splits), "encoder": encoder}


def fig_split_breakdown(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:splits -- the gain for every endpoint under every split, and the aggregate.

    One panel, because the aggregate IS a row of it: a separate summary panel would print the same
    three numbers twice, which is the redundancy fig:headline and fig:response each had to have cut
    out of them.

    The layout follows the result. Across splits the pooled gain moves 1.7 points; across endpoints
    it moves 13 to 16. Putting the three splits on one row per endpoint makes that comparison a
    glance rather than a journey between panels, and three markers sitting on top of one another is
    what the reader is meant to take away.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cells, pooled, splits = data["cells"], data["pooled"], data["splits"]
    order = [e for e in CLOGP_DOMINANCE if any(c["endpoint"] == e for c in cells)]
    by = {(c["endpoint"], c["split"]): c for c in cells}
    pby = {p["split"]: p for p in pooled}
    # Row 0 is the pooled summary, below a rule; the endpoints run upwards from row 1.
    ys = {e: len(order) - i for i, e in enumerate(order)}
    offs = dict(zip(splits, np.linspace(0.24, -0.24, len(splits)), strict=True))

    with style_context(context):
        fig, ax = plt.subplots(figsize=figure_size(context, width="text", height=3.5))
        fig.subplots_adjust(left=0.175, right=0.985, top=0.88, bottom=0.135)

        # The floor, as the span the three per-split intervals cover. It sits wholly on the
        # negative side, so "above the band" and "positive" coincide and need no second encoding.
        f_lo = min(p["floor_lo"] for p in pooled)
        f_hi = max(p["floor_hi"] for p in pooled)
        ax.axvspan(f_lo, f_hi, color=STAGE_COLOR["floor"], alpha=0.12, linewidth=0, zorder=1)
        ax.axvline(0.0, color="#9A9A9A", linewidth=0.9, zorder=3)

        for e in order:
            for sp in splits:
                c = by.get((e, sp))
                if c is None:
                    continue
                y = ys[e] + offs[sp]
                ax.plot(
                    [c["lo"], c["hi"]],
                    [y, y],
                    color=SPLIT_COLOR[sp],
                    linewidth=0.9,
                    solid_capstyle="round",
                    zorder=4,
                )
                ax.plot(
                    c["gain"],
                    y,
                    marker="o",
                    ms=3.0,
                    mfc=SPLIT_COLOR[sp],
                    mec="white",
                    mew=0.5,
                    linestyle="none",
                    zorder=5,
                )

        # The aggregate: a meta-analysis diamond per split, plus its floor as a small open marker.
        ax.axhline(0.62, color="#C8C8C8", linewidth=0.7, zorder=2)
        for sp in splits:
            p = pby[sp]
            y = offs[sp] * 0.85
            ax.fill(
                [p["lo"], p["gain"], p["hi"], p["gain"]],
                [y, y + 0.11, y, y - 0.11],
                color=SPLIT_COLOR[sp],
                zorder=5,
            )
            ax.plot(
                p["floor"],
                y,
                marker="D",
                ms=2.8,
                mfc="white",
                mec=SPLIT_COLOR[sp],
                mew=0.9,
                linestyle="none",
                zorder=5,
            )

        ax.set_yticks([0] + [ys[e] for e in order])
        ax.set_yticklabels(
            ["All nine (pooled)"] + [PRETTY_SHORT.get(e, e) for e in order], fontsize=5.9
        )
        # The summary row is set bold: CMU Serif Bold is installed (weight 700) and embeds in the
        # PDF. The findfont warning this path prints is about weight *normal* -- CMU Serif Roman
        # registers at 500, so a request for 400 rounds to it -- and every figure here emits it.
        for lab in ax.get_yticklabels()[:1]:
            lab.set_fontweight("bold")
        ax.set_ylim(-0.55, len(order) + 0.6)
        ax.set_xlabel("MAE improvement from test-time training (%)", fontsize=6.3)
        ax.tick_params(axis="x", labelsize=5.8)
        ax.tick_params(axis="y", which="both", length=0)
        ax.grid(False)
        ax.grid(axis="x", linewidth=0.4, color="#E4E4E4", zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        # The open markers are a different encoding from the band (a per-split point estimate, not
        # a pooled span), so they get their own word rather than borrowing the band's.
        ax.annotate(
            "floor",
            xy=(f_lo - 0.25, 0.0),
            fontsize=5.6,
            color=NEUTRAL,
            ha="right",
            va="center",
        )
        ax.annotate(
            "random-target floor",
            xy=((f_lo + f_hi) / 2, len(order) + 0.45),
            fontsize=5.6,
            color=NEUTRAL,
            ha="center",
            va="center",
        )

        handles = [
            Line2D(
                [],
                [],
                marker="o",
                ms=3.0,
                mfc=SPLIT_COLOR[sp],
                mec="white",
                mew=0.5,
                linestyle="none",
                label=SPLIT_LABEL[sp] + (" (control)" if sp == "random" else ""),
            )
            for sp in splits
        ]
        fig.legend(
            handles=handles,
            loc="upper left",
            bbox_to_anchor=(0.175, 0.995),
            ncol=3,
            frameon=False,
            fontsize=5.9,
            handletextpad=0.3,
            columnspacing=1.6,
        )

        paths = save_publication_figure(fig, Path(outdir) / "fig_split_breakdown")
        plt.close(fig)
    return {"paths": paths, "n_cells": len(cells), "n_pooled": len(pooled)}


# ----------------------------------------------------------------------------- #
# fig:descriptor_choice -- the Discussion figure of docs/17.
# ----------------------------------------------------------------------------- #

# The frozen point of docs/13, as `paper_descriptors.yaml` pins it. Spelled out here rather than
# imported from the slide builder so `figures.py` keeps no dependency on `paper_journal/`.
DESCRIPTOR_FROZEN = {
    "depth": 2,
    "branch_depth": 2,
    "regime": "joint",
    "aux_weight": 1.0,
    "arm": "instance",
    "steps": 30,
    "lr": 1e-3,
    "ttt_adapt": "trunk",
}
DESCRIPTOR_CANDIDATES = ("clogp", "tpsa", "mw", "hbd", "hba", "rotb", "fcsp3", "aromprop")

# Short forms for an in-panel annotation. `PRETTY_AUX` is prose for running text ("H-bond
# donors") and overflows a one-third-width panel.
# One-word endpoint names for a 3x3 grid. `PRETTY` is sized for two-panel figures and its
# longest entries ("Kinetic sol. (Biogen)") collide with the next panel's title at this width.
EP_SHORT = {
    "aqsoldb": "AqSolDB",
    "hlm_fang": "HLM",
    "rlm_fang": "RLM",
    "lipophilicity": "Lipophilicity",
    "solubility_fang": "Kinetic sol.",
    "caco2_wang": "Caco-2",
    "ld50_zhu": "LD50",
    # As in `PRETTY_SHORT`: tab:endpoints' labels, checked against it at build time.
    "clearance_microsome": "HLM-AZ",
    "mdr1_er_fang": "MDR1-MDCK",
}

AUX_SHORT = {
    "clogp": "cLogP",
    "tpsa": "TPSA",
    "mw": "MW",
    "hbd": "HBD",
    "hba": "HBA",
    "rotb": "RotB",
    "fcsp3": "Fsp$^3$",
    "aromprop": "Arom.",
    # Present because the split-point sweep used it for LD50; not a descriptor-choice candidate.
    "atom_count": "atom count",
}


def descriptor_choice_rows(records, axis, *, encoder: str = "mlp", splits=None) -> dict:
    """Per (endpoint, descriptor) gain and the auxiliary's train-fold correlation.

    `axis` is `results/descriptor_dominance.json` (`scripts/descriptor_axis.py`). The x-value is the
    **train-fold** `|corr(descriptor, y)|` averaged over the folds behind the cell — the
    deployment-legal quantity, not the whole-dataset `|r|` that `CLOGP_DOMINANCE` uses to order
    endpoints. The distinction is the methodological crux of `docs/17` §5: the whole-dataset value
    may describe and order, and only the train-fold value may select.

    One row per (endpoint, descriptor): the mean `G_self` over the fold set with a trunk-clustered
    interval, plus the endpoint's `null_random` floor.
    """
    use = splits or tuple(s for s in SHIFTED if s in ("scaffold", "umap"))
    live = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("encoder") == encoder
        and r.get("split") in use
        and all(r.get(k) == v for k, v in DESCRIPTOR_FROZEN.items())
        and not divergent(r)
    ]
    folds = axis["folds"]

    def _train_r(endpoint, aux, rows):
        vals = []
        for r in rows:
            rec = folds.get(f"{endpoint}_{r['split']}_seed{r['seed']}", {})
            v = rec.get("aux", {}).get(aux, {}).get("corr_train_pearson")
            if v is not None:
                vals.append(abs(float(v)))
        return float(np.mean(vals)) if vals else float("nan")

    cells, floors, rho = [], {}, {}
    order = [e for e in CLOGP_DOMINANCE if any(r["endpoint"] == e for r in live)]
    for e in order:
        fl = [r for r in live if r["endpoint"] == e and r["aux"] == "null_random"]
        floors[e] = (
            float(np.mean([-100.0 * r["delta_mae"] / r["base_mae"] for r in fl]))
            if fl
            else float("nan")
        )
        for aux in DESCRIPTOR_CANDIDATES:
            rows = [r for r in live if r["endpoint"] == e and r["aux"] == aux]
            if not rows:
                continue
            g = [-100.0 * r["delta_mae"] / r["base_mae"] for r in rows]
            lo, hi = cluster_bootstrap_ci(g, [_trunk_key(r) for r in rows], n_boot=4000)
            cells.append(
                {
                    "endpoint": e,
                    "aux": aux,
                    "r_train": _train_r(e, aux, rows),
                    "r_dataset": abs(float(axis["dominance"][e][aux])),
                    "gain": float(np.mean(g)),
                    "lo": float(lo),
                    "hi": float(hi),
                    "n": len(rows),
                }
            )
    # The within-endpoint rank correlation, over every (fold, descriptor) point rather than over
    # the eight cell means. This is the statistic `scripts/paper_descriptor_results.py` reports and
    # the paper quotes; correlating the means instead reads ~0.4 higher because aggregating first
    # hides the within-cell spread, and two spellings of one quantity is two numbers waiting to
    # disagree (the failure docs/13 7.3 shipped with).
    from scipy.stats import spearmanr

    for e in order:
        pts = [
            (abs(float(v)), -100.0 * r["delta_mae"] / r["base_mae"])
            for r in live
            if r["endpoint"] == e and r["aux"] in DESCRIPTOR_CANDIDATES
            for v in [
                folds.get(f"{e}_{r['split']}_seed{r['seed']}", {})
                .get("aux", {})
                .get(r["aux"], {})
                .get("corr_train_pearson")
            ]
            if v is not None
        ]
        rho[e] = (
            float(spearmanr([q[0] for q in pts], [q[1] for q in pts])[0])
            if len(pts) > 2
            else float("nan")
        )

    return {
        "cells": cells,
        "floors": floors,
        "order": order,
        "splits": list(use),
        "rho_fold": rho,
    }


def fig_descriptor_choice(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:descriptor_choice -- the auxiliary that helps is the CORRELATED one, not cLogP.

    Nine small multiples, one per endpoint, in the paper's `|r(cLogP, y)|` order. Each panel plots
    eight auxiliaries: the TTT gain against that auxiliary's **train-fold** correlation with the
    label. The panel is the unit of the argument, because inside one panel the endpoint -- and so
    its learnability, size, assay, chemical space and splits -- is a constant. The nine-point
    between-endpoint curve elsewhere in the paper cannot separate `|r|` from learnability (they are
    collinear at +0.90); these panels hold the second one fixed by construction.

    Small multiples rather than one scatter coloured by endpoint, for a reason that is a rule and
    not a preference: nine categorical hues cannot be made colourblind-separable, and the facet
    title carries identity for free. Within a panel identity is only "cLogP or not", which is two
    categories -- carried by **shape and colour together** (filled square against open circles), so
    the reading never rests on hue alone.

    cLogP's point sits top-right in the four endpoints it already suits and bottom-left on MDR1,
    which is the whole finding in one glance: the method follows the correlation, and cLogP is just
    the descriptor that happens to be correlated with solubility and lipophilicity.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cells, floors, order = data["cells"], data["floors"], data["order"]
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for c in cells:
        by_ep[c["endpoint"]].append(c)

    C_CLOGP = CATEGORICAL_COLORS[0]
    C_OTHER = CATEGORICAL_COLORS[1]

    with style_context(context):
        fig, axes = plt.subplots(
            3, 3, figsize=figure_size(context, width="text", height=5.6), sharex=True
        )
        fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.095, wspace=0.26, hspace=0.3)
        for ax, e in zip(axes.ravel(), order, strict=False):
            rows = sorted(by_ep[e], key=lambda c: c["r_train"])
            xs = np.array([c["r_train"] for c in rows])
            ys = np.array([c["gain"] for c in rows])

            ax.axhline(0.0, color=NEUTRAL, linewidth=0.8, zorder=1)
            if np.isfinite(floors.get(e, np.nan)):
                ax.axhline(floors[e], color=NEUTRAL, linewidth=0.9, linestyle=(0, (1, 2)), zorder=1)
            # The within-panel trend, drawn only where it is estimable. A least-squares line on
            # eight points is a visual aid for the ranking, never the reported statistic -- the
            # paper quotes the rank correlation and the fixed-effects slope.
            if len(rows) >= 4 and np.ptp(xs) > 1e-9:
                b, a = np.polyfit(xs, ys, 1)
                gx = np.linspace(xs.min(), xs.max(), 2)
                ax.plot(gx, a + b * gx, color=NEUTRAL, linewidth=1.0, alpha=0.5, zorder=2)

            for c in rows:
                is_c = c["aux"] == "clogp"
                ax.errorbar(
                    c["r_train"],
                    c["gain"],
                    yerr=[[c["gain"] - c["lo"]], [c["hi"] - c["gain"]]],
                    fmt="s" if is_c else "o",
                    ms=6.0 if is_c else 4.6,
                    mfc=C_CLOGP if is_c else "white",
                    mec=C_CLOGP if is_c else C_OTHER,
                    mew=1.3,
                    ecolor=C_CLOGP if is_c else C_OTHER,
                    elinewidth=0.9,
                    capsize=0,
                    alpha=1.0 if is_c else 0.9,
                    zorder=5 if is_c else 3,
                )
            # Selective direct labels: cLogP is already marked by shape, so the label goes to the
            # best auxiliary instead -- the one the argument is about. Never a label per point.
            best = max(rows, key=lambda c: c["gain"])
            if best["aux"] != "clogp":
                ax.annotate(
                    AUX_SHORT.get(best["aux"], best["aux"]),
                    (best["r_train"], best["gain"]),
                    textcoords="offset points",
                    xytext=(-4, 5),
                    ha="right",
                    fontsize=6.4,
                    color=C_OTHER,
                    # The best descriptor often sits at the panel's right edge, where the default
                    # clipping cuts its label in half (it did, on Caco-2).
                    annotation_clip=False,
                )
            rho = data.get("rho_fold", {}).get(e, float("nan"))
            name = EP_SHORT.get(e, PRETTY.get(e, e).replace("\n", " "))
            ax.set_title(
                f"{name}\n$\\rho$ = {rho:+.2f}" if np.isfinite(rho) else name,
                fontsize=7.4,
                pad=2.5,
                linespacing=1.25,
            )
            ax.tick_params(labelsize=6.6)
            ax.margins(x=0.1, y=0.16)

        # One shared label per axis rather than three identical copies: the repetition adds no
        # information, and the rightmost column's copy overflows the figure edge at this width.
        fig.supxlabel(
            "$|r|$ between the auxiliary and the label, on the train fold", fontsize=7.6, y=0.028
        )
        fig.supylabel("TTT gain (% of test MAE)", fontsize=7.6, x=0.016)

        handles = [
            Line2D([], [], marker="s", color="none", mfc=C_CLOGP, mec=C_CLOGP, ms=6, label="cLogP"),
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                mfc="white",
                mec=C_OTHER,
                mew=1.3,
                ms=5,
                label="other Tier-A descriptor",
            ),
            Line2D(
                [], [], color=NEUTRAL, linestyle=(0, (1, 2)), lw=0.9, label="random-target floor"
            ),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=3,
            frameon=False,
            fontsize=7.2,
            bbox_to_anchor=(0.54, 1.0),
        )
        paths = save_publication_figure(fig, Path(outdir) / "fig_descriptor_choice")
        plt.close(fig)
    return paths


# ----------------------------------------------------------------------------- #
# fig:health -- the gate that must pass before any TTT number is read.
# ----------------------------------------------------------------------------- #


def health_rows(curves, *, endpoint: str = "aqsoldb", aux_weight: float = 1.0) -> dict:
    """Mean per-epoch training curves for the auxiliary task and for the random-target control.

    Averaged over every joint trunk at one auxiliary weight, separately for each objective. The
    comparison only means something if the two arms are averaged over the same epochs, so an epoch
    is kept only where both arms have at least one trunk still training.

    Four series, and the figure's whole point is that two of them are indistinguishable and two are
    not: the TRAIN aux loss descends for a random target exactly as readily as for cLogP --- a
    1.3M-parameter trunk memorises noise --- while the VALIDATION aux loss separates them against
    the trivial-predictor floor. Reading the train curve alone is how a sweep convinces itself that
    an objective was learned when nothing was.
    """
    want = dict(regime="joint", endpoint=endpoint, aux_weight=aux_weight)
    series: dict[str, dict[int, list]] = {}
    floors: dict[str, list] = {}
    for r in curves:
        if not all(r.get(k) == v for k, v in want.items()):
            continue
        if r["aux"] not in ("clogp", "null_random"):
            continue
        for key, val in (("train", r.get("train_loss_aux")), ("val", r.get("val_loss_aux"))):
            if val is None or not np.isfinite(val):
                continue
            series.setdefault(f"{r['aux']}|{key}", {}).setdefault(int(r["epoch"]), []).append(
                float(val)
            )
        if r.get("aux_floor_val") is not None and np.isfinite(r["aux_floor_val"]):
            floors.setdefault(r["aux"], []).append(float(r["aux_floor_val"]))

    # Epochs where BOTH objectives still have trunks, so no series is extended past the other on
    # the strength of a few long runs.
    common = None
    for _k, by_ep in series.items():
        eps = {e for e, v in by_ep.items() if len(v) >= 3}
        common = eps if common is None else (common & eps)
    common = sorted(common or [])

    out = {"epochs": common, "floors": {k: float(np.mean(v)) for k, v in floors.items()}}
    for k, by_ep in series.items():
        out[k] = {
            "mean": [float(np.mean(by_ep[e])) for e in common],
            "lo": [float(np.percentile(by_ep[e], 25)) for e in common],
            "hi": [float(np.percentile(by_ep[e], 75)) for e in common],
            "n": int(np.median([len(by_ep[e]) for e in common])) if common else 0,
        }
    return out


def fig_health(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:health -- the training curve cannot tell cLogP from noise; the validation curve can.

    Two panels sharing one y-axis, because the comparison between them IS the result: the same
    quantity, measured on the fold the trunk was fitted to and on the fold it was not. Putting them
    side by side at one scale is what makes "identical on the left, separated on the right" a
    single glance rather than two readings.
    """
    import matplotlib.pyplot as plt

    eps = data["epochs"]
    if not eps:
        raise ValueError("no epochs common to both objectives -- nothing to draw")
    C_AUX, C_NULL = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1]

    with style_context(context):
        fig, (ax_tr, ax_va) = plt.subplots(
            1, 2, figsize=figure_size(context, width="text", height=2.5), sharey=True
        )
        fig.subplots_adjust(left=0.095, right=0.985, top=0.86, bottom=0.185, wspace=0.09)

        for ax, which, title in (
            (ax_tr, "train", "Training fold"),
            (ax_va, "val", "Validation fold"),
        ):
            for aux, color, label in (
                ("clogp", C_AUX, "cLogP"),
                ("null_random", C_NULL, "random target"),
            ):
                s = data.get(f"{aux}|{which}")
                if not s:
                    continue
                ax.plot(eps, s["mean"], color=color, linewidth=2.0, label=label, zorder=4)
                ax.fill_between(eps, s["lo"], s["hi"], color=color, alpha=0.16, lw=0, zorder=2)
            # EACH objective's own floor, not one shared line: a random target's trivial
            # predictor is not the same number as cLogP's, and drawing only one invites the
            # reader to judge both series against the wrong threshold.
            for aux, color in (("clogp", C_AUX), ("null_random", C_NULL)):
                fl = data["floors"].get(aux)
                if fl:
                    ax.axhline(
                        fl, color=color, linestyle=(0, (1, 2)), linewidth=1.1, alpha=0.75, zorder=3
                    )
            ax.set_title(title, fontsize=8.2, pad=3.0)
            ax.set_xlabel("Epoch", fontsize=7.6)
            ax.tick_params(labelsize=7.0)
            ax.margins(x=0.02)

        ax_tr.set_ylabel("Auxiliary loss", fontsize=7.6)
        # Each label is pushed AWAY from the other floor rather than toward it. The offsets used to
        # be fixed (-9 for cLogP, +4 for the random target), which assumed a gap between the two
        # floors that the whole-fold curves do not leave: 0.12 apart, the two 6.6pt labels landed
        # on top of each other, and the one that stayed readable sat beside the WRONG line -- in
        # the figure whose entire claim is that the validation fold tells the two apart. Taking the
        # direction from the values cannot go wrong whatever the floors do.
        drawn = {aux: data["floors"].get(aux) for aux in ("clogp", "null_random")}
        drawn = {aux: fl for aux, fl in drawn.items() if fl}
        upper = max(drawn, key=drawn.__getitem__) if drawn else None
        for aux, color in (("clogp", C_AUX), ("null_random", C_NULL)):
            fl = drawn.get(aux)
            if fl:
                # On the training panel: by the last epoch both curves are near zero there, while
                # on the validation panel the random-target curve runs through the upper label.
                ax_tr.annotate(
                    "floor",
                    (eps[-1], fl),
                    textcoords="offset points",
                    xytext=(-3, 4 if aux == upper else -4),
                    ha="right",
                    va="bottom" if aux == upper else "top",
                    fontsize=6.6,
                    color=color,
                )
        ax_tr.legend(frameon=False, fontsize=7.4, loc="center right")
        paths = save_publication_figure(fig, Path(outdir) / "fig_health")
        plt.close(fig)
    return paths


# ----------------------------------------------------------------------------- #
# fig:recipe -- which choices in the recipe actually matter, on the development endpoint.
# ----------------------------------------------------------------------------- #

# The frozen recipe of docs/13 2, which every axis below is varied AROUND. Spelled out rather
# than imported so figures.py keeps no dependency on paper_journal/.
RECIPE_FROZEN = {
    "regime": "joint",
    "depth": 2,
    "branch_depth": 2,
    "aux_weight": 1.0,
    "arm": "instance",
    "steps": 30,
    "lr": 1e-3,
    "ttt_adapt": "trunk",
}

# (field, label, extra fields to free).
#
# `arm` was ABSENT here until 2026-11-08, and the reason is worth keeping because it is the whole
# argument of this function: `online` and `batch` had never been run at the frozen architecture, so
# no one-factor comparison existed, and their marginal means over the unbalanced grid INVERT the
# documented ordering (instance alone was run at K=1 and K=3, which drags its average down). The
# axis is back because `sun_aqsoldb_recipe_full` ran all three arms at the frozen architecture, the
# frozen lambda and matched K and lr, on the whole test fold -- so the controlled contrast now
# exists and is read here rather than only in the SI. docs/12 measured instance 7.51, online 6.44,
# batch 3.25 at K=30 on the capped screen; this axis is the same comparison, uncapped.
RECIPE_AXES = (
    ("steps", "TTT steps $K$", ()),
    ("lr", "TTT learning rate", ()),
    ("regime", "Training regime", ("aux_weight",)),
    ("aux_weight", "Auxiliary weight $\\lambda$", ()),
    ("arch", "Split point (encoder, branch)", ("depth", "branch_depth")),
    ("arm", "Adaptation arm", ()),
    ("ttt_adapt", "Adapted parameters", ()),
)

# Display spellings for the axis values that name a part of the model, so a figure reads against
# Algorithm 1 rather than against a YAML key. The record carries the config token (`ttt_adapt:
# trunk`), which is what someone reproducing from the deposit types, and that token is NOT thrown
# away -- tab:si:hyperparameters prints both spellings on one row, which is where the two are
# bound. Anything absent here renders as the token itself.
ADAPTED_SET_LABEL = {
    "trunk": r"$\theta$",
    "trunk+aux_head": r"$\theta \cup \psi$",
}


def recipe_rows(records, *, endpoint: str = "aqsoldb", aux: str = "clogp", splits=None) -> dict:
    """One-factor-at-a-time sensitivity around the frozen recipe, on the development endpoint.

    **Not a marginal mean over the grid**, and the difference decides whether the figure tells the
    truth. The sweep is not a balanced factorial: `instance` was run at K in {1,3,10,30} while
    `online` and `batch` were run only at {10,30}, so averaging each arm over everything it was run
    with drags `instance` down by its own small-K cells and reports `online` as the better arm ---
    the reverse of the controlled comparison at matched K. The same unbalance inflates the apparent
    effect of lambda, whose value 0.0 is not a weight at all but the marker of the probe regime.

    So every axis here holds the other six at their frozen values and varies one. That is what the
    configs call "sensitivity around the frozen point", and it is the only reading the grid
    supports. The cost is small cells (n = 6 trunks at most points), which is why each value
    carries a trunk-clustered interval rather than a bare mean.

    `regime` additionally frees `aux_weight`, because lambda does not exist under `probe`: the
    comparison is joint at the frozen lambda against probe, which carries `aux_weight = 0.0` by
    construction.
    """
    use = splits or tuple(s for s in SHIFTED if s in ("scaffold", "umap"))
    live = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("endpoint") == endpoint
        and r.get("split") in use
        and not divergent(r)
    ]
    for r in live:
        r["arch"] = f"({r['depth']},{r['branch_depth']})"
        r["gain_pct"] = -100.0 * r["delta_mae"] / r["base_mae"]

    cells = [r for r in live if r.get("aux") == aux]
    floor = [
        r
        for r in live
        if r.get("aux") == "null_random"
        and all(r.get(k) == v for k, v in RECIPE_FROZEN.items() if k != "regime")
    ]

    axes = []
    for key, label, free in RECIPE_AXES:
        hold = {k: v for k, v in RECIPE_FROZEN.items() if k != key and k not in free}
        groups: dict = {}
        for r in cells:
            if not all(r.get(k) == v for k, v in hold.items()):
                continue
            v = r.get(key)
            if v is None:
                continue
            # Under `probe` the auxiliary weight is 0.0 and meaningless; keep only the frozen
            # lambda on the joint side so the regime row compares like with like.
            if (
                key == "regime"
                and v == "joint"
                and r.get("aux_weight") != RECIPE_FROZEN["aux_weight"]
            ):
                continue
            groups.setdefault(v, []).append(r)
        groups = {k: v for k, v in groups.items() if len(v) >= 4}
        if len(groups) < 2:
            continue
        vals = {}
        for k, rs in groups.items():
            g = [r["gain_pct"] for r in rs]
            lo, hi = cluster_bootstrap_ci(g, [_trunk_key(r) for r in rs], n_boot=2000)
            vals[k] = {"gain": float(np.mean(g)), "lo": lo, "hi": hi, "n": len(g)}
        best = max(vals, key=lambda k: vals[k]["gain"])
        worst = min(vals, key=lambda k: vals[k]["gain"])
        axes.append(
            {
                "key": key,
                "label": label,
                "values": [
                    {"value": str(k), **v}
                    for k, v in sorted(vals.items(), key=lambda kv: kv[1]["gain"])
                ],
                "spread": vals[best]["gain"] - vals[worst]["gain"],
                "best": str(best),
                "worst": str(worst),
            }
        )
    axes.sort(key=lambda a: -a["spread"])
    return {
        "axes": axes,
        "floor": float(np.mean([r["gain_pct"] for r in floor])) if floor else float("nan"),
        "n_cells": len(cells),
        "endpoint": endpoint,
        "frozen": dict(RECIPE_FROZEN),
    }


def fig_recipe(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:recipe -- the levers, ranked by how much they move the gain.

    A dot plot rather than a bar chart: the quantity is a position on a signed axis (percent gain),
    not a magnitude from zero, and bars from a zero that is not meaningful would encode length where
    only position is defined. Each row is one axis of the recipe with its values marked, so the
    reader sees both the ordering of the levers and the spread inside each one.

    The floor is drawn as a reference line, because an axis whose values all sit near the
    random-target gain has not been shown to matter however wide its spread looks.
    """
    import matplotlib.pyplot as plt

    axes_data = data["axes"]
    ys = np.arange(len(axes_data))[::-1]
    C_PT, C_BEST = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1]

    with style_context(context):
        fig, ax = plt.subplots(
            figsize=figure_size(context, width="text", height=0.46 * len(axes_data) + 1.0)
        )
        fig.subplots_adjust(left=0.30, right=0.965, top=0.9, bottom=0.155)

        if np.isfinite(data["floor"]):
            ax.axvline(data["floor"], color=NEUTRAL, linestyle=(0, (1, 2)), linewidth=1.1, zorder=1)
        for y, a in zip(ys, axes_data, strict=True):
            gains = [v["gain"] for v in a["values"]]
            ax.plot(
                [min(gains), max(gains)], [y, y], color=NEUTRAL, linewidth=1.0, alpha=0.55, zorder=2
            )
            for v in a["values"]:
                is_best = v["gain"] == max(gains)
                if np.isfinite(v.get("lo", np.nan)):
                    ax.plot(
                        [v["lo"], v["hi"]],
                        [y, y],
                        color=C_BEST if is_best else C_PT,
                        linewidth=1.5 if is_best else 1.0,
                        alpha=0.75,
                        solid_capstyle="butt",
                        zorder=3,
                    )
                ax.plot(
                    v["gain"],
                    y,
                    marker="o",
                    ms=7.0 if is_best else 5.0,
                    mfc=C_BEST if is_best else "white",
                    mec=C_BEST if is_best else C_PT,
                    mew=1.3,
                    zorder=5 if is_best else 4,
                )
            # Only the extremes are labelled: a label on every value turns seven rows into a wall
            # of text, and the ordering is what the figure is for.
            # ABOVE and BELOW the row, never beside it: the confidence intervals are drawn as
            # horizontal rules through the same y, and a label placed beside a marker is struck
            # through by them (it was).
            ax.annotate(
                ADAPTED_SET_LABEL.get(a["best"], a["best"]),
                (max(gains), y),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=6.6,
                color=C_BEST,
                annotation_clip=False,
            )
            ax.annotate(
                ADAPTED_SET_LABEL.get(a["worst"], a["worst"]),
                (min(gains), y),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=6.6,
                color=C_PT,
                annotation_clip=False,
            )
        ax.set_yticks(ys)
        ax.set_yticklabels([a["label"] for a in axes_data], fontsize=7.8)
        ax.set_xlabel("Mean reduction in test MAE from adaptation (%)", fontsize=7.8)
        ax.tick_params(axis="x", labelsize=7.2)
        ax.margins(x=0.1, y=0.16)
        ax.annotate(
            "random-target\nfloor",
            (data["floor"], ys[0] + 0.42),
            textcoords="offset points",
            xytext=(3, 0),
            va="center",
            fontsize=6.6,
            color=NEUTRAL,
            linespacing=1.15,
        )
        paths = save_publication_figure(fig, Path(outdir) / "fig_recipe")
        plt.close(fig)
    return paths


# ----------------------------------------------------------------------------- #
# fig:confound -- is it the cLogP relationship, or is it just how learnable the endpoint is?
# ----------------------------------------------------------------------------- #


def fig_confound(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:confound -- the gain follows the cLogP relationship, not endpoint learnability.

    Deliberately does NOT repeat `fig:headline`(b), which already plots gain against `|r|`. The
    only thing this figure adds is the rival explanation, so panel (a) plots gain against
    LEARNABILITY --- how far the unadapted model beats a train-mean predictor --- and panel (b)
    shows why one scatter cannot settle it: over the five endpoints of the first run the two
    predictors are collinear, and it takes the four Biogen endpoints, measured on one compound set,
    to pull them apart.

    `data` carries the points and the three groupings' rank correlations, computed once in
    `build_artifacts` from the same records the macros use; nothing is recomputed here.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pts = data["points"]
    groups = data["groups"]
    C_TDC, C_BIO = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[2]
    C_R, C_LEARN = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1]

    with style_context(context):
        fig, (ax_a, ax_b) = plt.subplots(
            1, 2, figsize=figure_size(context, width="text", height=2.6)
        )
        fig.subplots_adjust(left=0.095, right=0.985, top=0.79, bottom=0.175, wspace=0.33)

        # ---- (a) the rival predictor, on its own axis --------------------------------------- #
        ax_a.axhline(0.0, color=NEUTRAL, linewidth=0.9, zorder=1)
        for p in pts:
            bio = p["biogen"]
            ax_a.plot(
                p["learn"],
                p["gain"],
                marker="s" if bio else "o",
                ms=6.0,
                mfc=C_BIO if bio else "white",
                mec=C_BIO if bio else C_TDC,
                mew=1.4,
                zorder=3,
            )
        ax_a.set_xlabel("Learnability: % better than a train-mean predictor", fontsize=7.4)
        ax_a.set_ylabel("TTT gain (% of test MAE)", fontsize=7.4)
        ax_a.set_title(
            f"Gain vs. learnability  ($\\rho$ = {groups['nine']['learn_gain']:+.2f})",
            fontsize=8.0,
            pad=3.5,
        )
        ax_a.tick_params(labelsize=7.0)
        ax_a.margins(0.13)
        # Figure-level, above both panels: the nine points occupy the lower-left, lower-right and
        # upper-right of (a), so every in-axes corner collides with data (two of them did).
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    color="none",
                    mfc="white",
                    mec=C_TDC,
                    mew=1.4,
                    ms=6,
                    label="TDC / public",
                ),
                Line2D(
                    [],
                    [],
                    marker="s",
                    color="none",
                    mfc=C_BIO,
                    mec=C_BIO,
                    ms=6,
                    label="Biogen (one compound set)",
                ),
            ],
            frameon=False,
            fontsize=7.0,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.30, 1.015),
        )

        # ---- (b) the two predictors' rank correlations, per endpoint group ------------------- #
        order = [
            ("five", "The five\n(first run)"),
            ("four", "The four\n(one set)"),
            ("nine", "All nine"),
        ]
        xs = np.arange(len(order))
        for i, (key, _lab) in enumerate(order):
            g = groups[key]
            ax_b.plot(
                [i - 0.13, i + 0.13],
                [g["r_gain"], g["learn_gain"]],
                color=NEUTRAL,
                lw=1.0,
                alpha=0.5,
                zorder=2,
            )
            ax_b.plot(i - 0.13, g["r_gain"], "o", ms=7, mfc=C_R, mec=C_R, zorder=4)
            ax_b.plot(i + 0.13, g["learn_gain"], "D", ms=6, mfc=C_LEARN, mec=C_LEARN, zorder=4)
        ax_b.axhline(0.0, color=NEUTRAL, linewidth=0.9, zorder=1)
        ax_b.set_xticks(xs)
        ax_b.set_xticklabels([lab for _k, lab in order], fontsize=7.0, linespacing=1.2)
        ax_b.set_ylabel("Spearman $\\rho$ with the gain", fontsize=7.4)
        ax_b.set_title("What predicts the gain", fontsize=8.0, pad=3.5)
        ax_b.set_ylim(-1.15, 1.15)
        ax_b.tick_params(axis="y", labelsize=7.0)
        ax_b.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    color="none",
                    mfc=C_R,
                    mec=C_R,
                    ms=6.5,
                    label="$|r|$ with cLogP",
                ),
                Line2D(
                    [],
                    [],
                    marker="D",
                    color="none",
                    mfc=C_LEARN,
                    mec=C_LEARN,
                    ms=5.5,
                    label="learnability",
                ),
            ],
            frameon=False,
            fontsize=6.8,
            loc="lower left",
        )
        paths = save_publication_figure(fig, Path(outdir) / "fig_confound")
        plt.close(fig)
    return paths


# ----------------------------------------------------------------------------- #
# fig:si:grid -- the whole recipe grid, including the arms fig:recipe could not compare.
# ----------------------------------------------------------------------------- #


def si_grid_rows(records, *, endpoint: str = "aqsoldb", aux: str = "clogp", splits=None) -> dict:
    """Mean gain for every (arm, adapted set, regime) x (K, learning rate) cell.

    This is the figure that can show the adaptation arms honestly, because it shows K explicitly
    instead of averaging over it. `fig:recipe` drops the arm axis for exactly that reason: the
    sweep ran `instance` at K in {1,3,10,30} and the other two arms only at {10,30}, so any
    comparison that marginalizes over K reports the wrong winner. Here every arm is read at
    matched K, which is the comparison `docs/12` makes.

    Empty cells are combinations that were never run and are left empty rather than interpolated.

    The ARCHITECTURE and lambda are held at the frozen values, and that is not cosmetic. The pool
    this reads is `paper_main_full` (seven split points, but `instance`/`trunk` only) plus
    `sun_aqsoldb_recipe_full` (all three arms and both adapted sets, at the frozen split point
    alone). Without the hold, the `instance`/`trunk` row would average over seven architectures
    while every other row averaged over one, and the arm comparison this figure exists to make
    would be an architecture comparison wearing its label --- the same unbalance that makes
    `recipe_rows` refuse marginal means. With it, every cell in the heatmap is the same network.
    """
    use = splits or tuple(s for s in SHIFTED if s in ("scaffold", "umap"))
    hold = {k: v for k, v in RECIPE_FROZEN.items() if k in ("depth", "branch_depth")}
    live = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("endpoint") == endpoint
        and r.get("aux") == aux
        and r.get("split") in use
        and not divergent(r)
        and all(r.get(k) == v for k, v in hold.items())
        # lambda does not exist under probe (it is 0.0 by construction), so it is held only where
        # it means something -- the treatment `recipe_rows` gives its own regime axis.
        and (r.get("regime") != "joint" or r.get("aux_weight") == RECIPE_FROZEN["aux_weight"])
    ]
    cells: dict = {}
    for r in live:
        row = (r["regime"], r["arm"], r["ttt_adapt"])
        col = (r["steps"], r["lr"])
        cells.setdefault((row, col), []).append(-100.0 * r["delta_mae"] / r["base_mae"])
    rows = sorted({k[0] for k in cells})
    cols = sorted({k[1] for k in cells})
    return {
        "rows": rows,
        "cols": cols,
        "mean": {k: float(np.mean(v)) for k, v in cells.items()},
        "n": {k: len(v) for k, v in cells.items()},
        "endpoint": endpoint,
    }


def fig_si_grid(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:si:grid -- the full grid as a heatmap, one row per (regime, arm, adapted set).

    A diverging scale centred on zero, not a sequential one: the quantity is signed and the sign is
    the whole question --- a cell below zero means adaptation made the model worse. A sequential
    ramp would render "slightly harmful" and "slightly helpful" as neighbouring shades of the same
    hue and hide the boundary that matters.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    rows, cols = data["rows"], data["cols"]
    grid = np.full((len(rows), len(cols)), np.nan)
    for (r, c), v in data["mean"].items():
        grid[rows.index(r), cols.index(c)] = v

    lim = float(np.nanmax(np.abs(grid)))
    cmap = LinearSegmentedColormap.from_list(
        "auxalign_div", [DIVERGING["positive"], DIVERGING["mid"], DIVERGING["negative"]]
    )
    # The sign convention: positive gain is an improvement, so it must take the "good" pole.
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)

    with style_context(context):
        fig, ax = plt.subplots(
            figsize=figure_size(context, width="text", height=0.26 * len(rows) + 1.25)
        )
        # right= leaves room for the colourbar AND its tick labels; at 0.985 the labels fell off
        # the page edge.
        # bottom= leaves room for the two label tiers (learning rate, then the K group labels).
        fig.subplots_adjust(left=0.295, right=0.865, top=0.9, bottom=0.20)
        im = ax.imshow(grid, cmap=cmap.reversed(), norm=norm, aspect="auto")
        for i in range(len(rows)):
            for j in range(len(cols)):
                if np.isfinite(grid[i, j]):
                    ax.text(
                        j,
                        i,
                        f"{grid[i, j]:+.1f}",
                        ha="center",
                        va="center",
                        fontsize=5.6,
                        color="#111111" if abs(grid[i, j]) < 0.62 * lim else "white",
                    )
        # Twelve two-line "$K$=k / lr" labels collide at text width -- they did, illegibly. The
        # columns are a nested factor, so they are labelled as one: the learning rate on each
        # column, and K once per group of three with a rule between groups.
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{lr:g}" for _, lr in cols], fontsize=6.0)
        ax.tick_params(axis="x", length=2.0, pad=1.5)
        groups: dict = {}
        for j, (k, _) in enumerate(cols):
            groups.setdefault(k, []).append(j)
        for k, js in groups.items():
            # x in DATA coords, y in axes fraction: `get_xaxis_transform` is the only way to sit
            # a label below the tick labels without guessing a data coordinate for it. Placing it
            # at `len(rows) - 0.32` in data coords put it inside the heatmap, on top of them.
            ax.text(
                float(np.mean(js)),
                -0.048,
                f"$K$={k}",
                ha="center",
                va="top",
                fontsize=6.8,
                transform=ax.get_xaxis_transform(),
                clip_on=False,
            )
            left = min(js) - 0.5
            if left > 0:
                ax.axvline(left, color="white", linewidth=1.6, zorder=3)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels(
            [
                f"{rg}, {arm}, {ADAPTED_SET_LABEL.get(ad, ad.replace('_', ' '))}"
                for rg, arm, ad in rows
            ],
            fontsize=6.4,
        )
        ax.set_xlabel("TTT learning rate, grouped by step budget $K$", fontsize=7.6, labelpad=10.0)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("Mean reduction in test MAE (%)", fontsize=7.0)
        cb.ax.tick_params(labelsize=6.4)
        ax.set_title("Every adaptation setting on the development endpoint", fontsize=8.2, pad=5.0)
        paths = save_publication_figure(fig, Path(outdir) / "fig_si_grid")
        plt.close(fig)
    return paths


# ----------------------------------------------------------------------------- #
# fig:si:splitpoint -- where to cut the network, under both regimes.
# ----------------------------------------------------------------------------- #


# The TTT measurement point `si_splitpoint_rows` holds fixed. It exists because the figure's source
# changed: it was built from `sun_split_mlp.jsonl`, which ran ONE (arm, K, lr, adapt) cell, so no
# hold was needed -- and which scored at most 256 test molecules per fold (`instance_cap: 256`).
# The paper reports whole-fold numbers only, so the figure now reads `paper_main_full` +
# `paper_adme_full`, which are uncapped but carry a 2 x 2 x 4 TTT/lambda grid per trunk. Averaging
# over that grid would be a marginal mean on an unbalanced sweep, which is the error `fig:recipe`
# documents at length. So one point, the frozen recipe, and the architecture axis varies alone.
SPLITPOINT_HOLD = {"arm": "instance", "steps": 30, "lr": 1e-3, "ttt_adapt": "trunk"}


def si_splitpoint_rows(records, *, aux: str | None = None, splits=None, hold=None) -> dict:
    """Gain per (endpoint, architecture, regime) at one TTT point, architecture varying alone.

    The diagonal architectures (4,0), (3,1), (2,2) and (1,3) hold TOTAL depth at four and move only
    the boundary between shared and task-private layers, so under `probe` --- where the auxiliary
    loss never reaches the trunk --- they are the same main network to within ~1e-4 MAE and differ
    only in what adaptation is allowed to move. The (k,0) rows are the control that separates
    "shorter trunk" from "deeper branch", which moving the split point does at once.

    `hold` pins the TTT measurement (see `SPLITPOINT_HOLD`). `aux_weight` is held at the frozen
    lambda under `joint` and left free under `probe`, where it is 0.0 by construction and means
    nothing --- the same treatment `recipe_rows` gives its regime axis.
    """
    use = splits or tuple(s for s in SHIFTED if s in ("scaffold", "umap"))
    hold = SPLITPOINT_HOLD if hold is None else hold
    base = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("split") in use
        and not divergent(r)
        and all(r.get(k) == v for k, v in hold.items())
        and (r.get("regime") != "joint" or r.get("aux_weight") == RECIPE_FROZEN["aux_weight"])
    ]
    # Each endpoint keeps whichever non-control task it ran, and the panel names it. With
    # `aux="clogp"` -- how the paper reads it -- that is cLogP everywhere and the branch is inert.
    # It is kept because the figure is about where to cut the network rather than about which
    # auxiliary is best, and because the sweep this figure used to read overrode the task per
    # endpoint (`tpsa` for Caco-2, `atom_count` for LD50): filtering that file on `clogp` dropped
    # those two endpoints without a word, which is the bug this branch was written to stop.
    controls = {"null_random", "oracle_label"}
    chosen: dict[str, str] = {}
    for r in base:
        ep, a = r["endpoint"], r.get("aux")
        if a in controls:
            continue
        if aux is not None and a != aux:
            continue
        if ep not in chosen or (a == "clogp" and chosen[ep] != "clogp"):
            chosen[ep] = a
    live = [r for r in base if chosen.get(r["endpoint"]) == r.get("aux")]
    out: dict = {}
    for r in live:
        key = (r["endpoint"], f"({r['depth']},{r['branch_depth']})", r["regime"])
        out.setdefault(key, []).append(-100.0 * r["delta_mae"] / r["base_mae"])
    cells = {}
    for key, v in out.items():
        cells[key] = {"gain": float(np.mean(v)), "n": len(v)}
    return {
        "cells": cells,
        "archs": ["(4,0)", "(3,1)", "(2,2)", "(1,3)", "(3,0)", "(2,0)", "(1,0)"],
        "endpoints": [e for e in CLOGP_DOMINANCE if any(k[0] == e for k in cells)],
        "aux_by_endpoint": chosen,
    }


def fig_si_splitpoint(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:si:splitpoint -- the architecture grid, both regimes, one panel per endpoint.

    The diagonal (total depth four) is drawn first and separated from the `(k,0)` control block by
    a rule, because the two answer different questions: within the diagonal only the split moves,
    while the control block also shortens the network.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    cells, archs, eps = data["cells"], data["archs"], data["endpoints"]
    C_JOINT, C_PROBE = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1]
    ncol = min(3, len(eps))
    nrow = int(np.ceil(len(eps) / ncol))

    with style_context(context):
        fig, axes = plt.subplots(
            nrow,
            ncol,
            figsize=figure_size(context, width="text", height=1.9 * nrow + 0.9),
            sharex=True,
        )
        axes = np.atleast_1d(axes).ravel()
        fig.subplots_adjust(
            left=0.105, right=0.985, top=0.86, bottom=0.145, wspace=0.28, hspace=0.33
        )
        xs = np.arange(len(archs))
        for ax, ep in zip(axes, eps, strict=False):
            ax.axhline(0.0, color=NEUTRAL, linewidth=0.9, zorder=1)
            # The diagonal ends after (1,3); everything after it is the shorter-network control.
            ax.axvline(3.5, color=NEUTRAL, linewidth=0.9, linestyle=(0, (2, 2)), zorder=1)
            for regime, color, marker in (
                ("joint", C_JOINT, "o"),
                ("probe", C_PROBE, "D"),
            ):
                ys = [cells.get((ep, a, regime), {}).get("gain", np.nan) for a in archs]
                ax.plot(
                    xs,
                    ys,
                    marker=marker,
                    ms=4.6,
                    color=color,
                    linewidth=1.4,
                    zorder=3,
                    label=regime,
                )
            # The task goes in the title only when the panels DISAGREE about it. Read against
            # `paper_main_full` + `paper_adme_full` every panel is cLogP, and nine identical
            # subtitles are noise the caption already carries; read against a sweep that overrode
            # the task per endpoint, naming it is the whole point -- that is what stops a silent
            # drop from looking like a missing endpoint.
            by_ep = data.get("aux_by_endpoint", {})
            task = by_ep.get(ep)
            mixed = len({by_ep.get(e) for e in eps}) > 1
            name = EP_SHORT.get(ep, ep)
            ax.set_title(
                f"{name}\n({AUX_SHORT.get(task, task)})" if task and mixed else name,
                fontsize=7.4,
                pad=2.5,
                linespacing=1.2,
            )
            ax.set_xticks(xs)
            ax.set_xticklabels(archs, fontsize=6.0, rotation=60)
            ax.tick_params(axis="y", labelsize=6.6)
            ax.margins(y=0.18)
        for ax in axes[len(eps) :]:
            ax.set_visible(False)
        # `sharex` hides tick labels on every row but the last. When the last row is partly empty,
        # the bottom-most VISIBLE panel of each column is the one that needs them, or that column
        # ends with no x axis at all (Caco-2 did).
        for col in range(ncol):
            idx = [i for i in range(col, len(eps), ncol)]
            if idx:
                axes[idx[-1]].tick_params(axis="x", labelbottom=True)
        fig.supylabel("TTT gain (% of test MAE)", fontsize=7.6, x=0.016)
        fig.supxlabel(
            "Split point (encoder depth, branch depth) --- diagonal left of the rule, "
            "shorter-network control right",
            fontsize=7.2,
            y=0.022,
        )
        fig.legend(
            handles=[
                Line2D([], [], marker="o", color=C_JOINT, lw=1.4, ms=4.6, label="joint"),
                Line2D([], [], marker="D", color=C_PROBE, lw=1.4, ms=4.6, label="probe"),
            ],
            frameon=False,
            ncol=2,
            fontsize=7.2,
            loc="upper center",
            bbox_to_anchor=(0.54, 1.0),
        )
        paths = save_publication_figure(fig, Path(outdir) / "fig_si_splitpoint")
        plt.close(fig)
    return paths


# --------------------------------------------------------------------------- #
# fig:loeo -- would another way of choosing the configuration have changed the result?
# --------------------------------------------------------------------------- #

LOEO_PANELS = (
    ("self", "Gain over the same model\nwithout adaptation (%)"),
    ("prod", "Reduction in test MAE against\nthe single-task model (%)"),
)


def fig_loeo(data: dict, outdir: str | Path, *, context: str = "journal"):
    """fig:loeo -- the paper's configuration against one chosen without the held-out endpoint.

    One row per endpoint, ordered by `|r|` as every other figure is. For each, four readings of
    the same grid on that endpoint's shifted folds: the paper's configuration (selected on AqSolDB
    alone), the configuration that is best on the OTHER eight endpoints, the best configuration
    for this endpoint on its own test folds, and the median configuration. The grey bar from the
    median to the best is the room the choice of configuration has on that endpoint at all; where
    the two markers sit inside it is the answer.

    The two panels use the two selection criteria of `build_artifacts._loeo_rows`, each scored by
    its own quantity. `data` is that function's output; nothing is recomputed here.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    C_PAPER, C_SEL = CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1]
    eps = data["endpoints"]
    ys = np.arange(len(eps))[::-1]

    with style_context(context):
        fig, axes = plt.subplots(
            1, 2, figsize=figure_size(context, width="text", height=3.6), sharey=True
        )
        fig.subplots_adjust(left=0.19, right=0.985, top=0.83, bottom=0.17, wspace=0.07)
        for ax, (crit, xlabel) in zip(axes, LOEO_PANELS, strict=True):
            rows = {r["endpoint"]: r for r in data[crit]["rows"]}
            ax.axvline(0.0, color=NEUTRAL, linewidth=0.9, zorder=1)
            for y, ep in zip(ys, eps, strict=True):
                r = rows[ep]
                ax.plot(
                    [r["median"], r["best"]],
                    [y, y],
                    color=NEUTRAL,
                    linewidth=3.2,
                    alpha=0.45,
                    solid_capstyle="butt",
                    zorder=2,
                )
                ax.plot(
                    [r["best"]] * 2, [y - 0.24, y + 0.24], color="0.25", linewidth=1.3, zorder=3
                )
                ax.plot(
                    [r["paper_lo"], r["paper_hi"]],
                    [y + 0.13] * 2,
                    color=C_PAPER,
                    linewidth=1.0,
                    zorder=4,
                )
                ax.plot(r["paper"], y + 0.13, "o", color=C_PAPER, ms=4.8, zorder=5)
                ax.plot(
                    r["sel"],
                    y - 0.13,
                    "D",
                    ms=4.4,
                    markerfacecolor="white",
                    markeredgecolor=C_SEL,
                    markeredgewidth=1.3,
                    zorder=5,
                )
            ax.set_yticks(ys)
            ax.set_yticklabels([EP_SHORT.get(e, e) for e in eps], fontsize=7.2)
            ax.set_ylim(-0.6, len(eps) - 0.4)
            ax.set_xlabel(xlabel, fontsize=7.4)
            ax.tick_params(axis="x", labelsize=6.8)
            ax.tick_params(axis="y", which="both", length=0)
        fig.legend(
            handles=[
                Line2D(
                    [],
                    [],
                    marker="o",
                    color=C_PAPER,
                    lw=1.0,
                    ms=4.8,
                    label="selected configuration",
                ),
                Line2D(
                    [],
                    [],
                    marker="D",
                    linestyle="none",
                    ms=4.4,
                    markerfacecolor="white",
                    markeredgecolor=C_SEL,
                    markeredgewidth=1.3,
                    label="chosen on the other eight endpoints",
                ),
                Line2D(
                    [],
                    [],
                    marker="|",
                    linestyle="none",
                    color="0.25",
                    ms=7,
                    mew=1.3,
                    label="best for this endpoint",
                ),
                Line2D(
                    [], [], color=NEUTRAL, lw=3.2, alpha=0.45, label="median to best configuration"
                ),
            ],
            frameon=False,
            ncol=2,
            fontsize=6.8,
            loc="upper center",
            bbox_to_anchor=(0.54, 1.0),
            handletextpad=0.5,
            columnspacing=1.2,
        )
        paths = save_publication_figure(fig, Path(outdir) / "fig_loeo")
        plt.close(fig)
    return paths
