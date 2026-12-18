"""The headline figures: the gain per endpoint, alignment, shift response, and the per-split breakdown."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..stats.clustered import cluster_bootstrap_ci
from ..stats.pooled import _trunk_key, divergent, pool
from ..viz import (
    CATEGORICAL_COLORS,
    NEUTRAL,
    figure_size,
    panel_label,
    round_ticks,
    save_publication_figure,
    style_context,
    tint,
)
from .chemical_space import (
    SPLIT_COLOR,
    SPLIT_LABEL,
)
from .common import (
    CLOGP_DOMINANCE,
    PRETTY_SHORT,
)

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
        axa.set_yticklabels([PRETTY_SHORT.get(e, e) for e in order], fontsize=6.0)
        axa.set_ylim(-0.75, len(order) - 0.25)
        axa.set_xlabel("Test MAE reduction vs. no joint training (%)", fontsize=6.3)
        axa.tick_params(axis="x", labelsize=6.0)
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
                    fontsize=6.0,
                    color=color,
                    ha="left" if key != "joint" else "right",
                    va="top" if key != "joint" else "bottom",
                )
            ax.set_ylabel(ylab, fontsize=6.3)
            # Headroom top and bottom: without it the lowest joint-training points sit on the
            # spine and the topmost markers touch the frame.
            ax.margins(x=0.06, y=0.20)
            ax.tick_params(labelsize=6.0)
            ax.grid(linewidth=0.4, color="#EFEFEF", zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
        axb.axhline(0.0, color="#9A9A9A", linewidth=0.8, zorder=1)
        axc.axhline(0.5, color="#9A9A9A", linewidth=0.8, zorder=1)
        axc.set_xlabel(r"$|r_{\mathrm{cLogP}}|$, auxiliary task vs. label", fontsize=6.3)
        axb.set_xticklabels([])
        # 0, 5, 10 rather than the 2.5-step ladder the default locator picks for this range.
        round_ticks(axb, "y", nbins=4)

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
            fontsize=6.0,
            handletextpad=0.3,
            columnspacing=1.5,
        )
        for ax, letter in zip([axa, axb, axc], ["a", "b", "c"], strict=True):
            panel_label(ax, letter)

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
            fontsize=6.0,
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
        # Opaque tints, not translucent fills: through a translucent bar the minor ticks and the
        # gridlines showed, and in (c) the chance line read as a hole punched in the tallest bar.
        axb.hist(
            rho, bins=np.linspace(0.0, 1.0, 22), color=tint(STAGE_COLOR["ttt"], 0.45), zorder=3
        )
        axb.axvline(0.0, color="#9A9A9A", linewidth=0.8, zorder=2)
        axb.axvline(
            float(np.median(rho)),
            color="#2B2B2B",
            linewidth=0.9,
            linestyle=(0, (2.5, 1.5)),
            zorder=4,
        )
        axb.set_xlim(-0.05, 1.0)
        axb.set_xlabel("Rank correlation within a test set", fontsize=6.0)
        axb.set_ylabel("Test sets", fontsize=6.3)
        axb.annotate(
            f"median ${np.median(rho):.2f}$\n{int((rho > 0).sum())} of {len(rho)} positive",
            # Right of the zero line, which sits at 5% of the panel width and used to run
            # through the first letter of each line.
            xy=(0.09, 0.96),
            xycoords="axes fraction",
            fontsize=6.0,
            color=STAGE_COLOR["ttt"],
            ha="left",
            va="top",
        )
        axb.set_title("Within a test set", fontsize=6.4, pad=3)

        # ---- (c) the label-free version ----------------------------------------------------- #
        auc = np.array([r["gate_auc"] for r in rows], dtype=float)
        auc = auc[np.isfinite(auc)]
        axc.hist(
            auc, bins=np.linspace(0.35, 0.70, 22), color=tint(STAGE_COLOR["floor"], 0.55), zorder=3
        )
        # Chance is solid and the median dashed, both darker than the bars they cross.
        axc.axvline(0.5, color="#2B2B2B", linewidth=0.9, zorder=4)
        axc.axvline(
            float(np.median(auc)),
            color="#2B2B2B",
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
            fontsize=6.0,
            color=NEUTRAL,
            ha="right",
            va="top",
        )
        axc.set_title("Without the label", fontsize=6.4, pad=3)

        for ax in (axa, axb, axc):
            ax.tick_params(labelsize=6.0)
            ax.grid(linewidth=0.4, color="#EFEFEF", zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

        # Above the title line: (a)'s y label is as tall as the panel and reaches the corner.
        for ax, letter in zip([axa, axb, axc], ["a", "b", "c"], strict=True):
            panel_label(ax, letter, dx=-26.0, dy=11.0)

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
            width_ratios=[1.1, 1.0, 1.0],
            wspace=0.16,
            left=0.085,
            right=0.975,
            top=0.83,
            bottom=0.225,
        )
        axa = fig.add_subplot(gs[0, 0])
        # (a) and (b) are one quantity, so they are drawn on ONE scale and the label is printed
        # once. They used to carry the same y label twice over two different ranges, which made
        # the reader compare tick labels to learn that the panels agree.
        axb = fig.add_subplot(gs[0, 1], sharey=axa)
        axc = fig.add_subplot(gs[0, 2])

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
        # Beside the pooled line it describes, in that line's colour. It used to sit at the foot
        # of the panel, where the per-endpoint traces ran through it.
        axa.annotate(
            f"pooled: nearest {gain[0]:.1f}% $\\to$ farthest {gain[-1]:.1f}%",
            xy=(0.5, 0.965),
            xycoords="axes fraction",
            fontsize=6.0,
            color=STAGE_COLOR["ttt"],
            ha="center",
            va="top",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            zorder=6,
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
        axb.tick_params(labelleft=False)
        axb.set_title("Between folds", fontsize=6.4, pad=3)
        # Headroom above the highest point of either panel, where the two annotations sit clear
        # of the data; inside the cloud each was struck through by a marker.
        lo_y = min(imp.min(), min(min(w["per_endpoint"].values()) for w in within))
        hi_y = max(imp.max(), max(max(w["per_endpoint"].values()) for w in within))
        axa.set_ylim(lo_y - 0.06 * (hi_y - lo_y), hi_y + 0.20 * (hi_y - lo_y))
        axb.annotate(
            rf"$\rho = {rho_d.statistic:+.2f}$, n.s.",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            fontsize=6.0,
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
                fontsize=6.0,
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
            ax.tick_params(labelsize=6.0)
            ax.grid(linewidth=0.4, color="#EFEFEF", zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)

        panel_label(axa, "a", dx=-26.0, dy=11.0)
        panel_label(axb, "b", dx=-6.0, dy=11.0)
        panel_label(axc, "c", dx=-6.0, dy=11.0)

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
            ["All nine (pooled)"] + [PRETTY_SHORT.get(e, e) for e in order], fontsize=6.0
        )
        # The summary row is set bold: CMU Serif Bold is installed (weight 700) and embeds in the
        # PDF. The findfont warning this path prints is about weight *normal* -- CMU Serif Roman
        # registers at 500, so a request for 400 rounds to it -- and every figure here emits it.
        for lab in ax.get_yticklabels()[:1]:
            lab.set_fontweight("bold")
        ax.set_ylim(-0.55, len(order) + 0.6)
        ax.set_xlabel("MAE improvement from test-time training (%)", fontsize=6.3)
        ax.tick_params(axis="x", labelsize=6.0)
        ax.tick_params(axis="y", which="both", length=0)
        ax.grid(False)
        ax.grid(axis="x", linewidth=0.4, color="#E4E4E4", zorder=0)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        # The open markers are a different encoding from the band (a per-split point estimate, not
        # a pooled span), so they get their own word rather than borrowing the band's.
        # Beside the markers it names, inside the band. Left of the band it sat directly after the
        # row label and read as part of it: "All nine (pooled) floor".
        ax.annotate(
            "floor",
            xy=(min(p["floor"] for p in pooled), 0.0),
            textcoords="offset points",
            xytext=(-6, 0),
            fontsize=6.0,
            color=NEUTRAL,
            ha="right",
            va="center",
        )
        ax.annotate(
            "random-target floor",
            xy=((f_lo + f_hi) / 2, len(order) + 0.45),
            fontsize=6.0,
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
            fontsize=6.0,
            handletextpad=0.3,
            columnspacing=1.6,
        )

        paths = save_publication_figure(fig, Path(outdir) / "fig_split_breakdown")
        plt.close(fig)
    return {"paths": paths, "n_cells": len(cells), "n_pooled": len(pooled)}
