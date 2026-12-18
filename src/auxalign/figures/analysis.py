"""Descriptor choice, training health, recipe sensitivity and the learnability confound."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..stats.clustered import cluster_bootstrap_ci
from ..stats.pooled import _trunk_key, divergent
from ..viz import (
    CATEGORICAL_COLORS,
    NEUTRAL,
    categorical_axis,
    figure_size,
    panel_label,
    round_ticks,
    save_publication_figure,
    style_context,
)
from .common import (
    C_ALT,
    C_AUX,
    C_NULL,
    CLOGP_DOMINANCE,
    PRETTY,
    SHIFTED,
)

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
    "ld50_zhu": "LD$_{50}$",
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

    C_CLOGP = C_AUX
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
                # Centred above the TOP of its interval. Set to the left of the marker it ran off
                # the panel wherever the best descriptor was a weakly correlated one (on LD50 it
                # was printed across the y axis), and beside the marker it crossed a neighbour's
                # error bar.
                ax.annotate(
                    AUX_SHORT.get(best["aux"], best["aux"]),
                    (best["r_train"], best["hi"]),
                    textcoords="offset points",
                    xytext=(0, 2.5),
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    color=C_OTHER,
                    annotation_clip=False,
                )
            rho = data.get("rho_fold", {}).get(e, float("nan"))
            name = EP_SHORT.get(e, PRETTY.get(e, e).replace("\n", " "))
            # The statistic is wholly in math mode, so it is set in one weight under the bold name
            # (it used to be a regular rho beside bold digits) and its sign is a true minus.
            ax.set_title(
                f"{name}\n$\\rho = {rho:+.2f}$" if np.isfinite(rho) else name,
                fontsize=7.4,
                pad=2.5,
                linespacing=1.25,
            )
            ax.tick_params(labelsize=6.6)
            ax.margins(x=0.1, y=0.2)
            round_ticks(ax, "y", nbins=5)

        # One shared label per axis rather than three identical copies: the repetition adds no
        # information, and the rightmost column's copy overflows the figure edge at this width.
        fig.supxlabel(
            "$|r|$ between the auxiliary and the label, on the train fold",
            fontsize=7.6,
            y=0.028,
            fontweight="bold",
        )
        fig.supylabel("TTT gain (% of test MAE)", fontsize=7.6, x=0.016, fontweight="bold")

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
        # Each curve named where the two are furthest apart -- the validation panel -- instead of
        # in a legend box that sat in the middle of the training panel. On the training panel the
        # two curves end within 0.05 of each other, which is the point of that panel and leaves
        # no room for two labels.
        for aux, label in (("clogp", "cLogP"), ("null_random", "random target")):
            s = data.get(f"{aux}|val")
            if s:
                ax_va.annotate(
                    label,
                    # Above the band over the last quarter of training, not above its early peak.
                    (eps[-1], max(s["hi"][-max(1, len(eps) // 4) :])),
                    textcoords="offset points",
                    xytext=(0, 3),
                    ha="right",
                    va="bottom",
                    fontsize=7.4,
                    color=C_AUX if aux == "clogp" else C_NULL,
                )
        top = max(max(s["hi"]) for k, s in data.items() if "|" in k)
        ax_tr.set_ylim(top=top * 1.13)
        panel_label(ax_tr, "a")
        panel_label(ax_va, "b", dx=-6.0)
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
    # The best value of a setting in the paper's highlight colour and the rest neutral, so the
    # eye goes to one marker per row. Blue-on-vermillion (as this was) gave both equal weight and
    # spent the two strongest hues on "best" and "not best".
    C_PT, C_BEST = C_ALT, C_AUX

    with style_context(context):
        fig, ax = plt.subplots(
            figsize=figure_size(context, width="text", height=0.42 * len(axes_data) + 0.62)
        )
        fig.subplots_adjust(left=0.30, right=0.965, top=0.985, bottom=0.135)

        if np.isfinite(data["floor"]):
            ax.axvline(data["floor"], color=NEUTRAL, linestyle=(0, (1, 2)), linewidth=1.1, zorder=1)
        for y, a in zip(ys, axes_data, strict=True):
            gains = [v["gain"] for v in a["values"]]
            # One thin track per value, stacked inside the row in order of gain (`values` is
            # sorted ascending, so the best is the top track). Drawn on a single line the
            # intervals of up to five values overprinted one another and none could be read.
            n_v = len(a["values"])
            dys = np.linspace(-0.19, 0.19, n_v) if n_v > 1 else [0.0]
            for v, dy in zip(a["values"], dys, strict=True):
                is_best = v["gain"] == max(gains)
                yy = y + dy
                if np.isfinite(v.get("lo", np.nan)):
                    ax.plot(
                        [v["lo"], v["hi"]],
                        [yy, yy],
                        color=C_BEST if is_best else C_PT,
                        linewidth=1.3 if is_best else 0.8,
                        alpha=1.0 if is_best else 0.7,
                        solid_capstyle="butt",
                        zorder=3,
                    )
                ax.plot(
                    v["gain"],
                    yy,
                    marker="o",
                    ms=5.0 if is_best else 3.8,
                    mfc=C_BEST if is_best else "white",
                    mec=C_BEST if is_best else C_PT,
                    mew=1.0,
                    zorder=5 if is_best else 4,
                )
            # Only the extremes are labelled: a label on every value turns seven rows into a wall
            # of text, and the ordering is what the figure is for.
            # ABOVE and BELOW the row, never beside it: the confidence intervals are drawn as
            # horizontal rules through the same y, and a label placed beside a marker is struck
            # through by them (it was).
            ax.annotate(
                ADAPTED_SET_LABEL.get(a["best"], a["best"]),
                (max(gains), y + dys[-1]),
                textcoords="offset points",
                xytext=(0, 4.5),
                ha="center",
                va="bottom",
                fontsize=6.6,
                color=C_BEST,
                annotation_clip=False,
            )
            ax.annotate(
                ADAPTED_SET_LABEL.get(a["worst"], a["worst"]),
                (min(gains), y + dys[0]),
                textcoords="offset points",
                xytext=(0, -4.5),
                ha="center",
                va="top",
                fontsize=6.6,
                color=C_PT,
                annotation_clip=False,
            )
        ax.set_yticks(ys)
        ax.set_yticklabels([a["label"] for a in axes_data], fontsize=7.8)
        ax.set_xlabel("Mean reduction in test MAE from adaptation (%)", fontsize=7.8)
        ax.tick_params(axis="x", labelsize=7.2)
        ax.set_ylim(ys.min() - 0.78, ys.max() + 0.62)
        ax.margins(x=0.1)
        categorical_axis(ax, "y")
        ax.grid(axis="y", visible=False)
        # A hairline between rows, since each row is now a small stack of tracks.
        for y in ys[1:]:
            ax.axhline(y + 0.5, color="#E6E6E6", linewidth=0.4, zorder=0)
        ax.annotate(
            "random-target\nfloor",
            (data["floor"], ys[0] + 0.36),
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
    # (a) separates its two groups by SHAPE and FILL in one neutral ink, so the two hues of (b)
    # mean one thing each in this figure. Blue used to be both "TDC" in (a) and "|r| with cLogP"
    # in (b), which are unrelated.
    C_TDC = C_BIO = "#3A3A3A"
    C_R, C_LEARN = C_AUX, CATEGORICAL_COLORS[1]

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
                ms=4.2 if bio else 4.6,
                mfc=C_BIO if bio else "white",
                mec=C_BIO if bio else C_TDC,
                mew=1.1,
                zorder=3,
            )
        ax_a.set_xlabel("Learnability: % better than a train-mean predictor", fontsize=7.4)
        ax_a.set_ylabel("TTT gain (% of test MAE)", fontsize=7.4)
        ax_a.set_title("Gain vs. learnability", fontsize=8.0, pad=3.5)
        # The statistic inside the panel, as every other figure sets it, rather than in the bold
        # title where the rho was regular and its digits bold.
        ax_a.annotate(
            f"$\\rho = {groups['nine']['learn_gain']:+.2f}$",
            xy=(0.04, 0.96),
            xycoords="axes fraction",
            fontsize=7.0,
            color=NEUTRAL,
            ha="left",
            va="top",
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
                    mew=1.1,
                    ms=4.6,
                    label="TDC / public",
                ),
                Line2D(
                    [],
                    [],
                    marker="s",
                    color="none",
                    mfc=C_BIO,
                    mec=C_BIO,
                    ms=4.2,
                    label="Biogen (one compound set)",
                ),
            ],
            frameon=False,
            fontsize=7.0,
            ncol=2,
            loc="upper left",
            bbox_to_anchor=(0.085, 1.015),
            handletextpad=0.3,
            columnspacing=1.5,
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
            ax_b.plot(i - 0.13, g["r_gain"], "o", ms=5, mfc=C_R, mec=C_R, zorder=4)
            ax_b.plot(i + 0.13, g["learn_gain"], "D", ms=4.2, mfc=C_LEARN, mec=C_LEARN, zorder=4)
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
                    ms=5,
                    label="$|r|$ with cLogP",
                ),
                Line2D(
                    [],
                    [],
                    marker="D",
                    color="none",
                    mfc=C_LEARN,
                    mec=C_LEARN,
                    ms=4.2,
                    label="learnability",
                ),
            ],
            frameon=False,
            fontsize=6.8,
            loc="lower left",
        )
        categorical_axis(ax_b, "x", ticks=True)
        panel_label(ax_a, "a")
        panel_label(ax_b, "b")
        paths = save_publication_figure(fig, Path(outdir) / "fig_confound")
        plt.close(fig)
    return paths
