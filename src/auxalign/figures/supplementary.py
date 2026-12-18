"""SI figures: the full recipe grid, the split point, and leave-one-endpoint-out selection."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..stats.pooled import divergent
from ..viz import (
    CATEGORICAL_COLORS,
    DIVERGING,
    NEUTRAL,
    categorical_axis,
    figure_size,
    minus,
    panel_label,
    round_ticks,
    save_publication_figure,
    style_context,
)
from .analysis import (
    ADAPTED_SET_LABEL,
    AUX_SHORT,
    EP_SHORT,
    RECIPE_FROZEN,
)
from .common import (
    C_AUX,
    CLOGP_DOMINANCE,
    SHIFTED,
)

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
            figsize=figure_size(context, width="text", height=0.26 * len(rows) + 1.0)
        )
        # right= leaves room for the colourbar AND its tick labels; at 0.985 the labels fell off
        # the page edge.
        # bottom= leaves room for the two label tiers (learning rate, then the K group labels).
        fig.subplots_adjust(left=0.295, right=0.865, top=0.93, bottom=0.175)
        im = ax.imshow(grid, cmap=cmap.reversed(), norm=norm, aspect="auto")
        # A heat map has no scale between its cells: the house grid and tick marks were being
        # drawn THROUGH the cells and across their numbers.
        ax.grid(False)
        categorical_axis(ax, "xy")
        for i in range(len(rows)):
            for j in range(len(cols)):
                if np.isfinite(grid[i, j]):
                    ax.text(
                        j,
                        i,
                        # An exact-looking "+0.0" on a third of the cells is noise with a sign on
                        # it; a cell that rounds to zero prints as zero.
                        "0.0" if abs(grid[i, j]) < 0.05 else minus(f"{grid[i, j]:+.1f}"),
                        ha="center",
                        va="center",
                        fontsize=6.0,
                        color="#111111" if abs(grid[i, j]) < 0.62 * lim else "white",
                    )
        # Twelve two-line "$K$=k / lr" labels collide at text width -- they did, illegibly. The
        # columns are a nested factor, so they are labelled as one: the learning rate on each
        # column, and K once per group of three with a rule between groups.
        ax.set_xticks(range(len(cols)))
        # As powers of ten: "0.0001" is wider than its column, and ran into "0.001" beside it.
        ax.set_xticklabels([f"$10^{{{int(round(np.log10(lr)))}}}$" for _, lr in cols], fontsize=6.4)
        ax.tick_params(axis="x", pad=2.0)
        groups: dict = {}
        for j, (k, _) in enumerate(cols):
            groups.setdefault(k, []).append(j)
        for k, js in groups.items():
            # x in DATA coords, y in axes fraction: `get_xaxis_transform` is the only way to sit
            # a label below the tick labels without guessing a data coordinate for it. Placing it
            # at `len(rows) - 0.32` in data coords put it inside the heatmap, on top of them.
            ax.text(
                float(np.mean(js)),
                -0.062,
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
        ax.set_xlabel("TTT learning rate, grouped by step budget $K$", fontsize=7.6, labelpad=14.0)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("Mean reduction in test MAE (%)", fontsize=7.0)
        cb.ax.tick_params(labelsize=6.4)
        cb.ax.minorticks_off()
        round_ticks(cb.ax, "y", nbins=5)
        cb.outline.set_linewidth(0.5)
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
    C_JOINT, C_PROBE = C_AUX, CATEGORICAL_COLORS[1]
    ncol = min(3, len(eps))
    nrow = int(np.ceil(len(eps) / ncol))

    with style_context(context):
        fig, axes = plt.subplots(
            nrow,
            ncol,
            figsize=figure_size(context, width="text", height=1.7 * nrow + 0.85),
            sharex=True,
        )
        axes = np.atleast_1d(axes).ravel()
        fig.subplots_adjust(
            left=0.105, right=0.985, top=0.925, bottom=0.125, wspace=0.28, hspace=0.3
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
            categorical_axis(ax, "x", ticks=True)
            round_ticks(ax, "y", nbins=5)
        for ax in axes[len(eps) :]:
            ax.set_visible(False)
        # `sharex` hides tick labels on every row but the last. When the last row is partly empty,
        # the bottom-most VISIBLE panel of each column is the one that needs them, or that column
        # ends with no x axis at all (Caco-2 did).
        for col in range(ncol):
            idx = [i for i in range(col, len(eps), ncol)]
            if idx:
                axes[idx[-1]].tick_params(axis="x", labelbottom=True)
        fig.supylabel("TTT gain (% of test MAE)", fontsize=7.6, x=0.016, fontweight="bold")
        # A colon, not "---": matplotlib is not TeX, and the three hyphens were printed as three
        # hyphens.
        fig.supxlabel(
            "Split point (encoder depth, branch depth): diagonal left of the rule, "
            "shorter-network control right",
            fontsize=7.0,
            y=0.018,
            fontweight="bold",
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

    C_PAPER, C_SEL = C_AUX, CATEGORICAL_COLORS[1]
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
        for ax, letter in zip(axes, "ab", strict=True):
            panel_label(ax, letter, dx=-8.0, dy=3.0)
        paths = save_publication_figure(fig, Path(outdir) / "fig_loeo")
        plt.close(fig)
    return paths
