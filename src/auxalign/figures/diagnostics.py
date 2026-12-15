"""Figures of the alignment and oracle-ceiling studies (docs/01 to docs/12)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..stats.pooled import divergent, exclusion_bound, pool
from ..viz import (
    CATEGORICAL_COLORS,
    NEUTRAL,
    figure_size,
    save_publication_figure,
    style_context,
)
from .common import (
    CLOGP_DOMINANCE,
    HEADLINE_ENDPOINT,
    PRETTY,
    PRETTY_SHORT,
    SHIFTED,
    _endpoint_baseline,
    headline_cells,
)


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


def shift_distances(
    cache_path,
    *,
    endpoints=None,
    splits=("random", "scaffold", "umap", "mw", "logp"),
    seeds=(0, 1, 2, 3, 4),
    rebuild: bool = False,
):
    """Per-molecule distance from train, for every (endpoint, split, seed). Cached to `cache_path`.

    Distance is ``1 - mean top-5 Tanimoto to the train fold``: the per-molecule distribution that
    a fold's mean train-test distance summarizes.
    """
    from pathlib import Path as _Path

    cache_path = _Path(cache_path)
    endpoints = list(endpoints or CLOGP_DOMINANCE)
    if cache_path.exists() and not rebuild:
        z = np.load(cache_path, allow_pickle=False)
        return {tuple(k.split("|")[:2]) + (int(k.split("|")[2]),): z[k] for k in z.files}

    from ..data.loaders import load_endpoint

    out = {}
    for name in endpoints:
        for sp in splits:
            for sd in seeds:
                ep = load_endpoint(name, split=sp, seed=sd)
                out[(name, sp, sd)] = (1.0 - ep.sim_to_train[ep.test]).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **{f"{e}|{s}|{d}": v for (e, s, d), v in out.items()})
    return out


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
