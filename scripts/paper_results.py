#!/usr/bin/env python3
"""Every number the cheminformatics paper reports, from the cross-endpoint run.

Reads `results/paper_main.jsonl` (+ `_curves`) and `results/paper_clogp_feature.jsonl` and prints
the paper's results in order. Written as a committed script rather than an ad-hoc heredoc on
purpose: the split-point analysis in `results/sun_split_mlp_report.txt` was produced inline, which
is why that file contains a traceback and cannot be re-run.

The protocol is `docs/13_paper_protocol.md`, frozen before the run. Everything outside the frozen
point is SENSITIVITY, never selection.

    uv run python scripts/paper_results.py [--main results/paper_main.jsonl]
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from auxalign.figures import CLOGP_DOMINANCE, SHIFTED  # noqa: E402
from auxalign.stats.clustered import cluster_bootstrap_ci  # noqa: E402
from auxalign.stats.paper_quality import learnability as _learnability  # noqa: E402
from auxalign.stats.pooled import _trunk_key, divergent  # noqa: E402

# docs/13, table 2. Nothing here is re-chosen per endpoint.
FROZEN = {
    "depth": 2,
    "branch_depth": 2,
    "regime": "joint",
    "aux_weight": 1.0,
    "arm": "instance",
    "steps": 30,
    "lr": 1e-3,
    "ttt_adapt": "trunk",
}
# "The model you would train today": single-task, production shape, unadapted.
ANCHOR = {"regime": "probe", "depth": 2, "branch_depth": 0}
AUX, FLOOR = "clogp", "null_random"
DEV_ENDPOINT = "aqsoldb"  # the recipe was frozen on it; reported separately for that reason
ORDER = sorted(CLOGP_DOMINANCE, key=lambda e: -CLOGP_DOMINANCE[e])

# The headline averages the SHIFTED folds only. `figures.SHIFTED` and `figures.headline_cells` have
# done this since 2026-08-10; this script applied no split filter, which is how docs/13 §7.2 and
# docs/14 §9.2 came to average the in-distribution control into the effect. docs/13 §8 records the
# correction and both versions are printed side by side, never one instead of the other.
HEADLINE_SPLITS = tuple(x for x in SHIFTED if x in ("scaffold", "umap"))
# Learnability is a property of the endpoint, so it reads every split (see `learnability`).
ALL_SPLITS = ("random", "scaffold", "umap")


def load(path):
    return [json.loads(line) for line in open(path) if line.strip()]


def ci(values, rows, n_boot=4000):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()) if len(v) else np.nan, np.nan, np.nan
    lo, hi = cluster_bootstrap_ci(v, [_trunk_key(r) for r in rows], n_boot=n_boot)
    return float(v.mean()), lo, hi


def gself(r):
    return -100.0 * r["delta_mae"] / r["base_mae"]


def sel(rows, splits=None, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return [r for r in out if r["split"] in splits] if splits else out


def stars(lo, hi):
    return "" if not np.isfinite(lo) or (lo <= 0 <= hi) else " *"


# ----------------------------------------------------------------- 0. the grid --
def section_grid(rows):
    live = [r for r in rows if not r.get("skip_reason")]
    div = [r for r in live if divergent(r)]
    print(f"{len(rows)} rows, {len(live)} live, {len(div)} divergent excluded")
    per = collections.Counter((r["endpoint"], r["split"], r["seed"]) for r in live)
    sizes = sorted(set(per.values()))
    print(f"  cells per (endpoint, split, seed): {sizes}  over {len(per)} folds")
    if len(sizes) != 1:
        print("  WARNING: the grid is not balanced -- every pooled mean below is suspect")
    if div:
        by = collections.Counter((r["aux"], r["steps"], r["lr"]) for r in div)
        print(f"  divergence by (aux, K, lr): {dict(by.most_common(6))}")
    return [r for r in live if not divergent(r)]


# --------------------------------------------------- 1. were the models trained? --
def section_health(curves_path):
    """The gate: both tasks learned, on TRAIN and VALIDATION, cLogP against the random target."""
    print("\n=== 1. Training health: is the aux task learned, or memorised? ===")
    if not Path(curves_path).exists():
        print(f"  no curves file at {curves_path} -- run scripts/training_health.py separately")
        return
    curves = load(curves_path)
    TK = ("endpoint", "split", "seed", "depth", "branch_depth", "aux", "regime", "aux_weight")
    by = collections.defaultdict(list)
    for r in curves:
        if r["regime"] == "joint":
            by[tuple(r[k] for k in TK)].append(r)
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, rs in by.items():
        rs.sort(key=lambda r: r["epoch"])
        best = next((r for r in rs if r["is_best"]), rs[-1])
        kept = [r for r in rs if r["epoch"] <= best["epoch"]]
        d = dict(zip(TK, key, strict=True))
        a = acc[(d["endpoint"], d["aux"])]
        a["main_train"].append(kept[-1]["train_loss_main"] < kept[0]["train_loss_main"])
        a["main_val"].append(kept[-1]["val_loss_main"] < kept[0]["val_loss_main"])
        a["aux_train"].append(kept[-1]["train_loss_aux"] < kept[0]["train_loss_aux"])
        floor = best.get("aux_floor_val")
        a["aux_beats_floor"].append(
            bool(floor and best["val_loss_aux"] is not None and best["val_loss_aux"] < floor)
        )
        if floor:
            a["val_over_floor"].append(best["val_loss_aux"] / floor)
    print(
        f"  {'endpoint':22s} {'aux':13s} {'n':>4s} {'main tr':>8s} {'main val':>9s} "
        f"{'aux tr':>7s} {'aux<floor':>10s} {'val/floor':>10s}"
    )
    for ep in ORDER:
        for aux in (AUX, FLOOR):
            a = acc.get((ep, aux))
            if not a:
                continue
            print(
                f"  {ep:22s} {aux:13s} {len(a['main_train']):>4d} "
                f"{100 * np.mean(a['main_train']):>7.0f}% {100 * np.mean(a['main_val']):>8.0f}% "
                f"{100 * np.mean(a['aux_train']):>6.0f}% "
                f"{100 * np.mean(a['aux_beats_floor']):>9.0f}% "
                f"{np.median(a['val_over_floor']):>10.2f}"
            )
    print("  cLogP should beat its floor ~always and the random target ~never, while BOTH")
    print("  descend on train -- that contrast is why a training curve alone proves nothing.")


# ------------------------------------------------------------------ 2. headline --
def section_headline(rows, feature_rows):
    print("\n=== 2. Headline: TTT at the frozen recipe (docs/13, docs/13 §8 convention) ===")
    print(f"  headline splits: {', '.join(HEADLINE_SPLITS)}  (`random` is the control, not a third")
    print("  of the effect -- figures.SHIFTED; the all-splits column is the docs/13 §7.2 version)")
    print(
        f"  {'endpoint':22s} {'|r|':>5s} {'no TTT':>8s} {'+TTT':>8s} {'gain':>8s} "
        f"{'[95% CI]':>16s} {'helped':>7s} {'harm/ben':>9s} {'floor':>8s} {'all splits':>11s}"
    )
    out = {}
    for ep in ORDER:
        cells = sel(rows, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
        if not cells:
            print(f"  {ep:22s} -- no cells at the frozen recipe")
            continue
        m, lo, hi = ci([gself(r) for r in cells], cells)
        fl = sel(rows, splits=HEADLINE_SPLITS, endpoint=ep, aux=FLOOR, **FROZEN)
        flm = np.mean([gself(r) for r in fl]) if fl else np.nan
        allc = sel(rows, endpoint=ep, aux=AUX, **FROZEN)
        allm, alo, ahi = ci([gself(r) for r in allc], allc)
        out[ep] = (m, lo, hi, flm)
        # The tail asymmetry, in-script. docs/13 and docs/14 §9.2 computed it off-script, which is
        # the failure docs/14 itself criticises -- a coin-flip direction with a heavier harm tail is
        # WORSE than a clean null and looks identical in the mean (CLAUDE.md).
        ben = np.mean([r["benefit_tail"] for r in cells])
        harm = np.mean([r["harm_tail"] for r in cells])
        print(
            f"  {ep:22s} {CLOGP_DOMINANCE[ep]:>5.2f} "
            f"{np.mean([r['base_mae'] for r in cells]):>8.4f} "
            f"{np.mean([r['ttt_mae'] for r in cells]):>8.4f} {m:>+7.2f}% "
            f"[{lo:>+6.2f},{hi:>+6.2f}] {np.mean([r['frac_helped'] for r in cells]):>7.2f} "
            f"{harm / ben if ben else float('nan'):>9.2f} "
            f"{flm:>+7.2f}%{stars(lo, hi)} {allm:>+10.2f}%"
        )
    print("  * = trunk-clustered CI excludes zero. `floor` is null_random at the SAME setting.")
    print("  harm/ben < 1 means the benefit tail is heavier than the harm tail; ~1 at ~50% helped")
    print("  is what a null looks like however large the mean.")
    return out


# --------------------------------------------- 2b. the statistical requirements --
def section_rigor(rows):
    """Pooled effect, exclusion bound, clustered test and BH across the family.

    CLAUDE.md requires all four and none of them had been applied to the two paper runs: no BH
    anywhere, no pooled exclusion bounds, and the per-row scaffold-clustered `p_cluster` computed
    and then discarded. The specific demands:

      "every null must quote the bound it excludes" -- "no benefit" is unfalsifiable, "benefit
      excluded above 0.7% of baseline" is not;
      "`bh_qvalues` exists and must be applied" -- six ladder tasks once dropped from 3-9
      "significant" cells to ZERO under BH, so an uncorrected count measures the family size;
      "report a pooled effect size and an exclusion bound, not a count of significant cells".

    The family for the BH correction is the nine endpoints, which is a modelling choice and is
    stated rather than left implicit: one test per endpoint, the question being asked nine times.
    """
    from auxalign.stats.clustered import bh_qvalues, cluster_sign_flip_test
    from auxalign.stats.pooled import exclusion_bound, significance_counts

    print("\n=== 2b. Pooled effects, exclusion bounds, and BH over the nine endpoints ===")
    allrows = list(rows)
    per_ep, pvals = [], []
    for ep in ORDER:
        cells = sel(allrows, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
        if not cells:
            continue
        # `pool`/`exclusion_bound` read a named field, so inject the gain each cell represents.
        tagged = [{**r, "gain_pct": gself(r)} for r in cells]
        eb = exclusion_bound(tagged, value_key="gain_pct", n_boot=4000)
        pv = cluster_sign_flip_test(
            [gself(r) for r in cells], [_trunk_key(r) for r in cells], n_perm=10000
        )
        per_ep.append((ep, eb, pv))
        pvals.append(pv)
    qvals = bh_qvalues(pvals)

    print(
        f"  {'endpoint':22s} {'|r|':>5s} {'pooled gain':>12s} {'[95% CI]':>18s} "
        f"{'p':>8s} {'q (BH)':>8s} {'trunks':>7s}  verdict"
    )
    for (ep, eb, pv), qv in zip(per_ep, qvals, strict=True):
        if eb["excludes_zero"]:
            verdict = f"benefit, q={qv:.3f}" if qv < 0.05 else f"CI excludes 0 but q={qv:.3f}"
        else:
            verdict = f"null: benefit excluded above {eb['exclusion_bound']:.2f}% of baseline"
        print(
            f"  {ep:22s} {CLOGP_DOMINANCE[ep]:>5.2f} {eb['mean']:>+11.2f}% "
            f"[{eb['ci_lo']:>+6.2f},{eb['ci_hi']:>+6.2f}] {pv:>8.4f} {qv:>8.4f} "
            f"{eb['n_trunks']:>7d}  {verdict}"
        )
    print("  A null quotes the bound it excludes, not the absence of a number: the bound is")
    print("  max(|ci_lo|, |ci_hi|), so effects larger than it are inconsistent with these data.")

    # And the per-cell family, which is where an uncorrected count is most misleading.
    cells = [
        {**r, "gain_pct": gself(r)}
        for ep in ORDER
        for r in sel(allrows, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
    ]
    sc = significance_counts(cells)
    print(
        f"\n  per-cell family ({sc['n_cells']} cells): CI excludes zero in {sc['ci_excludes_zero']}, "
        f"p_cluster<.05 in {sc['p_cluster_sig']}, BH q<.05 in {sc['bh_q_sig']}"
    )
    print("  The gap between the second and third is the multiplicity inflation, which is why")
    print("  CLAUDE.md asks for a pooled effect rather than a count of significant cells.")
    return {ep: (eb, pv, qv) for (ep, eb, pv), qv in zip(per_ep, qvals, strict=True)}


# ------------------------------------------------------------- 3. dose-response --
def section_dose(headline):
    print("\n=== 3. Does the gain track |corr(cLogP, y)|? ===")
    eps = [e for e in ORDER if e in headline]
    if len(eps) < 3:
        print("  too few endpoints to say anything")
        return
    x = np.array([CLOGP_DOMINANCE[e] for e in eps])
    y = np.array([headline[e][0] for e in eps])
    from scipy.stats import pearsonr, spearmanr

    print(
        f"  all {len(eps)}: Spearman {spearmanr(x, y)[0]:+.3f}   Pearson {pearsonr(x, y)[0]:+.3f}"
    )
    keep = [i for i, e in enumerate(eps) if e != DEV_ENDPOINT]
    if len(keep) >= 3:
        print(
            f"  without {DEV_ENDPOINT} (the development endpoint): "
            f"Spearman {spearmanr(x[keep], y[keep])[0]:+.3f}   "
            f"Pearson {pearsonr(x[keep], y[keep])[0]:+.3f}"
        )
    print(f"  n is {len(eps)} endpoints: a rank correlation here is descriptive, not a test.")


# ----------------------------------------------------------------- 4. baselines --
def _fold(r):
    """The trained model a row belongs to: one split, one seed."""
    return (r["split"], r["seed"])


def section_baselines(rows, feature_rows):
    print("\n=== 4. Baselines: is TTT doing something a simpler model does not? ===")
    print(
        f"  {'endpoint':22s} {'standard':>9s} {'+cLogP feat':>12s} {'joint noTTT':>12s} "
        f"{'joint+TTT':>10s} | {'feat vs std':>12s} {'TTT vs std':>12s} {'(pooled)':>12s}"
    )
    for ep in ORDER:
        # Per fold, so the two arms are compared on the SAME trained split+seed. Keying by fold
        # also collapses the anchor's duplicate rows (one per lambda, all the same trunk).
        anc = {
            _fold(r): r["base_mae"]
            for r in sel(rows, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **ANCHOR)
        }
        ft = {
            _fold(r): r["base_mae"]
            for r in feature_rows
            if r["endpoint"] == ep and not r.get("skip_reason") and r["split"] in HEADLINE_SPLITS
        }
        cells = sel(rows, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
        if not cells:
            continue
        jn = {_fold(r): r["base_mae"] for r in cells}
        jt = {_fold(r): r["ttt_mae"] for r in cells}
        keys = sorted(set(anc) & set(ft) & set(jt))
        # Paired only if both runs scored the same molecules. The feature baseline is its own file,
        # so nothing else stops a capped baseline being paired with an uncapped recipe.
        caps = {r.get("instance_cap", "<missing>") for r in feature_rows if r["endpoint"] == ep}
        caps |= {r.get("instance_cap", "<missing>") for r in cells}
        if len(caps) > 1:
            raise SystemExit(f"{ep}: baseline and recipe were scored under instance_cap {caps}")
        std = np.mean([anc[k] for k in keys])
        # Paired: the mean of per-fold improvements. `pooled` is the ratio of the pooled means,
        # which weights folds by their MAE and is what an earlier version of this table printed;
        # both are shown so the ~0.7-point difference reads as an estimator choice, not drift.
        feat_paired = 100 * np.mean([(anc[k] - ft[k]) / anc[k] for k in keys])
        ttt_paired = 100 * np.mean([(anc[k] - jt[k]) / anc[k] for k in keys])
        ttt_pooled = 100 * (std - np.mean([jt[k] for k in keys])) / std
        print(
            f"  {ep:22s} {std:>9.4f} {np.mean([ft[k] for k in keys]):>12.4f} "
            f"{np.mean([jn[k] for k in keys]):>12.4f} {np.mean([jt[k] for k in keys]):>10.4f} | "
            f"{feat_paired:>+11.2f}% {ttt_paired:>+11.2f}% {ttt_pooled:>+11.2f}%"
        )
    print("  MAE, lower is better. `+cLogP feat` is the same model with cLogP as an input column;")
    print("  cLogP cannot also be the aux task there (it would predict its own input).")
    print("  The two `vs standard` columns are means of per-fold improvements, paired by")
    print("  (split, seed); `pooled` is the same comparison on the pooled means, for reference.")


# ------------------------------------------------------- 4b. capped vs full fold --
def section_cap_agreement(full_rows, capped_rows):
    """Does scoring 256 molecules instead of the whole test fold change the headline?

    The SI check for docs/13 §9 / docs/14 §11. Same trained models (the preflight proves training
    is bitwise identical), so the per-cell difference is purely which test molecules were scored.
    Folds of <= 256 molecules were never subsampled and must agree exactly.
    """
    print("\n=== 4b. Capped (256) vs full test fold, at the frozen recipe, shifted splits ===")
    key = ("endpoint", "split", "seed", "aux")
    capped = {
        tuple(r[k] for k in key): r for r in sel(capped_rows, splits=HEADLINE_SPLITS, **FROZEN)
    }
    print(
        f"  {'endpoint':22s} {'aux':12s} {'n folds':>7s} {'capped':>8s} {'full':>8s} "
        f"{'full-capped':>12s} {'95% CI':>18s} {'exact on uncapped folds':>24s}"
    )
    for ep in ORDER:
        for aux in (AUX, FLOOR):
            pairs = [
                (r, capped[tuple(r[k] for k in key)])
                for r in sel(full_rows, splits=HEADLINE_SPLITS, endpoint=ep, aux=aux, **FROZEN)
                if tuple(r[k] for k in key) in capped
            ]
            if not pairs:
                continue
            diff = [gself(f) - gself(c) for f, c in pairs]
            m, lo, hi = ci(diff, [f for f, _ in pairs])
            small = [(f, c) for f, c in pairs if c["n"] == f["n_test_fold"]]
            exact = all(f["delta_mae"] == c["delta_mae"] for f, c in small)
            print(
                f"  {ep:22s} {aux:12s} {len(pairs):>7d} "
                f"{np.mean([gself(c) for _, c in pairs]):>+7.2f}% "
                f"{np.mean([gself(f) for f, _ in pairs]):>+7.2f}% {m:>+11.2f}% "
                f"[{lo:>+6.2f}, {hi:>+6.2f}] "
                f"{(('yes' if exact else 'NO') + f' ({len(small)})') if small else '-':>24s}"
            )
    print("  Gain in % of unadapted MAE. A difference whose CI spans 0 means the cap did not move")
    print("  the result; the last column must read `yes` wherever a fold was never subsampled.")


# --------------------------------------------------------------- 5. sensitivity --
def section_sensitivity(rows):
    print("\n=== 5. Sensitivity around the frozen point (NOT selection) ===")
    for axis, fixed in (
        (
            "architecture",
            {k: v for k, v in FROZEN.items() if k not in ("depth", "branch_depth")},
        ),
        ("aux_weight", {k: v for k, v in FROZEN.items() if k != "aux_weight"}),
        ("K x lr", {k: v for k, v in FROZEN.items() if k not in ("steps", "lr")}),
    ):
        print(f"\n  -- {axis} --")
        print(f"  {'endpoint':22s} " + "value: gain%  ...")
        for ep in ORDER:
            cells = sel(rows, endpoint=ep, aux=AUX, **fixed)
            if not cells:
                continue
            if axis == "architecture":
                key = lambda r: f"{r['depth']},{r['branch_depth']}"  # noqa: E731
            elif axis == "aux_weight":
                key = lambda r: f"l={r['aux_weight']:g}"  # noqa: E731
            else:
                key = lambda r: f"K{r['steps']}/{r['lr']:g}"  # noqa: E731
            by = collections.defaultdict(list)
            for r in cells:
                by[key(r)].append(gself(r))
            items = sorted(by.items(), key=lambda kv: -np.mean(kv[1]))
            best, worst = items[0], items[-1]
            txt = "  ".join(f"{k} {np.mean(v):+.1f}" for k, v in items[:8])
            print(f"  {ep:22s} {txt}   spread {np.mean(best[1]) - np.mean(worst[1]):.1f} pts")


def section_blind_rule(rows):
    """Would a validation-only rule have found the best architecture, and what does missing cost?"""
    print("\n=== 6. Could a validation-only rule have picked the architecture? ===")
    print("  'truth' = best test gain on the shifted splits; the rule reads val_mae on `random`.")
    fixed = {k: v for k, v in FROZEN.items() if k not in ("depth", "branch_depth")}
    hit, costs = 0, []
    for ep in ORDER:
        cells = sel(rows, endpoint=ep, aux=AUX, **fixed)
        shifted = [r for r in cells if r["split"] != "random"]
        ident = [r for r in cells if r["split"] == "random"]
        if not shifted or not ident:
            continue
        arch = lambda r: (r["depth"], r["branch_depth"])  # noqa: E731
        truth_g = collections.defaultdict(list)
        for r in shifted:
            truth_g[arch(r)].append(gself(r))
        truth = max(truth_g, key=lambda a: np.mean(truth_g[a]))
        val_g = collections.defaultdict(list)
        for r in ident:
            if r.get("val_mae") is not None:
                val_g[arch(r)].append(r["val_mae"])
        if not val_g:
            continue
        pick = min(val_g, key=lambda a: np.mean(val_g[a]))
        cost = np.mean(truth_g[truth]) - np.mean(truth_g.get(pick, [np.nan]))
        frozen_arch = (FROZEN["depth"], FROZEN["branch_depth"])
        fcost = np.mean(truth_g[truth]) - np.mean(truth_g.get(frozen_arch, [np.nan]))
        hit += pick == truth
        costs.append(cost)
        print(
            f"  {ep:22s} truth={truth[0]},{truth[1]}  val-rule picks={pick[0]},{pick[1]}"
            f"{'  HIT' if pick == truth else '     '}  cost {cost:.2f} pts   "
            f"frozen (2,2) costs {fcost:.2f} pts"
        )
    if costs:
        print(
            f"  rule correct on {hit}/{len(costs)}; mean cost {np.mean(costs):.2f} points of gain"
        )


# ---------------------------------------------------------------- 7. robustness --
def section_robustness(rows):
    print("\n=== 7. Robustness across splits and seeds (frozen recipe) ===")
    for ep in ORDER:
        cells = sel(rows, endpoint=ep, aux=AUX, **FROZEN)
        if not cells:
            continue
        by_split = collections.defaultdict(list)
        for r in cells:
            by_split[r["split"]].append(gself(r))
        by_seed = collections.defaultdict(list)
        for r in cells:
            by_seed[r["seed"]].append(gself(r))
        fl = collections.defaultdict(list)
        for r in sel(rows, endpoint=ep, aux=FLOOR, **FROZEN):
            fl[r["split"]].append(gself(r))
        sp = "  ".join(
            f"{s} {np.mean(v):+.1f}(floor {np.mean(fl.get(s, [np.nan])):+.1f})"
            for s, v in sorted(by_split.items())
        )
        print(f"  {ep:22s} {sp}")
        print(
            f"  {'':22s} per seed: "
            + " ".join(f"{s}:{np.mean(v):+.1f}" for s, v in sorted(by_seed.items()))
        )


ADME = ("hlm_fang", "rlm_fang", "solubility_fang", "mdr1_er_fang")
# docs/14 section 5, pinned before the run: gain = 23.835*|r| - 3.477, fitted to the five endpoints
# of docs/13. Scored, not re-fitted.
ADME_PREDICTED = {
    "hlm_fang": 7.87,
    "rlm_fang": 6.63,
    "solubility_fang": 4.77,
    "mdr1_er_fang": -2.62,
}


def learnability(rows, endpoint: str) -> float:
    """How well the endpoint is fit at all: percent better than a train-mean predictor.

    The confound `docs/14` exists to break. Measured on the unadapted anchor model so it is a
    property of the endpoint rather than of the adaptation. The train-mean MAE is read on the same
    rows as `base_mae` (`auxalign.stats.paper_quality`); until 2026-10-15 it was the full fold
    against a 256-molecule `base_mae`.

    Over ALL THREE splits, as `docs/13` §7.1, `docs/14` §10 and the paper's `\\learn*` macros
    (`build_data.py`) define it. This read the shifted splits only until 2026-10-16, so section 8
    printed a different learnability (aqsoldb 25.4% against the paper's 34.9%) and a different
    confound statistic than the paper quotes.
    """
    return _learnability(rows, endpoint, splits=ALL_SPLITS, anchor=ANCHOR, aux=AUX)


def _partial_spearman(x, y, z) -> float:
    """Spearman of x and y with z partialled out, on ranks (Spearman = Pearson on ranks)."""
    from scipy.stats import rankdata

    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((rx, ry), (rx, rz), (ry, rz)))
    denom = np.sqrt((1 - rxz**2) * (1 - ryz**2))
    return float((rxy - rxz * ryz) / denom) if denom > 0 else float("nan")


def section_adme(adme_rows, main_rows):
    """The pre-registered test of docs/14: does the gain still track |r| once the endpoints stop
    being collinear with learnability?"""
    from scipy.stats import spearmanr

    print("\n=== 8. Biogen ADME: the axis against learnability (docs/14) ===")
    ok = [r for r in adme_rows if not r.get("skip_reason") and not divergent(r)]
    if not ok:
        print("  no ADME rows")
        return
    print(
        f"  {'endpoint':18s} {'|r|':>6s} {'learn':>7s} {'MAE':>8s} {'+TTT':>8s} {'gain':>8s} "
        f"{'95% CI':>18s} {'floor':>8s} {'predicted':>10s} {'error':>7s}"
    )
    table = []
    for ep in [e for e in ORDER if e in ADME]:
        cells = sel(ok, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
        floor = sel(ok, splits=HEADLINE_SPLITS, endpoint=ep, aux=FLOOR, **FROZEN)
        if not cells:
            continue
        g, lo, hi = ci([gself(r) for r in cells], cells)
        f = float(np.mean([gself(r) for r in floor])) if floor else float("nan")
        lrn = learnability(ok, ep)
        pred = ADME_PREDICTED[ep]
        table.append((ep, CLOGP_DOMINANCE[ep], lrn, g))
        print(
            f"  {ep:18s} {CLOGP_DOMINANCE[ep]:6.3f} {lrn:6.1f}% "
            f"{np.mean([r['base_mae'] for r in cells]):8.4f} "
            f"{np.mean([r['ttt_mae'] for r in cells]):8.4f} {g:>+7.2f}% "
            f"[{lo:>+6.2f},{hi:>+6.2f}] {f:>+7.2f}% {pred:>+9.2f}% {g - pred:>+6.2f}"
        )

    # The three statistics docs/14 section 8 commits to reporting, whichever framing is chosen.
    main_ok = [r for r in main_rows if not r.get("skip_reason") and not divergent(r)]
    rows_all = []
    for ep in ORDER:
        src = ok if ep in ADME else main_ok
        cells = sel(src, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
        if cells:
            rows_all.append(
                (
                    ep,
                    CLOGP_DOMINANCE[ep],
                    learnability(src, ep),
                    float(np.mean([gself(r) for r in cells])),
                )
            )
    print()
    if len(table) >= 3:
        r4 = spearmanr([t[1] for t in table], [t[3] for t in table])[0]
        print(f"  Spearman(|r|, gain), these {len(table)} endpoints only : {r4:+.2f}")
    if len(rows_all) >= 3:
        x = [t[1] for t in rows_all]
        z = [t[2] for t in rows_all]
        y = [t[3] for t in rows_all]
        print(
            f"  Spearman(|r|, gain), all {len(rows_all)} endpoints        : {spearmanr(x, y)[0]:+.2f}"
        )
        print(
            f"  Spearman(learnability, gain), all {len(rows_all)}         : {spearmanr(z, y)[0]:+.2f}"
        )
        print(
            f"  Spearman(|r|, learnability), all {len(rows_all)}          : {spearmanr(x, z)[0]:+.2f}"
        )
        print(
            f"  PARTIAL Spearman(|r|, gain | learnability)     : {_partial_spearman(x, y, z):+.2f}"
        )
    print("  The partial is the statistic this run exists to make computable: across the five")
    print("  endpoints of docs/13 alone, |r| and learnability are collinear at +0.90.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    # The `_full` files, scored on the WHOLE test fold. The capped files (`paper_main.jsonl`,
    # `paper_adme.jsonl`, instance_cap 256) are the SI agreement check and are passed via
    # `--capped`; they were the defaults here until 2026-11-08, which paired a capped recipe
    # against the uncapped feature baseline below -- `section_baselines` raises on that mix, so it
    # was loud rather than wrong, but the default should be the number the paper reports.
    ap.add_argument("--main", default="results/paper_main_full.jsonl")
    # nargs: the baseline is two files on the full-fold run, five docs/13 endpoints and the four
    # Biogen ones (docs/14 §12). `section_baselines` filters by endpoint, so concatenating is sound.
    ap.add_argument("--feature", nargs="+", default=["results/paper_clogp_rawbits_full.jsonl"])
    ap.add_argument("--adme", default="results/paper_adme_full.jsonl")
    ap.add_argument(
        "--capped",
        nargs="*",
        default=None,
        help="capped record files to compare the main/adme runs against (section 4b)",
    )
    args = ap.parse_args()

    if not Path(args.main).exists():
        print(f"missing {args.main} -- run ./scripts/run_paper_main.sh --merge first")
        return 1
    rows = load(args.main)
    feature_rows = [r for p in args.feature if Path(p).exists() for r in load(p)]
    for p in args.feature:
        if not Path(p).exists():
            print(f"note: {p} absent; its endpoints' cLogP-feature baseline will be blank\n")

    adme_rows = load(args.adme) if Path(args.adme).exists() else []
    if not adme_rows:
        print(f"note: {args.adme} absent; the axis is the five endpoints of docs/13 alone\n")

    # The endpoint-generic sections take BOTH runs. They used to see paper_main only, so the four
    # Biogen endpoints printed "no cells at the frozen recipe" in the headline table while section
    # 2b, which merged them, reported nine -- two tables in one report disagreeing about how many
    # endpoints exist. `sel` filters by endpoint, so merging is sound; the ADME-specific section
    # still gets its own file.
    ok = section_grid(rows + adme_rows)
    section_health(args.main.replace(".jsonl", "_curves.jsonl"))
    headline = section_headline(ok, feature_rows)
    section_rigor(ok)
    section_dose(headline)
    section_baselines(ok, feature_rows)
    if args.capped:
        capped = [r for p in args.capped for r in load(p)]
        section_cap_agreement(ok, [r for r in capped if not r.get("skip_reason")])
    section_sensitivity(ok)
    section_blind_rule(ok)
    section_robustness(ok)
    if adme_rows:
        section_adme(adme_rows, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
