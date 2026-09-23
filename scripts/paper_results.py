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

from auxalign.figures import CLOGP_DOMINANCE  # noqa: E402
from auxalign.stats.clustered import cluster_bootstrap_ci  # noqa: E402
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


def sel(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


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
    print("\n=== 2. Headline: TTT at the frozen recipe (docs/13) ===")
    print(
        f"  {'endpoint':22s} {'|r|':>5s} {'no TTT':>8s} {'+TTT':>8s} {'gain':>8s} "
        f"{'[95% CI]':>16s} {'helped':>7s} {'floor':>8s}"
    )
    out = {}
    for ep in ORDER:
        cells = sel(rows, endpoint=ep, aux=AUX, **FROZEN)
        if not cells:
            print(f"  {ep:22s} -- no cells at the frozen recipe")
            continue
        m, lo, hi = ci([gself(r) for r in cells], cells)
        fl = sel(rows, endpoint=ep, aux=FLOOR, **FROZEN)
        flm = np.mean([gself(r) for r in fl]) if fl else np.nan
        out[ep] = (m, lo, hi, flm)
        print(
            f"  {ep:22s} {CLOGP_DOMINANCE[ep]:>5.2f} "
            f"{np.mean([r['base_mae'] for r in cells]):>8.4f} "
            f"{np.mean([r['ttt_mae'] for r in cells]):>8.4f} {m:>+7.2f}% "
            f"[{lo:>+6.2f},{hi:>+6.2f}] {np.mean([r['frac_helped'] for r in cells]):>7.2f} "
            f"{flm:>+7.2f}%{stars(lo, hi)}"
        )
    print("  * = trunk-clustered CI excludes zero. `floor` is null_random at the SAME setting.")
    return out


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
    print("  n is 5 endpoints: a rank correlation here is descriptive, not a hypothesis test.")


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
        anc = {_fold(r): r["base_mae"] for r in sel(rows, endpoint=ep, aux=AUX, **ANCHOR)}
        ft = {
            _fold(r): r["base_mae"]
            for r in feature_rows
            if r["endpoint"] == ep and not r.get("skip_reason")
        }
        cells = sel(rows, endpoint=ep, aux=AUX, **FROZEN)
        if not cells:
            continue
        jn = {_fold(r): r["base_mae"] for r in cells}
        jt = {_fold(r): r["ttt_mae"] for r in cells}
        keys = sorted(set(anc) & set(ft) & set(jt))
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--main", default="results/paper_main.jsonl")
    ap.add_argument("--feature", default="results/paper_clogp_feature.jsonl")
    args = ap.parse_args()

    if not Path(args.main).exists():
        print(f"missing {args.main} -- run ./scripts/run_paper_main.sh --merge first")
        return 1
    rows = load(args.main)
    feature_rows = load(args.feature) if Path(args.feature).exists() else []
    if not feature_rows:
        print(f"note: {args.feature} absent; the cLogP-feature baseline column will be blank\n")

    ok = section_grid(rows)
    section_health(args.main.replace(".jsonl", "_curves.jsonl"))
    headline = section_headline(ok, feature_rows)
    section_dose(headline)
    section_baselines(ok, feature_rows)
    section_sensitivity(ok)
    section_blind_rule(ok)
    section_robustness(ok)
    return 0


if __name__ == "__main__":
    sys.exit(main())
