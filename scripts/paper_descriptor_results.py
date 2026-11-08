#!/usr/bin/env python3
"""Read `results/paper_descriptors.jsonl` -- the descriptor-choice run of `docs/17`.

Answers, in order, and refuses to answer anything before the gate:

  0. GATE      every cell's trunk actually learned its auxiliary (`aux_informative_val`), and the
                 floor did not (`null_random`). A descriptor sitting at its trivial-predictor floor
                 is uninterpretable and is EXCLUDED from the headline with a printed reason.
  1. CHECK     the re-run `clogp` rows reproduce paper_main_full / paper_adme_full on the MLP path.
  2. GRID      gain per (endpoint, descriptor), trunk-clustered CI, against that endpoint's floor.
  3. AXIS      the within-endpoint dose-response: gain on train-fold |r|, with endpoint fixed
                 effects. This is the number that separates correlation from learnability, which
                 nine one-per-endpoint points cannot.
  4. RESCUE    the two cells docs/17 named in advance: Caco-2 and MDR1, paired against cLogP.
  5. CONTROL   the four endpoints where cLogP is already the best Tier-A descriptor must NOT be
                 beaten. A sweep where everything wins everywhere is measuring something else.
  6. BLIND     the deployable rule: per fold pick argmax |corr(descriptor, y_train)| -- train labels
                 only -- and report what it realized, against always-cLogP and against the
                 test-optimal choice, which is a CEILING and is labelled as one.

Every statistic reuses the paper's own estimators (`slides/build_data.py`'s frozen point and
`gself`, `stats.clustered`, `stats.pooled`) rather than a second implementation -- the failure
`docs/13` §7.3 shipped with was two columns computed two ways.

Run: `uv run python scripts/paper_descriptor_results.py [--out results/paper_descriptors_report.txt]`
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from auxalign.stats.clustered import (  # noqa: E402
    bh_qvalues,
    cluster_bootstrap_ci,
    cluster_sign_flip_test,  # noqa: E402
)
from auxalign.stats.paper_quality import floor_pass  # noqa: E402
from auxalign.stats.pooled import _trunk_key, divergent  # noqa: E402

RECORDS = REPO / "results/paper_descriptors.jsonl"
CURVES = REPO / "results/paper_descriptors_curves.jsonl"
AXIS = REPO / "results/descriptor_dominance.json"
# The cLogP rows this run's own cLogP rows must reproduce.
EXISTING = [REPO / "results/paper_main_full.jsonl", REPO / "results/paper_adme_full.jsonl"]

N_BOOT = 4000  # matches build_data.ci_of, so every interval here agrees with the paper's


def _build_data():
    """The paper's own frozen point and gain definition, imported rather than restated."""
    path = REPO / "paper_journal/slides/build_data.py"
    spec = importlib.util.spec_from_file_location("deck_build_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BD = _build_data()
FROZEN, HEADLINE_SPLITS, gself, sel = BD.FROZEN, BD.HEADLINE_SPLITS, BD.gself, BD.sel
FLOOR = BD.FLOOR
# docs/17 §2: the candidate set, and the four endpoints that are the negative control.
CANDIDATES = ["clogp", "tpsa", "mw", "hbd", "hba", "rotb", "fcsp3", "aromprop"]
CONTROL = ["aqsoldb", "lipophilicity", "hlm_fang", "rlm_fang"]
RESCUE = {"caco2_wang": ("hbd", "tpsa"), "mdr1_er_fang": ("mw", "tpsa")}


def load(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def fold_key(r) -> str:
    return f"{r['endpoint']}|{r['split']}|{r['seed']}"


def ci_of(cells, clusters=None):
    v = [gself(r) for r in cells]
    if not v:
        return None, None, None
    cl = clusters if clusters is not None else [_trunk_key(r) for r in cells]
    lo, hi = cluster_bootstrap_ci(np.array(v), cl, n_boot=N_BOOT)
    return float(np.mean(v)), float(lo), float(hi)


def paired_diff(rows_a, rows_b):
    """Per-fold `gain(a) - gain(b)`, keyed on (split, seed) so nothing unpaired is averaged."""
    a = {(r["split"], r["seed"]): gself(r) for r in rows_a}
    b = {(r["split"], r["seed"]): gself(r) for r in rows_b}
    keys = sorted(set(a) & set(b))
    return keys, np.array([a[k] - b[k] for k in keys])


def fmt(v, w=6, p=2):
    return "    n/a" if v is None or not np.isfinite(v) else f"{v:+{w}.{p}f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO / "results/paper_descriptors_report.txt"))
    ap.add_argument("--all-splits", action="store_true", help="include the in-distribution control")
    a = ap.parse_args()

    if not RECORDS.exists():
        print(f"no records at {RECORDS} -- run scripts/run_paper_descriptors.sh first")
        return 1
    rows = load(RECORDS)
    curves = load(CURVES) if CURVES.exists() else []
    out: list[str] = []

    def say(s=""):
        print(s)
        out.append(s)

    splits = None if a.all_splits else HEADLINE_SPLITS
    label = "all three splits" if a.all_splits else " + ".join(HEADLINE_SPLITS)
    endpoints = [e for e in BD.ORDER if any(r["endpoint"] == e for r in rows)]

    say(f"{len(rows)} cells, {len({_trunk_key(r) for r in rows})} trunks")
    say(f"frozen recipe: {FROZEN}")
    say(f"headline splits: {label}")

    # --------------------------------------------------------------- 0. GATE --
    say("\n== 0. GATE: was the auxiliary actually learned? ==")
    skipped = [r for r in rows if r.get("skip_reason")]
    if skipped:
        say(f"  {len(skipped)} recorded skips:")
        for s in sorted({(r["endpoint"], r["aux"], r["skip_reason"]) for r in skipped}):
            say(f"    {s[0]:22s} {s[1]:10s} {s[2]}")
    div = [r for r in rows if divergent(r)]
    say(f"  divergent cells (|delta| > base): {len(div)}")
    ok = [r for r in rows if not r.get("skip_reason") and not divergent(r)]

    say(f"  {'endpoint':22s} " + " ".join(f"{c[:6]:>6s}" for c in CANDIDATES) + "   floor")
    uninformative: set[tuple[str, str]] = set()
    for e in endpoints:
        cols = []
        for c in CANDIDATES:
            cells = sel(ok, splits=splits, endpoint=e, aux=c, **FROZEN)
            if not cells:
                cols.append("     -")
                continue
            frac = 100 * np.mean([bool(r.get("aux_informative_val")) for r in cells])
            cols.append(f"{frac:6.0f}")
            if frac < 50:
                uninformative.add((e, c))
        fp = floor_pass(curves, e, FLOOR) if curves else float("nan")
        say(f"  {e:22s} " + " ".join(cols) + f"   {fp:5.0f}")
    say("  (percent of cells with aux_informative_val; last column = percent of null_random")
    say("   trunks whose VAL aux loss beat its floor, which must be ~0 or the rig leaks)")
    if uninformative:
        say("  EXCLUDED from the headline, at their trivial floor in a majority of cells:")
        for e, c in sorted(uninformative):
            say(f"    {e} / {c}")

    # ------------------------------------------------------------- 1. CHECK --
    say("\n== 1. CHECK: do the re-run cLogP rows reproduce the paper's? ==")
    prev = {}
    for p in EXISTING:
        if p.exists():
            for r in load(p):
                if r["aux"] == "clogp" and all(r.get(k) == v for k, v in FROZEN.items()):
                    prev[(r["endpoint"], r["split"], r["seed"])] = r
    n_cmp, worst = 0, 0.0
    for r in sel(rows, aux="clogp", **FROZEN):
        q = prev.get((r["endpoint"], r["split"], r["seed"]))
        if q is None:
            continue
        n_cmp += 1
        worst = max(worst, abs(r["base_mae"] - q["base_mae"]), abs(r["ttt_mae"] - q["ttt_mae"]))
    if n_cmp == 0:
        say("  no overlapping cLogP cells found -- CHECK NOT PERFORMED")
    else:
        verdict = "AGREES" if worst < 1e-6 else "*** MISMATCH ***"
        say(
            f"  {n_cmp} overlapping cells, max |difference| in base/ttt MAE = {worst:.2e}  {verdict}"
        )
        if worst >= 1e-6:
            say("  A provenance field drifted: the trunks are not the same models. STOP and diff")
            say("  featurizer / epochs / patience / instance_cap / device_kind before reading on.")

    # -------------------------------------------------------------- 2. GRID --
    say(f"\n== 2. GRID: G_self per (endpoint, descriptor), {label} ==")
    axis = json.loads(AXIS.read_text()) if AXIS.exists() else None
    if axis is None:
        say(f"  (no {AXIS.name}; run scripts/descriptor_axis.py for the |r| columns)")
    grid: dict[tuple[str, str], dict] = {}
    for e in endpoints:
        fl = ci_of(sel(ok, splits=splits, endpoint=e, aux=FLOOR, **FROZEN))
        say(f"\n  {e}   (floor {fmt(fl[0])}%)")
        say(
            f"    {'aux':10s} {'|r|':>6s} {'gain%':>8s} {'95% CI':>18s} {'vs clogp':>9s} "
            f"{'q':>6s}  n"
        )
        base = sel(ok, splits=splits, endpoint=e, aux="clogp", **FROZEN)
        for c in CANDIDATES:
            cells = sel(ok, splits=splits, endpoint=e, aux=c, **FROZEN)
            if not cells:
                continue
            g, lo, hi = ci_of(cells)
            r_abs = abs(axis["dominance"][e][c]) if axis else float("nan")
            d, p = float("nan"), float("nan")
            if c != "clogp" and base:
                keys, diff = paired_diff(cells, base)
                if diff.size:
                    d = float(diff.mean())
                    p = cluster_sign_flip_test(diff, [k[0] + str(k[1]) for k in keys])
            grid[(e, c)] = {
                "endpoint": e,
                "aux": c,
                "gain": g,
                "lo": lo,
                "hi": hi,
                "r": r_abs,
                "diff": d,
                "p": p,
                "n": len(cells),
                "floor": fl[0],
                "excluded": (e, c) in uninformative,
            }
            say(
                f"    {c:10s} {r_abs:6.3f} {fmt(g, 8)} [{fmt(lo)},{fmt(hi)}] {fmt(d, 9)} "
                f"{'':>6s}  {len(cells)}"
            )

    # BH across every descriptor-vs-cLogP comparison in the grid, never a count of significant cells.
    comps = [v for v in grid.values() if v["aux"] != "clogp" and np.isfinite(v["p"])]
    if comps:
        q = bh_qvalues([v["p"] for v in comps])
        for v, qq in zip(comps, q, strict=True):
            v["q"] = float(qq)
        say(f"\n  BH across all {len(comps)} descriptor-vs-cLogP comparisons:")
        hits = sorted((v for v in comps if v["q"] < 0.05), key=lambda v: -v["diff"])
        if not hits:
            say("    none survive at q < 0.05")
        for v in hits:
            mark = "  [EXCLUDED: at floor]" if v["excluded"] else ""
            say(
                f"    {v['endpoint']:22s} {v['aux']:10s} {fmt(v['diff'])} pts  q={v['q']:.4f}{mark}"
            )

    # -------------------------------------------------------------- 3. AXIS --
    say("\n== 3. AXIS: does gain follow correlation WITHIN an endpoint? ==")
    if axis is None:
        say("  skipped -- needs results/descriptor_dominance.json")
    else:
        # Per fold, so the x-value is the deployment-legal train-fold |r| of that fold.
        pts = []
        for (e, c), v in grid.items():
            if v["excluded"]:
                continue
            for r in sel(ok, splits=splits, endpoint=e, aux=c, **FROZEN):
                fk = f"{e}_{r['split']}_seed{r['seed']}"
                tr = axis["folds"].get(fk, {}).get("aux", {}).get(c, {})
                cp = tr.get("corr_train_pearson")
                if cp is None:
                    continue
                pts.append((e, c, abs(float(cp)), gself(r)))
        say(f"  {len(pts)} (fold, descriptor) points over {len({p[0] for p in pts})} endpoints")
        rhos = []
        say(f"    {'endpoint':22s} {'rho(|r|, gain)':>15s}  n_desc")
        for e in endpoints:
            sub = [(p[2], p[3]) for p in pts if p[0] == e]
            nd = len({p[1] for p in pts if p[0] == e})
            if len(sub) < 6 or nd < 3:
                continue
            rho = float(spearmanr([s[0] for s in sub], [s[1] for s in sub])[0])
            rhos.append((e, rho))
            say(f"    {e:22s} {rho:+15.2f}  {nd}")
        if rhos:
            vals = np.array([r for _, r in rhos])
            lo, hi = cluster_bootstrap_ci(vals, [e for e, _ in rhos], n_boot=N_BOOT)
            say(f"  mean WITHIN-endpoint Spearman = {vals.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
            say(f"  (positive in {int((vals > 0).sum())} of {len(vals)} endpoints)")
            say("  Compare the between-endpoint figure: there |r| and learnability are collinear")
            say("  (+0.90 over the five of docs/13). Here the endpoint is held fixed, so its")
            say("  learnability, size, assay, chemical space and splits cannot be the explanation.")

        # Fixed-effects slope: gain ~ |r| + endpoint dummies, CI resampling ENDPOINT clusters.
        eps = sorted({p[0] for p in pts})
        if len(eps) >= 3:

            def slope(sample):
                X = np.zeros((len(sample), len(eps) + 1))
                for i, (e, _c, x, _g) in enumerate(sample):
                    X[i, 0] = x
                    X[i, 1 + eps.index(e)] = 1.0
                y = np.array([s[3] for s in sample])
                return float(np.linalg.lstsq(X, y, rcond=None)[0][0])

            by_ep = {e: [p for p in pts if p[0] == e] for e in eps}
            rng = np.random.default_rng(42)
            boots = []
            for _ in range(1000):
                picks = rng.integers(0, len(eps), size=len(eps))
                smp = [q for i in picks for q in by_ep[eps[i]]]
                try:
                    boots.append(slope(smp))
                except np.linalg.LinAlgError:
                    pass
            blo, bhi = np.percentile(boots, [2.5, 97.5]) if boots else (np.nan, np.nan)
            say(
                f"  fixed-effects slope d(gain)/d(|r|) = {slope(pts):+.2f} "
                f"[{blo:+.2f}, {bhi:+.2f}] points per unit |r|"
            )
            say("  (endpoint dummies absorb every between-endpoint difference; the CI resamples")
            say("   endpoints, so it is the conservative interval, as spearNineCI is.)")

    # ------------------------------------------------------------ 4. RESCUE --
    say("\n== 4. RESCUE: the two cells docs/17 named in advance ==")
    for e, cs in RESCUE.items():
        base = sel(ok, splits=splits, endpoint=e, aux="clogp", **FROZEN)
        if not base:
            continue
        bg, blo2, bhi2 = ci_of(base)
        fl = ci_of(sel(ok, splits=splits, endpoint=e, aux=FLOOR, **FROZEN))
        say(f"\n  {e}:  clogp {fmt(bg)}% [{fmt(blo2)},{fmt(bhi2)}]   floor {fmt(fl[0])}%")
        for c in cs:
            v = grid.get((e, c))
            if v is None:
                continue
            keys, diff = paired_diff(sel(ok, splits=splits, endpoint=e, aux=c, **FROZEN), base)
            lo, hi = cluster_bootstrap_ci(diff, [k[0] + str(k[1]) for k in keys], n_boot=N_BOOT)
            flag = "  [EXCLUDED: at floor]" if v["excluded"] else ""
            say(
                f"    {c:10s} |r|={v['r']:.3f}  gain {fmt(v['gain'])}% "
                f"[{fmt(v['lo'])},{fmt(v['hi'])}]   paired vs clogp {fmt(diff.mean())} "
                f"[{fmt(lo)},{fmt(hi)}]  q={v.get('q', float('nan')):.4f}{flag}"
            )

    # ----------------------------------------------------------- 5. CONTROL --
    say("\n== 5. CONTROL: cLogP should stay best where it is already the best descriptor ==")
    for e in CONTROL:
        beaten = [
            v
            for (ee, c), v in grid.items()
            if ee == e
            and c != "clogp"
            and np.isfinite(v.get("q", np.nan))
            and v["q"] < 0.05
            and v["diff"] > 0
            and not v["excluded"]
        ]
        if not beaten:
            say(f"  {e:22s} not beaten by any descriptor at q < 0.05  -- as predicted")
        else:
            say(
                f"  {e:22s} BEATEN by "
                + ", ".join(f"{v['aux']} ({fmt(v['diff'])} pts, q={v['q']:.4f})" for v in beaten)
            )
            say("    docs/17 §4 predicted this would not happen. Report it; do not bury it.")

    # ------------------------------------------------------------- 6. BLIND --
    say("\n== 6. BLIND RULE: pick argmax |r| on the TRAIN fold, per fold ==")
    if axis is None:
        say("  skipped -- needs results/descriptor_dominance.json")
    else:
        by_cell = {}
        for r in sel(ok, splits=splits, **FROZEN):
            by_cell[(r["endpoint"], r["split"], r["seed"], r["aux"])] = r
        rule, always, oracle, picks = [], [], [], defaultdict(int)
        clusters = []
        for _fk, rec in axis["folds"].items():
            e, sp, sd = rec["endpoint"], rec["split"], rec["seed"]
            if splits is not None and sp not in splits:
                continue
            pick = rec["blind_pick"]
            cells = {c: by_cell.get((e, sp, sd, c)) for c in CANDIDATES}
            if cells.get(pick) is None or cells.get("clogp") is None:
                continue
            have = [c for c in CANDIDATES if cells.get(c) is not None]
            picks[pick] += 1
            rule.append(gself(cells[pick]))
            always.append(gself(cells["clogp"]))
            oracle.append(max(gself(cells[c]) for c in have))
            clusters.append(e)
        if not rule:
            say("  no folds with both the picked descriptor and cLogP present")
        else:
            rule, always, oracle = map(np.array, (rule, always, oracle))
            for nm, v in (
                ("blind rule", rule),
                ("always cLogP", always),
                ("test-optimal (CEILING, not a result)", oracle),
            ):
                lo, hi = cluster_bootstrap_ci(v, clusters, n_boot=N_BOOT)
                say(f"    {nm:38s} {v.mean():+6.2f}% [{lo:+6.2f}, {hi:+6.2f}]  n={len(v)} folds")
            d = rule - always
            lo, hi = cluster_bootstrap_ci(d, clusters, n_boot=N_BOOT)
            say(
                f"    blind rule - always cLogP          {d.mean():+6.2f} pts [{lo:+6.2f}, {hi:+6.2f}]"
            )
            say(
                f"    it picked cLogP on {picks.get('clogp', 0)} of {len(rule)} folds; "
                f"others: "
                + ", ".join(
                    f"{k} x{v}"
                    for k, v in sorted(picks.items(), key=lambda kv: -kv[1])
                    if k != "clogp"
                )
            )
            say("    The ceiling reads the test outcome and is the docs/12 lesson restated: a")
            say("    setting chosen on test outcomes is an upper bound, never a claim.")

    Path(a.out).write_text("\n".join(out) + "\n")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
