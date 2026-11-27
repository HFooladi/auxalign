"""Score `docs/21` §11's six pre-registered predictions for the three follow-up arms.

    uv run python scripts/meta_followups.py

The six were committed in `docs/21_meta_training.md` §11 (commit 0fb7715) BEFORE the runs started
and are reproduced here verbatim in `PREDICTIONS`, so the scoring cannot drift toward whatever the
numbers turned out to be -- the same discipline `scripts/meta_select.py` applies to §6's six.

WHAT IS COMPARED, AND WHY NOTHING REACHES ACROSS FOLDS. Every arm here carries its own matched
`joint` baseline in the same file, at the same (endpoint, split, seed, lambda), because §9.1's
lesson was that a missing baseline is how a confound hides: the selection stage had no `joint` at
lambda = 0.1 and reported a null for it. The one cross-file comparison is prediction 1's
`meta`(3) - `meta`(1), where lambda = 1 comes from `meta_select_k10_lam1` -- same endpoint, splits,
seeds, architecture and `aux_tasks`, so `prefix(objective)` matches (CLAUDE.md).

NOTHING HERE IS A PAPER NUMBER: `eval_fold: val` throughout, and the three new endpoints' TEST
folds are untouched, which is what keeps a later transport run honest.
"""

import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from meta_select import paired  # noqa: E402  -- the same pairing and CI used for §6

from auxalign.stats.pooled import pool  # noqa: E402

# Verbatim from `docs/21` §11, committed before the runs started.
PREDICTIONS = {
    1: "meta(3) - meta(1) in [-0.5, +2.0] and meta(10) - meta(3) in [-1.5, +1.0] "
    "-- saturation, not a climb",
    2: "meta(lam) - joint(lam) stays in [+0.5, +3.0] at BOTH lam=3 and lam=10",
    3: "at seeds 3-7, meta(1) - joint(1) in [+0.5, +3.0] -- +1.767 replicates off its own seeds",
    4: "the fraction of folds with a positive lift at seeds 3-7 is in [60%, 100%]",
    5: "meta(3) - joint(3) is positive on at least 2 of 3 new endpoints, pooled in [+0.3, +2.5]",
    6: "meta does NOT rescue ld50_zhu: its lift is in [-1.0, +1.0]",
}

FILES = (
    "meta_lam_curve",
    "meta_fresh_seeds",
    "meta_endpoints",
    "meta_select_k10_lam1",
    "meta_endpoints_lam1",
)

# §13's four, verbatim. Scored in their own block below §11's six, never folded in.
PREDICTIONS_13 = {
    1: "the nine-endpoint pooled lift at lam=1 is in [+0.4, +1.6] points",
    2: "lam=1 beats lam=3 by 0 to +1.5 pts on the three endpoints measured at both",
    3: "the lift is positive on at least 6 of 9 endpoints",
    4: "on caco2_wang, mdr1_er_fang and ld50_zhu the lift stays in [-1.0, +1.0]",
}
NO_ALIGNMENT = ("caco2_wang", "mdr1_er_fang", "ld50_zhu")


def load(name):
    rows = []
    try:
        f = open(f"results/{name}.jsonl")
    except FileNotFoundError:
        return rows
    with f:
        for line in f:
            r = json.loads(line)
            if r.get("skip_reason"):
                continue
            r["gain_self"] = -100.0 * r["delta_mae"] / r["base_mae"]
            rows.append(r)
    return rows


def arms(name, aux="clogp"):
    """`(endpoint, regime, lam) -> cells` for one file, one auxiliary task."""
    out = defaultdict(list)
    for r in load(name):
        if r["aux"] != aux:
            continue
        out[(r["endpoint"], r["regime"], r["aux_weight"])].append(r)
    return dict(out)


def _p(label, d, width=52):
    if not d["n"]:
        print(f"  {label:<{width}s} (no cells yet)")
        return
    pos = f"  {d.get('n_pos', '?')}/{d['n']} positive"
    print(f"  {label:<{width}s} {d['mean']:+8.3f}%  [{d['ci_lo']:+7.3f}, {d['ci_hi']:+7.3f}]{pos}")


def _roll(vs):
    """A composite verdict: PENDING if anything is missing, else HELD only if all held."""
    if any(v == "PENDING" for v in vs):
        return "PENDING"
    return "HELD" if all(v == "HELD" for v in vs) else "FAILED"


def _in(v, lo, hi):
    """HELD / FAILED / PENDING. PENDING is not a verdict: an absent arm must never read as a
    failed prediction, which is how a partial sweep would otherwise look like a negative result."""
    if not np.isfinite(v):
        return "PENDING"
    return "HELD" if lo <= v <= hi else "FAILED"


def main() -> int:
    missing = [n for n in FILES if not os.path.exists(f"results/{n}.jsonl")]
    if missing:
        print("NOT MERGED YET -- run ./scripts/run_dmpnn_arch.sh <name> --merge first for:")
        for n in missing:
            print(f"  {n}")
        print()
    A = {n: arms(n) for n in FILES}
    verdicts = {}

    # ------------------------------------------------------------------ the arms, as measured ----
    print("=== Arms (validation folds, MLP (2,2), K=10 matched train/test) ===")
    print(
        f"{'file':<22}{'endpoint':<16}{'regime':>7}{'lam':>6}{'n':>4}{'G_self':>10}"
        f"{'[ CI ]':>20}{'base MAE':>10}"
    )
    for name in FILES:
        for key in sorted(A[name]):
            ep, reg, lam = key
            c = A[name][key]
            g, b = pool(c, value_key="gain_self"), pool(c, value_key="base_mae")
            print(
                f"{name:<22}{ep:<16}{reg:>7}{lam:>6g}{len(c):>4d}{g['mean']:>+9.2f}%"
                f" [{g['ci_lo']:>+7.2f},{g['ci_hi']:>+7.2f}]{b['mean']:>10.4f}"
            )

    def cells(name, ep, reg, lam):
        return A[name].get((ep, reg, lam), [])

    # ---------------------------------------------------------------------------- prediction 1 --
    print(f"\n=== Prediction 1: {PREDICTIONS[1]} ===")
    m1 = cells("meta_select_k10_lam1", "aqsoldb", "meta", 1.0)
    m3 = cells("meta_lam_curve", "aqsoldb", "meta", 3.0)
    m10 = cells("meta_lam_curve", "aqsoldb", "meta", 10.0)
    d31 = paired(m3, m1, "gain_self")
    d103 = paired(m10, m3, "gain_self")
    _p("meta(3) - meta(1)   [joint's 1->3 step was +0.57]", d31)
    _p("meta(10) - meta(3)  [joint's 3->10 step was -0.10]", d103)
    v1a, v1b = _in(d31["mean"], -0.5, 2.0), _in(d103["mean"], -1.5, 1.0)
    verdicts[1] = f"{_roll([v1a, v1b])} (1->3 {v1a}, 3->10 {v1b})"
    print(f"  {verdicts[1]}")

    # ---------------------------------------------------------------------------- prediction 2 --
    print(f"\n=== Prediction 2: {PREDICTIONS[2]} ===")
    print(
        "  (section 10.1 measured +1.571 at lam=0.1 and +1.767 at lam=1; this is OUTSIDE that range)"
    )
    p2 = {}
    for lam in (3.0, 10.0):
        d = paired(
            cells("meta_lam_curve", "aqsoldb", "meta", lam),
            cells("meta_lam_curve", "aqsoldb", "joint", lam),
            "gain_self",
        )
        p2[lam] = d
        _p(f"meta({lam:g}) - joint({lam:g})", d)
    vs = [_in(d["mean"], 0.5, 3.0) for d in p2.values()]
    verdicts[2] = f"{_roll(vs)} ({', '.join(vs)})"
    print(f"  {verdicts[2]}")

    # -------------------------------------------------------------------------- predictions 3-4 --
    print(f"\n=== Prediction 3: {PREDICTIONS[3]} ===")
    d3 = paired(
        cells("meta_fresh_seeds", "aqsoldb", "meta", 1.0),
        cells("meta_fresh_seeds", "aqsoldb", "joint", 1.0),
        "gain_self",
    )
    _p("meta(1) - joint(1), seeds 3-7", d3)
    print("  seeds 0-2 measured +1.767, CI [+0.551, +2.959], 6/9 folds")
    verdicts[3] = _in(d3["mean"], 0.5, 3.0) + f" ({d3['mean']:+.3f})"
    print(f"  {verdicts[3]}")

    print(f"\n=== Prediction 4: {PREDICTIONS[4]} ===")
    frac = 100.0 * d3.get("n_pos", 0) / d3["n"] if d3["n"] else float("nan")
    print(f"  {d3.get('n_pos', 0)}/{d3['n']} folds positive = {frac:.0f}% (seeds 0-2 gave 67%)")
    verdicts[4] = _in(frac, 60.0, 100.0) + f" ({frac:.0f}%)"
    print(f"  {verdicts[4]}")

    # -------------------------------------------------------------------------- predictions 5-6 --
    print(f"\n=== Prediction 5: {PREDICTIONS[5]} ===")
    eps = sorted({k[0] for k in A["meta_endpoints"]})
    # The paper's own TEST-fold `joint` gains at lambda=3, for context on what each endpoint is.
    ctx = {"lipophilicity": "+8.21", "hlm_fang": "+5.24", "ld50_zhu": "-0.54"}
    per, allm, allj = {}, [], []
    for ep in eps:
        m = cells("meta_endpoints", ep, "meta", 3.0)
        j = cells("meta_endpoints", ep, "joint", 3.0)
        per[ep] = paired(m, j, "gain_self")
        allm += m
        allj += j
        _p(f"{ep} (paper's joint on TEST: {ctx.get(ep, '?')}%)", per[ep])
    dall = paired(allm, allj, "gain_self")
    _p("POOLED over the three endpoints", dall)
    n_pos_ep = sum(1 for d in per.values() if np.isfinite(d["mean"]) and d["mean"] > 0)
    v5 = _in(dall["mean"], 0.3, 2.5)
    if v5 == "HELD" and n_pos_ep < 2:
        v5 = "FAILED"
    verdicts[5] = f"{v5} ({n_pos_ep}/3 endpoints positive, pooled {dall['mean']:+.3f})"
    print(f"  {verdicts[5]}")

    print(f"\n=== Prediction 6: {PREDICTIONS[6]} ===")
    d6 = per.get("ld50_zhu", {"n": 0, "mean": float("nan")})
    _p("ld50_zhu lift  [joint is -0.54% on TEST; TTT hurts there]", d6)
    verdicts[6] = _in(d6["mean"], -1.0, 1.0) + f" ({d6['mean']:+.3f})"
    print(f"  {verdicts[6]}")
    print("  reading: HELD = the inner loop cannot fix a misaligned auxiliary gradient, as argued.")
    print("           FAILED HIGH = it CAN, which would be a bigger result than anything in §10.")

    # =============================== §13: nine endpoints at meta's own lambda = 1 ===============
    L1 = A.get("meta_endpoints_lam1", {})
    if L1:
        eps1 = sorted({k[0] for k in L1})
        print(f"\n\n{'=' * 30} docs/21 §13: nine endpoints at lambda = 1 {'=' * 30}")

        # The reproducibility check the config was built to allow: AqSolDB's cells here must
        # reproduce `meta_select_k10_lam1`'s EXACTLY, because the MLP path is deterministic.
        old = {
            (r["split"], r["seed"]): r
            for r in cells("meta_select_k10_lam1", "aqsoldb", "meta", 1.0)
        }
        new = {
            (r["split"], r["seed"]): r for r in cells("meta_endpoints_lam1", "aqsoldb", "meta", 1.0)
        }
        shared = sorted(set(old) & set(new))
        if shared:
            worst = max(abs(old[u]["base_mae"] - new[u]["base_mae"]) for u in shared)
            worstd = max(abs(old[u]["delta_mae"] - new[u]["delta_mae"]) for u in shared)
            ok = worst == 0.0 and worstd == 0.0
            print(
                f"  cross-file reproducibility (AqSolDB meta lam=1, {len(shared)} cells): "
                f"max |d base_mae| {worst:.3e}, max |d delta_mae| {worstd:.3e}  "
                f"-> {'EXACT' if ok else 'DIFFERS -- investigate before reading anything below'}"
            )

        print(f"\n=== §13 Prediction 1: {PREDICTIONS_13[1]} ===")
        per1, am, aj = {}, [], []
        for ep in eps1:
            m = cells("meta_endpoints_lam1", ep, "meta", 1.0)
            j = cells("meta_endpoints_lam1", ep, "joint", 1.0)
            per1[ep] = paired(m, j, "gain_self")
            am += m
            aj += j
            gj = pool(j, value_key="gain_self")["mean"] if j else float("nan")
            _p(f"{ep} (its own joint base {gj:+.2f}%)", per1[ep])
        d1 = paired(am, aj, "gain_self")
        _p("POOLED over nine endpoints", d1)
        verdicts["13.1"] = _in(d1["mean"], 0.4, 1.6) + f" ({d1['mean']:+.3f})"
        print(f"  {verdicts['13.1']}")

        print(f"\n=== §13 Prediction 2: {PREDICTIONS_13[2]} ===")
        both_eps = sorted({k[0] for k in A.get("meta_endpoints", {})} & set(eps1))
        diffs = []
        for ep in both_eps:
            d3 = paired(
                cells("meta_endpoints", ep, "meta", 3.0),
                cells("meta_endpoints", ep, "joint", 3.0),
                "gain_self",
            )
            delta = per1[ep]["mean"] - d3["mean"]
            diffs.append(delta)
            print(
                f"  {ep:<22} lam=1 {per1[ep]['mean']:+7.3f}  lam=3 {d3['mean']:+7.3f}  "
                f"diff {delta:+7.3f}"
            )
        md = float(np.mean(diffs)) if diffs else float("nan")
        verdicts["13.2"] = _in(md, 0.0, 1.5) + f" (mean diff {md:+.3f} over {len(diffs)})"
        print(f"  {verdicts['13.2']}")

        print(f"\n=== §13 Prediction 3: {PREDICTIONS_13[3]} ===")
        npos = sum(1 for d in per1.values() if np.isfinite(d["mean"]) and d["mean"] > 0)
        print(f"  {npos} of {len(per1)} endpoints have a positive lift")
        verdicts["13.3"] = (
            "PENDING" if len(per1) < 9 else ("HELD" if npos >= 6 else "FAILED")
        ) + f" ({npos}/{len(per1)})"
        print(f"  {verdicts['13.3']}")

        print(f"\n=== §13 Prediction 4: {PREDICTIONS_13[4]} ===")
        vs4 = []
        for ep in NO_ALIGNMENT:
            d = per1.get(ep)
            if d is None:
                vs4.append("PENDING")
                print(f"  {ep:<22} (not present)")
                continue
            v = _in(d["mean"], -1.0, 1.0)
            vs4.append(v)
            _p(f"{ep}", d)
        verdicts["13.4"] = f"{_roll(vs4)} ({', '.join(vs4)})"
        print(f"  {verdicts['13.4']}")
        print("  reading: HELD = meta multiplies an alignment, it does not create one (§12.3).")
        print("           FAILED HIGH would contradict §12.3 and be the more interesting outcome.")

        # ------------------------------------------------- section 14: two things §13 did not ask --
        # Both are post-hoc and labelled as such in `docs/21` §14.3-14.4. They live here, in the
        # committed scorer, rather than in a throwaway script, because the doc quotes them.
        print("\n=== §14.3 (post-hoc): is the gap out-of-sample, or just alignment strength? ===")
        NEW_TO_META = (
            "caco2_wang",
            "clearance_microsome",
            "mdr1_er_fang",
            "rlm_fang",
            "solubility_fang",
        )
        prior = tuple(e for e in eps1 if e not in NEW_TO_META)

        def _lift(group):
            m = [r for e in group for r in cells("meta_endpoints_lam1", e, "meta", 1.0)]
            j = [r for e in group for r in cells("meta_endpoints_lam1", e, "joint", 1.0)]
            return paired(m, j, "gain_self")

        d_new, d_old = _lift(NEW_TO_META), _lift(prior)
        _p("five endpoints NEW to meta", d_new)
        _p(f"four with a prior meta number ({', '.join(prior)})"[:52], d_old)

        base = np.array(
            [
                pool(cells("meta_endpoints_lam1", e, "joint", 1.0), value_key="gain_self")["mean"]
                for e in eps1
            ]
        )
        lft = np.array([per1[e]["mean"] for e in eps1])
        ok = np.isfinite(base) & np.isfinite(lft)
        if ok.sum() >= 3:
            from scipy import stats as _ss

            sl, ic = np.polyfit(base[ok], lft[ok], 1)
            print(
                f"  OLS lift ~ joint base over {int(ok.sum())} endpoints: slope {sl:+.3f} pts "
                f"per pt, intercept {ic:+.3f}"
            )
            for lbl, grp, meas in (("new five", NEW_TO_META, d_new), ("prior four", prior, d_old)):
                b = float(np.mean([base[eps1.index(e)] for e in grp if e in eps1]))
                print(
                    f"    {lbl:<11} mean joint base {b:+.3f} -> fit predicts {sl * b + ic:+.3f}, "
                    f"measured {meas['mean']:+.3f}"
                )
            pr, sr = _ss.pearsonr(base[ok], lft[ok]), _ss.spearmanr(base[ok], lft[ok])
            print(
                f"  Pearson r {pr[0]:+.3f} (p={pr[1]:.4f})   "
                f"Spearman rho {sr[0]:+.3f} (p={sr[1]:.4f})"
            )

        print("\n=== §14.4 (post-hoc): the lift against each endpoint's OWN null_random floor ===")
        print("  (CLAUDE.md: never threshold an absolute cosine -- use separation from the floor)")
        print(
            f"  {'endpoint':<22}{'n_test':>7}{'floor x':>9}{'aux/floor':>10}"
            f"{'joint':>8}{'meta':>8}{'lift':>8}{'folds':>7}"
        )
        nulls = [
            r
            for r in load("meta_endpoints_lam1")
            if r["regime"] == "joint" and r["aux"] == "null_random"
        ]
        seps, lfs = [], []
        for e in eps1:
            jr = cells("meta_endpoints_lam1", e, "joint", 1.0)
            nr = [r for r in nulls if r["endpoint"] == e]
            if not jr or not nr:
                continue
            mc = float(np.mean([abs(r["mean_cosine"]) for r in jr]))
            mn = float(np.mean([abs(r["mean_cosine"]) for r in nr]))
            af = float(np.mean([r["aux_loss_val"] / r["aux_floor_val"] for r in jr]))
            jg = pool(jr, value_key="gain_self")["mean"]
            mg = pool(cells("meta_endpoints_lam1", e, "meta", 1.0), value_key="gain_self")["mean"]
            d = per1[e]
            seps.append(mc / mn)
            lfs.append(d["mean"])
            print(
                f"  {e:<22}{sorted({r['n_test_fold'] for r in jr})[0]:>7}{mc / mn:>9.1f}"
                f"{af:>10.3f}{jg:>+8.2f}{mg:>+8.2f}{d['mean']:>+8.3f}"
                f"{str(d['n_pos']) + '/' + str(d['n']):>7}"
            )
        if len(seps) >= 3:
            from scipy import stats as _ss

            rr = _ss.spearmanr(np.array(seps), np.array(lfs))
            print(f"  Spearman(floor separation, lift) rho {rr[0]:+.3f} (p={rr[1]:.4f})")
            print(
                "  NOTE: `solubility_fang` sits AT its own floor (no measurable cLogP alignment)\n"
                "  and still lifts; it was not one of §13 prediction 4's three. See §14.4."
            )

    print("\n=== Verdicts ===")
    # Section 11 keys its predictions by int (1-6) and section 13 by string ("13.1"), so a bare
    # `sorted` raises TypeError comparing str to int. Sort on the dotted number instead, which
    # also orders 13.2 before 13.10 should either section ever grow past nine predictions.
    for i in sorted(verdicts, key=lambda k: tuple(int(p) for p in str(k).split("."))):
        label = f"\u00a711 pred {i}" if isinstance(i, int) else f"\u00a7{i}"
        print(f"  {label}: {verdicts[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
