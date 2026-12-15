"""Score `docs/21` §11's six pre-registered predictions for the three follow-up arms.

    uv run python scripts/exploratory/meta_followups.py

The six were committed in `docs/21_meta_training.md` §11 (commit 0fb7715) BEFORE the runs started
and are reproduced here verbatim in `PREDICTIONS`, so the scoring cannot drift toward whatever the
numbers turned out to be -- the same discipline `scripts/exploratory/meta_select.py` applies to §6's six.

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
from meta_select import _pkey, paired  # noqa: E402  -- the same pairing and CI used for §6

from auxalign.stats.clustered import cluster_bootstrap_ci  # noqa: E402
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
    "meta_k1_lam1",
    "meta_k4_lam1",
    "meta_lam_curve_hlm",
    "meta_transport",
    "meta_lam_edge",
)

# §13's four, verbatim. Scored in their own block below §11's six, never folded in.
PREDICTIONS_13 = {
    1: "the nine-endpoint pooled lift at lam=1 is in [+0.4, +1.6] points",
    2: "lam=1 beats lam=3 by 0 to +1.5 pts on the three endpoints measured at both",
    3: "the lift is positive on at least 6 of 9 endpoints",
    4: "on caco2_wang, mdr1_er_fang and ld50_zhu the lift stays in [-1.0, +1.0]",
}
NO_ALIGNMENT = ("caco2_wang", "mdr1_er_fang", "ld50_zhu")

# docs/21 section 15's two axes, verbatim, committed before either run started.
PREDICTIONS_15A = {
    1: "the K=1 lift is in [-0.2, +0.6] -- there is almost nothing to lift",
    2: "the K=4 lift is in [+0.4, +1.8]",
    3: "the lift is monotone increasing in K over {1, 4, 10}, so K=10 stays the argmax",
    4: "lift per inner step is highest at K=4",
}
PREDICTIONS_15B = {
    1: "the lam=10 lift on hlm_fang is in [-0.5, +0.8] -- decayed to nothing",
    2: "the lam=0.3 lift on hlm_fang is in [+0.8, +2.6]",
    3: "lam=1 is the argmax over {0.1, 0.3, 1, 3, 10} on hlm_fang",
    4: "the hlm_fang curve is single-peaked",
}
# Where each (K, lambda=1, aqsoldb) and (hlm_fang, lambda) arm lives. Every file below carries
# `aux_tasks: [clogp, null_random]`, so `prefix(objective)` matches and they may be read side by
# side (CLAUDE.md: never pool `joint` cells from files that build a different head prefix).
K_FILES = {1: "meta_k1_lam1", 4: "meta_k4_lam1", 10: "meta_endpoints_lam1"}

# docs/21 section 17's five, verbatim. The FIRST arm whose numbers may be quoted.
PREDICTIONS_17 = {
    1: "the pooled nine-endpoint TEST-fold lift is in [+0.6, +1.6] points",
    2: "the lift is positive on at least 6 of 9 endpoints",
    3: "the null_random OBJECTIVE control stays in [-0.5, +0.5] pooled "
    "-- if this fails high the lift is not alignment and nothing else may be quoted",
    4: "caco2_wang, mdr1_er_fang and ld50_zhu each stay in [-1.0, +1.0]",
    5: "Spearman(val per-endpoint lift, test per-endpoint lift) over the nine is in [+0.5, +1.0]",
}
# docs/21 section 18's four, verbatim.
PREDICTIONS_18 = {
    1: "the lam=0.03 lift is in [+0.5, +2.0] -- still on or near the plateau",
    2: "the lam=0.01 lift is in [-1.5, +1.5]",
    3: "lift(lam=0.1) - lift(lam=0.01), paired per fold, is in [0, +3.0]",
    4: "the aux head's drift at lam=0.01, aux_loss_val / aux_floor_val, is in [0.30, 0.70]",
}
# The existing TEST-fold `joint` baseline the transport's own joint cells must reproduce. The
# schema here uses `depth`/`branch_depth`/`lr` -- NOT `arch`/`ttt_lr`, which silently matched 0
# cells when I first wrote this selector.
PAPER_JOINT = dict(
    regime="joint",
    aux_weight=1.0,
    steps=10,
    lr=0.001,
    depth=2,
    branch_depth=2,
    ttt_adapt="trunk",
    arm="instance",
)
HLM_FILES = {
    0.1: "meta_lam_curve_hlm",
    0.3: "meta_lam_curve_hlm",
    1.0: "meta_endpoints_lam1",
    3.0: "meta_endpoints",
    10.0: "meta_lam_curve_hlm",
}
# Isolated cost of the inner loop relative to `joint`, from docs/21 section 5. The wall-clock
# `secs` column is contended across differently-loaded GPUs and is unusable across arms
# (section 10.2), so prediction 15A.4 is priced per INNER STEP, which is not contended.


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
        print(
            "NOT MERGED YET -- run ./scripts/exploratory/run_dmpnn_arch.sh <name> --merge first for:"
        )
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

    # ===================== docs/21 section 15: the K axis, and the lambda peak elsewhere ========
    print(f"\n\n{'=' * 26} docs/21 §15A: the inner-loop budget at lambda = 1 {'=' * 26}")
    kd, kg = {}, {}
    for k, f in sorted(K_FILES.items()):
        m = cells(f, "aqsoldb", "meta", 1.0)
        j = cells(f, "aqsoldb", "joint", 1.0)
        # Each file trains ONE K (resolved_meta_steps refuses a swept `steps`), so the file
        # identifies K; the assert keeps a mislabelled file from being read as another K.
        bad = [r for r in m if r.get("meta_steps") not in (None, k)]
        if bad:
            print(
                f"  K={k}: {f} holds meta_steps={sorted({r.get('meta_steps') for r in bad})}"
                f" -- WRONG FILE, not scored"
            )
            continue
        if not m or not j:
            print(f"  K={k:<3} (not present yet: meta={len(m)} joint={len(j)} cells)")
            continue
        kd[k] = paired(m, j, "gain_self")
        kg[k] = (pool(j, value_key="gain_self")["mean"], pool(m, value_key="gain_self")["mean"])
        print(
            f"  K={k:<3} joint {kg[k][0]:+6.2f}%  meta {kg[k][1]:+6.2f}%   lift "
            f"{kd[k]['mean']:+7.3f}  [{kd[k]['ci_lo']:+6.2f},{kd[k]['ci_hi']:+6.2f}]  "
            f"{kd[k]['n_pos']}/{kd[k]['n']} folds"
        )

    print(f"\n=== §15A Prediction 1: {PREDICTIONS_15A[1]} ===")
    v = kd[1]["mean"] if 1 in kd else float("nan")
    verdicts["15.1"] = _in(v, -0.2, 0.6) + (f" ({v:+.3f})" if np.isfinite(v) else "")
    print(f"  {verdicts['15.1']}")

    print(f"\n=== §15A Prediction 2: {PREDICTIONS_15A[2]} ===")
    v = kd[4]["mean"] if 4 in kd else float("nan")
    verdicts["15.2"] = _in(v, 0.4, 1.8) + (f" ({v:+.3f})" if np.isfinite(v) else "")
    print(f"  {verdicts['15.2']}")

    print(f"\n=== §15A Prediction 3: {PREDICTIONS_15A[3]} ===")
    if len(kd) < 3:
        verdicts["15.3"] = "PENDING"
    else:
        ks = sorted(kd)
        mono = all(kd[a]["mean"] <= kd[b]["mean"] for a, b in zip(ks, ks[1:], strict=False))
        best = max(ks, key=lambda k: kd[k]["mean"])
        verdicts["15.3"] = ("HELD" if mono else "FAILED") + (
            f" (argmax K={best}; " + ", ".join(f"K{k} {kd[k]['mean']:+.3f}" for k in ks) + ")"
        )
        print("  reading: FAILED with K=4 at or above K=10 is the USEFUL outcome -- it makes the")
        print("           recipe ~2.3x cheaper for the same effect (docs/22 recipe item 4).")
    print(f"  {verdicts['15.3']}")

    print(f"\n=== §15A Prediction 4: {PREDICTIONS_15A[4]} ===")
    if len(kd) < 3:
        verdicts["15.4"] = "PENDING"
    else:
        per = {k: kd[k]["mean"] / k for k in kd}
        for k in sorted(per):
            print(f"    K={k:<3} lift/step {per[k]:+.4f}")
        b = max(per, key=per.get)
        verdicts["15.4"] = ("HELD" if b == 4 else "FAILED") + f" (best K={b})"
    print(f"  {verdicts['15.4']}")

    print(f"\n\n{'=' * 24} docs/21 §15B: is the lambda peak general? (hlm_fang) {'=' * 24}")
    hd = {}
    for lam, f in sorted(HLM_FILES.items()):
        m, j = cells(f, "hlm_fang", "meta", lam), cells(f, "hlm_fang", "joint", lam)
        if not m or not j:
            print(f"  lam={lam:<5g} (not present yet: meta={len(m)} joint={len(j)} cells)")
            continue
        hd[lam] = paired(m, j, "gain_self")
        gj = pool(j, value_key="gain_self")["mean"]
        gm = pool(m, value_key="gain_self")["mean"]
        print(
            f"  lam={lam:<5g} joint {gj:+6.2f}%  meta {gm:+6.2f}%   lift {hd[lam]['mean']:+7.3f}"
            f"  [{hd[lam]['ci_lo']:+6.2f},{hd[lam]['ci_hi']:+6.2f}]  "
            f"{hd[lam]['n_pos']}/{hd[lam]['n']} folds   [{f}]"
        )
    print("  AqSolDB for comparison (§12.1): 0.1 +1.571 | 1 +1.767 | 3 +1.330 | 10 +0.420")

    print(f"\n=== §15B Prediction 1: {PREDICTIONS_15B[1]} ===")
    v = hd[10.0]["mean"] if 10.0 in hd else float("nan")
    verdicts["15.5"] = _in(v, -0.5, 0.8) + (f" ({v:+.3f})" if np.isfinite(v) else "")
    print(f"  {verdicts['15.5']}")
    if np.isfinite(v) and 1.0 in hd and v > hd[1.0]["mean"]:
        print("  !! lam=10 BEATS lam=1 -- the different-optima claim collapses (§15.2). Stop and")
        print("     revisit §12.1, §13 and §14's choice of weight before quoting anything.")

    print(f"\n=== §15B Prediction 2: {PREDICTIONS_15B[2]} ===")
    v = hd[0.3]["mean"] if 0.3 in hd else float("nan")
    verdicts["15.6"] = _in(v, 0.8, 2.6) + (f" ({v:+.3f})" if np.isfinite(v) else "")
    print(f"  {verdicts['15.6']}")

    print(f"\n=== §15B Prediction 3: {PREDICTIONS_15B[3]} ===")
    if len(hd) < 5:
        verdicts["15.7"] = f"PENDING ({len(hd)}/5 weights)"
    else:
        best = max(hd, key=lambda L: hd[L]["mean"])
        verdicts["15.7"] = ("HELD" if best == 1.0 else "FAILED") + f" (argmax lam={best:g})"
        if best < 1.0:
            print(
                "  reading: FAILED LOW means the claim is MIS-STATED, not wrong -- it should read"
            )
            print('           "meta wants lambda <= 1", and §14\'s +1.054 is then a LOWER bound.')
    print(f"  {verdicts['15.7']}")

    print(f"\n=== §15B Prediction 4: {PREDICTIONS_15B[4]} ===")
    if len(hd) < 5:
        verdicts["15.8"] = f"PENDING ({len(hd)}/5 weights)"
    else:
        xs = sorted(hd)
        ys = [hd[L]["mean"] for L in xs]
        top = ys.index(max(ys))
        uni = all(ys[i] <= ys[i + 1] for i in range(top)) and all(
            ys[i] >= ys[i + 1] for i in range(top, len(ys) - 1)
        )
        verdicts["15.8"] = (
            ("HELD" if uni else "FAILED")
            + " ("
            + ", ".join(f"{L:g}:{y:+.2f}" for L, y in zip(xs, ys, strict=True))
            + ")"
        )
    print(f"  {verdicts['15.8']}")

    # ===================== section 16: the SHARPER test both axes needed =======================
    # A per-lambda (or per-K) CI contains its own baseline's fold noise, so comparing two of them
    # by eye asks whether two noisy intervals overlap -- not whether the DIFFERENCE is resolved.
    # Pairing the two lifts on the same (split, seed) folds answers the second question, and on
    # the lambda axis it reverses the verdict a nominal argmax suggests (docs/21 §16.2).
    def _lift_by_fold(name, ep, lam):
        m = {_pkey(r): r for r in cells(name, ep, "meta", lam)}
        j = {_pkey(r): r for r in cells(name, ep, "joint", lam)}
        return {u: m[u]["gain_self"] - j[u]["gain_self"] for u in sorted(set(m) & set(j))}

    def _pairdiff(a, b, label):
        both = sorted(set(a) & set(b))
        if len(both) < 2:
            print(f"  {label:<38} (needs 2+ shared folds, have {len(both)})")
            return
        d = np.array([a[u] - b[u] for u in both], dtype=float)
        lo, hi = cluster_bootstrap_ci(d, [str(u) for u in both])
        res = "resolved" if (lo > 0 or hi < 0) else "NOT resolved"
        print(
            f"  {label:<38}{d.mean():+8.3f}  [{lo:+7.3f},{hi:+7.3f}]  "
            f"{int((d > 0).sum())}/{len(d)}  {res}"
        )

    print(f"\n\n{'=' * 22} docs/21 §16: is each ordering RESOLVED, paired per fold? {'=' * 22}")
    KL = {k: _lift_by_fold(f, "aqsoldb", 1.0) for k, f in sorted(K_FILES.items())}
    if all(KL.values()):
        print("  §16.1 the K axis (AqSolDB, lambda=1):")
        _pairdiff(KL[10], KL[4], "lift(K=10) - lift(K=4)")
        _pairdiff(KL[4], KL[1], "lift(K=4)  - lift(K=1)")
        _pairdiff(KL[10], KL[1], "lift(K=10) - lift(K=1)")

    HL = {lam: _lift_by_fold(f, "hlm_fang", lam) for lam, f in sorted(HLM_FILES.items())}
    if all(HL.values()):
        print("\n  §16.2 the lambda axis (hlm_fang), where the nominal argmax is lambda=0.1:")
        _pairdiff(HL[0.1], HL[1.0], "lift(0.1) - lift(1)")
        _pairdiff(HL[0.1], HL[0.3], "lift(0.1) - lift(0.3)")
        _pairdiff(HL[0.3], HL[1.0], "lift(0.3) - lift(1)  [the 'dip']")
        _pairdiff(HL[1.0], HL[3.0], "lift(1)   - lift(3)")
        _pairdiff(HL[3.0], HL[10.0], "lift(3)   - lift(10)")
        print(
            "  => flat over lambda in [0.1, 1], falling off ABOVE 1. The argmax inside the\n"
            "     plateau is NOT resolved, and AqSolDB's same comparison points the other way,\n"
            "     so §15B predictions 3-4 failed because an ARGMAX is a point claim (§16.2)."
        )

    # ========================= docs/21 section 17: the transport run ===========================
    T = A.get("meta_transport", {})
    if T:
        print(f"\n\n{'=' * 24} docs/21 §17: TRANSPORT -- test folds, seeds 0-4 {'=' * 24}")

        # The determinism gate, FIRST. The MLP path is deterministic, so this arm's own `joint`
        # cells must reproduce `paper_main_full`/`paper_adme_full`'s existing 270 exactly. This is
        # section 13's check run against the actual baseline a manuscript sentence rests on.
        paper = {}
        for f in ("paper_main_full", "paper_adme_full"):
            for r in load(f):
                if all(r.get(k) == v for k, v in PAPER_JOINT.items()):
                    paper[(r["endpoint"], r["split"], r["seed"], r["aux"])] = r
        mine = {
            (r["endpoint"], r["split"], r["seed"], r["aux"]): r
            for r in load("meta_transport")
            if r["regime"] == "joint" and r["aux_weight"] == 1.0
        }
        shared = sorted(set(paper) & set(mine))
        if shared:
            wb = max(abs(paper[u]["base_mae"] - mine[u]["base_mae"]) for u in shared)
            wd = max(abs(paper[u]["delta_mae"] - mine[u]["delta_mae"]) for u in shared)
            ok = wb == 0.0 and wd == 0.0
            print(
                f"  determinism gate vs paper_main_full/paper_adme_full ({len(shared)} joint "
                f"cells): max |d base_mae| {wb:.3e}, max |d delta_mae| {wd:.3e}\n  -> "
                + ("EXACT" if ok else "DIFFERS -- investigate before reading anything below")
            )
        else:
            print("  determinism gate: no shared joint cells yet (arm still running)")

        eps_t = sorted({k[0] for k in T})
        per_t, am, aj = {}, [], []
        print(f"\n  {'endpoint':<22}{'joint':>9}{'meta':>9}{'lift':>9}{'CI':>20}{'folds':>7}")
        for ep in eps_t:
            m, j = (
                cells("meta_transport", ep, "meta", 1.0),
                cells("meta_transport", ep, "joint", 1.0),
            )
            if not m or not j:
                continue
            per_t[ep] = paired(m, j, "gain_self")
            am += m
            aj += j
            d = per_t[ep]
            print(
                f"  {ep:<22}{pool(j, value_key='gain_self')['mean']:>+9.2f}"
                f"{pool(m, value_key='gain_self')['mean']:>+9.2f}{d['mean']:>+9.3f}"
                f"   [{d['ci_lo']:+6.2f},{d['ci_hi']:+6.2f}]{f'{d[chr(110) + chr(95) + chr(112) + chr(111) + chr(115)]}/{d[chr(110)]}':>7}"
            )
        d1 = paired(am, aj, "gain_self") if am and aj else {"n": 0, "mean": float("nan")}

        print(f"\n=== §17 Prediction 1: {PREDICTIONS_17[1]} ===")
        if d1["n"]:
            _p("POOLED over nine endpoints (TEST folds)", d1)
        verdicts["17.1"] = _in(d1["mean"], 0.6, 1.6) + (
            f" ({d1['mean']:+.3f})" if np.isfinite(d1["mean"]) else ""
        )
        print(f"  {verdicts['17.1']}")
        print(
            "  for reference: val-fold +1.054 [+0.778, +1.333]; §14.3 regression predicted +1.080"
        )

        print(f"\n=== §17 Prediction 2: {PREDICTIONS_17[2]} ===")
        npos = sum(1 for d in per_t.values() if np.isfinite(d["mean"]) and d["mean"] > 0)
        verdicts["17.2"] = (
            "PENDING" if len(per_t) < 9 else ("HELD" if npos >= 6 else "FAILED")
        ) + f" ({npos}/{len(per_t)} endpoints positive)"
        print(f"  {verdicts['17.2']}")

        print(f"\n=== §17 Prediction 3: {PREDICTIONS_17[3]} ===")
        # arms() filters to clogp, so the null_random OBJECTIVE arm is re-read from the file.
        nm = [
            r for r in load("meta_transport") if r["regime"] == "meta" and r["aux"] == "null_random"
        ]
        nj = [
            r
            for r in load("meta_transport")
            if r["regime"] == "joint" and r["aux"] == "null_random"
        ]
        dn = paired(nm, nj, "gain_self") if nm and nj else {"n": 0, "mean": float("nan")}
        if dn["n"]:
            _p("null_random as the OBJECTIVE, pooled", dn)
        verdicts["17.3"] = _in(dn["mean"], -0.5, 0.5) + (
            f" ({dn['mean']:+.3f})" if np.isfinite(dn["mean"]) else ""
        )
        print(f"  {verdicts['17.3']}")
        print(
            "  reading: HELD = the specificity result of §12.1 replicates at the paper's protocol"
        )
        print("           (val-fold was -0.037 [-0.166, +0.086]).")
        print(
            "           FAILED HIGH = the lift is NOT alignment, and nothing else here may be quoted."
        )

        print(f"\n=== §17 Prediction 4: {PREDICTIONS_17[4]} ===")
        vs = []
        for ep in NO_ALIGNMENT:
            d = per_t.get(ep)
            if d is None:
                vs.append("PENDING")
                continue
            vs.append(_in(d["mean"], -1.0, 1.0))
            _p(f"{ep}", d)
        verdicts["17.4"] = f"{_roll(vs)} ({', '.join(vs) if vs else 'none'})"
        print(f"  {verdicts['17.4']}")

        print(f"\n=== §17 Prediction 5: {PREDICTIONS_17[5]} ===")
        # Computed here from the same file section 13 reads, rather than reusing that block's
        # local, so prediction 5 does not depend on whether section 13 happened to run.
        pv = []
        for e in eps_t:
            mv = cells("meta_endpoints_lam1", e, "meta", 1.0)
            jv = cells("meta_endpoints_lam1", e, "joint", 1.0)
            if e in per_t and mv and jv:
                pv.append((paired(mv, jv, "gain_self")["mean"], per_t[e]["mean"]))
        if len(pv) >= 5:
            from scipy import stats as _ss

            rho = _ss.spearmanr([x[0] for x in pv], [x[1] for x in pv])
            print(f"  Spearman over {len(pv)} endpoints: rho {rho[0]:+.3f} (p={rho[1]:.4f})")
            verdicts["17.5"] = _in(rho[0], 0.5, 1.0) + f" (rho {rho[0]:+.3f})"
        else:
            verdicts["17.5"] = f"PENDING ({len(pv)}/9 endpoints paired)"
        print(f"  {verdicts['17.5']}")

    # ==================== docs/21 section 18: where the plateau ends ===========================
    E = A.get("meta_lam_edge", {})
    if E:
        print(f"\n\n{'=' * 24} docs/21 §18: where meta's lambda plateau ends {'=' * 24}")
        ed = {}
        for lam in (0.01, 0.03):
            m, j = (
                cells("meta_lam_edge", "aqsoldb", "meta", lam),
                cells("meta_lam_edge", "aqsoldb", "joint", lam),
            )
            if not m or not j:
                print(f"  lam={lam:<5g} (not present yet)")
                continue
            ed[lam] = paired(m, j, "gain_self")
            drift = float(np.mean([r["aux_loss_val"] / r["aux_floor_val"] for r in m]))
            print(
                f"  lam={lam:<5g} joint {pool(j, value_key='gain_self')['mean']:+6.2f}%  "
                f"meta {pool(m, value_key='gain_self')['mean']:+6.2f}%   lift {ed[lam]['mean']:+7.3f}"
                f"  [{ed[lam]['ci_lo']:+6.2f},{ed[lam]['ci_hi']:+6.2f}]  "
                f"{ed[lam]['n_pos']}/{ed[lam]['n']}   aux/floor {drift:.3f}"
            )
            ed[lam]["drift"] = drift
        print(
            "  the rest of the AqSolDB curve: 0 -1.278 (§9.3) | 0.1 +1.571 | 1 +1.767 | "
            "3 +1.330 | 10 +0.420"
        )

        print(f"\n=== §18 Prediction 1: {PREDICTIONS_18[1]} ===")
        v = ed[0.03]["mean"] if 0.03 in ed else float("nan")
        verdicts["18.1"] = _in(v, 0.5, 2.0) + (f" ({v:+.3f})" if np.isfinite(v) else "")
        print(f"  {verdicts['18.1']}")

        print(f"\n=== §18 Prediction 2: {PREDICTIONS_18[2]} ===")
        v = ed[0.01]["mean"] if 0.01 in ed else float("nan")
        verdicts["18.2"] = _in(v, -1.5, 1.5) + (f" ({v:+.3f})" if np.isfinite(v) else "")
        print(f"  {verdicts['18.2']}")

        print(f"\n=== §18 Prediction 3: {PREDICTIONS_18[3]} ===")
        # lambda = 0.1 lives in meta_select_k10 (meta) + meta_select_joint01 (joint), the only
        # place that pair exists; both are aqsoldb, K=10, val, same aux_tasks.
        l01 = {
            _pkey(r): r
            for r in load("meta_select_k10")
            if r["regime"] == "meta"
            and r["aux_weight"] == 0.1
            and r["aux"] == "clogp"
            and r["steps"] == 10
        }
        j01 = {
            _pkey(r): r
            for r in load("meta_select_joint01")
            if r["regime"] == "joint"
            and r["aux_weight"] == 0.1
            and r["aux"] == "clogp"
            and r["steps"] == 10
        }
        lift_01 = {
            u: l01[u]["gain_self"] - j01[u]["gain_self"] for u in sorted(set(l01) & set(j01))
        }
        if 0.01 in ed and lift_01:
            lift_001 = _lift_by_fold("meta_lam_edge", "aqsoldb", 0.01)
            _pairdiff(lift_01, lift_001, "lift(0.1) - lift(0.01)")
            both = sorted(set(lift_01) & set(lift_001))
            dv = float(np.mean([lift_01[u] - lift_001[u] for u in both])) if both else float("nan")
            verdicts["18.3"] = _in(dv, 0.0, 3.0) + (f" ({dv:+.3f})" if np.isfinite(dv) else "")
        else:
            verdicts["18.3"] = "PENDING"
        print(f"  {verdicts['18.3']}")

        print(f"\n=== §18 Prediction 4: {PREDICTIONS_18[4]} ===")
        v = ed[0.01].get("drift", float("nan")) if 0.01 in ed else float("nan")
        verdicts["18.4"] = _in(v, 0.30, 0.70) + (f" ({v:.3f})" if np.isfinite(v) else "")
        print(f"  {verdicts['18.4']}")
        print("  lam=1 is 0.272 and lam=0 is 0.678 (§9.3): this tests the trunk-anchor mechanism.")

    # ===================== section 19: the check none of the predictions made ==================
    # G_self = -100*delta_mae/base_mae is normalized by EACH ARM'S OWN base. Two arms whose trunks
    # differ therefore have different denominators, so a worse-trained trunk with more headroom can
    # post a LARGER relative gain while ending at a WORSE absolute error. That is not hypothetical:
    # on the lambda axis it inverts the ranking outright (docs/21 §19.5) -- meta's base is 4.8%
    # worse than joint's at lambda=0.01, where the relative lift is +1.664 and the adapted MAE is
    # 0.0254 WORSE. Select on the adapted MAE; keep G_self as the diagnostic it is. This is the
    # delta-MAE analogue of CLAUDE.md's rule about never comparing a raw cosine across trunks.
    def _adapted_delta(mcells, jcells, ep=None):
        """Paired (meta - joint) post-TTT MAE and its clustered CI, on the shared folds."""
        m = {_pkey(r): r for r in mcells}
        j = {_pkey(r): r for r in jcells}
        sh = sorted(set(m) & set(j))
        if len(sh) < 2:
            return None
        ad = lambda r: r["base_mae"] + r["delta_mae"]  # noqa: E731
        d = np.array([ad(m[u]) - ad(j[u]) for u in sh], dtype=float)
        lo, hi = cluster_bootstrap_ci(d, [str(u) for u in sh])
        rel = np.array([100.0 * (ad(m[u]) - ad(j[u])) / ad(j[u]) for u in sh], dtype=float)
        return dict(
            n=len(sh),
            d=d.mean(),
            lo=lo,
            hi=hi,
            rel=rel.mean(),
            jb=float(np.mean([j[u]["base_mae"] for u in sh])),
            mb=float(np.mean([m[u]["base_mae"] for u in sh])),
            ja=float(np.mean([ad(j[u]) for u in sh])),
            ma=float(np.mean([ad(m[u]) for u in sh])),
            verdict=("meta LOWER" if hi < 0 else "joint lower" if lo > 0 else "not resolved"),
            keys=[f"{ep}|{u}" for u in sh],
            rels=rel,
        )

    print(f"\n\n{'=' * 18} docs/21 §19: does the gain survive in ABSOLUTE error? {'=' * 18}")
    T = A.get("meta_transport", {})
    if T:
        print("  §19.3 transport (test folds, seeds 0-4): post-TTT MAE, meta - joint, paired")
        print(
            f"  {'endpoint':<22}{'n':>4}{'j base':>9}{'m base':>9}{'j adapt':>10}"
            f"{'m adapt':>10}{'rel %':>8}{'d adapt':>10}{'[ CI ]':>21}  verdict"
        )
        rels, keys = [], []
        for ep in sorted({k[0] for k in T}):
            r = _adapted_delta(T.get((ep, "meta", 1.0), []), T.get((ep, "joint", 1.0), []), ep=ep)
            if not r:
                continue
            print(
                f"  {ep:<22}{r['n']:>4d}{r['jb']:>9.4f}{r['mb']:>9.4f}{r['ja']:>10.4f}"
                f"{r['ma']:>10.4f}{r['rel']:>+8.2f}{r['d']:>+10.4f}"
                f"  [{r['lo']:+8.4f},{r['hi']:+8.4f}]  {r['verdict']}"
            )
            rels += list(r["rels"])
            keys += r["keys"]
        if rels:
            rels = np.array(rels, dtype=float)
            lo, hi = cluster_bootstrap_ci(rels, keys)
            print(
                f"\n  POOLED relative change in adapted MAE over {len(rels)} folds: "
                f"{rels.mean():+.3f}%  [{lo:+.3f}, {hi:+.3f}]   "
                f"{int((rels < 0).sum())}/{len(rels)} folds lower"
            )
            print(
                "  => the +0.907 G_self lift of §17.1 is a real ~0.9% lower absolute error, and the"
                "\n     bases are near-identical, so at lambda=1 it is NOT a handicap being undone."
            )

    # The same question along lambda, where it inverts the ranking (§19.5).
    LAM_SRC = {
        0.01: ("meta_lam_edge", "meta_lam_edge"),
        0.03: ("meta_lam_edge", "meta_lam_edge"),
        0.1: ("meta_select_k10", "meta_select_joint01"),
        1.0: ("meta_endpoints_lam1", "meta_endpoints_lam1"),
        3.0: ("meta_lam_curve", "meta_lam_curve"),
        10.0: ("meta_lam_curve", "meta_lam_curve"),
    }
    rows = []
    for lam, (mf, jf) in sorted(LAM_SRC.items()):
        # NOT `cells()`: that indexes `A`, which is built only for `FILES`, and the lambda=0.1
        # pair lives in `meta_select_k10` / `meta_select_joint01`, which are not in it. Filter the
        # raw load the way the section 18 block does.
        def _lam_sel(name, reg, lam=lam):
            return [
                r
                for r in load(name)
                if r["endpoint"] == "aqsoldb"
                and r["regime"] == reg
                and r["aux_weight"] == lam
                and r["aux"] == "clogp"
                and r["steps"] == 10
            ]

        mc, jc = _lam_sel(mf, "meta"), _lam_sel(jf, "joint")
        r = _adapted_delta(mc, jc, ep="aqsoldb")
        if r:
            rows.append((lam, r))
    if rows:
        print("\n  §19.5 the same question along lambda (AqSolDB, K=10, val) -- it INVERTS:")
        print(
            f"  {'lam':>6}{'n':>4}{'j base':>9}{'m base':>9}{'j adapt':>10}{'m adapt':>10}"
            f"{'d adapt':>10}{'[ CI ]':>21}  verdict"
        )
        for lam, r in rows:
            print(
                f"  {lam:>6g}{r['n']:>4d}{r['jb']:>9.4f}{r['mb']:>9.4f}{r['ja']:>10.4f}"
                f"{r['ma']:>10.4f}{r['d']:>+10.4f}  [{r['lo']:+8.4f},{r['hi']:+8.4f}]"
                f"  {r['verdict']}"
            )
        best = min(rows, key=lambda kv: kv[1]["d"])[0]
        print(
            f"  => in ADAPTED MAE the lambda argmin is {best:g}, not the G_self plateau's left end."
            "\n     At lambda=0.01 the SIGN REVERSES (+0.0254) on a 4.8% worse base: G_self made the"
            "\n     peak, not lambda. A per-arm-normalized gain is a diagnostic, NOT a selection"
            "\n     criterion across arms whose bases differ (docs/21 §19.5)."
        )

    # ============ section 19.9: is the advantage robust to joint's OWN lambda choice? ==========
    # Sections 17 and 19.3 compare the two regimes at MATCHED lambda=1, which answers the mechanism
    # question (does the inner loop help, holding the loss fixed?) and is the paper's own recipe.
    # It does NOT answer the practical one, because the paper runs `joint` at four lambdas and
    # `joint`'s adapted MAE improves with lambda. Comparing against each lambda separately avoids
    # selecting joint's lambda on the test fold. This was not pre-registered; it is the check a
    # reviewer would ask for, and it narrows the claim (docs/21 §19.9).
    def _adapted(r):
        return r["base_mae"] + r["delta_mae"]

    def _cellkey(r):
        return (r["endpoint"], r["split"], r["seed"])

    def _grab(rows, reg, lam):
        return {
            _cellkey(r): r
            for r in rows
            if r.get("regime") == reg
            and r.get("aux_weight") == lam
            and r.get("aux") == "clogp"
            and not r.get("skip_reason")
            # PAPER_JOINT pins BOTH `regime` and `aux_weight`; this helper varies both, so drop
            # them from the fixed set or every lambda but 1.0 is silently filtered out (it was).
            and all(
                r.get(f) == v for f, v in PAPER_JOINT.items() if f not in ("regime", "aux_weight")
            )
        }

    meta1 = _grab(load("meta_transport"), "meta", 1.0)
    if meta1:
        paper_rows = [r for f in ("paper_main_full", "paper_adme_full") for r in load(f)]
        lams = sorted({r.get("aux_weight") for r in paper_rows if r.get("regime") == "joint"})
        print(
            f"\n\n{'=' * 14} docs/21 §19.9: robust to joint's OWN lambda? {'=' * 14}\n"
            "  meta(lambda=1) vs joint at EACH lambda the paper runs -- test folds, adapted MAE"
        )
        print(
            f"  {'joint lam':>10}{'n':>5}{'joint adapt':>13}{'meta adapt':>12}"
            f"{'rel %':>9}{'[ CI ]':>21}  verdict"
        )
        verdict_by_lam = {}
        for lam in lams:
            j = _grab(paper_rows, "joint", lam)
            sh = sorted(set(j) & set(meta1))
            if not sh:
                continue
            rel = np.array(
                [100.0 * (_adapted(meta1[u]) - _adapted(j[u])) / _adapted(j[u]) for u in sh]
            )
            lo, hi = cluster_bootstrap_ci(rel, ["|".join(map(str, u)) for u in sh])
            v = "meta LOWER" if hi < 0 else "joint lower" if lo > 0 else "not resolved"
            verdict_by_lam[lam] = v
            print(
                f"  {lam:>10g}{len(sh):>5d}{np.mean([_adapted(j[u]) for u in sh]):>13.4f}"
                f"{np.mean([_adapted(meta1[u]) for u in sh]):>12.4f}{rel.mean():>+9.3f}"
                f"  [{lo:+8.3f},{hi:+8.3f}]  {v}"
            )
        won = [f"{k:g}" for k, v in verdict_by_lam.items() if v == "meta LOWER"]
        nr = [f"{k:g}" for k, v in verdict_by_lam.items() if v == "not resolved"]
        print(
            f"  => resolved in meta's favour against lambda in {{{', '.join(won)}}}; "
            f"NOT resolved against {{{', '.join(nr)}}}."
            "\n     So the matched-lambda lift answers the MECHANISM question, and the practical"
            "\n     claim 'use meta instead of joint' is NOT established against a lambda-tuned"
            "\n     joint: retuning joint's aux weight buys about as much (docs/21 §19.9)."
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
