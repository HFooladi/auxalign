"""Score the meta-training selection stage against `docs/21` §6's six registered predictions.

    uv run python scripts/exploratory/meta_select.py

The six predictions were written down BEFORE this ran and are reproduced here verbatim in
`PREDICTIONS`, so the scoring cannot quietly drift toward whatever the numbers turned out to be.
Each is an **interval**, not a one-sided threshold: `docs/19` §11.1 registered two predictions that
were unfalsifiable for exactly that reason -- "Spearman <= 0" was satisfied by -0.176 while meaning
*no relationship at all*.

WHAT IS COMPARED. The meta arms live in three files (one per inner-loop budget K, because
`meta_steps` changes the trunk at identical key fields), the `probe`/`joint` reference in a fourth.
A meta arm at `meta_steps = K` is read against the joint arm at TTT `steps = K` -- matched by
construction, since each K file pins `steps: [K]`. MolTTT's screen is the evidence that this
matters: the same checkpoints scored -0.097 against the trained-for inner loop and +0.039 against
the default one.

THREE SETTLING ARMS were added after the selection stage, from the literature review in `docs/22`
section 4, and are scored in sections 7-10 BELOW the six registered predictions rather than folded
into them. The predictions were registered against the arms that existed when they were written;
rescoring them against arms chosen after seeing the result would be exactly the drift the verbatim
`PREDICTIONS` block exists to prevent. So prediction 1 still reads against joint at lambda = 1.0,
and the matched baseline gets its own section.

CLUSTERING. `stats.pooled.pool` resamples trunks, and under `TRUNK_SEES_AUX` a meta trunk is one
per objective, so the 9 cells of an arm (3 splits x 3 seeds) are 9 clusters. Arm-vs-arm differences
are additionally reported PAIRED at matched (split, seed), which is the tighter and more honest
comparison: the two arms share the fold, the molecules and the seed, so the fold-to-fold variance
that dominates a 9-cell pool cancels.

NOTHING HERE IS A PAPER NUMBER. This is the selection stage on AqSolDB's VALIDATION folds
(`eval_fold: val`), which is allowed to search; the gate belongs on a transport run.
"""

import json
from collections import defaultdict

import numpy as np

from auxalign.stats.clustered import cluster_bootstrap_ci
from auxalign.stats.pooled import pool

STEM = "results/meta_select_"
KS = (1, 4, 10)
LAMS = (0.0, 0.1)

# The settling runs, as `file stem -> (variant tag, meta_steps)`. THE TAG IS LOAD-BEARING:
# `refit_aux_head` and `meta_warm_start` are deliberately NOT key fields (adding either to
# `SUN_KEY_FIELDS` would raise `KeyError` on every legacy row -- CLAUDE.md), so a
# `meta_select_k10_warm` row carries the same `(regime, aux_weight, steps, aux)` as a
# `meta_select_k10` row and the two arms would silently merge into one 18-cell pool without it.
# `joint01` needs no tag of its own -- `aux_weight = 0.1` under `regime = joint` is already unique
# -- but it is listed here so its curve file is read for the epoch counts.
VARIANTS = {
    "joint01": ("", None),
    "k10_refit": ("refit", 10),
    "k10_warm": ("warm", 10),
    # `meta` at lambda = 1 needs no tag either: no other file holds a meta row at that weight.
    "k10_lam1": ("", 10),
}

# Every curve file, as `(stem, variant, meta_steps)`. `meta_steps` is not written on curve rows,
# so it is supplied here and `_ekey` sees it exactly as a cell row carries it.
CURVE_FILES = (
    [("base", "", None)]
    + [(f"k{k}", "", k) for k in KS]
    + [(n, v, ms) for n, (v, ms) in VARIANTS.items()]
)

# Verbatim from `docs/21` §6, which was committed before the sweep ran (b74a95e).
PREDICTIONS = {
    1: "G_self for meta at matched K exceeds joint's by +1 to +15 points",
    2: "meta's un-adapted val MAE sits within [-2%, +8%] of joint's",
    3: "frac of folds with positive mean_cosine rises +5 to +25 points over joint, the signed "
    "pooled mean_cosine rises, and |cos| stays within +-50%",
    4: "the best K is 4 or 10, not 1",
    5: "|lambda=0.1 minus lambda=0| is within 2 points of gain",
    6: "the `null_random` floor stays within +-1.5% G_self",
}


def _load(name, var="", missing_ok=False):
    rows = []
    try:
        f = open(f"{STEM}{name}.jsonl")
    except FileNotFoundError:
        if missing_ok:
            return rows
        raise
    for line in f:
        r = json.loads(line)
        if r.get("skip_reason"):
            continue
        r["gain_self"] = -100.0 * r["delta_mae"] / r["base_mae"]
        r["abs_cosine"] = abs(r["mean_cosine"])
        r["pos_cosine"] = 100.0 * float(r["mean_cosine"] > 0)
        # `aux_loss_val / aux_floor_val`: how well the auxiliary head actually predicts cLogP,
        # as a fraction of its own trivial-predictor floor. This is the quantity the head-drift
        # diagnosis in `docs/21` section 7 rests on, so it is computed here rather than by eye.
        fl = r.get("aux_floor_val")
        r["aux_frac_floor"] = r["aux_loss_val"] / fl if fl else float("nan")
        r["_var"] = var
        rows.append(r)
    f.close()
    return rows


def _ekey(r):
    """A trunk's identity for joining a cell row to its curve rows: everything but the TTT axes."""
    return tuple(
        r.get(k) for k in ("endpoint", "split", "encoder", "aux", "regime", "aux_weight", "seed")
    ) + (r.get("meta_steps"),)


def epochs_per_trunk():
    """`(kept epoch, epochs run)` per trunk, read from the curve files.

    The cell rows carry neither, and `secs` cannot be read without the epoch count (see the cost
    block). `meta_steps` joins the key because three meta files hold three different trunks at
    otherwise identical fields.
    """
    out = {}
    for name, var, ms in CURVE_FILES:
        try:
            f = open(f"{STEM}{name}_curves.jsonl")
        except FileNotFoundError:
            continue
        with f:
            per = defaultdict(list)
            for line in f:
                r = json.loads(line)
                # The curve writer records `aux: ""` under probe -- one trunk serves every task --
                # so a probe cell's own `aux` must be dropped to find its curve.
                per[(var,) + _ekey({**r, "meta_steps": ms})].append(r)
            for key, rows in per.items():
                best = next((x["epoch"] for x in rows if x.get("is_best")), rows[-1]["epoch"])
                out[key] = (best, len(rows))
                if key[4] == "":  # probe: register it under every aux name a cell may carry
                    for aux in ("clogp", "null_random"):
                        out[key[:4] + (aux,) + key[5:]] = (best, len(rows))
    return out


def _ckey(r):
    """A cell row's key into `epochs_per_trunk`, variant tag included."""
    return (r.get("_var", ""),) + _ekey(r)


def arms():
    """Every arm as `(regime, lam, K, aux, variant) -> [9 cells]`, from all seven files."""
    out = defaultdict(list)
    for r in _load("base"):
        out[(r["regime"], r["aux_weight"], r["steps"], r["aux"], "")].append(r)
    for k in KS:
        for r in _load(f"k{k}"):
            out[("meta", r["aux_weight"], r["steps"], r["aux"], "")].append(r)
    for name, (var, _) in VARIANTS.items():
        for r in _load(name, var, missing_ok=True):
            out[(r["regime"], r["aux_weight"], r["steps"], r["aux"], var)].append(r)
    return dict(out)


def _pkey(r):
    """A cell's pairing identity: the fold it was scored on.

    `endpoint` IS LOAD-BEARING even though every arm in `meta_select.py` is AqSolDB-only. Without
    it, pooling across endpoints collapses onto 9 (split, seed) keys and the dict comprehension
    below keeps only the LAST endpoint's rows -- so a three-endpoint pool silently reports one
    endpoint's number, with its CI and its fold count. That is exactly what
    `scripts/exploratory/meta_followups.py` prediction 5 printed on 2026-11-26 before this was fixed: a
    "pooled over the three endpoints" line identical to `lipophilicity`'s, down to the 7/9.
    """
    return (r.get("endpoint"), r["split"], r["seed"])


def paired(a, b, key):
    """`mean(a - b)` over cells matched on (endpoint, split, seed), with a bootstrap CI.

    Each pair is its own cluster -- the fold is shared between the two arms, so there is nothing
    left to cluster BY, and the pairing is what removes the fold variance.
    """
    ia = {_pkey(r): r for r in a}
    ib = {_pkey(r): r for r in b}
    both = sorted(set(ia) & set(ib))
    if not both:
        return {"n": 0, "mean": float("nan"), "ci_lo": float("nan"), "ci_hi": float("nan")}
    d = np.array([ia[u][key] - ib[u][key] for u in both], dtype=float)
    lo, hi = cluster_bootstrap_ci(d, [str(u) for u in both])
    return {
        "n": len(d),
        "mean": float(d.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "n_pos": int((d > 0).sum()),
    }


def _p(label, d, unit="%"):
    print(
        f"  {label:<44s} {d['mean']:+8.3f}{unit}  [{d['ci_lo']:+7.3f}, {d['ci_hi']:+7.3f}]"
        + (f"  {d.get('n_pos', '')}/{d['n']} positive" if "n_pos" in d else f"  n={d['n_cells']}")
    )


def main() -> int:
    A = arms()
    verdicts = {}

    def arm(regime, lam, k, aux="clogp", var=""):
        return A[(regime, lam, k, aux, var)]

    # ---------------------------------------------------------------- the arms, as measured ----
    # `floor x` is |cos| divided by the |cos| of the SAME arm's `null_random` cells. CLAUDE.md:
    # "never threshold on an absolute cosine magnitude (it is gating a nuisance parameter -- use
    # separation from the `null_random` floor measured in the same run)". It is load-bearing here
    # rather than decorative: meta at lambda = 0 raises its own floor's |cos| by 15x over probe's,
    # so a bare |cos| comparison across regimes credits that inflation as alignment.
    print("=== Arms (AqSolDB validation folds, 3 splits x 3 seeds = 9 cells each) ===")
    print(
        f"{'regime':>6} {'var':>5} {'lam':>4} {'K':>3} {'aux':>12} {'n':>3} {'G_self':>9} "
        f"{'[ CI ]':>18} {'base MAE':>9} {'cos':>8} {'|cos|':>7} {'floor x':>8} {'cos>0':>6} "
        f"{'aux/fl':>7}"
    )
    for key in sorted(A, key=lambda k: (k[3], k[0], k[4], k[2], k[1])):
        regime, lam, k, aux, var = key
        c = A[key]
        g, b = pool(c, value_key="gain_self"), pool(c, value_key="base_mae")
        cs, ca = pool(c, value_key="mean_cosine"), pool(c, value_key="abs_cosine")
        pc = np.mean([r["pos_cosine"] for r in c])
        fl = A.get((regime, lam, k, "null_random", var))
        ratio = ca["mean"] / pool(fl, value_key="abs_cosine")["mean"] if fl else float("nan")
        af = pool(c, value_key="aux_frac_floor")["mean"]
        print(
            f"{regime:>6} {var or '-':>5} {lam:>4g} {k:>3d} {aux:>12} {len(c):>3d} "
            f"{g['mean']:>+8.2f}% [{g['ci_lo']:>+7.2f},{g['ci_hi']:>+7.2f}] {b['mean']:>9.4f} "
            f"{cs['mean']:>+8.4f} {ca['mean']:>7.4f} {ratio:>7.1f}x {pc:>5.0f}% {af:>7.3f}"
        )

    # Cost and the epoch budget, both registered as risks in section 6.
    #
    # `secs` is WALL CLOCK FOR THE WHOLE FIT, so it conflates the per-epoch cost of the inner loop
    # with however many epochs early stopping happened to run -- and those differ by 2x across
    # these arms. Dividing by the epochs actually run is what isolates the inner loop's cost; the
    # raw column is kept beside it because it is the number that decides a GPU budget.
    #
    # AND IT IS CONTENDED, SO READ IT AS AN UPPER BOUND ON A BUSY CARD, NOT AS THE INNER LOOP'S
    # COST. All four configs ran concurrently on one GPU (3) because 0/1/2 were saturated, so each
    # arm's wall clock includes the others. The tell is in the table itself: K=10 at lambda=0.1
    # prints a LOWER s/epoch than K=4, which a longer inner loop cannot do. The isolated
    # measurement is `docs/21` section 5's (1.3x / 3.3x / 7.7x for K = 1/4/10) and that is the one
    # to budget from.
    print("\n=== Cost and epoch budget (cap 60, patience 12; GPU CONTENDED -- see comment) ===")
    print(
        f"  {'arm':<18} {'secs':>8} {'epochs':>7} {'s/epoch':>8} {'x joint':>8} "
        f"{'kept':>5} {'at cap':>7}"
    )
    ep = epochs_per_trunk()

    def _cost(label, cells):
        sec = float(np.mean([r["secs"] for r in cells]))
        e = [ep.get(_ckey(r), (np.nan, np.nan)) for r in cells]
        n_ep = float(np.nanmean([x[1] for x in e]))
        kept = float(np.nanmean([x[0] for x in e]))
        at_cap = int(sum(x[1] >= 60 for x in e if np.isfinite(x[1])))
        return label, sec, n_ep, sec / n_ep, kept, at_cap

    jl, jsec, jep, jper, jkept, jcap = _cost("joint lam=1", arm("joint", 1.0, 1))
    rows_cost = [(jl, jsec, jep, jper, jkept, jcap), _cost("probe", arm("probe", 0.0, 1))]
    for k in KS:
        for lam in LAMS:
            rows_cost.append(_cost(f"meta K={k} lam={lam:g}", arm("meta", lam, k)))
    rows_cost.append(_cost("joint lam=0.1", arm("joint", 0.1, 10)))
    rows_cost.append(_cost("meta K=10 refit", arm("meta", 0.0, 10, var="refit")))
    rows_cost.append(_cost("meta K=10 warm15", arm("meta", 0.1, 10, var="warm")))
    if A.get(("meta", 1.0, 10, "clogp", "")):
        rows_cost.append(_cost("meta K=10 lam=1", arm("meta", 1.0, 10)))
    for label, sec, n_ep, per, kept, at_cap in rows_cost:
        print(
            f"  {label:<18} {sec:>8.1f} {n_ep:>7.1f} {per:>8.2f} {per / jper:>7.2f}x "
            f"{kept:>5.1f} {at_cap:>7d}"
        )

    # ------------------------------------------------------------------------ predictions ----
    print(f"\n=== Prediction 1: {PREDICTIONS[1]} ===")
    p1 = {}
    for k in KS:
        j = arm("joint", 1.0, k)
        for lam in LAMS:
            d = paired(arm("meta", lam, k), j, "gain_self")
            p1[(k, lam)] = d
            _p(f"K={k:<2d} meta(lam={lam:g}) - joint", d)
    best = max(p1.values(), key=lambda d: d["mean"])
    verdicts[1] = (
        "HELD" if 1.0 <= best["mean"] <= 15.0 else ("FAILED LOW" if best["mean"] < 1.0 else "ABOVE")
    )
    print(f"  best lift {best['mean']:+.3f} points -> {verdicts[1]}")

    print(f"\n=== Prediction 2: {PREDICTIONS[2]} ===")
    p2 = {}
    for k in KS:
        jb = pool(arm("joint", 1.0, k), value_key="base_mae")["mean"]
        for lam in LAMS:
            mb = pool(arm("meta", lam, k), value_key="base_mae")["mean"]
            rel = 100.0 * (mb - jb) / jb
            p2[(k, lam)] = rel
            print(
                f"  K={k:<2d} meta(lam={lam:g}) base MAE {mb:.4f} vs joint {jb:.4f}  {rel:+6.2f}%"
            )
    worst = max(p2.values())
    best2 = min(p2.values())
    verdicts[2] = "HELD" if -2.0 <= best2 and worst <= 8.0 else "FAILED"
    print(f"  range [{best2:+.2f}%, {worst:+.2f}%] vs registered [-2%, +8%] -> {verdicts[2]}")

    print(f"\n=== Prediction 3: {PREDICTIONS[3]} ===")
    p3 = {}
    for k in KS:
        j = arm("joint", 1.0, k)
        jp, jc, ja = (
            np.mean([r["pos_cosine"] for r in j]),
            pool(j, value_key="mean_cosine")["mean"],
            pool(j, value_key="abs_cosine")["mean"],
        )
        jr = ja / pool(arm("joint", 1.0, k, "null_random"), value_key="abs_cosine")["mean"]
        for lam in LAMS:
            m = arm("meta", lam, k)
            mp = np.mean([r["pos_cosine"] for r in m])
            mc = pool(m, value_key="mean_cosine")["mean"]
            ma = pool(m, value_key="abs_cosine")["mean"]
            p3[(k, lam)] = (mp - jp, mc - jc, 100.0 * (ma - ja) / ja)
            mr = ma / pool(arm("meta", lam, k, "null_random"), value_key="abs_cosine")["mean"]
            print(
                f"  K={k:<2d} lam={lam:g}  cos>0 {mp:>5.0f}% vs {jp:>5.0f}% ({mp - jp:+5.0f} pts)"
                f"   signed {mc:+.4f} vs {jc:+.4f}   |cos| {ma:.4f} vs {ja:.4f} "
                f"({100.0 * (ma - ja) / ja:+6.1f}%)   over own floor {mr:>5.1f}x vs {jr:>5.1f}x"
            )
    dp, dc, da = p3[max(p1, key=lambda u: p1[u]["mean"])]
    verdicts[3] = (
        "HELD" if (5.0 <= dp <= 25.0 and dc > 0 and abs(da) <= 50.0) else "FAILED"
    ) + f" at the best-gain cell (pts {dp:+.0f}, signed {dc:+.4f}, |cos| {da:+.1f}%)"
    print(f"  {verdicts[3]}")

    print(f"\n=== Prediction 4: {PREDICTIONS[4]} ===")
    byk = {k: max(p1[(k, lam)]["mean"] for lam in LAMS) for k in KS}
    for k in KS:
        print(f"  K={k:<2d} best lift over joint {byk[k]:+.3f} points")
    bestk = max(byk, key=byk.get)
    verdicts[4] = f"{'HELD' if bestk in (4, 10) else 'FAILED'} (argmax K = {bestk})"
    print(f"  {verdicts[4]}")

    print(f"\n=== Prediction 5: {PREDICTIONS[5]} ===")
    p5 = {}
    for k in KS:
        d = paired(arm("meta", 0.1, k), arm("meta", 0.0, k), "gain_self")
        p5[k] = d
        _p(f"K={k:<2d} lam=0.1 - lam=0", d)
    mx = max(abs(d["mean"]) for d in p5.values())
    verdicts[5] = f"{'HELD' if mx <= 2.0 else 'FAILED'} (max |effect| {mx:.3f} points)"
    print(f"  {verdicts[5]}")

    print(f"\n=== Prediction 6: {PREDICTIONS[6]} ===")
    fl = {}
    for k in KS:
        for lam in LAMS:
            f = pool(arm("meta", lam, k, "null_random"), value_key="gain_self")
            fl[(k, lam)] = f["mean"]
            print(
                f"  K={k:<2d} lam={lam:g}  null_random G_self {f['mean']:+7.3f}% "
                f"[{f['ci_lo']:+.3f},{f['ci_hi']:+.3f}]"
            )
    for k in KS:
        f = pool(arm("joint", 1.0, k, "null_random"), value_key="gain_self")
        print(f"  K={k:<2d} joint reference   null_random G_self {f['mean']:+7.3f}%")
    mxf = max(abs(v) for v in fl.values())
    verdicts[6] = f"{'HELD' if mxf <= 1.5 else 'FAILED'} (max |floor| {mxf:.3f}%)"
    print(f"  {verdicts[6]}")

    # ====================================================================================
    # The three settling arms. Scored BELOW the registered predictions, never folded into
    # them -- see the header. Each answers one question the selection stage left open.
    # ====================================================================================

    # Section 7. MT3's comparison, which is the one we were missing. Its JT baseline minimizes
    # EXACTLY the loss its meta arm does (L_CE + gamma * L_BYOL, gamma = 0.1) and differs only by
    # having no inner step; gamma = 0.1 is our lambda = 0.1 on the same term. `docs/21` section 7's
    # headline instead compared meta(lambda = 0.1) against joint(lambda = 1.0), moving the inner
    # loop and the auxiliary weight together, so it could not attribute its +0.76 to either.
    print("\n=== Section 7: the matched comparison -- meta(lam=0.1) - joint(lam=0.1) ===")
    s7 = {}
    for k in KS:
        d = paired(arm("meta", 0.1, k), arm("joint", 0.1, k), "gain_self")
        s7[k] = d
        _p(f"K={k:<2d} meta(lam=0.1) - joint(lam=0.1)", d)

    # Section 8. The headline, decomposed. Both differences are paired on the same 9 (split, seed)
    # cells, and a mean of differences is linear, so the two parts sum to the whole EXACTLY -- the
    # residual is printed as an arithmetic check, not as a finding.
    print("\n=== Section 8: decomposing the section-7 headline at K=10 ===")
    d_tot = paired(arm("meta", 0.1, 10), arm("joint", 1.0, 10), "gain_self")
    d_inner = paired(arm("meta", 0.1, 10), arm("joint", 0.1, 10), "gain_self")
    d_lam = paired(arm("joint", 0.1, 10), arm("joint", 1.0, 10), "gain_self")
    _p("TOTAL   meta(0.1) - joint(1.0)  [the headline]", d_tot)
    _p("  inner loop   meta(0.1) - joint(0.1)", d_inner)
    _p("  lambda axis  joint(0.1) - joint(1.0)", d_lam)
    resid = d_tot["mean"] - d_inner["mean"] - d_lam["mean"]
    print(f"  {'residual (must be 0)':<44s} {resid:+8.2e}")

    # Section 9. Head drift vs trunk drift at lambda = 0. `refit_aux_head` refits the auxiliary
    # head by ridge on the FROZEN meta trunk, then runs TTT through it -- so the trunk is held and
    # only the head changes. Gain returning means lambda was anchoring the HEAD; gain not returning
    # means the head was a symptom and lambda protects the trunk.
    print("\n=== Section 9: head drift -- refit the aux head on the frozen lam=0 trunk ===")
    for lab, cells in (
        ("meta lam=0   (as trained)", arm("meta", 0.0, 10)),
        ("meta lam=0   + refit head", arm("meta", 0.0, 10, var="refit")),
        ("meta lam=0.1 (as trained)", arm("meta", 0.1, 10)),
    ):
        af = pool(cells, value_key="aux_frac_floor")
        g = pool(cells, value_key="gain_self")
        print(
            f"  {lab:<28s} aux/floor {af['mean']:.3f} [{af['ci_lo']:.3f},{af['ci_hi']:.3f}]"
            f"   G_self {g['mean']:+7.2f}%"
        )
    _p(
        "refit - as trained (lam=0)",
        paired(arm("meta", 0.0, 10, var="refit"), arm("meta", 0.0, 10), "gain_self"),
    )
    _p(
        "refit(lam=0) - meta(lam=0.1)",
        paired(arm("meta", 0.0, 10, var="refit"), arm("meta", 0.1, 10), "gain_self"),
    )

    # Section 10. The two-stage warm start: 15 epochs of plain joint training, then the meta
    # objective. Point-TTA, Highlight-TTA and Drug-TTA all do this and `docs/21`'s selection stage
    # did not. The kept epoch is verified to be a meta epoch on all 18 trunks (warm-start epochs
    # neither set `best` nor advance patience), so this arm cannot be the joint model it started
    # from -- which is the silent failure the implementation had to close.
    print("\n=== Section 10: the two-stage warm start (15 joint epochs, then meta) ===")
    _p(
        "warm - meta(lam=0.1) cold [the recipe item]",
        paired(arm("meta", 0.1, 10, var="warm"), arm("meta", 0.1, 10), "gain_self"),
    )
    _p(
        "warm - joint(lam=0.1)  [matched baseline]",
        paired(arm("meta", 0.1, 10, var="warm"), arm("joint", 0.1, 10), "gain_self"),
    )
    _p(
        "warm - joint(lam=1.0)  [section-7 reference]",
        paired(arm("meta", 0.1, 10, var="warm"), arm("joint", 1.0, 10), "gain_self"),
    )

    # Section 11. The lambda axis UNDER `meta`, which section 6's grid never opened: it swept
    # lambda in {0, 0.1} from MolTTT's default, before section 9.2 showed the axis is worth -0.81
    # points on its own under `joint`. meta(1.0) against joint(1.0) is the fully matched comparison
    # at the paper's OWN auxiliary weight, and the first arm that could beat the recipe outright.
    if A.get(("meta", 1.0, 10, "clogp", "")):
        print("\n=== Section 11: the lambda axis under `meta` -- matched at lambda = 1 ===")
        for lab, cells in (
            ("meta lam=0.1", arm("meta", 0.1, 10)),
            ("meta lam=1.0", arm("meta", 1.0, 10)),
            ("joint lam=0.1", arm("joint", 0.1, 10)),
            ("joint lam=1.0", arm("joint", 1.0, 10)),
        ):
            g = pool(cells, value_key="gain_self")
            b = pool(cells, value_key="base_mae")
            af = pool(cells, value_key="aux_frac_floor")
            print(
                f"  {lab:<16s} G_self {g['mean']:+7.2f}% [{g['ci_lo']:+6.2f},{g['ci_hi']:+6.2f}]"
                f"   base MAE {b['mean']:.4f}   aux/floor {af['mean']:.3f}"
            )
        print("  -- the inner loop, at each lambda (the comparison MT3 makes):")
        d01 = paired(arm("meta", 0.1, 10), arm("joint", 0.1, 10), "gain_self")
        d10 = paired(arm("meta", 1.0, 10), arm("joint", 1.0, 10), "gain_self")
        _p("meta(0.1) - joint(0.1)", d01)
        _p("meta(1.0) - joint(1.0)  [the paper's weight]", d10)
        print("  -- the lambda axis, within each regime:")
        _p(
            "joint(0.1) - joint(1.0)",
            paired(arm("joint", 0.1, 10), arm("joint", 1.0, 10), "gain_self"),
        )
        _p(
            "meta(0.1)  - meta(1.0)",
            paired(arm("meta", 0.1, 10), arm("meta", 1.0, 10), "gain_self"),
        )
        print("  -- and the question this arm was built to answer:")
        _p(
            "BEST meta - joint(1.0)  [the paper's recipe]",
            paired(
                arm("meta", 1.0, 10) if d10["mean"] > d01["mean"] else arm("meta", 0.1, 10),
                arm("joint", 1.0, 10),
                "gain_self",
            ),
        )

    print("\n=== Verdicts ===")
    for i in sorted(verdicts):
        print(f"  {i}. {verdicts[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
