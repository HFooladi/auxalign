"""Score the meta-training selection stage against `docs/21` §6's six registered predictions.

    uv run python scripts/meta_select.py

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


def _load(name):
    rows = []
    for line in open(f"{STEM}{name}.jsonl"):
        r = json.loads(line)
        if r.get("skip_reason"):
            continue
        r["gain_self"] = -100.0 * r["delta_mae"] / r["base_mae"]
        r["abs_cosine"] = abs(r["mean_cosine"])
        r["pos_cosine"] = 100.0 * float(r["mean_cosine"] > 0)
        rows.append(r)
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
    for name in ("base",) + tuple(f"k{k}" for k in KS):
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
                per[_ekey({**r, "meta_steps": None if name == "base" else int(name[1:])})].append(r)
            for key, rows in per.items():
                best = next((x["epoch"] for x in rows if x.get("is_best")), rows[-1]["epoch"])
                out[key] = (best, len(rows))
                if key[3] == "":  # probe: register it under every aux name a cell may carry
                    for aux in ("clogp", "null_random"):
                        out[key[:3] + (aux,) + key[4:]] = (best, len(rows))
    return out


def arms():
    """Every arm as `(regime, lam, K, aux) -> [9 cells]`, from all four files at once."""
    out = defaultdict(list)
    for r in _load("base"):
        out[(r["regime"], r["aux_weight"], r["steps"], r["aux"])].append(r)
    for k in KS:
        for r in _load(f"k{k}"):
            out[("meta", r["aux_weight"], r["steps"], r["aux"])].append(r)
    return dict(out)


def paired(a, b, key):
    """`mean(a - b)` over cells matched on (split, seed), with a bootstrap CI over the pairs.

    Each pair is its own cluster -- the fold is shared between the two arms, so there is nothing
    left to cluster BY, and the pairing is what removes the fold variance.
    """
    ia = {(r["split"], r["seed"]): r for r in a}
    ib = {(r["split"], r["seed"]): r for r in b}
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

    def arm(regime, lam, k, aux="clogp"):
        return A[(regime, lam, k, aux)]

    # ---------------------------------------------------------------- the arms, as measured ----
    # `floor x` is |cos| divided by the |cos| of the SAME arm's `null_random` cells. CLAUDE.md:
    # "never threshold on an absolute cosine magnitude (it is gating a nuisance parameter -- use
    # separation from the `null_random` floor measured in the same run)". It is load-bearing here
    # rather than decorative: meta at lambda = 0 raises its own floor's |cos| by 15x over probe's,
    # so a bare |cos| comparison across regimes credits that inflation as alignment.
    print("=== Arms (AqSolDB validation folds, 3 splits x 3 seeds = 9 cells each) ===")
    print(
        f"{'regime':>6} {'lam':>4} {'K':>3} {'aux':>12} {'n':>3} {'G_self':>9} "
        f"{'[ CI ]':>18} {'base MAE':>9} {'cos':>8} {'|cos|':>7} {'floor x':>8} {'cos>0':>6}"
    )
    for key in sorted(A, key=lambda k: (k[3], k[0], k[2], k[1])):
        regime, lam, k, aux = key
        c = A[key]
        g, b = pool(c, value_key="gain_self"), pool(c, value_key="base_mae")
        cs, ca = pool(c, value_key="mean_cosine"), pool(c, value_key="abs_cosine")
        pc = np.mean([r["pos_cosine"] for r in c])
        fl = A.get((regime, lam, k, "null_random"))
        ratio = ca["mean"] / pool(fl, value_key="abs_cosine")["mean"] if fl else float("nan")
        print(
            f"{regime:>6} {lam:>4g} {k:>3d} {aux:>12} {len(c):>3d} {g['mean']:>+8.2f}% "
            f"[{g['ci_lo']:>+7.2f},{g['ci_hi']:>+7.2f}] {b['mean']:>9.4f} "
            f"{cs['mean']:>+8.4f} {ca['mean']:>7.4f} {ratio:>7.1f}x {pc:>5.0f}%"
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
        e = [ep.get(_ekey(r), (np.nan, np.nan)) for r in cells]
        n_ep = float(np.nanmean([x[1] for x in e]))
        kept = float(np.nanmean([x[0] for x in e]))
        at_cap = int(sum(x[1] >= 60 for x in e if np.isfinite(x[1])))
        return label, sec, n_ep, sec / n_ep, kept, at_cap

    jl, jsec, jep, jper, jkept, jcap = _cost("joint lam=1", arm("joint", 1.0, 1))
    rows_cost = [(jl, jsec, jep, jper, jkept, jcap), _cost("probe", arm("probe", 0.0, 1))]
    for k in KS:
        for lam in LAMS:
            rows_cost.append(_cost(f"meta K={k} lam={lam:g}", arm("meta", lam, k)))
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

    print("\n=== Verdicts ===")
    for i in sorted(verdicts):
        print(f"  {i}. {verdicts[i]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
