"""The maximum TTT gain reachable on one endpoint, and the floor's maximum beside it.

Answers "have I tried everything, and what is the best I can get?" — honestly, which means three
things the obvious version of this script does not do.

**1. Three baselines, because "gain over the baseline" is three different questions.**

    G_self          -100 * delta_mae / base_mae. This cell's own un-adapted prediction: how much
                    does test-time training recover? The headline.
    G_prod          vs the production (probe, depth 2, branch 0) model's base_mae at the same
                    (split, seed). Mixes the TTT effect with architecture and joint-training gains.
                    On one already-measured gine cell this reads -15% while TTT itself was HURTING
                    (-3.3% on its own base), which is exactly why it cannot be the headline.
    G_best_no_ttt   vs the LOWEST base_mae anywhere in the grid at that (split, seed). The strict
                    question: does adapting at test time beat simply picking a better architecture
                    and not adapting at all?

**2. The floor runs through the identical argmax.** The maximum over ~18k cells is the maximum of a
noise distribution, and nothing in a table of maxima says how much of it is noise. `null_random`
carries no information, so whatever ITS best cell reads is the selection bias, measured rather than
assumed. If the floor's max is 4% and cLogP's is 6%, the search found mostly noise.

**3. The divergence rule is applied, counted, and shown both ways.** `delta_mae > base_mae` is a
solver failure, not a measurement, and it is unbounded above while the effects are a few percent --
docs/10 section 7 records one such cell moving a headline from -19.3% to +12.3%.

    uv run python scripts/max_gain.py results/sun_aqsoldb_max.jsonl [--top 15]

Clusters are trunks (`stats.pooled._trunk_key`), which under `joint` now includes `aux` because one
trunk is trained per objective there.
"""

import sys
from collections import defaultdict

import numpy as np

from auxalign.figures import load, select_arm
from auxalign.models.trunks import DEFAULT_CAPACITY
from auxalign.stats.clustered import cluster_bootstrap_ci
from auxalign.stats.pooled import _trunk_key, divergent

PATH = sys.argv[1] if len(sys.argv) > 1 else "results/sun_aqsoldb_max.jsonl"
TOP = int(sys.argv[sys.argv.index("--top") + 1]) if "--top" in sys.argv else 12
FLOOR = "null_random"
# What a "setting" is: everything a deployer chooses. Not the split, not the seed -- those are the
# population a setting is averaged over.
SETTING = ("depth", "branch_depth", "regime", "aux_weight", "arm", "steps", "lr", "ttt_adapt")


def anchor_for(encoder: str) -> dict:
    """Today's production shape for THIS encoder: no branch, the encoder's own default depth.

    This was a module-level constant pinned at depth 2, which is the MLP's shape. A graph encoder's
    default depth is 3 (`DEFAULT_CAPACITY`), so on a D-MPNN file the anchor matched nothing and
    `G_prod` came back blank behind a WARNING rather than an error -- a silent hole in one of the
    paper's three reported gains. Derive it instead.
    """
    return {"regime": "probe", "depth": int(DEFAULT_CAPACITY[encoder]["depth"]), "branch_depth": 0}


def _fmt(setting):
    d, bd, regime, lam, arm, k, lr, adapt = setting
    return f"{d},{bd} {regime:<5s} l={lam:<4g} {arm:<8s} K={k:<2d} lr={lr:<6g} {adapt}"


def main() -> int:
    recs = select_arm(load(PATH), "v1")
    live = [r for r in recs if not r.get("skip_reason")]
    div = [r for r in live if divergent(r)]
    ok = [r for r in live if not divergent(r)]
    eps = sorted({r["endpoint"] for r in ok})
    print(f"{len(recs)} rows, {len(live)} live, {len(div)} divergent excluded; endpoints={eps}")
    encoders = {r.get("encoder") for r in ok}
    if len(encoders) > 1:
        sys.exit("more than one encoder in this file; filter first")
    anchor = anchor_for(next(iter(encoders)))

    # The two rival denominators, per (endpoint, split, seed).
    prod_base, best_base = {}, {}
    for r in live:  # divergence is a property of the ADAPTED model; a base_mae is still a base_mae
        fold = (r["endpoint"], r["split"], r["seed"])
        b = r.get("base_mae")
        if b is None or not np.isfinite(b):
            continue
        if all(r.get(k) == v for k, v in anchor.items()):
            prod_base[fold] = b
        best_base[fold] = min(best_base.get(fold, np.inf), b)
    if not prod_base:
        print(f"WARNING: no production anchor {anchor} in this file; G_prod will be blank\n")

    def gains(r):
        fold = (r["endpoint"], r["split"], r["seed"])
        ttt, base = r["ttt_mae"], r["base_mae"]
        p, b = prod_base.get(fold), best_base.get(fold)
        return {
            "G_self": -100.0 * r["delta_mae"] / base,
            "G_prod": -100.0 * (ttt - p) / p if p else np.nan,
            "G_best_no_ttt": -100.0 * (ttt - b) / b if b else np.nan,
        }

    def table(cells, label, drop_divergent=True):
        by = defaultdict(list)
        for r in cells:
            by[tuple(r[k] for k in SETTING)].append(r)
        rows = []
        for setting, rs in by.items():
            g = [gains(r) for r in rs]
            vals = np.array([x["G_self"] for x in g])
            lo, hi = cluster_bootstrap_ci(vals, [_trunk_key(r) for r in rs], n_boot=2000)
            rows.append(
                {
                    "setting": setting,
                    "n": len(rs),
                    "G_self": float(vals.mean()),
                    "lo": lo,
                    "hi": hi,
                    "G_prod": float(np.nanmean([x["G_prod"] for x in g])),
                    "G_best": float(np.nanmean([x["G_best_no_ttt"] for x in g])),
                    # Per split, because POOLING HIDES A SIGN FLIP. Measured on seed 0: the
                    # G_self argmax read +16.4% on umap while ending 1.74% BEHIND the unadapted
                    # production model there, and the pooled row averaged that away against a
                    # genuine +18% on random. A setting that is negative on any split has to be
                    # visible in the same line that ranks it.
                    "by_split": {
                        sp: float(
                            np.mean([g[i]["G_prod"] for i, r in enumerate(rs) if r["split"] == sp])
                        )
                        for sp in sorted({r["split"] for r in rs})
                    },
                    "fh": float(np.mean([r["frac_helped"] for r in rs])),
                    "hb": float(
                        np.mean(
                            [
                                r["harm_tail"] / r["benefit_tail"]
                                for r in rs
                                if r.get("benefit_tail")
                            ]
                            or [np.nan]
                        )
                    ),
                }
            )
        rows.sort(key=lambda r: -r["G_self"])
        splits = sorted({r["split"] for r in cells})
        print(f"\n=== {label} — top {TOP} of {len(rows)} settings, by G_self ===")
        print(
            f"{'arch regime  lambda  arm       K     lr      adapt':<58s} "
            f"{'n':>3s} {'G_self':>8s} {'[  CI  ]':>16s} {'G_prod':>8s} {'G_best':>8s} "
            f"{'help':>5s} {'h/b':>5s}  " + " ".join(f"{sp[:8]:>8s}" for sp in splits)
        )
        print(
            f"{'':<58s} {'':>3s} {'':>8s} {'':>16s} {'':>8s} {'':>8s} {'':>5s} {'':>5s}  "
            f"{'<- G_prod per split; any negative one is a setting that ENDS BEHIND doing nothing'}"
        )
        for r in rows[:TOP]:
            star = "" if (r["lo"] <= 0 <= r["hi"]) else " *"
            per = " ".join(f"{r['by_split'].get(sp, float('nan')):>+7.2f}%" for sp in splits)
            flag = "  <<< negative on a split" if any(v < 0 for v in r["by_split"].values()) else ""
            print(
                f"{_fmt(r['setting']):<58s} {r['n']:>3d} {r['G_self']:>+7.2f}% "
                f"[{r['lo']:>+6.2f},{r['hi']:>+6.2f}] {r['G_prod']:>+7.2f}% {r['G_best']:>+7.2f}% "
                f"{r['fh']:>5.2f} {r['hb']:>5.2f}{star}  {per}{flag}"
            )
        return rows[0] if rows else None

    aux_names = sorted({r["aux"] for r in ok} - {FLOOR})
    best = {}
    for aux in aux_names:
        best[aux] = table([r for r in ok if r["aux"] == aux], f"{aux}")
    floor_rows = [r for r in ok if r["aux"] == FLOOR]
    best[FLOOR] = table(floor_rows, f"{FLOOR} (the FLOOR, same argmax)") if floor_rows else None

    print("\n=== the honest reading ===")
    if best.get(FLOOR) is None:
        print("  no floor in this file — the maximum below carries an unbounded selection bias")
    for aux in aux_names:
        b, f = best.get(aux), best.get(FLOOR)
        if not b:
            continue
        line = f"  best {aux:<12s} {b['G_self']:+.2f}% at [{_fmt(b['setting'])}]"
        if f:
            line += (
                f"\n    vs the FLOOR's best over the SAME grid: {f['G_self']:+.2f}% "
                f"-> {b['G_self'] - f['G_self']:+.2f}% net of the selection bias"
            )
        print(line)
    print(
        "\n  These are SCREEN maxima chosen on the outcome and are biased upward. They are a "
        "shortlist,\n  not a result: confirm them at seeds the search never saw "
        "(sun_aqsoldb_confirm.yaml)."
    )

    if div:
        print(f"\n=== divergence: {len(div)} of {len(live)} cells, excluded above ===")
        by_s = defaultdict(int)
        for r in div:
            by_s[(r["lr"], r["steps"], r["ttt_adapt"])] += 1
        for (lr, k, a), n in sorted(by_s.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  lr={lr:<7g} K={k:<3d} {a:<15s} {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
