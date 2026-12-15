"""Paired instance vs online TTT, within one run (`experiments/configs/exploratory/phase3/phase3_online_compare.yaml`).

Both arms share a trunk per (endpoint, split, encoder, seed) -- `_run_trunk` builds one capped,
fixed-seed test set and adapts every (aux, arm, K) cell on it -- so the comparison is paired and the
D-MPNN path's CUDA-nondeterminism cannot separate them. Percentages use the same denominator
convention as `compare_oracles.py`: mean `base_mae` over the endpoint's clogp cells.

Headline comparison: `instance@K=10` (today's reset-every-time setting) vs `online@K=1` (one gradient
step per molecule, carried into the next, matching the original TTT release's `--online` mode). The
`K=1`/`K=10` cells for the *other* arm are also in this file and printed alongside, so the step-count
axis and the reset-vs-carry axis are not confounded with each other.
"""

import sys
from collections import defaultdict

import numpy as np

from auxalign.figures import CLOGP_DOMINANCE, _endpoint_baseline, headline_cells, load, select_arm
from auxalign.stats.pooled import exclusion_bound

path = sys.argv[1] if len(sys.argv) > 1 else "results/phase3_online_compare.jsonl"
recs = select_arm(load(path), "v1")

instance_cells, n_drop_i = headline_cells(recs, arm="instance", steps=10)
online_cells, n_drop_o = headline_cells(recs, arm="online", steps=1)
print(
    f"{len(recs)} rows -> {len(instance_cells)} instance@K=10 cells ({n_drop_i} divergent dropped), "
    f"{len(online_cells)} online@K=1 cells ({n_drop_o} divergent dropped)\n"
)

print(f"{'endpoint':<22s} {'base':>6s} {'instance@K=10':>26s} {'online@K=1':>26s}  ratio")
for ep in CLOGP_DOMINANCE:
    base = _endpoint_baseline(instance_cells, ep)
    out = {}
    for name, cells in (("instance", instance_cells), ("online", online_cells)):
        cs = [c for c in cells if c["endpoint"] == ep]
        if not cs:
            continue
        e = exclusion_bound(cs, value_key="delta_mae", n_boot=2000)
        out[name] = (
            -100 * e["mean"] / base,
            -100 * e["ci_hi"] / base,
            -100 * e["ci_lo"] / base,
            len(cs),
        )
    if "instance" not in out or "online" not in out:
        continue
    inst, onl = out["instance"], out["online"]
    print(
        f"{ep:<22s} {base:6.3f} {inst[0]:+7.2f}% [{inst[1]:+6.2f},{inst[2]:+6.2f}] n={inst[3]:2d} "
        f"{onl[0]:+7.2f}% [{onl[1]:+6.2f},{onl[2]:+6.2f}] n={onl[3]:2d}  {onl[0] / inst[0]:5.2f}x"
    )

# Paired, trunk by trunk: how often does online beat instance on the same trunk?
by = defaultdict(dict)
for c in instance_cells:
    by[(c["endpoint"], c["split"], c["encoder"], c["seed"], c["aux"])]["instance"] = c
for c in online_cells:
    by[(c["endpoint"], c["split"], c["encoder"], c["seed"], c["aux"])]["online"] = c
w = n = 0
diffs = []
for _k, d in by.items():
    if "instance" in d and "online" in d:
        n += 1
        diffs.append(d["online"]["delta_mae"] - d["instance"]["delta_mae"])
        w += d["online"]["delta_mae"] < d["instance"]["delta_mae"]
print(
    f"\npaired on the same trunk: online better on {w}/{n} ({100 * w / max(n, 1):.0f}%), "
    f"mean paired diff {np.mean(diffs):+.4f} MAE"
)

print(
    f"\n{'arm':<12s} {'frac_helped':>12s} {'benefit_tail':>13s} {'harm_tail':>10s} {'|pred shift|':>13s}"
)
for name, cells in (("instance@K=10", instance_cells), ("online@K=1", online_cells)):
    if not cells:
        continue
    print(
        f"{name:<12s} {np.mean([c['frac_helped'] for c in cells]):12.3f} "
        f"{np.mean([c['benefit_tail'] for c in cells]):13.4f} "
        f"{np.mean([c['harm_tail'] for c in cells]):10.4f} "
        f"{np.mean([c['mean_abs_pred_shift'] for c in cells]):13.4f}"
    )

# The step-count axis on its own: does the online arm just want more (or fewer) steps per molecule?
print(f"\n{'arm@K':<14s} {'delta_mae':>10s} {'frac_helped':>12s}")
for arm in ("instance", "online"):
    for k in (1, 10):
        cs, _ = headline_cells(recs, arm=arm, steps=k)
        if not cs:
            continue
        print(
            f"{arm + '@' + str(k):<14s} {np.mean([c['delta_mae'] for c in cs]):10.4f} "
            f"{np.mean([c['frac_helped'] for c in cs]):12.3f}"
        )
