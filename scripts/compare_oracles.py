"""Paired oracle_label vs oracle_residual at the headline cell, within one run.

Both tasks share a trunk per (endpoint, split, encoder, seed), so the comparison is paired and the
CUDA-nondeterminism of the D-MPNN path cannot separate them. Percentages use the same denominator
convention as the paper (`_endpoint_baseline`: mean base_mae over the endpoint's clogp cells).
"""

import sys
from collections import defaultdict

import numpy as np

from auxalign.figures import CLOGP_DOMINANCE, _endpoint_baseline, headline_cells, load, select_arm
from auxalign.stats.pooled import divergence_report, exclusion_bound

path = sys.argv[1] if len(sys.argv) > 1 else "results/phase3_ttt_oracles.jsonl"
recs = select_arm(load(path), "v1")
cells, n_drop = headline_cells(recs)  # instance, K=10, lr=1e-3, shifted splits, no divergent
print(f"{len(recs)} rows -> {len(cells)} headline cells ({n_drop} divergent dropped)\n")

rep = divergence_report(
    [
        r
        for r in recs
        if r.get("arm") == "instance"
        and r.get("steps") == 10
        and r.get("lr") == 1e-3
        and r.get("split") in ("scaffold", "umap", "mw", "logp")
    ]
)
print(f"divergent: {rep['n_divergent']}/{rep['n_total']}")
for c in rep["cells"]:
    print(
        "   ",
        c["endpoint"],
        c["split"],
        c["encoder"],
        "seed",
        c["seed"],
        c["aux"],
        f"base={c['base_mae']:.3f} d={c['delta_mae']:+.3f}",
    )

print(
    f"\n{'endpoint':<22s} {'base':>6s} {'oracle_label':>26s} {'oracle_residual':>26s} {'clogp':>10s}  ratio"
)
rows = []
for ep in CLOGP_DOMINANCE:
    base = _endpoint_baseline(cells, ep)
    out = {}
    for aux in ("oracle_label", "oracle_residual", "clogp"):
        cs = [c for c in cells if c["endpoint"] == ep and c["aux"] == aux]
        if not cs:
            continue
        e = exclusion_bound(cs, value_key="delta_mae", n_boot=2000)
        out[aux] = (
            -100 * e["mean"] / base,
            -100 * e["ci_hi"] / base,
            -100 * e["ci_lo"] / base,
            len(cs),
            float(np.mean([c["frac_helped"] for c in cs])),
        )
    if "oracle_label" not in out or "oracle_residual" not in out:
        continue
    L, R, C = out["oracle_label"], out["oracle_residual"], out.get("clogp", (float("nan"),) * 5)
    print(
        f"{ep:<22s} {base:6.3f} {L[0]:+7.2f}% [{L[1]:+6.2f},{L[2]:+6.2f}] n={L[3]:2d} "
        f"{R[0]:+7.2f}% [{R[1]:+6.2f},{R[2]:+6.2f}] n={R[3]:2d} {C[0]:+9.2f}%  {L[0] / R[0]:5.2f}x"
    )
    rows.append((ep, L, R, C))

# Paired, trunk by trunk: how often is oracle_label better on the same trunk?
by = defaultdict(dict)
for c in cells:
    by[(c["endpoint"], c["split"], c["encoder"], c["seed"])][c["aux"]] = c
w = n = 0
diffs = []
for d in by.values():
    if "oracle_label" in d and "oracle_residual" in d:
        n += 1
        diffs.append(d["oracle_label"]["delta_mae"] - d["oracle_residual"]["delta_mae"])
        w += d["oracle_label"]["delta_mae"] < d["oracle_residual"]["delta_mae"]
print(
    f"\npaired on the same trunk: oracle_label better on {w}/{n} ({100 * w / max(n, 1):.0f}%), "
    f"mean paired diff {np.mean(diffs):+.4f} MAE"
)

print(f"\n{'aux':<18s} {'frac_helped':>12s} {'mean|pred shift|':>17s}")
agg = defaultdict(list)
for c in cells:
    agg[c["aux"]].append(c)
for aux in sorted(agg):
    cs = agg[aux]
    print(
        f"{aux:<18s} {np.mean([c['frac_helped'] for c in cs]):12.3f} "
        f"{np.mean([c['mean_abs_pred_shift'] for c in cs]):17.4f}"
    )
