#!/usr/bin/env python
"""Compare test-time training across ENCODERS at each one's own selected recipe (docs/20 §11).

Why this exists. `scripts/max_gain.py` searches a grid for its best cell; this script does the
opposite -- it reads ONE frozen configuration per encoder and prints the nine-endpoint table in a
single shape, so the MLP and the D-MPNN can be set beside each other without a number being typed
by hand. Every statistic comes from the records through the pipeline the paper already uses:
`stats.pooled.pool` for the trunk-clustered bootstrap CI, `stats.pooled.divergent` for the paper's
predefined divergence rule, and the `null_random` floor computed through the identical argmax.

The two recipes differ in their step budget by selection, not by oversight: the paper's MLP recipe
is K=30, and `docs/15` §3 froze K=10 for the graph encoder after K=30 drove its null floor to -8.4%
pooled. `--steps` therefore overrides the step budget so a STEP-MATCHED comparison is available --
read that one when comparing encoders, and the per-encoder frozen one when quoting either alone.

GNN runs are CUDA-nondeterministic (`index_add_` atomics), so this script quotes pooled means over
trained models only and never a single cell (`docs/15` §9.2).

    uv run python scripts/exploratory/encoder_compare.py                  # each encoder at its own recipe
    uv run python scripts/exploratory/encoder_compare.py --steps 10       # step-matched
    uv run python scripts/exploratory/encoder_compare.py --splits all     # include the `random` split
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from auxalign.figures import CLOGP_DOMINANCE, HEADLINE_SPLITS
from auxalign.stats.pooled import divergent, pool

REPO = Path(__file__).resolve().parents[2]

#: The nine endpoints, in descending |corr(cLogP, y)| on the training fold.
NINE = [
    "aqsoldb",
    "hlm_fang",
    "lipophilicity",
    "rlm_fang",
    "solubility_fang",
    "caco2_wang",
    "ld50_zhu",
    "clearance_microsome",
    "mdr1_er_fang",
]
LABEL = {
    "aqsoldb": "AqSolDB",
    "lipophilicity": "Lipophilicity",
    "hlm_fang": "HLM",
    "rlm_fang": "RLM",
    "solubility_fang": "Kinetic sol.",
    "caco2_wang": "Caco-2",
    "ld50_zhu": "LD50",
    "clearance_microsome": "Clearance",
    "mdr1_er_fang": "MDR1-MDCK",
}

#: One frozen configuration per encoder, each as its own selection stage left it. `pool` is the
#: graph readout (`docs/20` §6); it is absent from MLP rows, which have no readout at all.
RECIPES = {
    "mlp": {
        "name": "MLP, the paper's selected recipe",
        "files": ["results/paper_main_full.jsonl", "results/paper_adme_full.jsonl"],
        "filter": {
            "depth": 2,
            "branch_depth": 2,
            "regime": "joint",
            "aux_weight": 1.0,
            "arm": "instance",
            "steps": 30,
            "lr": 1e-3,
            "ttt_adapt": "trunk",
        },
    },
    "dmpnn": {
        "name": "D-MPNN, the selected graph recipe (norm readout)",
        "files": ["results/dmpnn_norm_nine.jsonl"],
        "filter": {
            "depth": 2,
            "branch_depth": 2,
            "regime": "joint",
            "aux_weight": 1.0,
            "arm": "instance",
            "steps": 10,
            "lr": 1e-3,
            "ttt_adapt": "trunk",
            "pool": "norm",
        },
    },
}


def _load(files) -> list[dict]:
    out: list[dict] = []
    for f in files:
        with open(REPO / f) as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
    return out


def _live(records, encoder, flt, splits, aux):
    """Cells at one frozen point, with skips and the paper's divergent cells removed."""
    out = []
    for r in records:
        if r.get("encoder") != encoder or r.get("aux") != aux or r.get("skip_reason"):
            continue
        if r.get("split") not in splits or not r.get("base_mae"):
            continue
        # `pool` is recorded only when non-default, so a missing field reads as `mean`.
        if any(r.get(k, "mean" if k == "pool" else None) != v for k, v in flt.items()):
            continue
        if divergent(r):
            continue
        r = dict(r)
        r["gain_self"] = -100.0 * r["delta_mae"] / r["base_mae"]
        out.append(r)
    return out


def arm(encoder: str, *, steps: int | None, splits) -> dict:
    """Every statistic the table needs, for one encoder at one frozen point."""
    spec = RECIPES[encoder]
    flt = dict(spec["filter"])
    if steps is not None:
        flt["steps"] = steps
    records = _load(spec["files"])
    clogp = _live(records, encoder, flt, splits, "clogp")
    floor = _live(records, encoder, flt, splits, "null_random")
    per = {}
    for e in NINE:
        c = [r for r in clogp if r["endpoint"] == e]
        if not c:
            continue
        f = [r for r in floor if r["endpoint"] == e]
        g = pool(c, value_key="gain_self")
        tails = [r["harm_tail"] / r["benefit_tail"] for r in c if r.get("benefit_tail")]
        per[e] = {
            **g,
            "base_mae": float(np.mean([r["base_mae"] for r in c])),
            "ttt_mae": float(np.mean([r["ttt_mae"] for r in c])),
            "floor": pool(f, value_key="gain_self")["mean"] if f else float("nan"),
            "helped": float(np.mean([r["frac_helped"] for r in c])),
            "harm_ben": float(np.mean(tails)) if tails else float("nan"),
            "excludes_zero": bool(g["ci_lo"] > 0 or g["ci_hi"] < 0),
        }
    tails = [r["harm_tail"] / r["benefit_tail"] for r in clogp if r.get("benefit_tail")]
    pts = [(CLOGP_DOMINANCE[e], per[e]["mean"]) for e in per]
    return {
        "encoder": encoder,
        "name": spec["name"],
        "steps": flt["steps"],
        "per": per,
        "pooled": pool(clogp, value_key="gain_self"),
        "floor": pool(floor, value_key="gain_self"),
        "helped": float(np.mean([r["frac_helped"] for r in clogp])) if clogp else float("nan"),
        "harm_ben": float(np.mean(tails)) if tails else float("nan"),
        "spearman": float(spearmanr(*zip(*pts, strict=True))[0]) if len(pts) > 2 else float("nan"),
        "n_excl": sum(v["excludes_zero"] for v in per.values()),
    }


def print_arm(a: dict) -> None:
    print(f"\n{'=' * 104}\n{a['name']}  --  K={a['steps']}\n{'=' * 104}")
    print(
        f"{'endpoint':15s} {'|r|':>5} {'base MAE':>9} {'TTT MAE':>8} {'G_self':>8} "
        f"{'95% CI':>18} {'floor':>7} {'helped':>7} {'harm/ben':>9} {'n':>4}"
    )
    print("-" * 104)
    for e in NINE:
        v = a["per"].get(e)
        if not v:
            continue
        print(
            f"{LABEL[e]:15s} {CLOGP_DOMINANCE[e]:5.2f} {v['base_mae']:9.4f} {v['ttt_mae']:8.4f} "
            f"{v['mean']:+7.2f}%  [{v['ci_lo']:+6.2f}, {v['ci_hi']:+6.2f}] {v['floor']:+6.2f}% "
            f"{v['helped']:6.1%} {v['harm_ben']:9.2f} {v['n_cells']:4d}"
            f"{'  *' if v['excludes_zero'] else ''}"
        )
    p = a["pooled"]
    print("-" * 104)
    print(
        f"{'POOLED':15s} {'':5s} {'':9s} {'':8s} {p['mean']:+7.2f}%  "
        f"[{p['ci_lo']:+6.2f}, {p['ci_hi']:+6.2f}] {a['floor']['mean']:+6.2f}% "
        f"{a['helped']:6.1%} {a['harm_ben']:9.2f} {p['n_cells']:4d}   ({p['n_trunks']} trunks)"
    )
    print(
        f"   intervals excluding zero: {a['n_excl']}/{len(a['per'])}   "
        f"Spearman(|corr(cLogP,y)|, G_self) = {a['spearman']:+.3f}"
    )


def print_compare(arms: list[dict]) -> None:
    print(f"\n{'=' * 104}\nSIDE BY SIDE\n{'=' * 104}")
    head = f"{'':34s}" + "".join(f"{a['encoder'] + ' K=' + str(a['steps']):>22s}" for a in arms)
    print(head)
    rows = [
        ("pooled G_self", lambda a: f"{a['pooled']['mean']:+.2f}%"),
        ("  95% CI", lambda a: f"[{a['pooled']['ci_lo']:+.2f}, {a['pooled']['ci_hi']:+.2f}]"),
        ("  null_random floor", lambda a: f"{a['floor']['mean']:+.2f}%"),
        ("intervals excluding zero", lambda a: f"{a['n_excl']}/{len(a['per'])}"),
        ("Spearman(|corr|, gain)", lambda a: f"{a['spearman']:+.3f}"),
        ("molecules helped", lambda a: f"{a['helped']:.1%}"),
        ("harm / benefit tail", lambda a: f"{a['harm_ben']:.2f}"),
        ("cells / trunks", lambda a: f"{a['pooled']['n_cells']} / {a['pooled']['n_trunks']}"),
    ]
    for name, fn in rows:
        print(f"{name:34s}" + "".join(f"{fn(a):>22s}" for a in arms))

    # The comparison that reframes the rest: is the BETTER model the one that benefits?
    print(
        f"\n{'=' * 104}\nABSOLUTE MAE: does adaptation close the gap between the encoders?\n{'=' * 104}"
    )
    a0, a1 = arms[0], arms[1]
    print(
        f"{'endpoint':15s} {a0['encoder'] + ' base':>12s} {a0['encoder'] + ' +TTT':>12s} "
        f"{a1['encoder'] + ' base':>12s} {'vs base':>10s} {'vs +TTT':>10s}"
    )
    print("-" * 104)
    d_base, d_ttt = [], []
    for e in NINE:
        v0, v1 = a0["per"].get(e), a1["per"].get(e)
        if not (v0 and v1):
            continue
        b = 100.0 * (v0["base_mae"] - v1["base_mae"]) / v0["base_mae"]
        t = 100.0 * (v0["ttt_mae"] - v1["base_mae"]) / v0["ttt_mae"]
        d_base.append(b)
        d_ttt.append(t)
        print(
            f"{LABEL[e]:15s} {v0['base_mae']:12.4f} {v0['ttt_mae']:12.4f} {v1['base_mae']:12.4f} "
            f"{b:+9.1f}% {t:+9.1f}%"
        )
    print("-" * 104)
    print(
        f"{'MEAN':15s} {'':12s} {'':12s} {'':12s} {np.mean(d_base):+9.1f}% {np.mean(d_ttt):+9.1f}%"
    )
    print(
        f"\n  {a1['encoder']} unadapted beats {a0['encoder']} unadapted on "
        f"{sum(x > 0 for x in d_base)}/{len(d_base)}, and beats {a0['encoder']} ADAPTED on "
        f"{sum(x > 0 for x in d_ttt)}/{len(d_ttt)}."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--steps",
        type=int,
        default=None,
        help="override K on every encoder, for a step-matched comparison (default: each recipe's own)",
    )
    ap.add_argument(
        "--splits",
        choices=("shifted", "all"),
        default="shifted",
        help="shifted = scaffold+umap, the paper's convention (default); all adds `random`",
    )
    args = ap.parse_args()
    splits = HEADLINE_SPLITS if args.splits == "shifted" else ("random", "scaffold", "umap")
    print(f"splits: {list(splits)}   (divergent cells dropped by the paper's rule)")
    arms = [arm(e, steps=args.steps, splits=splits) for e in ("mlp", "dmpnn")]
    for a in arms:
        print_arm(a)
    print_compare(arms)


if __name__ == "__main__":
    main()
