"""Every headline number the paper and the slide deck quote, computed once from the records.

`compute()` returns the per-endpoint gains, intervals, floors, baselines and the cross-endpoint
statistics at the selected recipe (`FROZEN`). `scripts/paper_journal/build_artifacts.py` renders
them into `artifacts/tables/numbers.tex`; the slide deck renders the same dict. One implementation,
or the two drift the way the two columns of docs/13 §7.3 did.

The selected recipe and the three gain definitions are the ones in `docs/13_paper_protocol.md` and
`scripts/paper_results.py`; the estimators come from `auxalign.stats`.

Until 2026-12-15 this lived in the manuscript tree (`paper_journal/slides/build_data.py`), which is
not part of the repository -- so the builder that the paper's availability statement points at
could not run from a clone.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..figures import CLOGP_DOMINANCE, SHIFTED
from ..harness.paths import REPO_ROOT
from .clustered import cluster_bootstrap_ci
from .paper_quality import floor_pass, learnability, n_curated, n_trunks
from .pooled import _trunk_key, divergent

REPO = Path(REPO_ROOT)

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
# Same architecture as FROZEN, single-task; mirrors figures.HEADLINE_ANCHOR. (2,0) until 2026-12-14.
ANCHOR = {"regime": "probe", "depth": 2, "branch_depth": 2}
# The cLogP-as-a-feature run trained ONE architecture, (2,0) (paper_clogp_rawbits_full.yaml), so it
# is scored against the single-task model of THAT shape, not against ANCHOR.
FEATURE_ANCHOR = {"regime": "probe", "depth": 2, "branch_depth": 0}

# WHICH SPLITS THE HEADLINE AVERAGES, and why this is not a free choice.
#
# `figures.SHIFTED` has existed since 2026-08-10 -- before docs/10, docs/13 and docs/14 -- and
# `figures.headline_cells` has filtered on it all along: the paper is about chemical-space shift,
# so the in-distribution `random` fold is a control, not a third of the headline. But
# `scripts/paper_results.py` applied no split filter, so docs/13 §7.2 and docs/14 §9.2 averaged
# `random` in, and this builder inherited that.
#
# Both are computed and both are reported. The convention is adopted because it predates every
# pre-registration here, NOT because of what it does to the numbers -- and what it does cuts both
# ways, which is what makes it safe to act on: Caco-2 and MDR1 lose their marginal significance
# while the dose-response Spearman rises. Choosing it after seeing that would be selection;
# choosing it on the date and reporting both is not.
HEADLINE_SPLITS = tuple(s for s in SHIFTED if s in ("scaffold", "umap"))
AUX, FLOOR = "clogp", "null_random"
DEV = "aqsoldb"
PRETTY = {
    "hlm_fang": "HLM",
    "rlm_fang": "RLM",
    "solubility_fang": "Kinetic sol.",
    "mdr1_er_fang": "MDR1 efflux",
    "aqsoldb": "AqSolDB",
    "lipophilicity": "Lipophilicity",
    "caco2_wang": "Caco-2",
    "ld50_zhu": "LD50",
    "clearance_microsome": "Clearance",
}
# Which dataset each endpoint comes from. The four Biogen endpoints share ONE molecule set, which
# is the entire reason they can separate |r| from learnability -- and the reason they are one
# cluster, not four, when the nine-point axis is resampled.
DATASET = {
    "aqsoldb": "AqSolDB",
    "lipophilicity": "AZ logD",
    "caco2_wang": "Caco-2",
    "ld50_zhu": "LD50",
    "clearance_microsome": "AZ clearance",
    "hlm_fang": "Biogen ADME",
    "rlm_fang": "Biogen ADME",
    "solubility_fang": "Biogen ADME",
    "mdr1_er_fang": "Biogen ADME",
}
BIOGEN = {e for e, d in DATASET.items() if d == "Biogen ADME"}

# Molecule counts, model quality against a train-mean predictor, and the null floor's pass rate are
# COMPUTED in `compute()` from the records and the committed fold pins (`auxalign.stats.
# paper_quality`). They were hand-copied dicts until 2026-10-15, and the learnability one could no
# longer be reproduced from the records (up to 1.8 points off on Caco-2).

# The record files every number is built from, named once. `scripts/paper_journal/
# build_artifacts.py` hashes the same list.
#
# The `_full` files are scored on the whole test fold (docs/13 §9, docs/14 §11); the capped files
# they replaced are the SI agreement check, read by scripts/paper_results.py --capped, not here.
# The feature baseline is raw Morgan bits + a standardized cLogP column, all nine endpoints
# (docs/14 §13). The `paper_clogp_feature*_full` files z-scored the bits too and are NOT the
# baseline: that rescaling alone cost 6-11 points (docs/14 §13.1).
RECORDS = {
    "main": REPO / "results/paper_main_full.jsonl",
    "adme": REPO / "results/paper_adme_full.jsonl",
    "feature": [REPO / "results/paper_clogp_rawbits_full.jsonl"],
}


def curves_of(path: Path) -> Path:
    return path.with_name(path.name.replace(".jsonl", "_curves.jsonl"))


gself = lambda r: -100.0 * r["delta_mae"] / r["base_mae"]  # noqa: E731
ORDER = sorted(CLOGP_DOMINANCE, key=lambda e: -CLOGP_DOMINANCE[e])


def clean(v):
    """None rather than NaN: `NaN` is not valid JSON, and an absent baseline is not a zero."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if not np.isfinite(f) else round(f, 2)


def load(p):
    return [json.loads(line) for line in open(p) if line.strip()]


def sel(rows, splits=None, **kw):
    out = [r for r in rows if all(r.get(k) == v for k, v in kw.items())]
    return [r for r in out if r["split"] in splits] if splits else out


def spread(rows, keyfn):
    """Mean gain per value of one axis, sorted best first, plus the max-min spread."""
    by = collections.defaultdict(list)
    for r in rows:
        by[keyfn(r)].append(gself(r))
    items = sorted(((k, float(np.mean(v))) for k, v in by.items()), key=lambda kv: -kv[1])
    return {
        "values": [{"k": k, "v": round(v, 2)} for k, v in items],
        "spread": round(items[0][1] - items[-1][1], 2) if items else None,
    }


def confound_stats(eps):
    """The three statistics docs/14 §8 commits to reporting, plus the dataset-clustered interval.

    The point of the ADME endpoints is that |r| and learnability come apart on them, so the
    collinearity that makes the five-endpoint trend ambiguous can be measured before and after.
    The nine points are resampled BY DATASET, not by endpoint: the Biogen four share a molecule
    set and are one cluster. (Measured: it barely matters -- the two intervals agree to 0.05 --
    which is itself worth showing rather than assuming.)
    """
    from scipy.stats import rankdata

    r = np.array([e["r"] for e in eps])
    g = np.array([e["gain"] for e in eps])
    z = np.array([e["trivial"] for e in eps])
    old = np.array([e["key"] not in BIOGEN for e in eps])

    def partial(x, y, w):
        rx, ry, rw = (rankdata(v) for v in (x, y, w))
        xy, xw, yw = (np.corrcoef(a, b)[0, 1] for a, b in ((rx, ry), (rx, rw), (ry, rw)))
        d = np.sqrt((1 - xw**2) * (1 - yw**2))
        return float((xy - xw * yw) / d) if d > 0 else float("nan")

    rng = np.random.default_rng(0)
    clusters = {}
    for i, e in enumerate(eps):
        clusters.setdefault(DATASET[e["key"]], []).append(i)
    units = list(clusters.values())
    boots = []
    for _ in range(20000):
        idx = [i for u in (units[j] for j in rng.integers(0, len(units), len(units))) for i in u]
        if len(set(r[idx])) < 3:
            continue
        v = spearmanr(r[idx], g[idx])[0]
        if np.isfinite(v):
            boots.append(v)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    def block(mask):
        return {
            "r_gain": round(float(spearmanr(r[mask], g[mask])[0]), 2),
            "learn_gain": round(float(spearmanr(z[mask], g[mask])[0]), 2),
            "r_learn": round(float(spearmanr(r[mask], z[mask])[0]), 2),
            "n": int(mask.sum()),
        }

    return {
        "five": block(old),
        "four": block(~old),
        "nine": block(np.ones(len(eps), bool)),
        "partial_nine": round(partial(r, g, z), 2),
        "nine_ci": [round(float(lo), 2), round(float(hi), 2)],
        "n_clusters": len(units),
    }


def compute() -> dict:
    """Every number the deck and the manuscript quote, computed once from the records.

    Returned rather than written, so `paper_journal`'s `build_artifacts.py` renders the same
    values into `numbers.tex` instead of recomputing them. One implementation, or the slide and
    the paper drift the way docs/13 §7.3's two columns did.
    """
    main_path, adme_path, feat_path = RECORDS["main"], RECORDS["adme"], RECORDS["feature"]
    if not main_path.exists():
        raise FileNotFoundError(
            f"{main_path} -- see REPRODUCING.md for where the records come from"
        )
    rows = load(main_path) + (load(adme_path) if adme_path.exists() else [])
    curves = [p for p in (curves_of(main_path), curves_of(adme_path)) if p.exists()]
    curve_rows = [r for p in curves for r in load(p)]
    live = [r for r in rows if not r.get("skip_reason")]
    ok = [r for r in live if not divergent(r)]
    feat = [r for p in feat_path if p.exists() for r in load(p) if not r.get("skip_reason")]

    out = {
        "totals": {
            "cells": len(rows),
            "trunks": n_trunks(rows),
            "folds": len({(r["endpoint"], r["split"], r["seed"]) for r in live}),
            "divergent": sum(1 for r in live if divergent(r)),
            "splits": sorted({r["split"] for r in live}),
            "seeds": sorted({r["seed"] for r in live}),
            "archs": len({(r["depth"], r["branch_depth"]) for r in live}),
            "lambdas": sorted({r["aux_weight"] for r in live if r["regime"] == "joint"}),
        },
        "frozen": {
            "arch": f"{FROZEN['depth']},{FROZEN['branch_depth']}",
            "lam": FROZEN["aux_weight"],
            "steps": FROZEN["steps"],
            "lr": FROZEN["lr"],
        },
        "datasets": len({DATASET[e] for e in ORDER}),
        "headline_splits": list(HEADLINE_SPLITS),
        "feature_endpoints": sorted({r["endpoint"] for r in feat}),
        "endpoints": [],
    }

    def ci_of(cells):
        v = [gself(r) for r in cells]
        if not v:
            return None, None, None
        # n_boot matches scripts/paper_results.py so every quoted interval agrees with docs/13.
        lo, hi = cluster_bootstrap_ci(np.array(v), [_trunk_key(r) for r in cells], n_boot=4000)
        return clean(np.mean(v)), clean(lo), clean(hi)

    blind_hits, blind_costs, frozen_costs = 0, [], []
    for ep in ORDER:
        # Headline = shifted splits only, per HEADLINE_SPLITS above. `all_*` keeps the version
        # docs/13 §7.2 and docs/14 §9.2 scored, so both are always on the record.
        cells = sel(ok, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FROZEN)
        floor_cells = sel(ok, splits=HEADLINE_SPLITS, endpoint=ep, aux=FLOOR, **FROZEN)
        all_cells = sel(ok, endpoint=ep, aux=AUX, **FROZEN)
        all_floor = sel(ok, endpoint=ep, aux=FLOOR, **FROZEN)
        gain, lo, hi = ci_of(cells)
        gain_all, lo_all, hi_all = ci_of(all_cells)

        anc = {
            (r["split"], r["seed"]): r["base_mae"]
            for r in sel(live, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **ANCHOR)
        }
        anc_ft = {
            (r["split"], r["seed"]): r["base_mae"]
            for r in sel(live, splits=HEADLINE_SPLITS, endpoint=ep, aux=AUX, **FEATURE_ANCHOR)
        }
        ft = {
            (r["split"], r["seed"]): r["base_mae"]
            for r in feat
            if r["endpoint"] == ep and r["split"] in HEADLINE_SPLITS
        }
        ttt_by_fold = {(r["split"], r["seed"]): r["ttt_mae"] for r in cells}
        keys = sorted(set(anc) & set(anc_ft) & set(ft) & set(ttt_by_fold))

        per_split = {}
        for sp in out["totals"]["splits"]:
            g = [gself(r) for r in all_cells if r["split"] == sp]
            f = [gself(r) for r in all_floor if r["split"] == sp]
            per_split[sp] = {
                "gain": round(float(np.mean(g)), 2) if g else None,
                "floor": round(float(np.mean(f)), 2) if f else None,
            }
        per_seed = {
            str(sd): round(float(np.mean([gself(r) for r in cells if r["seed"] == sd])), 2)
            for sd in out["totals"]["seeds"]
        }

        # Sensitivity: vary ONE axis, everything else at the frozen point.
        no_arch = {k: x for k, x in FROZEN.items() if k not in ("depth", "branch_depth")}
        no_lam = {k: x for k, x in FROZEN.items() if k != "aux_weight"}
        no_klr = {k: x for k, x in FROZEN.items() if k not in ("steps", "lr")}
        sens = {
            "arch": spread(
                sel(ok, endpoint=ep, aux=AUX, **no_arch),
                lambda r: f"{r['depth']},{r['branch_depth']}",
            ),
            "lam": spread(
                sel(ok, endpoint=ep, aux=AUX, **no_lam), lambda r: f"λ={r['aux_weight']:g}"
            ),
            "klr": spread(
                sel(ok, endpoint=ep, aux=AUX, **no_klr), lambda r: f"K{r['steps']}/{r['lr']:g}"
            ),
        }
        # ...and the same architecture axis with (1,0) removed: one shared block is a crippled
        # model, and it carries most of the apparent spread (docs/13 section 7.4, prediction 5).
        sens["arch_sane"] = spread(
            [
                r
                for r in sel(ok, endpoint=ep, aux=AUX, **no_arch)
                if (r["depth"], r["branch_depth"]) != (1, 0)
            ],
            lambda r: f"{r['depth']},{r['branch_depth']}",
        )

        # Would a validation-only rule have picked the best architecture? Truth = best test gain on
        # the SHIFTED splits; the rule reads val_mae on `random` only.
        cand = sel(ok, endpoint=ep, aux=AUX, **no_arch)
        shifted = [r for r in cand if r["split"] != "random"]
        ident = [r for r in cand if r["split"] == "random" and r.get("val_mae") is not None]
        truth_g = collections.defaultdict(list)
        for r in shifted:
            truth_g[(r["depth"], r["branch_depth"])].append(gself(r))
        val_g = collections.defaultdict(list)
        for r in ident:
            val_g[(r["depth"], r["branch_depth"])].append(r["val_mae"])
        truth = max(truth_g, key=lambda a: np.mean(truth_g[a]))
        pick = min(val_g, key=lambda a: np.mean(val_g[a]))
        cost = float(np.mean(truth_g[truth]) - np.mean(truth_g[pick]))
        fcost = float(
            np.mean(truth_g[truth]) - np.mean(truth_g[(FROZEN["depth"], FROZEN["branch_depth"])])
        )
        blind_hits += pick == truth
        blind_costs.append(cost)
        frozen_costs.append(fcost)

        out["endpoints"].append(
            {
                "key": ep,
                "name": PRETTY[ep],
                "dataset": DATASET[ep],
                "biogen": ep in BIOGEN,
                "n": n_curated(ep),
                "r": round(CLOGP_DOMINANCE[ep], 3),
                "base": round(float(np.mean([r["base_mae"] for r in cells])), 4),
                "ttt": round(float(np.mean([r["ttt_mae"] for r in cells])), 4),
                "gain": gain,
                "lo": lo,
                "hi": hi,
                "floor": clean(np.mean([gself(r) for r in floor_cells])),
                # The same quantities over all three splits -- the convention docs/13 §7.2 and
                # docs/14 §9.2 used -- reported alongside, never instead.
                "gain_all": gain_all,
                "lo_all": lo_all,
                "hi_all": hi_all,
                "floor_all": clean(np.mean([gself(r) for r in all_floor])),
                "helped": round(float(np.mean([r["frac_helped"] for r in cells])), 2),
                # Paired by (split, seed) -- the mean of per-fold improvements, which is what the
                # slide's caption claims. `scripts/paper_results.py` prints the ratio of the pooled
                # means instead, so docs/13 section 7.3 reads up to ~0.7 points lower; both are
                # printed below so the difference stays visible rather than looking like drift.
                # `clean` -> None when the fold set is empty: the four Biogen endpoints have no
                # cLogP-as-a-feature run, and an absent baseline is not a zero.
                "feature": clean(np.mean([100 * (anc_ft[k] - ft[k]) / anc_ft[k] for k in keys])),
                "ttt_vs_std": clean(
                    np.mean([100 * (anc[k] - ttt_by_fold[k]) / anc[k] for k in keys])
                ),
                "feature_pooled": clean(
                    100
                    * (np.mean([anc_ft[k] for k in keys]) - np.mean([ft[k] for k in keys]))
                    / np.mean([anc_ft[k] for k in keys])
                ),
                "ttt_vs_std_pooled": clean(
                    100
                    * (np.mean([anc[k] for k in keys]) - np.mean([ttt_by_fold[k] for k in keys]))
                    / np.mean([anc[k] for k in keys])
                ),
                # Over all three splits, as docs/13 §7.1 presented it: a property of the endpoint.
                "trivial": round(
                    learnability(
                        live, ep, splits=("random", "scaffold", "umap"), anchor=ANCHOR, aux=AUX
                    ),
                    1,
                ),
                "null_floor_pass": round(floor_pass(curve_rows, ep, FLOOR)),
                "per_split": per_split,
                "per_seed": per_seed,
                "sens": sens,
            }
        )

    x = [e["r"] for e in out["endpoints"]]
    y = [e["gain"] for e in out["endpoints"]]
    out["spearman_all"] = round(float(spearmanr(x, y)[0]), 2)
    out["spearman_nodev"] = round(float(spearmanr(x[1:], y[1:])[0]), 2)
    out["confound"] = confound_stats(out["endpoints"])
    out["blind_rule"] = {
        "hits": int(blind_hits),
        "n": len(blind_costs),
        "mean_cost": round(float(np.mean(blind_costs)), 2),
        "frozen_cost": round(float(np.mean(frozen_costs)), 2),
    }

    return out
