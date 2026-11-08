"""Per-endpoint model-quality numbers the paper quotes, computed from the records.

Until 2026-10-15 these lived as hand-copied dicts in `paper_journal/slides/build_data.py`
(`TRIVIAL`, `NULL_FLOOR_PASS`, `N_CURATED`) and a typed trunk count, so a re-run moved every
other number in the paper while these stayed put. They are now functions of the record files,
shared by `scripts/paper_results.py` and `build_data.py`, so the two cannot disagree either.
"""

from __future__ import annotations

import collections

import numpy as np

_TRIVIAL_CACHE: dict = {}


def trivial_mae(endpoint: str, split: str, seed: int, instance_cap: int | None) -> float:
    """MAE of predicting the TRAIN mean, in raw units, on the rows a cell was scored on.

    `y` is stored standardised by the train fold, so `y_raw - y_mean == y_std * y` and the
    train-mean predictor's error is exactly `y_std * mean|y|`. The rows are `sun.eval_rows`, the
    same subsample the cell's `base_mae` was read on -- the full fold when the run was uncapped.
    """
    from ..data.loaders import load_endpoint
    from ..sun import eval_rows

    key = (endpoint, split, seed, instance_cap)
    if key not in _TRIVIAL_CACHE:
        ep = load_endpoint(endpoint, split=split, seed=seed)
        rows = eval_rows(ep.test, instance_cap)
        _TRIVIAL_CACHE[key] = float(ep.y_std * np.abs(ep.y[rows]).mean())
    return _TRIVIAL_CACHE[key]


_SCALE_CACHE: dict = {}


def label_scale(endpoint: str, split: str, seed: int) -> float:
    """The train-fold standard deviation of the label, i.e. raw units per standardised unit.

    `y` is stored standardised on the train fold, so every MAE on a record row is in standardised
    units and `raw_mae == y_std * mae`. A table that prints "MAE" without this factor is quoting a
    unitless number under a column headed with the endpoint's real units, which is how a reader
    concludes the model is ten times better (or worse) than it is.
    """
    from ..data.loaders import load_endpoint

    key = (endpoint, split, seed)
    if key not in _SCALE_CACHE:
        _SCALE_CACHE[key] = float(load_endpoint(endpoint, split=split, seed=seed).y_std)
    return _SCALE_CACHE[key]


def learnability(rows, endpoint: str, *, splits, anchor: dict, aux: str) -> float:
    """Percent better than a train-mean predictor, on the unadapted anchor model.

    Averaged per (split, seed) fold, then over folds. A property of the endpoint, not of the
    adaptation, which is why it reads the anchor and not the frozen recipe.
    """
    by_fold: dict = collections.defaultdict(list)
    for r in rows:
        if r.get("skip_reason") or r["endpoint"] != endpoint or r["aux"] != aux:
            continue
        if r["split"] not in splits or any(r.get(k) != v for k, v in anchor.items()):
            continue
        by_fold[(r["split"], r["seed"], r.get("instance_cap"))].append(r["base_mae"])
    if not by_fold:
        return float("nan")
    return float(
        np.mean(
            [
                100 * (1 - np.mean(v) / trivial_mae(endpoint, sp, sd, cap))
                for (sp, sd, cap), v in by_fold.items()
            ]
        )
    )


def floor_pass(curves, endpoint: str, aux: str) -> float:
    """Percent of joint trunks whose kept-epoch aux VAL loss beats the trivial-predictor floor.

    For `null_random` this should be ~0: a head that generalised on a noise target would mean the
    rig leaks. The same computation as `paper_results.section_health`'s `aux<floor` column.
    """
    tk = ("endpoint", "split", "seed", "depth", "branch_depth", "aux", "regime", "aux_weight")
    by = collections.defaultdict(list)
    for r in curves:
        if r["regime"] == "joint" and r["endpoint"] == endpoint and r["aux"] == aux:
            by[tuple(r[k] for k in tk)].append(r)
    if not by:
        return float("nan")
    hits = []
    for rs in by.values():
        rs.sort(key=lambda r: r["epoch"])
        best = next((r for r in rs if r["is_best"]), rs[-1])
        floor = best.get("aux_floor_val")
        hits.append(
            bool(floor and best["val_loss_aux"] is not None and best["val_loss_aux"] < floor)
        )
    return float(100 * np.mean(hits))


def n_curated(endpoint: str) -> int:
    """Molecules after curation v1, from the committed fold pins (any fold: the total is fixed)."""
    from ..data.paper_folds import FOLDS, fold_id, load_pins

    p = load_pins()[fold_id(endpoint, "random", 0)]
    return int(sum(p[f"n_{w}"] for w in FOLDS))


def n_trunks(rows) -> int:
    """Distinct trained models behind a set of rows, by the pooled-statistics trunk key."""
    from .pooled import _trunk_key

    return len({_trunk_key(r) for r in rows if not r.get("skip_reason")})
