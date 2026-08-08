# Ported from ../focalign/focalign/evaluate.py @ 2026-08-02. Divergence: MAE added and made the
# primary metric — it is what TTT deltas are reported in, in both MolTTT and BindTTT, so the
# comparison to their numbers has to be like-for-like.
"""Regression metrics, computed in the endpoint's raw units."""

from __future__ import annotations

import numpy as np
from scipy import stats


def regression_metrics(y_true, y_pred) -> dict:
    """MAE (primary), RMSE, RAE, R², Pearson and Spearman.

    RAE (relative absolute error, MAE divided by the MAE of the mean predictor) is kept alongside
    MAE because per-fold R² is useless on shifted folds — MolTTT measured a median R² of −0.21 even
    for the published reference models, since a small congeneric fold has little variance to explain
    and a systematic offset. RAE degrades gracefully where R² does not.
    """
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    n = y_true.size
    if n == 0:
        return {k: float("nan") for k in ("mae", "rmse", "rae", "r2", "pearson", "spearman", "n")}

    err = y_pred - y_true
    mae = float(np.abs(err).mean())
    baseline_mae = float(np.abs(y_true - y_true.mean()).mean())
    ss_res = float((err**2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())

    out = {
        "n": int(n),
        "mae": mae,
        "rmse": float(np.sqrt((err**2).mean())),
        "rae": mae / baseline_mae if baseline_mae > 0 else float("nan"),
        "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan"),
    }
    if n >= 3 and y_true.std() > 0 and y_pred.std() > 0:
        out["pearson"] = float(stats.pearsonr(y_true, y_pred).statistic)
        out["spearman"] = float(stats.spearmanr(y_true, y_pred).statistic)
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out
