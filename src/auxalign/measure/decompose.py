# Decomposition machinery ported in spirit from ../MolTTT/molttt/analysis/alignment_mechanism.py
# @ 2026-08-02 (decompose_alignment, variance_attribution, sign_independence_test, IDENTITY_ATOL,
# RESID_UNSTABLE_ATOL). Divergence: MolTTT recovers `g` post-hoc from a stored CSV because its aux
# residual is unobservable; here both terms are measured directly, and the new rho_sign split is added.
"""Exact decompositions of the alignment, and the diagnostics that read them.

Two identities, both exact by construction (population covariance, ddof=0):

    mean_cosine = mean(s_main)·mean(g)          + Cov(s_main, g)              [MolTTT's split]
    mean_cosine = rho_sign  ·mean(h)            + Cov(s_main·s_aux, h)        [the new split]

with ``rho_sign = mean(s_main·s_aux)``. The second holds only for `scalar_mse` tasks.

What the split is *for*: MolTTT found the label-dependent bias term carried 84.8% of cross-fold
variance while being statistically independent of the label-free term, which is precisely why no
label-free gate could exist there. Running the same attribution here is how this project learns
whether it has escaped that or merely relocated it.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

# The recorded cosine and its reconstruction should agree to machine precision; anything above this
# means the two halves were computed against different model states.
IDENTITY_ATOL = 1e-9

# Below this |residual| the sign is decided by numerical noise rather than by the model's error.
# Because the cosine is scale-invariant, such a molecule still contributes |cos| = |h| at FULL
# magnitude with an essentially random sign — it is contamination, not a small perturbation. Flagged
# rather than dropped: the sensitivity check is the point.
RESID_UNSTABLE_ATOL = 0.05


def _cov(a: np.ndarray, b: np.ndarray) -> float:
    """Population covariance (ddof=0), so ``mean(ab) == mean(a)mean(b) + Cov(a,b)`` holds exactly."""
    return float(((a - a.mean()) * (b - b.mean())).mean())


def decompose_alignment(records) -> dict:
    """Both decompositions of a fold's mean cosine, with their reconstruction errors.

    ``recon_err`` must be ~0. It is returned rather than asserted because a nonzero value is
    diagnostic information (it says the two gradients came from different model states), not
    something to crash on mid-sweep.
    """
    cos = np.array([r["cos_full"] for r in records], dtype=np.float64)
    g = np.array([r["g"] for r in records], dtype=np.float64)
    s_main = np.array([r["s_main"] for r in records], dtype=np.float64)

    mean_cos = float(cos.mean())
    out = {
        "mean_cosine": mean_cos,
        "mean_s_main": float(s_main.mean()),
        "mean_g": float(g.mean()),
        "bias_term": float(s_main.mean() * g.mean()),
        "instance_term": _cov(s_main, g),
    }
    out["recon_err"] = abs(mean_cos - (out["bias_term"] + out["instance_term"]))
    out["identity_ok"] = bool(out["recon_err"] <= IDENTITY_ATOL)

    s_aux = np.array([r["s_aux"] for r in records], dtype=np.float64)
    h = np.array([r["h"] for r in records], dtype=np.float64)
    if np.isfinite(s_aux).all() and np.isfinite(h).all():
        prod = s_main * s_aux
        out.update(
            rho_sign=float(prod.mean()),
            mean_h=float(h.mean()),
            sign_term=float(prod.mean() * h.mean()),
            geom_term=_cov(prod, h),
            decomp_exact=True,
        )
        out["recon_err_h"] = abs(mean_cos - (out["sign_term"] + out["geom_term"]))
        out["identity_ok_h"] = bool(out["recon_err_h"] <= IDENTITY_ATOL)

        r_aux = np.array([r["r_aux"] for r in records], dtype=np.float64)
        r_main = np.array([r["r_main"] for r in records], dtype=np.float64)
        out["frac_resid_unstable"] = float(
            ((np.abs(r_main) < RESID_UNSTABLE_ATOL) | (np.abs(r_aux) < RESID_UNSTABLE_ATOL)).mean()
        )
    else:
        out.update(
            rho_sign=float("nan"),
            mean_h=float("nan"),
            sign_term=float("nan"),
            geom_term=float("nan"),
            recon_err_h=float("nan"),
            identity_ok_h=False,
            decomp_exact=False,
            frac_resid_unstable=float("nan"),
        )
    return out


def variance_attribution(fold_rows, terms=("bias_term", "instance_term")) -> dict:
    """How much of the cross-fold variance in mean cosine each term accounts for.

    Shares are ``Cov(term, mean_cosine) / Var(mean_cosine)``; they sum to 1 exactly when the terms
    sum to the total, which is what makes this readable as an attribution rather than a set of
    unrelated correlations. MolTTT's answer was `bias_term` 84.8%.
    """
    total = np.array([r["mean_cosine"] for r in fold_rows], dtype=np.float64)
    if total.size < 2:
        return {"n_folds": int(total.size)}
    var = float(total.var())
    out = {"n_folds": int(total.size), "var_mean_cosine": var}
    if var <= 0:
        return out
    for t in terms:
        vals = np.array([r.get(t, np.nan) for r in fold_rows], dtype=np.float64)
        out[f"share_{t}"] = float("nan") if not np.isfinite(vals).all() else _cov(vals, total) / var
    return out


def sign_independence_test(fold_rows) -> dict:
    """Fisher exact on ``sign(mean s_main·s_aux)`` vs ``sign(mean h)`` across folds.

    MolTTT's decisive test. If the label-dependent factor and the label-free geometry are
    independent (it measured OR 1.02, p = 1.00), then knowing the label-free half tells you nothing
    about the sign of the alignment — which is exactly why no deployable gate could exist. A gate
    claim in this repo has to survive this test first.
    """
    rho = np.array([r.get("rho_sign", np.nan) for r in fold_rows], dtype=np.float64)
    h = np.array([r.get("mean_h", np.nan) for r in fold_rows], dtype=np.float64)
    ok = np.isfinite(rho) & np.isfinite(h) & (rho != 0) & (h != 0)
    if ok.sum() < 4:
        return {"n": int(ok.sum()), "odds_ratio": float("nan"), "p": float("nan")}
    a = rho[ok] > 0
    b = h[ok] > 0
    table = [
        [int((a & b).sum()), int((a & ~b).sum())],
        [int((~a & b).sum()), int((~a & ~b).sum())],
    ]
    odds, p = stats.fisher_exact(table)
    return {"n": int(ok.sum()), "table": table, "odds_ratio": float(odds), "p": float(p)}


def corr_pair(x, y) -> dict:
    """Pearson and Spearman with p-values, NaN-tolerant."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return {
            "n": int(ok.sum()),
            "pearson": float("nan"),
            "pearson_p": float("nan"),
            "spearman": float("nan"),
            "spearman_p": float("nan"),
        }
    pr = stats.pearsonr(x[ok], y[ok])
    sr = stats.spearmanr(x[ok], y[ok])
    return {
        "n": int(ok.sum()),
        "pearson": float(pr.statistic),
        "pearson_p": float(pr.pvalue),
        "spearman": float(sr.statistic),
        "spearman_p": float(sr.pvalue),
    }
