# Ported from ../MolTTT/molttt/analysis/alignment_mechanism.py @ 2026-08-02 (cluster_bootstrap_ci,
# cluster_sign_flip_test, intraclass_correlation, bh_qvalues, _cluster_codes), including both
# hard-won guards: k<2 -> (NaN CI, p=1.0), and the ULP tolerance in the sign-flip comparison.
"""Scaffold-clustered inference. The default unit of analysis is the **scaffold**, not the molecule.

Molecules in a shifted test fold are not independent: a congeneric series contributes roughly one
observation, not `len(series)`. Treating them as independent is badly anti-conservative — MolTTT
found 30 of 422 folds "significant" under a per-molecule test and **zero** after clustering by
Murcko scaffold. Every function here resamples or permutes clusters; the naive per-molecule number
is computed alongside only so the inflation stays measurable rather than hidden.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

NOT_SIGNIFICANT = "not_significant"
# Deliberately not the more natural "null": pandas coerces that string to NaN on read, and
# `NaN != "null"` is True, so every downstream `label != "null"` filter would match every row.


def _cluster_codes(clusters) -> np.ndarray:
    """Map arbitrary cluster labels to contiguous integer codes 0..k-1."""
    _, codes = np.unique(np.asarray(clusters, dtype=object), return_inverse=True)
    return codes


def cluster_bootstrap_ci(
    values, clusters, n_boot: int = 5000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile CI for the mean, resampling **clusters** with replacement.

    Returns ``(nan, nan)`` when there are fewer than two clusters: resampling a single cluster
    always returns the same molecules, so the interval collapses to zero width and would read as
    infinite precision when in fact the fold carries no independent replication at all.
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan"), float("nan")
    codes = _cluster_codes(clusters)
    k = len(np.unique(codes))
    if k < 2:
        return float("nan"), float("nan")
    members = [np.flatnonzero(codes == c) for c in range(k)]
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        picks = rng.integers(0, k, size=k)
        # Concatenating members reproduces each drawn cluster at its true size, so large series
        # keep their weight in the mean.
        boots[b] = v[np.concatenate([members[p] for p in picks])].mean()
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def cluster_sign_flip_test(values, clusters, n_perm: int = 10000, seed: int = 42) -> float:
    """Two-sided cluster sign-flip permutation test for ``mean(values) == 0``.

    Under the null that the distribution is symmetric about zero, flipping the sign of a whole
    cluster is exchangeable. Returns exactly 1.0 for a single cluster — both possible sign
    assignments give the same ``|mean|``, so the fold carries no evidence either way.
    """
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return float("nan")
    codes = _cluster_codes(clusters)
    k = len(np.unique(codes))
    if k < 2:
        return 1.0
    obs = abs(v.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, k))
    perm_means = np.abs((signs[:, codes] * v).mean(axis=1))
    # Compare with a tolerance, not bare `>=`. NumPy blocks a 1-D reduction differently from an
    # axis-1 reduction of a 2-D array, so a permutation mathematically identical to the observed
    # statistic can land an ULP below it. Without this, a fold whose permutations all tie with the
    # observed mean counts zero exceedances and is handed the p-value floor — maximal significance
    # for a fold carrying no evidence.
    tol = 1e-12 + 1e-9 * obs
    return float((1 + int((perm_means >= obs - tol).sum())) / (1 + n_perm))


def intraclass_correlation(values, clusters) -> dict:
    """One-way-ANOVA ICC plus the design effect and effective sample size it implies.

    ``design_effect = 1 + (m̄ − 1)·ICC`` and ``ess = n / design_effect``. Reporting ESS next to n is
    the compact way to show how much of a fold's apparent sample size is real: an ESS of 4 on 114
    molecules says the CI should be ~5x wider than the naive one.
    """
    v = np.asarray(values, dtype=float)
    n = v.size
    if n == 0:
        return {"icc": float("nan"), "n_clusters": 0, "design_effect": float("nan"), "ess": 0.0}
    codes = _cluster_codes(clusters)
    k = len(np.unique(codes))
    if k < 2 or k == n:
        # All one cluster, or all singletons: ICC is undefined / zero respectively.
        icc = 1.0 if k < 2 else 0.0
        deff = 1.0 + (n / max(k, 1) - 1.0) * icc
        return {"icc": icc, "n_clusters": k, "design_effect": deff, "ess": n / max(deff, 1e-12)}

    grand = v.mean()
    sizes = np.array([int((codes == c).sum()) for c in range(k)], dtype=float)
    means = np.array([v[codes == c].mean() for c in range(k)])
    ms_between = float((sizes * (means - grand) ** 2).sum() / (k - 1))
    ms_within = float(sum(((v[codes == c] - means[c]) ** 2).sum() for c in range(k)) / (n - k))
    m0 = (n - (sizes**2).sum() / n) / (k - 1)
    denom = ms_between + (m0 - 1.0) * ms_within
    icc = 0.0 if denom <= 0 else float((ms_between - ms_within) / denom)
    icc = min(max(icc, 0.0), 1.0)
    deff = 1.0 + (n / k - 1.0) * icc
    return {
        "icc": icc,
        "n_clusters": k,
        "design_effect": float(deff),
        "ess": float(n / max(deff, 1e-12)),
    }


def bh_qvalues(pvalues) -> np.ndarray:
    """Benjamini-Hochberg FDR-adjusted q-values, passing NaN through as NaN.

    NaN tolerance matters: a fold with one scaffold has no p-value, and letting that poison the
    whole vector would silently drop every other fold's correction.
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    if ok.sum() == 0:
        return out
    out[ok] = stats.false_discovery_control(p[ok], method="bh")
    return out


def naive_binomial_p(values) -> float:
    """Per-molecule sign test — the anti-conservative comparator, reported only to expose inflation."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v != 0)]
    if v.size == 0:
        return float("nan")
    return float(stats.binomtest(int((v > 0).sum()), v.size, 0.5).pvalue)


def fold_significance(
    values, clusters, *, n_boot: int = 5000, n_perm: int = 10000, seed: int = 42
) -> dict:
    """Every statistic for one fold: naive and cluster-corrected, side by side.

    ``label`` is the verdict a downstream table should read: ``"positive"``, ``"negative"`` or
    ``NOT_SIGNIFICANT``, decided by the **clustered** CI, never the naive p-value.
    """
    v = np.asarray(values, dtype=float)
    lo, hi = cluster_bootstrap_ci(v, clusters, n_boot=n_boot, seed=seed)
    p_cluster = cluster_sign_flip_test(v, clusters, n_perm=n_perm, seed=seed)
    icc = intraclass_correlation(v, clusters)

    if np.isfinite(lo) and lo > 0:
        label = "positive"
    elif np.isfinite(hi) and hi < 0:
        label = "negative"
    else:
        label = NOT_SIGNIFICANT

    return {
        "n": int(v.size),
        "mean": float(v.mean()) if v.size else float("nan"),
        "ci_lo": lo,
        "ci_hi": hi,
        "p_cluster": p_cluster,
        "p_naive": naive_binomial_p(v),
        "label": label,
        **icc,
    }


def cluster_bootstrap_corr_ci(
    x, y, clusters, n_boot: int = 5000, seed: int = 42, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile CI for **Pearson r(x, y)**, resampling clusters with replacement.

    `cluster_bootstrap_ci` cannot do this by being called twice: the two vectors have to be
    resampled on ONE index set, or the resampled pairing is not the data's pairing and the
    interval describes a correlation nobody measured.

    Returns ``(nan, nan)`` below two clusters, for the reason the mean version does. A resample in
    which either vector is constant has no correlation; those draws are DROPPED rather than
    propagated as NaN, and `corr_cluster_stats` reports how many there were -- a fold where most
    draws degenerate is one scaffold wearing a confidence interval.
    """
    lo, hi, _n_bad = _corr_boot(x, y, clusters, n_boot=n_boot, seed=seed, alpha=alpha)
    return lo, hi


def _corr_boot(x, y, clusters, *, n_boot: int, seed: int, alpha: float):
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    if a.size == 0 or a.size != b.size:
        return float("nan"), float("nan"), 0
    codes = _cluster_codes(clusters)
    k = len(np.unique(codes))
    if k < 2:
        return float("nan"), float("nan"), 0
    members = [np.flatnonzero(codes == c) for c in range(k)]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        picks = rng.integers(0, k, size=k)
        idx = np.concatenate([members[p] for p in picks])
        aa, bb = a[idx], b[idx]
        if aa.std() == 0 or bb.std() == 0:
            continue
        boots.append(np.corrcoef(aa, bb)[0, 1])
    n_bad = n_boot - len(boots)
    if len(boots) < 2:
        return float("nan"), float("nan"), n_bad
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi), n_bad


def corr_cluster_stats(x, y, clusters, *, n_boot: int = 5000, seed: int = 42) -> dict:
    """``r`` with its clustered interval, and the per-molecule SE beside it.

    ``se_naive = sqrt((1 - r**2) / (n - 2))`` is the anti-conservative comparator and is reported
    only so the inflation stays visible -- the same rule `fold_significance` follows by returning
    `p_naive` next to `p_cluster`. On a congeneric test fold it is several times too small.
    """
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b = a[ok], b[ok]
    cl = np.asarray(clusters, dtype=object)[ok]
    n = int(a.size)
    r = float(np.corrcoef(a, b)[0, 1]) if n >= 3 and a.std() > 0 and b.std() > 0 else float("nan")
    lo, hi, n_bad = _corr_boot(a, b, cl, n_boot=n_boot, seed=seed, alpha=0.05)
    se_naive = float(np.sqrt((1 - r**2) / (n - 2))) if n > 2 and np.isfinite(r) else float("nan")
    return {
        "r": r,
        "ci_lo": lo,
        "ci_hi": hi,
        "se_naive": se_naive,
        "n": n,
        "n_clusters": int(len(np.unique(_cluster_codes(cl)))) if n else 0,
        "n_degenerate": int(n_bad),
    }
