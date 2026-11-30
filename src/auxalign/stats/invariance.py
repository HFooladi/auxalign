"""Is the auxiliary--label relation invariant across groupings of the data?

The question `docs/23` exists to answer: for one endpoint, does `r(descriptor, label)` stay the
same when the molecules are partitioned differently -- a different seed, a different grouping
scheme, the held-out fold rather than the training one? That is the invariance-across-environments
question of the OOD literature (Peters et al. 2016; Arjovsky et al. 2019; Krueger et al. 2021),
asked of the *data* rather than of a learned predictor.

**The whole difficulty is the null, and the obvious null is wrong.** The tempting move is to put a
standard error on each correlation -- `(1 - r^2)/sqrt(n - 3)`, or `1/sqrt(n - 3)` in Fisher z --
and call any larger movement real. Two assumptions behind that formula fail here, both in the
anti-conservative direction:

1. **The folds partition one fixed dataset.** Train and test `r` are not two independent estimates
   of a superpopulation parameter; they are complementary halves of a finite set, so they are
   dependent and the variance of their difference is not the sum of their variances.
2. **Whole groups move together.** A scaffold split never splits a Murcko group and a UMAP split
   never splits a cluster, so the effective number of independent units is the number of *groups*,
   not the number of molecules. Measured on the paper's folds, a scaffold-clustered bootstrap
   inflates SE(z) by 1.01x to 2.22x depending on how congeneric the fold is.

Together these made AqSolDB's scaffold-split drift read as 11.5x its "noise floor" when the honest
figure is near 2x, and made every descriptor look non-invariant under UMAP when none of them is.

**The null used here is re-randomization.** Rebuild the split from the *same group structure* at
the *same fold sizes*, assigning groups in random order instead of `splits._grouped_assign`'s
largest-first order. Largest-first is the single ingredient that turns a partition into a shift --
train gets the dense core of chemical space, test the rare outlying groups -- so holding the
grouping fixed and randomizing only the order isolates it. Everything else (finite-population
dependence, group sizes, fold sizes, the label distribution) is held exactly, because it is the
same molecules in the same groups.

The null therefore answers: *how much would this correlation move if we grouped the data this
coarsely but did not deliberately shift it?* An observed drift at the null means the relation is
invariant and the movement is a mechanical consequence of coarse grouping. Only drift above the
null is evidence that the shift itself breaks the relation.
"""

from __future__ import annotations

import numpy as np

# atanh(1) is infinite, and a fold where the descriptor and the label agree exactly would otherwise
# poison every mean it enters. Clipping at this bound caps |z| near 7.3, far outside any real fold.
_R_CLIP = 1.0 - 1e-6


def fisher_z(r):
    """Fisher's variance-stabilizing transform, clipped so |r| = 1 cannot produce an infinity."""
    return np.arctanh(np.clip(np.asarray(r, dtype=float), -_R_CLIP, _R_CLIP))


def inverse_fisher_z(z):
    """Back to correlation units, for display."""
    return np.tanh(np.asarray(z, dtype=float))


def naive_se_z(n: int) -> float:
    """The textbook `1/sqrt(n - 3)` SE of Fisher z, assuming independent molecules.

    Wrong here for the two reasons in the module docstring. It is computed and recorded anyway, so
    the inflation over the honest figure stays measurable rather than hidden -- the same rule the
    repo applies to per-molecule versus scaffold-clustered inference.
    """
    return float("nan") if n <= 3 else float(1.0 / np.sqrt(n - 3))


def correlation(x, y) -> float:
    """Pearson r, returning NaN rather than raising when a fold is degenerate."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    a, b = a[ok], b[ok]
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def assign_groups(groups, quotas, order) -> tuple[np.ndarray, ...]:
    """Assign whole groups to folds in `order`, each to whichever fold is furthest short of quota.

    This is `splits._grouped_assign`'s loop with the ordering lifted out as an argument. The real
    splitter sorts largest-first; the null passes a random permutation. Keeping the assignment rule
    byte-identical is what makes the comparison a controlled one -- the two differ in the ordering
    and in nothing else, which `tests/test_invariance.py` pins by reproducing `_grouped_assign`'s
    exact output when handed its own largest-first order.
    """
    folds: list[list[int]] = [[], [], []]
    for g in order:
        deficits = [q - len(f) for q, f in zip(quotas, folds, strict=True)]
        folds[int(np.argmax(deficits))] += list(groups[g])
    return tuple(np.asarray(f, dtype=int) for f in folds)


def group_codes(labels) -> list[np.ndarray]:
    """Group index lists from arbitrary group labels (Murcko strings, UMAP cluster ints)."""
    _, codes = np.unique(np.asarray(labels, dtype=object), return_inverse=True)
    return [np.flatnonzero(codes == c) for c in range(int(codes.max()) + 1)]


def drift(x, y, train_idx, test_idx) -> float:
    """|z(r_test) - z(r_train)| -- how far the relation moves from the training fold to the test one.

    Absolute, because the two shifted splits move it in opposite directions on different endpoints
    (cLogP's grip on AqSolDB solubility weakens; on microsomal clearance it strengthens) and a
    signed mean over endpoints would cancel a real effect to zero.
    """
    r_tr = correlation(np.asarray(x)[train_idx], np.asarray(y)[train_idx])
    r_te = correlation(np.asarray(x)[test_idx], np.asarray(y)[test_idx])
    if not (np.isfinite(r_tr) and np.isfinite(r_te)):
        return float("nan")
    return float(abs(fisher_z(r_te) - fisher_z(r_tr)))


def null_drift(x, y, groups, quotas, *, n_draw: int = 1000, seed: int = 42) -> np.ndarray:
    """The drift distribution under re-randomization of `groups` at the fixed `quotas`.

    One draw = one partition built by `assign_groups` from a random group order. Returns the finite
    draws only; a draw whose test fold is degenerate (constant descriptor, too few molecules) is
    dropped rather than counted as zero drift, which would bias the null downward.
    """
    rng = np.random.default_rng(seed)
    k = len(groups)
    out = np.empty(n_draw)
    for b in range(n_draw):
        tr, _va, te = assign_groups(groups, quotas, rng.permutation(k))
        out[b] = drift(x, y, tr, te)
    return out[np.isfinite(out)]


def excess_ratio(observed, null_draws, *, n_resample: int = 10000, seed: int = 42) -> dict:
    """How far the observed drift sits above what re-randomizing the same grouping produces.

    `observed` is the handful of real folds (five seeds); `null_draws` is `null_drift`'s output.
    The ratio of means is the effect size. The p-value compares the observed *mean of m* against
    the null distribution of a mean of m draws, not against single draws -- with m = 5 the sampling
    error on the observed mean is large, and testing it against the single-draw distribution would
    read ordinary small-sample noise as signal. (It did during planning: AqSolDB's random split,
    where the null is by construction exactly right, came out at 1.5x on a mean-to-mean reading.)
    """
    obs = np.asarray(observed, dtype=float)
    obs = obs[np.isfinite(obs)]
    nul = np.asarray(null_draws, dtype=float)
    nul = nul[np.isfinite(nul)]
    if obs.size == 0 or nul.size < 2:
        return {
            "n_obs": int(obs.size),
            "n_null": int(nul.size),
            "obs_mean": float(obs.mean()) if obs.size else float("nan"),
            "null_mean": float(nul.mean()) if nul.size else float("nan"),
            "ratio": float("nan"),
            "p": float("nan"),
            "ratio_lo": float("nan"),
            "ratio_hi": float("nan"),
        }
    rng = np.random.default_rng(seed)
    obs_mean = float(obs.mean())
    null_mean = float(nul.mean())
    means = nul[rng.integers(0, nul.size, size=(n_resample, obs.size))].mean(axis=1)
    p = float((1 + int((means >= obs_mean).sum())) / (1 + n_resample))
    # Interval on the ratio from resampling the observed folds; with five of them it is coarse, and
    # saying so is better than a smooth interval that implies precision the design does not have.
    boot = obs[rng.integers(0, obs.size, size=(n_resample, obs.size))].mean(axis=1) / null_mean
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "n_obs": int(obs.size),
        "n_null": int(nul.size),
        "obs_mean": obs_mean,
        "null_mean": null_mean,
        "ratio": obs_mean / null_mean,
        "p": p,
        "ratio_lo": float(lo),
        "ratio_hi": float(hi),
    }


def spread_ratio(observed_z, null_z, *, n_resample: int = 10000, seed: int = 42) -> dict:
    """Does re-running one grouping scheme at a new seed move the relation more than chance?

    The companion to `excess_ratio`, and the direct answer to "how much does it vary across seeds".
    `observed_z` is the test-fold Fisher z of the real seeds, `null_z` the same quantity over the
    re-randomized draws. Compares standard deviations, so the units are those of z.
    """
    obs = np.asarray(observed_z, dtype=float)
    obs = obs[np.isfinite(obs)]
    nul = np.asarray(null_z, dtype=float)
    nul = nul[np.isfinite(nul)]
    if obs.size < 2 or nul.size < 2:
        return {"obs_sd": float("nan"), "null_sd": float("nan"), "ratio": float("nan"), "p": 1.0}
    rng = np.random.default_rng(seed)
    obs_sd = float(obs.std(ddof=1))
    null_sd = float(nul.std(ddof=1))
    sds = nul[rng.integers(0, nul.size, size=(n_resample, obs.size))].std(axis=1, ddof=1)
    return {
        "obs_sd": obs_sd,
        "null_sd": null_sd,
        "ratio": obs_sd / null_sd if null_sd > 0 else float("nan"),
        "p": float((1 + int((sds >= obs_sd).sum())) / (1 + n_resample)),
    }


def cluster_plan(clusters):
    """Precompute the ragged structure a clustered resample needs, once per fold partition.

    Returns ``(order, starts, counts)``: `order` lists the row indices sorted by cluster, so
    cluster `c` occupies ``order[starts[c] : starts[c] + counts[c]]``. `resample_index` turns a
    vector of cluster picks into a row index array with no Python-level loop over clusters, which
    is what makes a 2000-draw bootstrap affordable on a 7000-molecule training fold.
    """
    codes = np.asarray(clusters, dtype=object)
    _, codes = np.unique(codes, return_inverse=True)
    order = np.argsort(codes, kind="stable")
    counts = np.bincount(codes)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    return order, starts, counts


def resample_index(plan, picks) -> np.ndarray:
    """Row indices for one clustered resample, fully vectorized.

    Each drawn cluster is reproduced at its true size, so a large congeneric series keeps its
    weight -- the same property `clustered.cluster_bootstrap_ci` gets by concatenating members.
    """
    order, starts, counts = plan
    take = counts[picks]
    out_starts = np.concatenate([[0], np.cumsum(take)[:-1]])
    pos = np.arange(int(take.sum()))
    within = pos - np.repeat(out_starts, take)
    return order[np.repeat(starts[picks], take) + within]


def cluster_corr_ci_multi(
    X, y, clusters, *, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05
) -> list[dict]:
    """Clustered percentile CIs for ``r(X[:, j], y)`` for every column j, on ONE resampling plan.

    Sharing the plan across descriptors is both cheaper and more honest: the eight intervals are
    then differences between descriptors rather than between resamples, so they can be read against
    each other. Degenerate draws (a resample where a column or the label is constant) are dropped
    per column and counted, never propagated as NaN.
    """
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    plan = cluster_plan(clusters)
    k = len(plan[2])
    if k < 2:
        return [
            {"ci_lo": float("nan"), "ci_hi": float("nan"), "n_degenerate": 0}
            for _ in range(Xa.shape[1])
        ]
    rng = np.random.default_rng(seed)
    draws = [[] for _ in range(Xa.shape[1])]
    for _ in range(n_boot):
        idx = resample_index(plan, rng.integers(0, k, size=k))
        yy = ya[idx]
        if yy.std() == 0:
            continue
        xx = Xa[idx]
        sd = xx.std(axis=0)
        yc = yy - yy.mean()
        num = (xx - xx.mean(axis=0)).T @ yc / len(yy)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = num / (sd * yc.std())
        for j, val in enumerate(r):
            if sd[j] > 0 and np.isfinite(val):
                draws[j].append(val)
    out = []
    for j in range(Xa.shape[1]):
        d = np.asarray(draws[j])
        if d.size < 2:
            out.append({"ci_lo": float("nan"), "ci_hi": float("nan"), "n_degenerate": n_boot})
            continue
        lo, hi = np.percentile(d, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        out.append({"ci_lo": float(lo), "ci_hi": float(hi), "n_degenerate": int(n_boot - d.size)})
    return out


def _singleton(groups) -> bool:
    return all(len(g) == 1 for g in groups)


def null_partition(groups, quotas, rng) -> tuple[np.ndarray, np.ndarray]:
    """One re-randomized (train, test) partition from `groups` at `quotas`.

    When every group is a singleton this reduces exactly to a uniform random split at the quotas,
    and is computed that way. The reduction is not an approximation: with unit groups the
    largest-deficit rule fills each fold precisely to its quota, so the position-to-fold map is a
    fixed function of the index and a uniform random order therefore induces a uniform random
    partition at those sizes -- the same distribution `splits.random_split` draws from. Doing it
    with the general loop would cost one Python iteration per molecule per draw.
    """
    if _singleton(groups):
        perm = rng.permutation(sum(len(g) for g in groups))
        n_tr, n_va, _ = quotas
        return perm[:n_tr], perm[n_tr + n_va : n_tr + n_va + quotas[2]]
    tr, _va, te = assign_groups(groups, quotas, rng.permutation(len(groups)))
    return tr, te


def null_drift_multi(X, y, groups, quotas, *, n_draw: int = 200, seed: int = 42) -> np.ndarray:
    """Drift under re-randomization for every descriptor column at once: `(n_draw, n_desc)`.

    All descriptors share each drawn partition, which is both cheaper and necessary for the
    comparison between them to mean anything -- otherwise two descriptors would differ partly
    because they were judged against different partitions.
    """
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    out = np.full((n_draw, Xa.shape[1]), np.nan)
    for b in range(n_draw):
        tr, te = null_partition(groups, quotas, rng)
        for j in range(Xa.shape[1]):
            out[b, j] = drift(Xa[:, j], ya, tr, te)
    return out


def null_test_z(X, y, groups, quotas, *, n_draw: int = 200, seed: int = 42) -> np.ndarray:
    """Test-fold Fisher z under re-randomization: `(n_draw, n_desc)`. The null for `spread_ratio`."""
    Xa = np.asarray(X, dtype=float)
    ya = np.asarray(y, dtype=float)
    rng = np.random.default_rng(seed)
    out = np.full((n_draw, Xa.shape[1]), np.nan)
    for b in range(n_draw):
        _tr, te = null_partition(groups, quotas, rng)
        for j in range(Xa.shape[1]):
            r = correlation(Xa[te, j], ya[te])
            out[b, j] = fisher_z(r) if np.isfinite(r) else np.nan
    return out
