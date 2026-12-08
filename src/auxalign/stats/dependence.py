"""Dependence between an auxiliary target and the label WITHOUT assuming it is linear.

The paper's relatedness axis is `|r|`, the absolute Pearson correlation (`figures.CLOGP_DOMINANCE`).
Pearson measures linear association only, so a small `|r|` does not show that a label is unrelated
to cLogP -- and the encoder is non-linear, so it could exploit a dependence `|r|` cannot see. This
module puts four further numbers beside `|r|`, each relaxing one more assumption, all on the same
0-to-1 scale so they can be read against each other:

| name        | assumes        | definition                                                        |
|-------------|----------------|-------------------------------------------------------------------|
| `pearson`   | linear         | `|r|`                                                             |
| `spearman`  | monotone       | `|rho|` on ranks                                                  |
| `lin_cv`    | linear         | sqrt of the OUT-OF-FOLD R^2 of a straight-line fit                |
| `eta_cv`    | smooth         | sqrt of the OUT-OF-FOLD R^2 of a cubic-spline fit (*)             |
| `info_corr` | nothing        | `sqrt(1 - exp(-2 I))`, `I` the kNN mutual information in nats     |

(*) per-level means when `x` takes at most 20 distinct values -- the correlation ratio; see
`is_discrete`.

**Why `lin_cv` is there at all.** `eta_cv` is cross-validated and `|r|` is not, so `eta_cv - |r|`
mixes two things: the non-linear excess and the shrinkage any out-of-fold estimate carries. The
like-for-like comparison is `eta_cv - lin_cv`: same folds, same scoring, and the only difference is
whether the fit may bend.

**Why `info_corr` is rescaled.** For a bivariate Gaussian `I = -0.5 log(1 - r^2)`, so Linfoot's
informational coefficient `sqrt(1 - exp(-2 I))` equals `|r|` exactly there and exceeds it whenever
there is dependence a line misses. It is zero iff the two variables are independent, which is the
literal answer to "low `|r|` does not imply independence".

**Why every number comes with a permutation null.** A kNN mutual-information estimate and a flexible
fit are both biased upward on a finite sample, and the smallest endpoint has ~1.1k molecules. A
value is only "dependence" if it clears what shuffling the label produces at the same `n`, with the
same estimator. `null_p` is that comparison; `null_q95` is the bound a null has to be quoted with.

**Why the uncertainty is a block jackknife, not a bootstrap.** A bootstrap resample contains
duplicated molecules, and a nearest-neighbour estimator reads a duplicate as a neighbour at distance
zero -- it inflates `I` on every draw, by construction. Deleting blocks never duplicates anything.
Blocks are whole Murcko scaffolds (the repo's clustering rule), so the standard error does not treat
a congeneric series as independent molecules.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

MEASURES = ("pearson", "spearman", "lin_cv", "eta_cv", "info_corr")

# Spline flexibility and the ridge that keeps the normal equations well conditioned. Both are fixed
# in advance and are NOT tuned per endpoint: tuning them on the label would make `eta_cv` a selected
# quantity and its permutation null the wrong null.
N_KNOTS = 8
RIDGE = 1e-6
N_FOLDS = 5
KNOT_RANGE = (0.01, 0.99)
MAX_DISCRETE_LEVELS = 20
MI_NEIGHBORS = 3  # scikit-learn's default, and Kraskov et al.'s recommended small k


def _clean(x, y):
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.shape != ya.shape:
        raise ValueError(f"x and y differ in length: {xa.shape} vs {ya.shape}")
    return xa, ya


def group_folds(groups, n_folds: int = N_FOLDS) -> np.ndarray:
    """Assign every row to one of `n_folds` blocks, keeping each group whole.

    Deterministic largest-first greedy fill: groups are taken in decreasing size (ties broken by
    first appearance) and each goes to the currently smallest block. No RNG, so the folds are a
    function of the grouping alone and a permutation null reuses exactly the same partition.
    """
    codes = np.unique(np.asarray(groups, dtype=object), return_inverse=True)[1]
    counts = np.bincount(codes)
    if len(counts) < n_folds:
        raise ValueError(f"{len(counts)} groups cannot fill {n_folds} folds")
    fold_of_group = np.empty(len(counts), dtype=np.int64)
    load = np.zeros(n_folds, dtype=np.int64)
    for g in np.argsort(-counts, kind="stable"):
        f = int(np.argmin(load))
        fold_of_group[g] = f
        load[f] += counts[g]
    return fold_of_group[codes]


def is_discrete(x) -> bool:
    """A count-valued descriptor (H-bond donors, rotatable bonds): few distinct values.

    Such an `x` gets a different estimator, not a different question. A spline has nothing to bend
    between a handful of integers and its quantile knots collapse onto each other, and a
    nearest-neighbour estimator sees thousands of ties at distance zero.
    """
    return len(np.unique(np.asarray(x))) <= MAX_DISCRETE_LEVELS


def random_folds(n: int, n_folds: int = N_FOLDS, seed: int = 0) -> np.ndarray:
    """A balanced random assignment of `n` rows to `n_folds` folds, fixed by `seed`.

    The fit is cross-validated on RANDOM folds and the uncertainty is clustered by scaffold; the two
    are deliberately different. The out-of-fold score exists only to stop a flexible fit from
    scoring its own noise, and the quantity it estimates -- how much of the label a function of `x`
    accounts for over this dataset -- is the same one `|r|` describes. Scaffold-grouped folds
    estimate something else, transfer across chemotypes: every acyclic molecule shares the empty
    scaffold, so one fold becomes "all acyclic molecules" and a straight line through AqSolDB's
    TPSA scored an out-of-fold R^2 below zero against an in-sample `|r|` of 0.13.
    """
    return np.random.default_rng(seed).permutation(n) % n_folds


def spline_basis(x, n_knots: int = N_KNOTS) -> np.ndarray:
    """Cubic B-spline design matrix with knots at the distinct quantiles of `x`.

    The knots read `x` only -- never the label -- so building the basis once on all rows leaks
    nothing into an out-of-fold score. Linear extrapolation keeps a held-out molecule beyond the
    training range from being predicted by a cubic tail, and the boundary knots sit at the 1st and
    99th centiles rather than the extremes so that a handful of outlying molecules do not get a
    cubic segment to themselves. Quantiles are de-duplicated because a descriptor with a spike
    (many molecules at exactly 0) otherwise yields repeated knots.
    """
    from sklearn.preprocessing import SplineTransformer

    xa = np.asarray(x, dtype=np.float64).reshape(-1, 1)
    knots = np.unique(np.quantile(xa, np.linspace(*KNOT_RANGE, n_knots)))
    if len(knots) < 2:
        raise ValueError("x is constant; no dependence measure is defined")
    return SplineTransformer(
        degree=3, knots=knots.reshape(-1, 1), extrapolation="linear", include_bias=True
    ).fit_transform(xa)


def level_basis(x) -> np.ndarray:
    """One indicator column per distinct value: the fit is the per-level mean.

    `sqrt(R^2)` of this fit is the classical correlation ratio eta, here cross-validated. A level
    absent from a training fold is predicted at zero offset by the ridge, i.e. it costs the fit
    rather than crashing it.
    """
    codes = np.unique(np.asarray(x), return_inverse=True)[1]
    return np.eye(codes.max() + 1)[codes]


def flexible_basis(x) -> np.ndarray:
    return level_basis(x) if is_discrete(x) else spline_basis(x)


def linear_basis(x) -> np.ndarray:
    xa = np.asarray(x, dtype=np.float64).ravel()
    sd = xa.std()
    return np.stack([np.ones_like(xa), (xa - xa.mean()) / (sd if sd > 0 else 1.0)], axis=1)


class CVFit:
    """Out-of-fold R^2 of a fixed basis, with everything that does not depend on `y` precomputed.

    A permutation null re-scores the SAME `x`, basis and folds against a shuffled label a thousand
    times. Only `y` changes, so the per-fold solve `(B'B + ridge I)^-1 B'` is done once here and a
    null draw costs two small matrix products per fold.
    """

    def __init__(self, basis: np.ndarray, folds: np.ndarray, ridge: float = RIDGE):
        self.folds = np.asarray(folds)
        self.parts = []
        eye = np.eye(basis.shape[1])
        for f in np.unique(self.folds):
            te = self.folds == f
            b_tr = basis[~te]
            solve = np.linalg.solve(b_tr.T @ b_tr + ridge * len(b_tr) * eye, b_tr.T)
            self.parts.append((te, solve, basis[te]))

    def r2(self, y: np.ndarray) -> float:
        """Pooled out-of-fold R^2, each fold scored against ITS OWN training mean.

        The baseline is the train-fold mean rather than the held-out mean, so a fit that learns
        nothing scores slightly below zero instead of exactly zero -- the honest value, and what
        makes the permutation null centre where it should.
        """
        sse = sst = 0.0
        for te, solve, b_te in self.parts:
            y_tr = y[~te]
            sse += float(((y[te] - b_te @ (solve @ y_tr)) ** 2).sum())
            sst += float(((y[te] - y_tr.mean()) ** 2).sum())
        return 1.0 - sse / sst if sst > 0 else float("nan")

    def score(self, y: np.ndarray) -> float:
        """`sqrt(max(R^2, 0))` -- on the correlation scale, floored where the fit beats nothing."""
        r2 = self.r2(y)
        return float(np.sqrt(max(r2, 0.0))) if np.isfinite(r2) else float("nan")


def mutual_information(x, y, *, n_neighbors: int = MI_NEIGHBORS, seed: int = 0) -> float:
    """kNN mutual information in nats (Kraskov, Stoegbauer & Grassberger 2004), via scikit-learn.

    `random_state` is fixed because the estimator adds a 1e-10-scale jitter to break ties; without
    it the same data returns a different last digit on every call.
    """
    from sklearn.feature_selection import mutual_info_regression

    xa, ya = _clean(x, y)
    return float(
        mutual_info_regression(
            xa.reshape(-1, 1),
            ya,
            n_neighbors=n_neighbors,
            random_state=seed,
            discrete_features=is_discrete(xa),
        )[0]
    )


def info_corr_from_mi(mi: float) -> float:
    """Linfoot's informational coefficient of correlation: `sqrt(1 - exp(-2 I))`."""
    return float(np.sqrt(max(1.0 - np.exp(-2.0 * max(mi, 0.0)), 0.0)))


def info_corr(x, y, *, n_neighbors: int = MI_NEIGHBORS, seed: int = 0) -> float:
    return info_corr_from_mi(mutual_information(x, y, n_neighbors=n_neighbors, seed=seed))


def measures(x, y, *, n_folds: int = N_FOLDS, seed: int = 0) -> dict:
    """All five dependence measures for one `(x, y)` sample, on the 0-to-1 correlation scale."""
    xa, ya = _clean(x, y)
    folds = random_folds(len(xa), n_folds, seed)
    return _measures(xa, ya, CVFit(linear_basis(xa), folds), CVFit(flexible_basis(xa), folds))


def _measures(xa, ya, lin: CVFit, spl: CVFit) -> dict:
    return {
        "pearson": abs(float(np.corrcoef(xa, ya)[0, 1])),
        "spearman": abs(float(stats.spearmanr(xa, ya).statistic)),
        "lin_cv": lin.score(ya),
        "eta_cv": spl.score(ya),
        "info_corr": info_corr(xa, ya),
    }


def _null_draw(xa, ya, lin, spl, seed):
    yp = np.random.default_rng(seed).permutation(ya)
    return _measures(xa, yp, lin, spl)


def permutation_null(x, y, *, n_perm: int = 1000, seed: int = 42, n_jobs: int = 1) -> dict:
    """Each measure recomputed on `n_perm` label shuffles: `{measure: array(n_perm)}`.

    The shuffle is over molecules, which is the null of *no dependence at all*. `x`, the bases and
    the random folds are held fixed, so the only thing a draw destroys is the pairing.
    """
    from joblib import Parallel, delayed

    xa, ya = _clean(x, y)
    folds = random_folds(len(xa))
    lin, spl = CVFit(linear_basis(xa), folds), CVFit(flexible_basis(xa), folds)
    seeds = np.random.SeedSequence(seed).generate_state(n_perm)
    rows = Parallel(n_jobs=n_jobs)(delayed(_null_draw)(xa, ya, lin, spl, int(s)) for s in seeds)
    return {m: np.array([r[m] for r in rows]) for m in MEASURES}


def dependence_row(
    x, y, groups, *, n_perm: int = 1000, seed: int = 42, n_jobs: int = 1, n_blocks: int = 20
) -> dict:
    """One record: every measure with its jackknife SE, permutation p and the null's 95th centile.

    `excess = eta_cv - lin_cv` is the like-for-like non-linear excess (see the module docstring),
    reported with its own SE rather than left for a reader to subtract two rounded cells.
    """
    xa, ya = _clean(x, y)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya, g = xa[ok], ya[ok], np.asarray(groups, dtype=object)[ok]
    obs = measures(xa, ya)
    null = permutation_null(xa, ya, n_perm=n_perm, seed=seed, n_jobs=n_jobs)
    block = group_folds(g, n_blocks)
    reps = [measures(xa[block != b], ya[block != b]) for b in range(n_blocks)]

    def _se(v):
        v = np.asarray(v)
        return float(np.sqrt((n_blocks - 1) / n_blocks * ((v - v.mean()) ** 2).sum()))

    row = {"n": int(ok.sum()), "n_groups": int(len(set(g.tolist()))), "n_perm": int(n_perm)}
    row["mi_nats"] = mutual_information(xa, ya)
    for m in MEASURES:
        row[m] = obs[m]
        row[f"{m}_se"] = _se([r[m] for r in reps])
        row[f"{m}_null_q95"] = float(np.quantile(null[m], 0.95))
        row[f"{m}_null_p"] = float((1 + int((null[m] >= obs[m]).sum())) / (1 + n_perm))
    # No permutation p for the excess. Shuffling the label is the null of NO dependence, under which
    # both fits score ~0 and so does their difference -- any real relation, however straight,
    # clears it (it flagged an excess of +0.013 +/- 0.108). The null that matters for the excess is
    # "the relation is linear", and the scaffold-clustered standard error is what tests that.
    row["excess"] = obs["eta_cv"] - obs["lin_cv"]
    row["excess_se"] = _se([r["eta_cv"] - r["lin_cv"] for r in reps])
    row["excess_z"] = row["excess"] / row["excess_se"] if row["excess_se"] > 0 else float("nan")
    return row
