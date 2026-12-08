"""`stats.dependence`: each measure must see exactly the dependence it claims to and no more.

Three synthetic cases with a known answer. They are the reason the module can be trusted on real
endpoints: a measure that reports dependence under independence, or misses `y = x^2`, would make
the supervisor's question unanswerable rather than answered.
"""

import numpy as np
import pytest

from auxalign.stats import dependence as dep

N = 3000


def _groups(n, size=3):
    # Small "scaffolds", so the grouped folds and the block jackknife have something to keep whole.
    return np.arange(n) // size


def test_gaussian_all_measures_agree_with_pearson():
    """Bivariate Gaussian: the relation IS linear, so no measure may exceed |r| by more than noise.

    This is what licenses reading the five columns on one scale -- Linfoot's rescaling of mutual
    information equals |r| here by construction.
    """
    rng = np.random.default_rng(0)
    x = rng.standard_normal(N)
    y = 0.6 * x + 0.8 * rng.standard_normal(N)
    m = dep.measures(x, y)
    assert m["pearson"] == pytest.approx(0.6, abs=0.03)
    for name in ("lin_cv", "eta_cv", "info_corr"):
        assert m[name] == pytest.approx(m["pearson"], abs=0.05), name
    assert abs(m["eta_cv"] - m["lin_cv"]) < 0.02


def test_quadratic_is_invisible_to_pearson_and_visible_to_the_rest():
    """`y = x^2 + noise` on symmetric x: the supervisor's case exactly.

    Pearson, Spearman and the cross-validated LINE all report nothing; the spline and the mutual
    information both report strong dependence.
    """
    rng = np.random.default_rng(1)
    x = rng.standard_normal(N)
    y = x**2 + 0.5 * rng.standard_normal(N)
    m = dep.measures(x, y)
    assert m["pearson"] < 0.08
    assert m["spearman"] < 0.08
    assert m["lin_cv"] < 0.08
    assert m["eta_cv"] > 0.85
    assert m["info_corr"] > 0.75


def test_independent_sits_inside_its_own_null():
    """No dependence: no measure may be flagged, and the fit must not beat the training mean."""
    rng = np.random.default_rng(2)
    x, y = rng.standard_normal(1200), rng.standard_normal(1200)
    row = dep.dependence_row(x, y, _groups(1200), n_perm=200, seed=7)
    for name in ("pearson", "spearman", "eta_cv", "info_corr"):
        assert row[f"{name}_null_p"] > 0.01, (name, row[name], row[f"{name}_null_p"])
    assert row["eta_cv"] < 0.1
    assert "excess_null_p" not in row and abs(row["excess_z"]) < 3


def test_null_is_reproducible_and_keeps_groups_whole():
    rng = np.random.default_rng(3)
    x, y = rng.standard_normal(600), rng.standard_normal(600)
    g = _groups(600, size=7)
    a = dep.permutation_null(x, y, n_perm=20, seed=5)
    b = dep.permutation_null(x, y, n_perm=20, seed=5)
    for name in dep.MEASURES:
        assert np.array_equal(a[name], b[name]), name
    folds = dep.group_folds(g)
    assert all(len(set(folds[g == k])) == 1 for k in np.unique(g))
    assert set(folds) == set(range(dep.N_FOLDS))


def test_spiked_and_count_valued_descriptors_do_not_break_the_fit():
    """Real descriptors are not continuous: TPSA piles up at 0, H-bond donors are small integers.

    A spike gives repeated quantile knots and a count gives the spline nothing to bend between;
    both must still return a finite score, and the count must recover a non-monotone level effect.
    """
    rng = np.random.default_rng(4)
    spike = np.where(rng.random(N) < 0.4, 0.0, rng.gamma(2.0, 20.0, N))
    m = dep.measures(spike, 0.02 * spike + rng.standard_normal(N))
    assert np.isfinite(m["eta_cv"]) and m["eta_cv"] == pytest.approx(m["pearson"], abs=0.06)

    count = rng.integers(0, 6, N)
    assert dep.is_discrete(count)
    m = dep.measures(count, np.array([0, 2, 0, 2, 0, 2])[count] + 0.5 * rng.standard_normal(N))
    assert m["eta_cv"] > 0.8 and m["info_corr"] > 0.8
