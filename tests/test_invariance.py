"""The invariance measure is only as good as its null, and the obvious null is wrong.

`docs/23` exists because a textbook `1/sqrt(n-3)` standard error made AqSolDB's scaffold-split
drift read as **11.5x** its noise floor when the honest figure is near 2x, and made all eight
descriptors look non-invariant under UMAP when none of them is. Two assumptions behind that formula
fail on these folds: they partition one fixed dataset (train and test `r` are dependent), and whole
scaffold or UMAP groups move together (the effective n is the number of groups).

So the tests that matter here are not "does the arithmetic run". They are:

- the null differs from the real splitter in the group **ordering** and in nothing else
  (`test_assign_groups_reproduces_grouped_assign`);
- the clustered interval is actually wider than the naive one on clustered data
  (`test_clustered_interval_is_wider_when_data_is_clustered`);
- the p-value compares a mean of m against the null distribution of a mean of m, which is the exact
  bug that produced a spurious 1.5x on the random split during planning
  (`test_excess_ratio_accounts_for_the_small_observed_sample`).

The cache checks are `slow`: they read `results/invariance_folds.json`, which is gitignored and
absent from a bare checkout. Run with `uv run pytest tests/ -q -m ""`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from auxalign.data.paper_folds import (
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    load_pins,
)
from auxalign.data.splits import _grouped_assign
from auxalign.stats.clustered import cluster_bootstrap_corr_ci, corr_cluster_stats
from auxalign.stats.invariance import (
    assign_groups,
    cluster_corr_ci_multi,
    correlation,
    drift,
    excess_ratio,
    fisher_z,
    group_codes,
    inverse_fisher_z,
    naive_se_z,
    null_partition,
    resample_index,
    spread_ratio,
)

pytestmark = pytest.mark.unit

CACHE = Path(__file__).resolve().parents[1] / "results/invariance_folds.json"


def _clustered_xy(n_clusters=10, per=20, noise=0.05, seed=0):
    """A congeneric dataset: `n_clusters` scaffolds, `per` near-identical members each."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=n_clusters)
    g = np.repeat(np.arange(n_clusters), per)
    x = np.repeat(base, per) + rng.normal(scale=noise, size=n_clusters * per)
    y = np.repeat(base * 0.8, per) + rng.normal(scale=noise, size=n_clusters * per)
    return x, y, g


# --------------------------------------------------------------------------- the null's construction


def test_assign_groups_reproduces_grouped_assign():
    """Handed its own largest-first order, the null's loop IS `splits._grouped_assign`.

    This is the test the whole analysis rests on. The null's claim is that it differs from the real
    splitter in the group ORDERING and in nothing else; if the assignment rule had drifted, the
    comparison would be measuring the drift instead of the shift, and nothing downstream could
    detect it.
    """
    rng = np.random.default_rng(3)
    sizes = rng.integers(1, 40, size=60)
    groups, start = [], 0
    for s in sizes:
        groups.append(np.arange(start, start + s))
        start += int(s)
    n = int(sizes.sum())
    frac = (0.8, 0.1, 0.1)
    want = _grouped_assign([list(g) for g in groups], n, frac, seed=0)

    # `_grouped_assign`'s own ordering: by (size, md5(seed|first index)) descending.
    import hashlib

    order = sorted(
        range(len(groups)),
        key=lambda i: (len(groups[i]), hashlib.md5(f"0|{groups[i][0]}".encode()).digest()),
        reverse=True,
    )
    got = assign_groups(
        groups, (int(frac[0] * n), int(frac[1] * n), n - int(frac[0] * n) - int(frac[1] * n)), order
    )
    for a, b in zip(want, got, strict=True):
        assert np.array_equal(np.sort(a), np.sort(b))


def test_null_partition_hits_the_quotas_and_is_disjoint():
    rng = np.random.default_rng(0)
    singles = [np.array([i]) for i in range(100)]
    tr, te = null_partition(singles, (80, 10, 10), rng)
    assert len(tr) == 80 and len(te) == 10
    assert set(tr).isdisjoint(set(te))

    grouped = [np.arange(i * 5, (i + 1) * 5) for i in range(20)]
    tr, te = null_partition(grouped, (80, 10, 10), rng)
    assert set(tr).isdisjoint(set(te))
    # Whole groups never span folds -- the property that makes this the matched null.
    for g in grouped:
        assert len(set(g) & set(tr)) in (0, len(g))


def test_singleton_shortcut_is_uniform_over_molecules():
    """The fast path must not bias WHICH molecules land in test, only how fast we get there."""
    rng = np.random.default_rng(1)
    singles = [np.array([i]) for i in range(50)]
    counts = np.zeros(50)
    for _ in range(4000):
        _tr, te = null_partition(singles, (40, 5, 5), rng)
        counts[te] += 1
    # Each molecule should land in a 5-of-50 test fold about 10% of the time.
    assert counts.sum() == 4000 * 5
    assert counts.min() > 250 and counts.max() < 550, (counts.min(), counts.max())


def test_resample_index_reproduces_each_cluster_at_its_true_size():
    plan = (np.array([0, 1, 2, 3, 4]), np.array([0, 2]), np.array([2, 3]))
    idx = resample_index(plan, np.array([0, 0, 1]))
    assert list(idx) == [0, 1, 0, 1, 2, 3, 4]


# --------------------------------------------------------------------------- transforms


def test_fisher_z_round_trips_and_clips():
    r = np.array([-0.9, -0.1, 0.0, 0.3, 0.99])
    assert inverse_fisher_z(fisher_z(r)) == pytest.approx(r, abs=1e-12)
    # |r| = 1 must not produce an infinity that then poisons every mean it enters.
    assert np.isfinite(fisher_z(np.array([-1.0, 1.0]))).all()


def test_correlation_returns_nan_rather_than_raising():
    assert np.isnan(correlation([1.0, 2.0], [1.0, 2.0]))  # fewer than three points
    assert np.isnan(correlation([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))  # constant input
    assert np.isnan(naive_se_z(3))
    assert naive_se_z(103) == pytest.approx(0.1, abs=1e-12)


def test_drift_is_absolute_so_opposite_endpoints_do_not_cancel():
    x = np.arange(100.0)
    y = np.concatenate([x[:50], -x[50:]])
    d = drift(x, y, np.arange(50), np.arange(50, 100))
    assert d > 0


# --------------------------------------------------------------------------- clustered intervals


def test_clustered_interval_is_wider_when_data_is_clustered():
    """The module's whole premise. Pin the direction, never the width."""
    x, y, g = _clustered_xy()
    clustered = corr_cluster_stats(x, y, g, n_boot=800)
    singleton = corr_cluster_stats(x, y, np.arange(len(x)), n_boot=800)
    w_cl = clustered["ci_hi"] - clustered["ci_lo"]
    w_sg = singleton["ci_hi"] - singleton["ci_lo"]
    assert w_cl > 2 * w_sg, (w_cl, w_sg)
    # And the naive SE, which the JSON records beside it, is smaller still.
    assert clustered["se_naive"] < w_cl


def test_clustered_corr_ci_guards_and_determinism():
    x, y, g = _clustered_xy()
    assert np.isnan(cluster_bootstrap_corr_ci(x, y, np.zeros(len(x)))).all()  # one cluster
    assert np.isnan(cluster_bootstrap_corr_ci([], [], [])).all()
    a = cluster_bootstrap_corr_ci(x, y, g, n_boot=200, seed=1)
    b = cluster_bootstrap_corr_ci(x, y, g, n_boot=200, seed=1)
    c = cluster_bootstrap_corr_ci(x, y, g, n_boot=200, seed=2)
    assert a == b and a != c  # a dropped seed= would make every interval in the paper one resample


def test_multi_column_bootstrap_matches_the_single_column_one():
    """The vectorized path shares one resampling plan; on one column it must agree exactly."""
    x, y, g = _clustered_xy()
    multi = cluster_corr_ci_multi(x[:, None], y, g, n_boot=300, seed=7)[0]
    lo, hi = cluster_bootstrap_corr_ci(x, y, g, n_boot=300, seed=7)
    assert multi["ci_lo"] == pytest.approx(lo, abs=1e-12)
    assert multi["ci_hi"] == pytest.approx(hi, abs=1e-12)


def test_bootstrap_resamples_the_pairing_not_two_marginals():
    """Calling the mean bootstrap twice would miss this: permuting y must move the interval."""
    x, y, g = _clustered_xy()
    rng = np.random.default_rng(0)
    lo1, hi1 = cluster_bootstrap_corr_ci(x, y, g, n_boot=300, seed=7)
    lo2, hi2 = cluster_bootstrap_corr_ci(x, rng.permutation(y), g, n_boot=300, seed=7)
    assert abs(lo1 - lo2) > 0.1 or abs(hi1 - hi2) > 0.1


# --------------------------------------------------------------------------- the excess statistic


def test_excess_ratio_is_one_when_the_observed_comes_from_the_null():
    rng = np.random.default_rng(0)
    nul = np.abs(rng.normal(size=4000))
    out = excess_ratio(nul[:5], nul[5:])
    assert out["ratio"] == pytest.approx(out["obs_mean"] / out["null_mean"], abs=1e-12)
    assert out["p"] > 0.05


def test_excess_ratio_fires_on_a_real_shift():
    rng = np.random.default_rng(0)
    nul = np.abs(rng.normal(size=4000))
    out = excess_ratio(nul[:5] + 3.0, nul[5:])
    assert out["ratio"] > 2 and out["p"] < 0.01


def test_excess_ratio_accounts_for_the_small_observed_sample():
    """The planning bug, pinned.

    Comparing the observed MEAN of five folds against the distribution of single null draws reads
    ordinary small-sample noise as signal: it put AqSolDB's random split -- where the null is by
    construction exactly right -- at 1.5x. Drawing many five-fold samples from the null must give
    a roughly uniform p, so a nominal 5% test rejects near 5% and not far above it.
    """
    rng = np.random.default_rng(0)
    nul = np.abs(rng.normal(size=3000))
    rejects = sum(
        excess_ratio(rng.choice(nul, size=5), nul, n_resample=400, seed=int(i))["p"] < 0.05
        for i in range(200)
    )
    assert rejects < 30, rejects  # 5% nominal on 200 trials; >15% means the null is single-draw


def test_excess_ratio_degrades_rather_than_raising():
    out = excess_ratio([], [1.0, 2.0])
    assert np.isnan(out["ratio"]) and out["n_obs"] == 0
    out = excess_ratio([1.0], [])
    assert np.isnan(out["ratio"])


def test_spread_ratio_compares_seed_spread_against_the_null():
    rng = np.random.default_rng(0)
    nul = rng.normal(size=3000)
    assert excess_ratio([1.0], [1.0, 1.0])["ratio"] == pytest.approx(1.0)
    tight = spread_ratio(rng.normal(scale=0.05, size=5), nul)
    wide = spread_ratio(rng.normal(scale=5.0, size=5), nul)
    assert tight["ratio"] < 1 < wide["ratio"]
    assert wide["p"] < tight["p"]


def test_group_codes_partitions_every_row_exactly_once():
    labels = ["c1", "c2", "c1", "c3", "c2", "c2"]
    groups = group_codes(labels)
    assert sorted(np.concatenate(groups).tolist()) == list(range(6))
    assert sorted(len(g) for g in groups) == [1, 2, 3]


# --------------------------------------------------------------------------- the cache


@pytest.mark.slow
def test_cache_covers_exactly_the_pinned_folds():
    """The figure may only describe the folds every result was scored on."""
    inv = json.loads(CACHE.read_text())
    pins = load_pins()
    want = {
        fold_id(e, s, seed) for e in PAPER_ENDPOINTS for s in PAPER_SPLITS for seed in PAPER_SEEDS
    }
    assert set(inv["folds"]) == want
    for fid, rec in inv["folds"].items():
        for key in ("n_train", "n_val", "n_test", "sha_train", "sha_val", "sha_test"):
            assert rec[key] == pins[fid][key], (fid, key)


@pytest.mark.slow
def test_cache_whole_dataset_correlation_reproduces_the_paper_axis():
    from auxalign.figures import CLOGP_DOMINANCE

    inv = json.loads(CACHE.read_text())
    for name, pinned in CLOGP_DOMINANCE.items():
        got = inv["whole"][name]["clogp"]
        assert abs(got) == pytest.approx(pinned, abs=1e-3), (name, got, pinned)


@pytest.mark.slow
def test_cache_values_are_internally_consistent():
    inv = json.loads(CACHE.read_text())
    for fid, rec in inv["folds"].items():
        for name in inv["candidates"]:
            r = rec["r"][name]
            for part, v in r.items():
                assert np.isfinite(v) and -1.0 <= v <= 1.0, (fid, name, part, v)
            assert rec["delta_r"][name] == pytest.approx(r["test"] - r["train"], abs=1e-6)
            lo, hi = rec["ci"][name]["test"]
            if np.isfinite(lo) and np.isfinite(hi):
                assert lo <= r["test"] <= hi, (fid, name, lo, r["test"], hi)


@pytest.mark.slow
def test_the_random_split_sits_at_its_own_null():
    """The analysis's floor, and the reason to trust every other column.

    For `random` the groups are singletons, so the matched null IS the split's own construction.
    Any systematic departure from 1.0 there means the null is misbuilt and nothing else in the
    figure can be read. Pinned as an exception SET, not a count: a count passes through a
    regression that moves which endpoint violates.
    """
    inv = json.loads(CACHE.read_text())
    bad = {
        ep
        for ep, by_split in inv["excess"].items()
        if (by_split["random"]["clogp"]["p"] or 1.0) < 0.01
    }
    assert bad == set(), bad
