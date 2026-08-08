"""Tests 4, 5 and 10 — the decompositions, the layer partition, and level (a) vs level (b)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import build_fitted

from auxalign.batching import make_batch
from auxalign.measure.alignment import batch_alignment, probe_samples, summarize
from auxalign.measure.decompose import decompose_alignment, variance_attribution
from auxalign.measure.grads import flat_grad_by_layer, temporarily_require_grad
from auxalign.stats.clustered import (
    NOT_SIGNIFICANT,
    cluster_bootstrap_ci,
    cluster_sign_flip_test,
    fold_significance,
    intraclass_correlation,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("task_name", ["clogp", "ecfp1024"])
def test_decompose_reconstructs_exactly(endpoint, task_name):
    """Test 4: both splits must reconstruct the mean cosine to machine precision."""
    task, model = build_fitted(task_name, endpoint)
    recs = probe_samples(model, task, endpoint, "mlp", "cpu", cap=32, dtype=torch.float64)
    d = decompose_alignment(recs)

    assert d["recon_err"] < 1e-12, "mean_cosine != mean(s)·mean(g) + Cov(s, g)"
    assert d["identity_ok"]
    if task.scalar_mse:
        assert d["recon_err_h"] < 1e-12, "mean_cosine != rho_sign·mean(h) + Cov(s_main·s_aux, h)"
        assert d["identity_ok_h"]
    else:
        # h is meaningless for a non-scalar aux; reporting a number would be a category error.
        assert not d["decomp_exact"]
        assert np.isnan(d["rho_sign"]) and np.isnan(d["mean_h"])


def test_layer_buckets_partition_the_flat_gradient(endpoint):
    """Test 5: the per-layer buckets are a strict partition of the flat trunk gradient."""
    task, model = build_fitted("clogp", endpoint, hidden=8, depth=3)
    params = [p for _, p in model.named_trunk_params]
    batch = make_batch(endpoint, endpoint.test[:4], "mlp", "cpu", dtype=torch.float64)

    with temporarily_require_grad(params):
        loss = task.loss(model, batch).loss
        flat, by_layer = flat_grad_by_layer(loss, model.named_trunk_params)

    assert sum(v.numel() for v in by_layer.values()) == flat.numel()
    assert flat.numel() == model.n_trunk_params
    # Order is preserved, so concatenating the buckets rebuilds the flat vector exactly.
    assert torch.equal(torch.cat(list(by_layer.values())), flat)
    assert len(by_layer) == 3, "a depth-3 MLP trunk has three Linear layers"


def test_batch_cosine_is_not_the_mean_of_sample_cosines(endpoint):
    """Test 10: levels (a) and (b) are distinct measurements, not two estimates of one thing.

    Summing gradients first lets coherent directions reinforce and incoherent ones cancel; averaging
    cosines throws that away. Conflating them is how a per-sample null gets read as a verdict on
    batch-TTT, which adapts on the whole shifted set at once.
    """
    task, model = build_fitted("clogp", endpoint)
    per_sample = probe_samples(model, task, endpoint, "mlp", "cpu", cap=64, dtype=torch.float64)
    mean_of_cosines = float(np.mean([r["cos_full"] for r in per_sample]))

    rows = np.array([r["row"] for r in per_sample])
    agg = batch_alignment(model, task, endpoint, rows, "mlp", "cpu", chunk=8, dtype=torch.float64)

    assert abs(agg["cos_batch"] - mean_of_cosines) > 1e-6, (
        "the aggregate cosine coincided with the mean of per-sample cosines; if this ever holds "
        "exactly, one of the two is not computing what it claims"
    )


def test_summarize_reports_mechanism_terms(endpoint):
    task, model = build_fitted("clogp", endpoint)
    recs = probe_samples(model, task, endpoint, "mlp", "cpu", cap=32, dtype=torch.float64)
    s = summarize(recs)
    for key in ("mean_cosine", "frac_positive", "rho_sign", "mean_h", "mean_gate"):
        assert np.isfinite(s[key]), f"{key} missing from the fold summary"
    assert 0.0 <= s["frac_positive"] <= 1.0
    assert -1.0 <= s["rho_sign"] <= 1.0


# --------------------------------------------------------------------------- #
# Test 13 — clustered-statistics invariants
# --------------------------------------------------------------------------- #
def test_single_cluster_carries_no_evidence():
    """One scaffold => a NaN CI and p == 1.0, never a confident answer.

    A fold whose molecules are all one congeneric series has no independent replication. Returning a
    zero-width bootstrap interval would read as infinite precision; returning the p-value floor
    would read as maximal significance. Both are wrong in the same direction.
    """
    values = np.array([0.4, 0.5, 0.45, 0.55])
    clusters = ["scafA"] * 4
    assert np.isnan(cluster_bootstrap_ci(values, clusters)).all()
    assert cluster_sign_flip_test(values, clusters) == 1.0
    assert fold_significance(values, clusters)["label"] == NOT_SIGNIFICANT


def test_all_singletons_behave_like_iid():
    values = np.array([0.1, -0.2, 0.3, -0.15, 0.05, 0.22])
    clusters = [f"s{i}" for i in range(len(values))]
    icc = intraclass_correlation(values, clusters)
    assert icc["icc"] == 0.0
    assert icc["ess"] == pytest.approx(len(values))
    assert icc["n_clusters"] == len(values)


def test_clustering_widens_the_interval():
    """The whole point: a congeneric fold must get a wider interval than an iid one.

    Same values, same n — only the dependence structure differs. If clustering did not widen the
    interval, it would not be doing anything.
    """
    rng = np.random.default_rng(0)
    # Six scaffolds of ten molecules each, with a strong per-scaffold offset: n=60 but ESS ~ 6.
    offsets = rng.normal(0, 0.5, size=6)
    values = np.concatenate([offsets[c] + rng.normal(0, 0.02, size=10) for c in range(6)])
    clustered = [f"s{c}" for c in range(6) for _ in range(10)]
    singletons = [f"m{i}" for i in range(60)]

    lo_c, hi_c = cluster_bootstrap_ci(values, clustered, n_boot=2000)
    lo_s, hi_s = cluster_bootstrap_ci(values, singletons, n_boot=2000)
    assert (hi_c - lo_c) > 3 * (hi_s - lo_s)
    assert intraclass_correlation(values, clustered)["ess"] < 12


def test_variance_attribution_shares_sum_to_one():
    """The two terms partition the cross-fold variance exactly, which is what makes it an attribution."""
    rng = np.random.default_rng(1)
    folds = []
    for _ in range(30):
        bias, inst = rng.normal(0, 0.1), rng.normal(0, 0.03)
        folds.append({"mean_cosine": bias + inst, "bias_term": bias, "instance_term": inst})
    va = variance_attribution(folds)
    assert va["share_bias_term"] + va["share_instance_term"] == pytest.approx(1.0, abs=1e-9)
