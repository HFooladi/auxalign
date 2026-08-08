"""The label-free gate. Every test here exists because a gate is easy to fool.

The bar is MolTTT's: its best label-free gate reached AUC 0.526 and lost to never adapting. So the
tests check not that a gate can be fit, but that a *useless* gate is correctly reported as useless.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.measure.deployable import (
    auc,
    evaluate_gate,
    fit_threshold,
    gate_values,
    policy_deltas,
    split_by_cluster,
)

pytestmark = pytest.mark.unit


def test_auc_is_one_for_a_perfect_score():
    scores = np.array([0.1, 0.2, 0.3, 0.4])
    helped = np.array([False, False, True, True])
    assert auc(scores, helped) == pytest.approx(1.0)


def test_auc_is_half_for_an_uninformative_score():
    rng = np.random.default_rng(0)
    scores = rng.normal(size=4000)
    helped = rng.random(4000) < 0.5
    assert auc(scores, helped) == pytest.approx(0.5, abs=0.05)


def test_auc_is_nan_when_one_class_is_empty():
    assert np.isnan(auc(np.array([0.1, 0.2]), np.array([True, True])))


def test_threshold_selects_the_helpful_region():
    """Adapting only above the threshold should recover the negative-delta molecules."""
    scores = np.array([-1.0, -0.5, 0.5, 1.0])
    deltas = np.array([+0.2, +0.1, -0.1, -0.3])  # negative = helped
    fit = fit_threshold(scores, deltas)
    assert fit["tau"] < 0.5 and fit["tau"] >= -0.5
    assert policy_deltas(scores, deltas, fit["tau"])["gated"] < 0


def test_never_adapt_is_exactly_zero_and_reported():
    """`never` must be present and exactly 0, so `gated < 0` cannot be read as success alone."""
    pol = policy_deltas(np.array([1.0, -1.0]), np.array([0.5, 0.5]), tau=0.0)
    assert pol["never"] == 0.0
    assert pol["always"] == pytest.approx(0.5)


def test_a_useless_gate_does_not_beat_the_trivial_policies():
    """A random score on random outcomes must be reported as not beating both. The MolTTT case."""
    rng = np.random.default_rng(1)
    n = 800
    scores = rng.normal(size=n)
    deltas = rng.normal(loc=0.02, scale=0.1, size=n)  # TTT hurts slightly on average, at random
    half = n // 2
    res = evaluate_gate(scores[:half], deltas[:half], scores[half:], deltas[half:])
    assert not res["beats_both"]
    assert res["auc"] == pytest.approx(0.5, abs=0.08)
    # The specific way noise sneaks through: the threshold sweep picks a very high tau, the gate
    # fires on a handful of molecules, and their summed delta lands just below zero. Both extra
    # criteria must be what rejects it, not the delta comparison.
    assert not res["criteria"]["auc_above_chance"]
    assert not res["criteria"]["fires_enough"]


def test_a_real_gate_beats_both_policies_out_of_sample():
    """When the score genuinely predicts the sign, the gate should survive a held-out evaluation."""
    rng = np.random.default_rng(2)
    n = 800
    scores = rng.normal(size=n)
    # Delta is helpful exactly where the score is positive, plus noise.
    deltas = np.where(scores > 0, -0.10, +0.10) + rng.normal(scale=0.02, size=n)
    half = n // 2
    res = evaluate_gate(scores[:half], deltas[:half], scores[half:], deltas[half:])
    assert res["beats_both"]
    assert res["auc"] > 0.9
    assert res["eval_gated"] < res["eval_always"]
    assert all(res["criteria"].values())
    assert res["eval_frac_gated_on"] > 0.3, "a real gate should adapt a substantial share"


def test_in_sample_fitting_would_flatter_the_gate():
    """Why held-out evaluation is mandatory, stated as a test.

    Fitting and scoring on the same molecules lets the threshold sweep carve out the helped cases,
    so even a pure-noise score looks better in-sample than it does out-of-sample.
    """
    rng = np.random.default_rng(3)
    n = 400
    scores = rng.normal(size=n)
    deltas = rng.normal(loc=0.02, scale=0.1, size=n)

    in_sample = policy_deltas(scores, deltas, fit_threshold(scores, deltas)["tau"])["gated"]
    half = n // 2
    out = evaluate_gate(scores[:half], deltas[:half], scores[half:], deltas[half:])["eval_gated"]
    assert in_sample <= out, "in-sample gating should look at least as good as held-out"


def test_cluster_split_keeps_scaffolds_on_one_side():
    """Fit/eval must split by scaffold — a molecule-level split leaks congeneric near-copies."""
    clusters = [f"s{i // 10}" for i in range(100)]  # 10 scaffolds of 10 molecules
    fit, ev = split_by_cluster(clusters, frac=0.5, seed=0)
    assert len(set(fit) & set(ev)) == 0
    c = np.asarray(clusters, dtype=object)
    assert set(c[fit]).isdisjoint(set(c[ev])), "a scaffold spans both folds"


def test_gate_values_are_nan_where_the_decomposition_does_not_hold():
    """A non-scalar aux task has no `h`, so it has no gate — and must say so rather than guess."""
    recs = [
        {"s_aux": 1.0, "h": 0.4},
        {"s_aux": -1.0, "h": 0.6},
        {"s_aux": float("nan"), "h": float("nan")},
    ]
    g = gate_values(recs)
    assert g[0] == pytest.approx(0.4)
    assert g[1] == pytest.approx(-0.6)
    assert np.isnan(g[2])


def test_a_gate_that_barely_fires_is_rejected():
    """Adapting a handful of molecules is 'never adapt' with extra steps, however good it looks."""
    rng = np.random.default_rng(4)
    n = 600
    scores = rng.normal(size=n)
    deltas = np.full(n, 0.05)
    deltas[scores > 2.5] = -1.0  # a tiny, extremely helpful tail
    half = n // 2
    res = evaluate_gate(scores[:half], deltas[:half], scores[half:], deltas[half:])
    assert res["eval_frac_gated_on"] < 0.05
    assert not res["criteria"]["fires_enough"]
    assert not res["beats_both"]


def test_a_gate_with_chance_auc_is_rejected_even_if_the_delta_looks_good():
    """Beating both policies on delta is not sufficient — the score must actually rank."""
    rng = np.random.default_rng(5)
    n = 600
    scores = rng.normal(size=n)
    # Helped/harmed assigned independently of the score: no ranking power by construction.
    deltas = np.where(rng.random(n) < 0.5, -0.2, +0.1)
    half = n // 2
    res = evaluate_gate(scores[:half], deltas[:half], scores[half:], deltas[half:])
    assert not res["criteria"]["auc_above_chance"]
    assert not res["beats_both"]
