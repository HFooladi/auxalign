"""Test 1 and 3 — the whole theory, in asserts.

Everything this repo reports is a consequence of two identities. If they do not hold numerically,
every downstream number is meaningless, so these run in float64 and assert at 1e-12 rather than at a
comfortable 1e-6 that a nearly-right implementation would also pass.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import DTYPE, build_fitted

from auxalign.batching import make_batch
from auxalign.measure.alignment import sample_alignment
from auxalign.measure.grads import cosine, flat_grad, temporarily_require_grad

pytestmark = pytest.mark.unit

TOL = 1e-12


def _direct_terms(model, task, endpoint, idx):
    """Compute ∇ŷ, ∇ẑ and ∇L_aux the long way, with no shortcuts, for cross-checking."""
    params = [p for _, p in model.named_trunk_params]
    batch = make_batch(endpoint, [idx], "mlp", "cpu", dtype=DTYPE)
    with temporarily_require_grad(params):
        y_hat = model.forward_main(batch.inp)
        g_yhat = flat_grad(y_hat.sum(), params)
        out = task.loss(model, batch)
        g_aux = flat_grad(out.loss, params, retain_graph=True)
        z_hat = out.pred.reshape(-1)[0]
        g_zhat = flat_grad(z_hat, params)
        r_main = float((y_hat - batch.y)[0].detach())
        r_aux = float(task.residual(out).reshape(-1)[0].detach())
    # ∇L_main = 2·r_main·∇ŷ — the main loss gradient is never materialized in production, so build
    # it explicitly here and check the shortcut against it.
    return g_yhat, g_zhat, g_aux, r_main, r_aux


@pytest.mark.parametrize("task_name", ["clogp", "tpsa", "null_random", "oracle_label"])
def test_scalar_identity_exact(endpoint, task_name):
    """cos(∇L_main, ∇L_aux) ≡ sign(r_main)·sign(r_aux)·cos(∇ŷ, ∇ẑ), to 1e-12 in float64."""
    task, model = build_fitted(task_name, endpoint)
    for idx in endpoint.test[:6]:
        g_yhat, g_zhat, g_aux, r_main, r_aux = _direct_terms(model, task, endpoint, int(idx))
        if abs(r_main) < 1e-8 or abs(r_aux) < 1e-8:
            continue  # sign is numerically undefined; flagged upstream as frac_resid_unstable

        g_main = 2.0 * r_main * g_yhat
        cos_direct = cosine(g_main, g_aux)

        s_main = np.sign(r_main)
        s_aux = np.sign(r_aux)
        h = cosine(g_yhat, g_zhat)
        assert cos_direct == pytest.approx(s_main * s_aux * h, abs=TOL), (
            f"{task_name} row {idx}: the h-decomposition does not reproduce the cosine"
        )


@pytest.mark.parametrize("task_name", ["clogp", "ecfp1024", "atom_count", "contrastive"])
def test_general_identity_exact(endpoint, task_name):
    """cos(∇L_main, ∇L_aux) ≡ sign(r_main)·g holds for EVERY aux task, scalar or not.

    This is the identity that survives when `scalar_mse` is False — the boundary the repo must not
    cross when it reports `h`.
    """
    task, model = build_fitted(task_name, endpoint)
    params = [p for _, p in model.named_trunk_params]
    for idx in endpoint.test[:5]:
        batch = make_batch(endpoint, [int(idx)], "mlp", "cpu", dtype=DTYPE)
        with temporarily_require_grad(params):
            y_hat = model.forward_main(batch.inp)
            g_yhat = flat_grad(y_hat.sum(), params)
            g_aux = flat_grad(task.loss(model, batch).loss, params)
            r_main = float((y_hat - batch.y)[0].detach())
        if abs(r_main) < 1e-8:
            continue
        cos_direct = cosine(2.0 * r_main * g_yhat, g_aux)
        assert cos_direct == pytest.approx(np.sign(r_main) * cosine(g_yhat, g_aux), abs=TOL)


@pytest.mark.parametrize("task_name", ["clogp", "atom_count", "null_random", "ecfp1024"])
def test_inner_product_identity(endpoint, task_name):
    """⟨∇L_main, ∇L_aux⟩ ≡ 2·|r_main|·‖∇ŷ‖·‖∇L_aux‖·cos_full, from the stored fields alone.

    `phase3` reconstructs the gradient inner product — the first-order predicted change in the main
    loss, and the quantity Sun et al. (2020) correlate with TTT improvement — from what
    `sample_alignment` already records, rather than by a third backward pass. If that arithmetic is
    wrong, `spearman_inner_delta` is measuring nothing in particular, so it is pinned here against a
    directly computed inner product.

    Parametrized across `scalar_mse` and non-`scalar_mse` tasks on purpose: unlike the h-split, this
    identity uses only ‖∇L_main‖ = 2·|r_main|·‖∇ŷ‖ and must therefore hold for *every* aux loss.
    `ecfp1024` rather than a Tier-C task supplies the non-scalar case, because every Tier-C loss
    draws a fresh mask/view from an RNG that advances per call. This test is the one place that
    compares **two separate** `task.loss` evaluations — the direct one here and the one inside
    `sample_alignment` — so a stochastic loss would fail it for a reason that has nothing to do with
    the arithmetic under test. (`test_general_identity_exact` covers `contrastive`; it derives both
    sides from a single evaluation, so the sampling cancels.)
    """
    task, model = build_fitted(task_name, endpoint)
    params = [p for _, p in model.named_trunk_params]
    checked = 0
    for idx in endpoint.test[:6]:
        batch = make_batch(endpoint, [int(idx)], "mlp", "cpu", dtype=DTYPE)
        with temporarily_require_grad(params):
            y_hat = model.forward_main(batch.inp)
            g_yhat = flat_grad(y_hat.sum(), params)
            g_aux = flat_grad(task.loss(model, batch).loss, params)
            r_main = float((y_hat - batch.y)[0].detach())
        if abs(r_main) < 1e-8:
            continue
        direct = float(torch.dot(2.0 * r_main * g_yhat, g_aux))

        rec = sample_alignment(model, task, endpoint, int(idx), "mlp", "cpu", dtype=DTYPE)
        reconstructed = (
            2.0 * abs(rec["r_main"]) * rec["norm_yhat"] * rec["norm_aux"] * rec["cos_full"]
        )
        # Relative tolerance: the inner product carries two gradient norms, so its scale is set by
        # the trunk rather than bounded in [-1, 1] like every other quantity in this file.
        assert reconstructed == pytest.approx(direct, rel=1e-9, abs=1e-12), (
            f"{task_name} row {idx}: the stored norms do not reproduce ⟨∇L_main, ∇L_aux⟩"
        )
        checked += 1
    assert checked, f"{task_name}: every row had a degenerate residual; nothing was tested"


@pytest.mark.parametrize("task_name", ["clogp", "mw", "null_random"])
def test_two_pass_shortcut(endpoint, task_name):
    """Test 3: ∇L_aux == 2·r_aux·∇ẑ, which licenses recovering h without a third backward pass."""
    task, model = build_fitted(task_name, endpoint)
    for idx in endpoint.test[:5]:
        g_yhat, g_zhat, g_aux, _, r_aux = _direct_terms(model, task, endpoint, int(idx))
        reconstructed = 2.0 * r_aux * g_zhat
        assert torch.allclose(g_aux, reconstructed, atol=1e-10), (
            f"{task_name}: the scalar-MSE aux gradient is not 2·r_aux·∇ẑ, so deriving h from g "
            "algebraically would be wrong"
        )


@pytest.mark.parametrize("task_name", ["clogp", "tpsa", "null_random"])
def test_sample_alignment_matches_direct(endpoint, task_name):
    """The production probe reproduces the hand-computed cosine and h."""
    task, model = build_fitted(task_name, endpoint)
    for idx in endpoint.test[:5]:
        g_yhat, g_zhat, g_aux, r_main, r_aux = _direct_terms(model, task, endpoint, int(idx))
        if abs(r_main) < 1e-8 or abs(r_aux) < 1e-8:
            continue
        rec = sample_alignment(model, task, endpoint, int(idx), "mlp", "cpu", dtype=DTYPE)
        assert rec["cos_full"] == pytest.approx(cosine(2.0 * r_main * g_yhat, g_aux), abs=TOL)
        # h is derived as s_aux·g in production; here it is checked against a real ∇ẑ backward.
        assert rec["h"] == pytest.approx(cosine(g_yhat, g_zhat), abs=TOL)
        assert rec["s_main"] == pytest.approx(np.sign(r_main))
        assert rec["s_aux"] == pytest.approx(np.sign(r_aux))


def test_random_aux_head_gives_no_alignment(endpoint):
    """An *uncalibrated* aux head reports ≈0 alignment even for a perfectly informative target.

    For linear heads over a shared trunk, ∇_θ ŷ = w_main·J and ∇_θ ẑ = w_aux·J. At initialization
    w_main and w_aux are independent, so the two trunk gradients are near-orthogonal **however
    related the targets are** — `oracle_label`'s target IS the main label and it still lands near
    zero here.

    This is pinned as a property of the method, not an accident, because it is a live candidate
    explanation for the prior nulls: MolTTT's `recipe=probing` froze the SSL head, so its 422-fold
    null was measured in exactly this regime.
    """
    task, model = build_fitted("oracle_label", endpoint)  # head left at initialization
    recs = [
        sample_alignment(model, task, endpoint, int(i), "mlp", "cpu", dtype=DTYPE)
        for i in endpoint.test
    ]
    assert abs(float(np.mean([r["h"] for r in recs]))) < 0.5


def test_fitted_oracle_head_is_near_perfectly_aligned(endpoint):
    """The ceiling control, with the aux head calibrated: |h| must approach 1.

    Once the aux head is least-squares fit against the main label on the frozen trunk, w_aux → w_main
    and the two trunk gradients become parallel. This is the end-to-end wiring check — it fails if
    targets, batching, head fitting or gradients are misaligned anywhere in the chain.
    """
    from auxalign.train import TrainConfig, fit_aux_heads, fit_main_head

    task, model = build_fitted("oracle_label", endpoint)
    cfg = TrainConfig(device="cpu")
    # BOTH heads at their least-squares optimum. With the same target, they then solve the same
    # problem, so w_aux == w_main and the two trunk gradients are parallel. Fitting only the aux
    # head against a random main head gives h ~ 0.15 — measured, and the reason `refit_main_head`
    # defaults to True.
    fit_main_head(model, endpoint, cfg, "mlp")
    fit_aux_heads(model, [task], endpoint, cfg, "mlp")
    recs = [
        sample_alignment(model, task, endpoint, int(i), "mlp", "cpu", dtype=DTYPE)
        for i in endpoint.test
    ]
    assert float(np.mean([abs(r["h"]) for r in recs])) > 0.99, (
        "a fitted oracle_label head must reproduce the main head's direction through the trunk"
    )


def test_null_random_is_near_zero(endpoint_random):
    """The floor control: an information-free target must not produce alignment.

    Fitted head, random split — so neither an uncalibrated head nor a shift can be blamed. A
    nonzero result here would mean the instrument manufactures signal.

    Averaged over seeds, and at a wider trunk than the identity tests use, because the single-seed
    form at `hidden=8` was a coin flip that happened to be landing on the right side. Measured over
    20 seeds it produced |cos| > 0.35 on 20% of draws under the ordering this repo shipped for
    months, and 25% under the corrected one — so the assertion was passing by luck, and the
    main-head ordering fix moved the pinned draw across the line without changing the control's
    behaviour. At `hidden=8` the trunk is near-rank-1 on this 64-molecule fixture, which inflates
    |h| for *any* target (`CLAUDE.md`, the CPU/GPU trunk note); at `hidden=32` the mean falls from
    -0.22 to -0.10 and no draw in 12 exceeded the threshold.

    The claim being tested is about the expectation, not about one draw, so the mean over seeds is
    what the assertion reads.
    """
    from auxalign.train import TrainConfig, fit_aux_heads, train_model

    means = []
    for seed in range(5):
        task, model = build_fitted("null_random", endpoint_random, hidden=32, seed=seed)
        train_model(
            endpoint_random,
            model,
            [task],
            encoder="mlp",
            cfg=TrainConfig(device="cpu", seed=seed, epochs=8, patience=8),
        )
        fit_aux_heads(model, [task], endpoint_random, TrainConfig(device="cpu"), "mlp")
        recs = [
            sample_alignment(model, task, endpoint_random, int(i), "mlp", "cpu", dtype=DTYPE)
            for i in endpoint_random.test
        ]
        means.append(float(np.mean([r["cos_full"] for r in recs])))
    assert abs(float(np.mean(means))) < 0.35, f"per-seed means: {means}"
