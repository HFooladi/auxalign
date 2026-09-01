"""Tests 11 and 12 — TTT restores state exactly, and zero steps is exactly a no-op.

Test 12 is the one that matters most. "The predictions changed, so adaptation happened" is the
fallacy that bit MolTTT: its BatchTTT does not pin the Performer omega buffers, so `steps=0` already
perturbed every prediction by ~1e-6 of random-feature noise, and a verifier had to use a 1e-4
threshold to tell real adaptation from that. Our encoders have no such buffer, so `steps=0` must be
**bitwise** identical — an invariant worth having rather than a tolerance worth guessing.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import build_fitted

from auxalign.ttt.adapt import TTTConfig, batch_ttt, instance_ttt, online_ttt
from auxalign.ttt.session import snapshot, ttt_session

pytestmark = pytest.mark.unit


def _state_equal(a: dict, b: dict) -> bool:
    return set(a) == set(b) and all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("arm", [instance_ttt, batch_ttt, online_ttt])
def test_zero_steps_is_exactly_a_no_op(endpoint, arm):
    """K=0 must give delta_mae == 0.0 exactly and move no prediction at all."""
    task, model = build_fitted("clogp", endpoint, double=False)
    res = arm(model, task, endpoint, endpoint.test[:8], "mlp", TTTConfig(steps=0, device="cpu"))
    assert res["delta_mae"] == 0.0
    assert res["mean_abs_pred_shift"] == 0.0
    assert res["base_mae"] == res["ttt_mae"]


@pytest.mark.parametrize("arm", [instance_ttt, batch_ttt, online_ttt])
def test_state_is_restored_bitwise(endpoint, arm):
    task, model = build_fitted("clogp", endpoint, double=False)
    before = snapshot(model)
    arm(model, task, endpoint, endpoint.test[:8], "mlp", TTTConfig(steps=3, lr=1e-2, device="cpu"))
    assert _state_equal(before, snapshot(model)), "TTT left the model mutated"


def test_state_is_restored_even_when_the_body_raises(endpoint):
    """A crashed adaptation must not poison the next molecule."""
    _, model = build_fitted("clogp", endpoint, double=False)
    before = snapshot(model)
    with pytest.raises(RuntimeError):
        with ttt_session(model) as params:
            with torch.no_grad():
                params[0].add_(1.0)  # mutate, then fail
            raise RuntimeError("boom")
    assert _state_equal(before, snapshot(model))


def test_session_freezes_the_main_head_by_default(endpoint):
    """Adapting the main head is not test-time training — it is fitting the aux loss directly."""
    _, model = build_fitted("clogp", endpoint, double=False)
    with ttt_session(model) as params:
        ids = {id(p) for p in params}
        assert all(id(p) not in ids for p in model.head_params(None)), "main head is adapting"
        assert all(id(p) in ids for p in model.trunk_params), "trunk is not adapting"
        assert all(not p.requires_grad for p in model.head_params(None))


def test_session_restores_requires_grad_flags(endpoint):
    _, model = build_fitted("clogp", endpoint, double=False)
    for p in model.parameters():
        p.requires_grad_(False)
    with ttt_session(model):
        pass
    assert all(not p.requires_grad for p in model.parameters()), "session leaked requires_grad"


def test_steps_actually_move_the_predictions(endpoint):
    """The complement of test 12: with steps > 0 the predictions must move materially.

    Without this, `test_zero_steps_is_exactly_a_no_op` would also pass on a TTT loop that does
    nothing at all.
    """
    task, model = build_fitted("clogp", endpoint, double=False)
    res = instance_ttt(
        model, task, endpoint, endpoint.test[:8], "mlp", TTTConfig(steps=5, lr=1e-2, device="cpu")
    )
    assert res["mean_abs_pred_shift"] > 1e-4


def test_instance_arm_is_order_independent(endpoint):
    """Per-molecule adaptation resets between molecules, so shuffling the test set changes nothing."""
    task, model = build_fitted("clogp", endpoint, double=False)
    cfg = TTTConfig(steps=2, lr=1e-2, device="cpu")
    rows = np.array(endpoint.test[:6])

    a = instance_ttt(model, task, endpoint, rows, "mlp", cfg)
    b = instance_ttt(model, task, endpoint, rows[::-1].copy(), "mlp", cfg)

    by_row_a = dict(zip(a["rows"], a["per_molecule_delta"], strict=True))
    by_row_b = dict(zip(b["rows"], b["per_molecule_delta"], strict=True))
    for r in rows:
        assert by_row_a[r] == pytest.approx(by_row_b[r], abs=1e-6)


def test_online_arm_is_order_dependent(endpoint):
    """The complement of the instance-arm test above: online never resets, so a later molecule's
    result depends on which molecules the stream already adapted on before it."""
    task, model = build_fitted("clogp", endpoint, double=False)
    cfg = TTTConfig(steps=1, lr=1e-1, device="cpu")
    rows = np.array(endpoint.test[:6])

    a = online_ttt(model, task, endpoint, rows, "mlp", cfg)
    b = online_ttt(model, task, endpoint, rows[::-1].copy(), "mlp", cfg)

    by_row_a = dict(zip(a["rows"], a["per_molecule_delta"], strict=True))
    by_row_b = dict(zip(b["rows"], b["per_molecule_delta"], strict=True))
    assert any(by_row_a[r] != pytest.approx(by_row_b[r], abs=1e-6) for r in rows), (
        "online adaptation should be order-dependent, unlike the instance arm"
    )


def test_online_carries_adaptation_across_rows(endpoint):
    """The point of `online`: a row's result reflects every row that came before it in the stream.

    The complement of `test_zero_steps_is_exactly_a_no_op` in spirit -- without this, an `online_ttt`
    that silently restored between rows (i.e. was just `instance_ttt` under another name) would pass
    every other test in this file.
    """
    task, model = build_fitted("clogp", endpoint, double=False)
    cfg = TTTConfig(steps=1, lr=1e-1, device="cpu")
    rows = np.array(endpoint.test[:4])

    onl = online_ttt(model, task, endpoint, rows, "mlp", cfg)
    inst = instance_ttt(model, task, endpoint, rows, "mlp", cfg)

    last = rows[-1]
    onl_delta = dict(zip(onl["rows"], onl["per_molecule_delta"], strict=True))[last]
    inst_delta = dict(zip(inst["rows"], inst["per_molecule_delta"], strict=True))[last]
    assert onl_delta != pytest.approx(inst_delta, abs=1e-6), (
        "the last row's outcome should differ from a fresh reset on that row alone"
    )


def test_online_matches_instance_on_first_row(endpoint):
    """Both arms start from the same pristine trunk, so the very first row must agree exactly."""
    task, model = build_fitted("clogp", endpoint, double=False)
    cfg = TTTConfig(steps=1, lr=1e-1, momentum=0.0, device="cpu")
    rows = np.array(endpoint.test[:3])

    onl = online_ttt(model, task, endpoint, rows, "mlp", cfg)
    inst = instance_ttt(model, task, endpoint, rows, "mlp", cfg)

    first = rows[0]
    onl_delta = dict(zip(onl["rows"], onl["per_molecule_delta"], strict=True))[first]
    inst_delta = dict(zip(inst["rows"], inst["per_molecule_delta"], strict=True))[first]
    assert onl_delta == pytest.approx(inst_delta, abs=1e-6)


def test_tail_asymmetry_is_reported(endpoint):
    """A coin-flip direction with a heavier harm tail is worse than a clean null and must be visible."""
    task, model = build_fitted("clogp", endpoint, double=False)
    res = instance_ttt(
        model, task, endpoint, endpoint.test, "mlp", TTTConfig(steps=3, lr=1e-2, device="cpu")
    )
    assert 0.0 <= res["frac_helped"] <= 1.0
    assert res["benefit_tail"] >= 0.0 and res["harm_tail"] >= 0.0
    # delta_mae must reconcile with the per-molecule deltas it summarizes.
    assert res["delta_mae"] == pytest.approx(float(np.mean(res["per_molecule_delta"])), abs=1e-9)


def test_headless_tier_d_task_can_drive_ttt(endpoint):
    """Tier-D objectives have no aux head, and must still be able to adapt the trunk."""
    task, model = build_fitted("variance_min", endpoint, double=False)
    task.prepare(model, endpoint, "mlp", "cpu")
    res = instance_ttt(
        model, task, endpoint, endpoint.test[:6], "mlp", TTTConfig(steps=3, lr=1e-2, device="cpu")
    )
    assert np.isfinite(res["delta_mae"])
    assert res["mean_abs_pred_shift"] > 0


def test_model_dependent_task_actually_adapts_after_finalize(endpoint):
    """`oracle_residual` must move predictions. A zero head means it silently adapts nothing.

    Its head is shaped against a **zero placeholder** target so the model can be built before
    training. If the head is fit while that placeholder is in place, least squares returns W = 0
    exactly, and `∇ẑ = W·J = 0` — the aux gradient vanishes. Measured before the fix:
    `mean_abs_pred_shift` = 1e-8, i.e. the *cheating upper bound* reporting that nothing is on the
    table, which is exactly backwards.

    `finalize_aux_tasks` runs prepare() and then refits the heads whose targets it changed.
    """
    from auxalign.auxtasks import registry
    from auxalign.models.model import build_model
    from auxalign.train import TrainConfig, finalize_aux_tasks, train_model

    task = registry.get("oracle_residual").fit(endpoint, "mlp")
    model = build_model("mlp", [task], in_dim=endpoint.n_features, hidden=16, seed=0)
    cfg = TrainConfig(device="cpu", epochs=4, patience=4)
    train_model(endpoint, model, [task], encoder="mlp", cfg=cfg)

    head = model.aux_heads["oracle_residual"]
    assert float(head.weight.norm()) == 0.0, (
        "precondition: the head is fit against the zero placeholder during training"
    )

    finalize_aux_tasks(model, [task], endpoint, cfg, "mlp")
    assert float(head.weight.norm()) > 0, "finalize must refit the head against the real targets"

    res = instance_ttt(
        model, task, endpoint, endpoint.test[:8], "mlp", TTTConfig(steps=5, lr=1e-2, device="cpu")
    )
    assert res["mean_abs_pred_shift"] > 1e-4, "a finalized oracle_residual must adapt"


def test_finalize_does_not_refit_ordinary_heads(endpoint):
    """Only `needs_trained_model` heads are refit.

    Refitting the rest would either be a no-op (the closed-form ridge is idempotent) or silently
    double the SGD budget for the heads fit that way — a change to the experiment made by accident.
    """
    import torch

    from auxalign.auxtasks import registry
    from auxalign.models.model import build_model
    from auxalign.train import TrainConfig, finalize_aux_tasks, train_model

    task = registry.get("bit_mlm").fit(endpoint, "mlp")  # SGD-fit head, not model-dependent
    model = build_model("mlp", [task], in_dim=endpoint.n_features, hidden=16, seed=0)
    cfg = TrainConfig(device="cpu", epochs=4, patience=4)
    train_model(endpoint, model, [task], encoder="mlp", cfg=cfg)

    before = [p.detach().clone() for p in model.aux_heads["bit_mlm"].parameters()]
    finalize_aux_tasks(model, [task], endpoint, cfg, "mlp")
    after = list(model.aux_heads["bit_mlm"].parameters())
    assert all(torch.equal(a, b) for a, b in zip(before, after, strict=True))


# ------------------------------------------------------------- split point --
# Moving layers out of the trunk into task-private branches changes *what TTT adapts*: the shared
# bottom shrinks and the branches must stay frozen. Both invariants above have to survive that, and
# the freeze one acquires a second half — Sun et al. adapt theta_e only, with theta_m AND theta_s
# held fixed, so an aux branch that quietly joined the update would be a different algorithm.

SPLITS = [(4, 0), (3, 1), (2, 2), (1, 3)]


@pytest.mark.parametrize(("depth", "branch_depth"), SPLITS)
def test_zero_steps_is_a_no_op_at_every_split_point(endpoint, depth, branch_depth):
    task, model = build_fitted(
        "clogp", endpoint, depth=depth, branch_depth=branch_depth, double=False
    )
    res = instance_ttt(
        model, task, endpoint, endpoint.test[:8], "mlp", TTTConfig(steps=0, device="cpu")
    )
    assert res["delta_mae"] == 0.0
    assert res["mean_abs_pred_shift"] == 0.0


@pytest.mark.parametrize(("depth", "branch_depth"), SPLITS)
def test_ttt_adapts_the_shared_bottom_only(endpoint, depth, branch_depth):
    """theta_e adapts; theta_m and theta_s do not, at every position of the split."""
    task, model = build_fitted(
        "clogp", endpoint, depth=depth, branch_depth=branch_depth, double=False
    )
    branch = [*model.head_params(None), *model.head_params("clogp")]
    assert branch, "no branch parameters to check"
    with ttt_session(model, adapt_aux_head=None) as params:
        ids = {id(p) for p in params}
        assert all(id(p) in ids for p in model.trunk_params), "shared bottom is not adapting"
        assert not any(id(p) in ids for p in branch), "a branch joined the update"
        assert all(not p.requires_grad for p in branch)


@pytest.mark.parametrize(("depth", "branch_depth"), SPLITS)
def test_state_is_restored_bitwise_at_every_split_point(endpoint, depth, branch_depth):
    task, model = build_fitted(
        "clogp", endpoint, depth=depth, branch_depth=branch_depth, double=False
    )
    before = snapshot(model)
    instance_ttt(
        model, task, endpoint, endpoint.test[:6], "mlp", TTTConfig(steps=3, lr=1e-2, device="cpu")
    )
    assert _state_equal(before, snapshot(model))


def test_a_branched_model_still_actually_adapts(endpoint):
    """The complement: the freeze tests above would all pass on a model that could not move."""
    task, model = build_fitted("clogp", endpoint, depth=2, branch_depth=2, double=False)
    res = instance_ttt(
        model, task, endpoint, endpoint.test[:8], "mlp", TTTConfig(steps=5, lr=1e-2, device="cpu")
    )
    assert res["mean_abs_pred_shift"] > 0.0
