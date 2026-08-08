"""Gate 2a — the identity the design law is built on.

For linear heads over a shared trunk ``∇_θ ŷ = Jᵀw_main`` and ``∇_θ ẑ = Jᵀw_aux``, so

    h = cos(∇_θ ŷ, ∇_θ ẑ) = cos_M(w_main, w_aux),   M := J Jᵀ

`J` is a trunk object but `w_aux` is task-specific, so `h` is a *joint* property of trunk and aux
head — the correction to `CLAUDE.md`'s "`h` says nothing about the aux task" that Phase 2 rests on.
These tests pin the algebra, not the correction: if the identity fails, the code is wrong and no
measurement above it can be read.

Three things are pinned separately because they fail independently:

* `metric_apply` really computes ``M v``. It avoids materializing `J` via a double-backward JVP —
  2 backward passes per (molecule, vector) rather than `hidden` — and that shortcut is what makes
  `h_closed` affordable in the sweep, so it is checked against an explicit ``J Jᵀ``.
* `h_closed` reproduces the `h` that `sample_alignment` reports, which reaches it by a different
  route (algebraically, from ``g = sign(r_aux)·h``).
* `sample_alignment` sets eval mode itself. It did not, once, and a caller that probed a model left
  in train mode measured dropout noise: `h` missed the closed form by up to 0.67 with nothing in
  the record marking the number as meaningless.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.measure.alignment import sample_alignment
from auxalign.measure.design import (
    design_predictors,
    h_closed,
    head_vectors,
    metric_apply,
    target_stats,
    trunk_metric,
)
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, train_model

pytestmark = pytest.mark.unit

IDENTITY_TOL = 1e-5


def _fit(hidden: int, aux=("clogp", "null_random")):
    ep = synthetic(n=160, seed=0, split="mw")
    tasks = [registry.get(a).fit(ep, "mlp") for a in aux]
    model = build_model("mlp", tasks, in_dim=ep.n_features, hidden=hidden, seed=0)
    train_model(
        ep,
        model,
        tasks,
        encoder="mlp",
        cfg=TrainConfig(device="cpu", seed=0, epochs=8, patience=8),
    )
    return ep, model, tasks


@pytest.mark.parametrize("hidden", [16, 32])
def test_metric_apply_matches_explicit_jacobian(hidden):
    """``metric_apply`` == ``(J Jᵀ) v``, without ever building J."""
    ep, model, tasks = _fit(hidden)
    row = int(ep.test[0])
    w_main, w_aux = head_vectors(model, tasks[0].name)
    M = trunk_metric(model, ep, [row], "mlp", "cpu")
    got = metric_apply(model, ep, [row], "mlp", "cpu", np.stack([w_main, w_aux]))
    for want, have in ((M @ w_main, got[0]), (M @ w_aux, got[1])):
        assert np.linalg.norm(want - have) / np.linalg.norm(want) < 1e-5


@pytest.mark.parametrize("hidden", [16, 32])
def test_h_closed_reproduces_measured_h(hidden):
    """Gate 2a at two trunk widths, for an aligned task and for the floor control."""
    ep, model, tasks = _fit(hidden)
    for task in tasks:
        for row in ep.test[:3]:
            rec = sample_alignment(model, task, ep, int(row), "mlp", "cpu")
            got = h_closed(model, task, ep, [int(row)], "mlp", "cpu")
            assert abs(got - rec["h"]) <= IDENTITY_TOL, f"{task.name} row {row}"


def test_sample_alignment_is_eval_mode_independent():
    """The measurement must not depend on the mode the caller happened to leave the model in.

    Without `eval_mode` inside `sample_alignment` this fails by up to 0.67 in `h` whenever the trunk
    carries dropout — silently, since nothing in the record says the model was training.
    """
    ep, model, tasks = _fit(32)
    row = int(ep.test[0])
    model.train()
    a = sample_alignment(model, tasks[0], ep, row, "mlp", "cpu")
    assert model.training, "sample_alignment must restore the caller's mode"
    model.eval()
    b = sample_alignment(model, tasks[0], ep, row, "mlp", "cpu")
    assert a["h"] == pytest.approx(b["h"], abs=1e-9)
    assert a["cos_full"] == pytest.approx(b["cos_full"], abs=1e-9)


def test_predictors_are_finite_and_label_free_where_claimed():
    """`target_stats` must never read a test label, and must produce usable numbers."""
    ep, model, tasks = _fit(32)
    task = tasks[0]
    stats = target_stats(task, ep)
    for k in ("corr_train_pearson", "partial_corr_train", "target_shift"):
        assert np.isfinite(stats[k]), k

    # F1 and F3 are computed from train labels and unlabeled test molecules only. Corrupting the
    # test labels must therefore leave every predictor bit-identical; if it does not, something is
    # reading `y[test]` and the "label-free at test time" claim is false.
    before = design_predictors(model, task, ep, "mlp", "cpu")
    y = ep.y.copy()
    ep.y[ep.test] = -999.0
    after = design_predictors(model, task, ep, "mlp", "cpu")
    ep.y[:] = y
    for k, v in before.items():
        if np.isfinite(v):
            assert after[k] == pytest.approx(v, abs=1e-12), k


def test_metric_apply_on_the_graph_encoder():
    """The D-MPNN carries trunk parameters the embedding path never reaches.

    `metric_apply` used a raw `autograd.grad` without `allow_unused`, so it raised on the first
    graph trunk and killed the sweep — while every MLP test passed straight through the bug. Pinned
    on the encoder that actually exercises it.
    """
    ep = synthetic(n=64, seed=0, split="mw")
    tasks = [registry.get("clogp").fit(ep, "dmpnn")]
    model = build_model("dmpnn", tasks, in_dim=ep.n_features, hidden=32, seed=0)
    train_model(
        ep,
        model,
        tasks,
        encoder="dmpnn",
        cfg=TrainConfig(device="cpu", seed=0, epochs=3, patience=3),
    )
    w_main, w_aux = head_vectors(model, "clogp")
    got = metric_apply(model, ep, ep.test[:2], "dmpnn", "cpu", np.stack([w_main, w_aux]))
    assert got.shape == (2, model.hidden)
    assert np.isfinite(got).all() and np.abs(got).sum() > 0

    row = int(ep.test[0])
    rec = sample_alignment(model, tasks[0], ep, row, "dmpnn", "cpu")
    assert abs(h_closed(model, tasks[0], ep, [row], "dmpnn", "cpu") - rec["h"]) <= IDENTITY_TOL


def test_multi_output_aux_head_has_no_h():
    """A non-`scalar_mse` task has no single `w_aux`, so the predictors must decline, not invent."""
    ep, model, tasks = _fit(32, aux=("delaney4",))
    assert head_vectors(model, "delaney4") is None
    preds = design_predictors(model, tasks[0], ep, "mlp", "cpu")
    assert not np.isfinite(preds["h_euclid"])
