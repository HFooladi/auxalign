"""The per-epoch record: is the main task AND the aux task actually being learned?

`train.py` used to fold the aux term into the total loss in place and record only the sum, and
nothing anywhere read `TrainResult.history`. Under `joint` that made the central question
unanswerable: a curve that goes down tells you nothing about which of the two components moved.

The identity pinned here — `train_loss == train_loss_main + aux_weight * train_loss_aux` — is doing
more work than it looks. It is the guard that `task.loss` is called exactly ONCE per task per batch
and that the recorded value is the one the optimizer descended.
`test_joint_regime.test_joint_trains_against_exactly_one_aux_loss` counts a *set* of task names, so
a duplicated call passes it; and `denoise_feat` / `contrastive` / `mask_atom` draw fresh noise on
every call, so a second call would report a number that was never in the gradient.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, train_model

pytestmark = pytest.mark.unit


def _run(regime: str, weight: float = 1.0, branch_depth: int = 0, epochs: int = 4):
    ep = synthetic(n=160, seed=0, split="mw")
    tasks = [registry.get(n).fit(ep, "mlp") for n in ("clogp", "null_random")]
    model = build_model(
        "mlp",
        tasks,
        in_dim=ep.n_features,
        hidden=16,
        depth=2,
        branch_depth=branch_depth,
        seed=0,
    )
    objective = [tasks[0]] if regime == "joint" else tasks
    res = train_model(
        ep,
        model,
        objective,
        encoder="mlp",
        cfg=TrainConfig(
            device="cpu",
            seed=0,
            epochs=epochs,
            patience=epochs,
            aux_head_regime=regime,
            aux_weight=weight,
        ),
    )
    return res


@pytest.mark.parametrize("weight", [0.1, 1.0, 3.0])
def test_the_joint_loss_decomposes_exactly(weight):
    """total == main + w * aux, every epoch. The call-count guard."""
    res = _run("joint", weight=weight)
    assert res.history
    for row in res.history:
        recon = row["train_loss_main"] + weight * row["train_loss_aux"]
        assert row["train_loss"] == pytest.approx(recon, rel=1e-5, abs=1e-6), row


def test_probe_records_no_aux_term():
    """NaN, not 0.0 — under probe there was no aux term, which is not the same as it being zero."""
    res = _run("probe")
    for row in res.history:
        assert np.isnan(row["train_loss_aux"]), row
        # With no aux term the total IS the main term.
        assert row["train_loss"] == pytest.approx(row["train_loss_main"], rel=1e-9)


def test_the_aux_curve_actually_moves_under_joint():
    """The complement: a recorder that always wrote a constant would pass everything above."""
    res = _run("joint", weight=1.0, epochs=8)
    aux = [r["train_loss_aux"] for r in res.history]
    assert len(set(aux)) > 1, "aux loss is constant across epochs"
    assert aux[-1] < aux[0], f"aux loss did not descend: {aux[0]:.4f} -> {aux[-1]:.4f}"


def test_curve_is_recorded_for_a_branched_model_too():
    res = _run("joint", weight=1.0, branch_depth=2)
    assert res.history
    for row in res.history:
        recon = row["train_loss_main"] + row["train_loss_aux"]
        assert row["train_loss"] == pytest.approx(recon, rel=1e-5, abs=1e-6)


def test_history_has_one_row_per_epoch_run_and_marks_the_restored_one():
    """`best_epoch` is what TTT is measured on; the curve must let a reader find it."""
    res = _run("joint", epochs=5)
    assert [r["epoch"] for r in res.history] == list(range(len(res.history)))
    assert 0 <= res.best_epoch < len(res.history)
    val = [r["val_mae"] for r in res.history]
    assert res.best_epoch == int(np.argmin(val)), "best_epoch is not the argmin of val MAE"
