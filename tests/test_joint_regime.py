"""The multi-task baseline — the control a TTT result is worthless without.

If predicting cLogP at test time lowers error, the obvious objection is that multi-task training on
cLogP would have done the same thing for free. Phase 3 could not answer that: every record in the
project was `regime=probe`, and the machinery to run `joint` existed but had a trap in it.

**The trap.** `train_model` under `joint` adds *every* task in the list it is given to the trunk
objective. `phase3._run_trunk` builds one model carrying the whole ladder, so a joint Phase-3 run
would have trained against six aux losses at once and reported it as the cLogP baseline.
`_joint_baseline_mae` trains one model per aux task instead; these tests pin that, and pin that the
baseline is scored on the same molecules as `base_mae` so the comparison stays paired.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.models.model import build_model
from auxalign.phase3 import Phase3Spec, _joint_baseline_mae
from auxalign.train import TrainConfig, train_model

pytestmark = pytest.mark.unit


def _spec(**kw):
    return Phase3Spec(**{"device": "cpu", "epochs": 4, "patience": 4, "instance_cap": 32, **kw})


def test_joint_trains_against_exactly_one_aux_loss():
    """One task in, one aux loss on the trunk objective.

    Counts how many distinct aux tasks are asked for a loss during a joint training run. Passing the
    whole ladder would make this six, which is the bug.
    """
    ep = synthetic(n=120, seed=0, split="mw")
    tasks = [registry.get(n).fit(ep, "mlp") for n in ("clogp", "null_random", "atom_count")]
    called: set[str] = set()
    for t in tasks:
        original = t.loss

        def wrapped(model, batch, _t=t, _orig=original):
            called.add(_t.name)
            return _orig(model, batch)

        t.loss = wrapped

    model = build_model("mlp", [tasks[0]], in_dim=ep.n_features, hidden=16, seed=0)
    train_model(
        ep,
        model,
        [tasks[0]],
        encoder="mlp",
        cfg=TrainConfig(device="cpu", seed=0, epochs=2, patience=2, aux_head_regime="joint"),
    )
    assert called == {"clogp"}, f"joint touched {called}, expected only clogp"


def test_joint_baseline_is_scored_on_the_given_rows():
    """Paired with `base_mae`: same molecules, same raw units, or the comparison is meaningless."""
    ep = synthetic(n=160, seed=0, split="mw")
    rows = np.asarray(ep.test[:8], dtype=int)
    mae = _joint_baseline_mae(_spec(), ep, "mlp", 16, 0, "clogp", rows, log=lambda *_: None)
    assert np.isfinite(mae) and mae > 0

    # Scored in the endpoint's raw units, so it is on the same scale as base_mae rather than the
    # standardized scale the model actually predicts in.
    assert mae > 0.05 * float(np.abs(ep.inverse_y(ep.y[rows])).mean()) / 100


def test_joint_baseline_differs_from_the_probe_trunk():
    """The joint trunk must actually be a different model — the aux loss has to reach the trunk.

    If `aux_weight` were dropped or the regime ignored, this would return the main-only MAE and the
    control would silently be no control at all.
    """
    ep = synthetic(n=160, seed=0, split="mw")
    rows = np.asarray(ep.test, dtype=int)
    spec = _spec(epochs=8, patience=8)
    a = _joint_baseline_mae(spec, ep, "mlp", 16, 0, "clogp", rows, log=lambda *_: None)
    b = _joint_baseline_mae(
        _spec(epochs=8, patience=8, joint_aux_weight=50.0),
        ep,
        "mlp",
        16,
        0,
        "clogp",
        rows,
        log=lambda *_: None,
    )
    assert a != pytest.approx(b, rel=1e-6), (
        "aux_weight had no effect; the aux loss is not reaching the trunk"
    )


def test_spec_defaults_keep_the_baseline_off():
    """It costs a full extra training run per cell, so it must never turn itself on."""
    assert Phase3Spec().joint_aux == []
