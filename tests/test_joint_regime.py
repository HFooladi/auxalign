"""The multi-task control — the baseline a TTT result is worthless without.

If descending a cLogP loss at test time lowers error, the cheap alternative is to put that loss in
the training objective and pay nothing at inference. `auxalign.joint` answers that; these tests pin
the three things that would silently make its answer meaningless.

**The trap it exists to avoid.** `train_model` under `joint` adds *every* task in the list it is
given to the trunk objective. Phase 3 builds one model carrying the whole ladder, so wiring the
baseline in there would have trained against six aux losses at once and labelled the result "the
cLogP baseline".

**The pairing it depends on.** `probe_mae` and `joint_mae` are scored on the molecules Phase 3
adapted. If `capped_rows` ever drifts from Phase 3's subsample, the two files describe different
test sets and no comparison across them means anything — hence `consistency_report`.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.joint import (
    JOINT_KEY_FIELDS,
    JointSpec,
    _mae_on_rows,
    _train,
    capped_rows,
    consistency_report,
)
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, train_model

pytestmark = pytest.mark.unit


def _spec(**kw):
    return JointSpec(**{"device": "cpu", "epochs": 4, "patience": 4, "instance_cap": 32, **kw})


def test_joint_trains_against_exactly_one_aux_loss():
    """One task in, one aux loss on the trunk objective.

    Counts which aux tasks are asked for a loss during a joint run. Handing `train_model` the whole
    ladder would make this three, which is the bug this module was split out to avoid.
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


def test_capped_rows_reproduces_the_phase3_subsample():
    """The pairing precondition: same molecules, deterministically, or the files are incomparable."""
    ep = synthetic(n=400, seed=0, split="mw")
    a = capped_rows(ep, 32)
    b = capped_rows(ep, 32)
    assert np.array_equal(a, b), "not deterministic"
    assert len(a) == 32 and set(a).issubset(set(ep.test.tolist()))

    # Phase 3's own line, replicated here. If either drifts, this fails rather than the two files
    # quietly describing different test sets.
    expected = np.sort(
        np.random.default_rng(12345).choice(np.asarray(ep.test, dtype=int), 32, replace=False)
    )
    assert np.array_equal(a, expected)

    # A cap above the fold size must take the whole fold, not resample it.
    assert np.array_equal(capped_rows(ep, 10**6), np.asarray(ep.test, dtype=int))


def test_aux_weight_actually_reaches_the_trunk():
    """Without this the control could degenerate into the main-only model and look like it passed."""
    ep = synthetic(n=200, seed=0, split="mw")
    rows = capped_rows(ep, 64)
    spec = _spec(epochs=10, patience=10)

    def mae(weight, regime="joint"):
        task = registry.get("clogp").fit(ep, "mlp")
        m = _train(ep, "mlp", 16, 0, [task], [task], regime, weight, spec)
        return _mae_on_rows(m, ep, "mlp", "cpu", rows)[0]

    assert mae(1.0) != pytest.approx(mae(50.0), rel=1e-6), "aux_weight had no effect on the trunk"


def test_consistency_report_flags_an_mlp_mismatch():
    """A drifted molecule set must fail loudly; graph encoders are exempt and counted separately."""
    base = dict(endpoint="e", split="mw", encoder="mlp", hidden=16, aux="clogp", seed=0)
    ttt = [{**base, "base_mae": 1.0, "skip_reason": ""}]

    ok = consistency_report([{**base, "probe_mae": 1.0, "skip_reason": ""}], ttt)
    assert ok["matched"] == 1 and not ok["mismatched_mlp"]

    bad = consistency_report([{**base, "probe_mae": 1.5, "skip_reason": ""}], ttt)
    assert len(bad["mismatched_mlp"]) == 1

    graph = dict(base, encoder="dmpnn")
    exempt = consistency_report(
        [{**graph, "probe_mae": 1.5, "skip_reason": ""}],
        [{**graph, "base_mae": 1.0, "skip_reason": ""}],
    )
    assert exempt["mismatched_graph"] == 1 and not exempt["mismatched_mlp"]


def test_aux_weight_is_a_dedup_key():
    """Sweeping the multi-task weight must write new rows, not collide with weight 1.0."""
    assert "aux_weight" in JOINT_KEY_FIELDS
