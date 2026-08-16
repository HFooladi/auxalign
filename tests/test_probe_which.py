"""`probe_which` — the fold the alignment was measured on, as a key field.

Selecting an aux task by its test-fold alignment and then scoring TTT on that same fold uses the
fold twice. Measuring on `val` makes the selection blind to the fold the outcome is scored on, which
is what lets the deployable claim be "the aux task is pickable without test labels".

That only works if a val row and a test row are different *records*. If `probe_which` were a
measurement rather than part of the dedup key, the val arm would resume as already-done against the
test rows and silently write nothing — the failure mode this file exists to prevent.

The second half pins `cos_batch`, which Phase 2 did not record at all: without it the batch-TTT arm
of any selection is ranked by a per-sample statistic.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.harness import Checkpoint
from auxalign.measure.alignment import batch_alignment
from auxalign.measure.grads import eval_mode, flat_grad, temporarily_require_grad
from auxalign.models.model import build_model
from auxalign.phase2 import PHASE2_KEY_FIELDS, PHASE2_MEASURE_FIELDS, phase2_record
from auxalign.train import TrainConfig, train_model

pytestmark = pytest.mark.unit


def _dims(probe_which: str) -> dict:
    return {
        "endpoint": "synthetic",
        "curation": "raw",
        "split": "mw",
        "encoder": "mlp",
        "hidden": 64,
        "featurizer": "morgan",
        "aux": "clogp",
        "regime": "probe",
        "head_alpha_mode": "val",
        "probe_which": probe_which,
        "seed": 0,
        "tier": "A_computable",
        "target_kind": "computable",
        "scalar_mse": True,
        "test_time_available": True,
    }


def test_probe_which_is_in_the_dedup_key():
    assert "probe_which" in PHASE2_KEY_FIELDS


def test_val_and_test_rows_do_not_collide(tmp_path):
    """The property the key field buys: both arms of one trunk persist."""
    path = str(tmp_path / "p2.jsonl")
    ck = Checkpoint(path, PHASE2_KEY_FIELDS)
    ck.append(phase2_record(_dims("test"), {"mean_cosine": 0.5}))
    ck.append(phase2_record(_dims("val"), {"mean_cosine": 0.2}))

    reopened = Checkpoint(path, PHASE2_KEY_FIELDS)
    assert len(reopened.records) == 2
    # Built from the field list rather than typed out: a hand-written 11-tuple silently tests the
    # wrong thing the moment a field moves, which is exactly what this file is guarding.
    for which in ("val", "test"):
        key = tuple(_dims(which)[f] for f in PHASE2_KEY_FIELDS)
        assert reopened.has(*key), f"{which} arm did not persist"


def test_a_legacy_row_without_probe_which_raises_rather_than_keying_on_none(tmp_path):
    """`Checkpoint._key` must indict an unmigrated file instead of keying it `(..., None, ...)`.

    Softening this to `.get()` would key a legacy row and a new one differently and duplicate the
    entire file on the next resume. The fix is `auxalign backfill`, not a defaulted lookup.
    """
    import json

    path = tmp_path / "legacy.jsonl"
    legacy = phase2_record(_dims("test"), {"mean_cosine": 0.5})
    legacy.pop("probe_which")
    path.write_text(json.dumps(legacy) + "\n")

    with pytest.raises(KeyError):
        Checkpoint(str(path), PHASE2_KEY_FIELDS)


def test_cos_batch_is_a_recorded_measurement():
    for k in ("cos_batch", "norm_main_batch", "norm_aux_batch"):
        assert k in PHASE2_MEASURE_FIELDS


def test_batch_alignment_equals_the_cosine_of_summed_gradients():
    """Level (b) is `cos(Σ∇L_main, Σ∇L_aux)`, and the chunk-sum shortcut must be exact, not close.

    `batch_alignment` never forms per-sample gradients — it backwards a *summed* loss per chunk,
    which already is `Σ_i ∇L_i`. This recomputes the same quantity the slow way, one molecule at a
    time, so the shortcut is pinned against its definition rather than against itself.
    """
    ep = synthetic(n=64, seed=0, split="mw")
    task = registry.get("clogp").fit(ep, "mlp")
    model = build_model("mlp", [task], in_dim=ep.n_features, hidden=32, seed=0)
    train_model(
        ep, model, [task], encoder="mlp", cfg=TrainConfig(epochs=4, device="cpu", patience=4)
    )

    rows = np.asarray(ep.test, dtype=int)
    fast = batch_alignment(model, task, ep, rows, "mlp", "cpu")

    from auxalign.batching import make_batch
    from auxalign.measure.alignment import _main_terms

    params = [p for _, p in model.named_trunk_params]
    acc_main = acc_aux = None
    with eval_mode(model), temporarily_require_grad(params):
        for i in rows:
            b = make_batch(ep, [int(i)], "mlp", "cpu", dtype=torch.float32)
            _, r_main = _main_terms(model, b)
            gm = flat_grad((r_main**2).sum(), params, retain_graph=True)
            ga = flat_grad(task.loss(model, b).loss, params)
            acc_main = gm if acc_main is None else acc_main + gm
            acc_aux = ga if acc_aux is None else acc_aux + ga

    slow = float(
        torch.dot(acc_main, acc_aux)
        / (torch.linalg.vector_norm(acc_main) * torch.linalg.vector_norm(acc_aux))
    )
    assert fast["cos_batch"] == pytest.approx(slow, abs=1e-5)


def test_batch_cosine_is_not_the_mean_of_per_sample_cosines():
    """Pitfall 2, pinned. Summing first lets coherent directions reinforce; averaging cosines washes
    that out. A run that conflated them would read as a measurement, not as an error."""
    from auxalign.measure.alignment import probe_samples, summarize

    ep = synthetic(n=64, seed=0, split="mw")
    task = registry.get("clogp").fit(ep, "mlp")
    model = build_model("mlp", [task], in_dim=ep.n_features, hidden=32, seed=0)
    train_model(
        ep, model, [task], encoder="mlp", cfg=TrainConfig(epochs=4, device="cpu", patience=4)
    )

    per_sample = summarize(probe_samples(model, task, ep, "mlp", "cpu", cap=64))["mean_cosine"]
    batch = batch_alignment(model, task, ep, ep.test, "mlp", "cpu")["cos_batch"]
    assert per_sample != pytest.approx(batch, abs=1e-6)
