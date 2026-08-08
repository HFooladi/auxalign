"""Test 2 — a measurement must never perturb the run it observes.

The whole design rests on being able to probe inside a training loop. If a probe writes into
``.grad`` or advances the optimizer state, then adding a diagnostic silently changes the experiment,
and every trajectory in the repo is measuring the instrument as much as the model.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from conftest import build_fitted

from auxalign.batching import make_batch
from auxalign.measure.alignment import batch_alignment, probe_samples, sample_alignment
from auxalign.measure.grads import grads_unchanged, snapshot_grads

pytestmark = pytest.mark.unit


def _seed_grads(model, endpoint, task):
    """Leave a recognizable sentinel in every ``.grad`` buffer."""
    batch = make_batch(endpoint, endpoint.train[:8], "mlp", "cpu", dtype=torch.float64)
    loss = ((model.forward_main(batch.inp) - batch.y) ** 2).mean() + task.loss(model, batch).loss
    model.zero_grad(set_to_none=True)
    loss.backward()
    for p in model.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        p.grad.add_(1.2345)


def test_sample_alignment_leaves_grad_buffers_bitwise_identical(endpoint):
    task, model = build_fitted("clogp", endpoint)
    _seed_grads(model, endpoint, task)
    before = snapshot_grads(model)

    for i in endpoint.test[:6]:
        sample_alignment(
            model, task, endpoint, int(i), "mlp", "cpu", dtype=torch.float64, with_layers=True
        )

    assert grads_unchanged(model, before), "sample_alignment wrote into a .grad buffer"


def test_batch_alignment_leaves_grad_buffers_bitwise_identical(endpoint):
    task, model = build_fitted("ecfp1024", endpoint)
    _seed_grads(model, endpoint, task)
    before = snapshot_grads(model)

    batch_alignment(
        model, task, endpoint, endpoint.test, "mlp", "cpu", chunk=8, dtype=torch.float64
    )

    assert grads_unchanged(model, before), "batch_alignment wrote into a .grad buffer"


def test_probe_does_not_perturb_a_live_training_run(endpoint):
    """Interleaving a probe into a live Adam loop must not change the trajectory at all.

    The strongest form of the claim: two runs from the same seed, one probed every step and one not,
    must end at bitwise-identical parameters. That catches optimizer-state mutation and RNG-stream
    advancement, neither of which a `.grad` comparison alone would see.
    """

    def run(with_probe: bool):
        task, model = build_fitted("clogp", endpoint, seed=3)
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        for step in range(6):
            batch = make_batch(endpoint, endpoint.train[:16], "mlp", "cpu", dtype=torch.float64)
            opt.zero_grad(set_to_none=True)
            (((model.forward_main(batch.inp) - batch.y) ** 2).mean()).backward()
            opt.step()
            if with_probe:
                sample_alignment(
                    model,
                    task,
                    endpoint,
                    int(endpoint.test[step % len(endpoint.test)]),
                    "mlp",
                    "cpu",
                    dtype=torch.float64,
                )
        return [p.detach().clone() for p in model.parameters()], opt.state_dict()

    clean_params, clean_state = run(False)
    probed_params, probed_state = run(True)

    for a, b in zip(clean_params, probed_params, strict=True):
        assert torch.equal(a, b), "probing changed the training trajectory"
    assert clean_state["state"].keys() == probed_state["state"].keys()
    for k in clean_state["state"]:
        for field in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(clean_state["state"][k][field], probed_state["state"][k][field]), (
                f"probing perturbed the optimizer's {field}"
            )


def test_probe_preserves_train_eval_mode(endpoint):
    """A probe must restore whatever mode it found the model in."""
    task, model = build_fitted("clogp", endpoint)
    model.train()
    probe_samples(model, task, endpoint, "mlp", "cpu", cap=4, dtype=torch.float64)
    assert model.training, "probe_samples left the model in eval mode"

    model.eval()
    probe_samples(model, task, endpoint, "mlp", "cpu", cap=4, dtype=torch.float64)
    assert not model.training, "probe_samples left the model in train mode"


def test_probe_restores_requires_grad_flags(endpoint):
    """Alignment stays measurable on a FROZEN trunk — the probing/TTT setting — without unfreezing it.

    MolTTT and BindTTT both measure alignment on a frozen encoder. If the probe left
    ``requires_grad=True`` behind, the next optimizer step would silently start updating the trunk.
    """
    task, model = build_fitted("clogp", endpoint)
    for p in model.trunk_params:
        p.requires_grad_(False)

    rec = sample_alignment(
        model, task, endpoint, int(endpoint.test[0]), "mlp", "cpu", dtype=torch.float64
    )

    assert np.isfinite(rec["cos_full"]), "alignment must be measurable on a frozen trunk"
    assert rec["norm_yhat"] > 0, "a frozen trunk still has a well-defined gradient"
    assert all(not p.requires_grad for p in model.trunk_params), "probe left the trunk unfrozen"
