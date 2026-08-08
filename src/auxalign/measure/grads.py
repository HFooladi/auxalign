# Ported from ../focalign/focalign/train.py (_layer_key, _trunk_grad_on, _flat_grad, _cos) and
# ../BindTTT/bindttt/diagnostics/grad_alignment.py (temporarily_require_grad, eval_mode) @ 2026-08-02.
"""Gradient plumbing for the probes. Measurement-only, by construction.

Two disciplines are enforced here and nowhere else, so every probe inherits them:

**Isolation.** Gradients are read with :func:`torch.autograd.grad`, which returns them *without*
writing into any parameter's ``.grad``. A live optimizer is therefore physically unaffected by a
measurement — the property that makes it safe to probe inside a training loop. Test 2 pins it.

**Determinism.** :func:`eval_mode` disables dropout for the duration of a measurement. Without it a
single-molecule gradient depends on which units happened to be dropped, and the resulting cosine is
dominated by that noise rather than by the quantity of interest.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import torch
import torch.nn as nn

EPS = 1e-12


@contextmanager
def eval_mode(model: nn.Module):
    """Put `model` in eval mode for the block, restoring the previous mode afterwards."""
    was_training = model.training
    model.eval()
    try:
        yield model
    finally:
        if was_training:
            model.train()


@contextmanager
def temporarily_require_grad(params):
    """Turn on ``requires_grad`` for `params` for the block, restoring each flag afterwards.

    Needed because alignment stays well-defined on a **frozen** trunk — that is exactly the
    probing/TTT setting MolTTT and BindTTT run in — but autograd will not produce a gradient for a
    parameter whose flag is off.
    """
    params = list(params)
    saved = [p.requires_grad for p in params]
    for p in params:
        p.requires_grad_(True)
    try:
        yield params
    finally:
        for p, flag in zip(params, saved, strict=True):
            p.requires_grad_(flag)


def flat_grad(scalar: torch.Tensor, params, retain_graph: bool = False) -> torch.Tensor:
    """Flattened ``d(scalar)/d(params)``, read without touching any ``.grad`` buffer.

    ``allow_unused=True`` because a parameter a particular objective does not reach genuinely
    contributes zero — a headless Tier-D task that only reads the main head, for instance. Treating
    that as an error would make half the ladder unmeasurable; treating it as zero is correct.
    """
    grads = torch.autograd.grad(scalar, params, retain_graph=retain_graph, allow_unused=True)
    return torch.cat(
        [
            (g if g is not None else torch.zeros_like(p)).reshape(-1)
            for g, p in zip(grads, params, strict=True)
        ]
    ).detach()


def layer_key(name: str) -> str:
    """Bucket a parameter name into its layer (a layer's weight and bias share one key)."""
    head, _, tail = name.rpartition(".")
    return head if tail in ("weight", "bias") and head else name


def flat_grad_by_layer(scalar: torch.Tensor, named_params, retain_graph: bool = False):
    """``(flat_gradient, {layer_key: flat_gradient_slice})`` in one backward pass.

    The per-layer view is not cosmetic: BindTTT found alignment decays monotonically with encoder
    depth, so "which layers should TTT adapt" is answerable from this dict alone. The buckets are a
    strict partition of the flat vector — test 5 pins that.
    """
    params = [p for _, p in named_params]
    grads = torch.autograd.grad(scalar, params, retain_graph=retain_graph, allow_unused=True)
    filled = [
        (g if g is not None else torch.zeros_like(p)) for g, p in zip(grads, params, strict=True)
    ]
    flat = torch.cat([g.reshape(-1) for g in filled]).detach()
    buckets: dict[str, list[torch.Tensor]] = {}
    for (nm, _), g in zip(named_params, filled, strict=True):
        buckets.setdefault(layer_key(nm), []).append(g.reshape(-1))
    return flat, {k: torch.cat(v).detach() for k, v in buckets.items()}


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    """Cosine between two flat gradients, accumulated in float64.

    float64 matters: a trunk gradient can have millions of entries spanning many orders of
    magnitude, and in float32 the dot product's rounding error is comparable to the small cosines
    (|cos| ~ 0.01) this study is trying to resolve. Returns 0.0 when either vector is degenerate —
    a sentinel, not a measurement, so callers filter on the norms rather than on the cosine.
    """
    a64, b64 = a.double(), b.double()
    na, nb = float(a64.norm()), float(b64.norm())
    if na <= EPS or nb <= EPS:
        return 0.0
    return float(torch.dot(a64, b64) / (na * nb))


def norms(a: torch.Tensor) -> float:
    return float(a.double().norm())


def sign(x: float) -> float:
    """Sign with 0 mapped to +1.

    An exactly-zero residual has no meaningful sign, and mapping it to 0 would silently zero that
    molecule's whole contribution to the cosine. It is flagged as unstable upstream (see
    `RESID_UNSTABLE_ATOL` in decompose.py) rather than being made to disappear here.
    """
    return -1.0 if x < 0 else 1.0


class GradientAccumulator:
    """Running ``Σ_i ∇_θ L_i``, one buffer per parameter.

    Ported from ../MolTTT/molttt/core/gradient_alignment.py @ 2026-08-02.

    Exists because the per-sample cosine and the aggregate cosine answer different questions.
    Per-sample alignment governs instance-TTT; batch-TTT is governed by

        cos( Σ_i ∇L_main_i , Σ_i ∇L_aux_i )

    which is **not** the mean of per-sample cosines — summing first lets coherent directions
    reinforce and incoherent ones cancel, exactly the effect a mean-of-cosines averages away. Test
    10 constructs a case where they differ.

    Accumulates in place rather than retaining per-sample gradients, which would be O(n · |θ|).
    """

    def __init__(self, params):
        self.params = list(params)
        self.buffers = [torch.zeros_like(p, dtype=torch.float64) for p in self.params]
        self.n = 0

    def add_flat(self, flat: torch.Tensor) -> None:
        i = 0
        for buf in self.buffers:
            k = buf.numel()
            buf.add_(flat[i : i + k].view_as(buf).double())
            i += k
        self.n += 1

    def flat(self) -> torch.Tensor:
        return torch.cat([b.reshape(-1) for b in self.buffers])

    def reset(self) -> None:
        for b in self.buffers:
            b.zero_()
        self.n = 0


def snapshot_grads(model: nn.Module) -> dict[str, torch.Tensor | None]:
    """Deep copy of every parameter's ``.grad`` — the fixture test 2 compares against."""
    return {
        n: (None if p.grad is None else p.grad.detach().clone())
        for n, p in model.named_parameters()
    }


def grads_unchanged(model: nn.Module, before: dict) -> bool:
    """True iff every ``.grad`` is bitwise identical to `before`."""
    for n, p in model.named_parameters():
        was, now = before.get(n), p.grad
        if (was is None) != (now is None):
            return False
        if was is not None and not torch.equal(was, now):
            return False
    return True


def as_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().double().cpu().numpy()
