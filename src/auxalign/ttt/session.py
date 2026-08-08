# Ported from ../BindTTT/bindttt/adaptation/_session.py @ 2026-08-02 (snapshot/restore context
# manager, restore-in-finally). Divergence: no Hydra cfg — the optimizer is passed in as a builder,
# matching MolTTT's injectable-builder pattern so the inner loop can rebuild fresh state per sample.
"""Test-time adaptation sessions: adapt, predict, restore — always.

The restore is in a ``finally``. A TTT run that leaves the model mutated turns every subsequent
measurement into a measurement of the previous one, and the failure is invisible: results simply
drift. BindTTT and MolTTT both structure it this way for the same reason.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch


def snapshot(model) -> dict:
    """Detached clone of every parameter and buffer."""
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


@contextmanager
def ttt_session(
    model,
    *,
    adapt_trunk: bool = True,
    adapt_aux_head: str | None = None,
    adapt_main_head: bool = False,
):
    """Snapshot the model, expose the parameters to adapt, and restore on exit.

    Defaults mirror the canonical TTT recipe (Sun et al., and both sibling repos): the **trunk**
    adapts, the **main head is frozen**. Adapting the main head would let the model fit the aux
    objective by moving its own output directly, which is not test-time training — it is fitting
    noise with extra steps.

    Yields the list of parameters an optimizer should be built over. Restoration runs even if the
    body raises, so a crashed adaptation cannot poison the next sample.
    """
    original = snapshot(model)
    saved_flags = [p.requires_grad for p in model.parameters()]

    params = []
    if adapt_trunk:
        params += model.trunk_params
    if adapt_aux_head:
        params += model.head_params(adapt_aux_head)
    if adapt_main_head:
        params += model.head_params(None)

    # Freeze everything, then unfreeze exactly what adapts — so a parameter left trainable by an
    # earlier stage cannot silently join the update.
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)

    try:
        yield params
    finally:
        model.load_state_dict(original)
        for p, flag in zip(model.parameters(), saved_flags, strict=True):
            p.requires_grad_(flag)


def make_optimizer(
    kind: str = "sgd", lr: float = 1e-3, momentum: float = 0.9, weight_decay: float = 0.0
):
    """Return a builder ``params -> Optimizer``.

    A *builder*, not an optimizer: the inner loop rebuilds it per sample so no adaptation inherits
    momentum from the previous molecule. MolTTT made the same choice for the same reason.
    """

    def build(params):
        if kind == "sgd":
            return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
        if kind == "adam":
            return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
        if kind == "adamw":
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        raise ValueError(f"unknown optimizer {kind!r}")

    return build


@contextmanager
def dropout_disabled(model):
    """Zero every dropout probability for the block, restoring after.

    The model still runs in ``train()`` mode during adaptation, but dropout noise would make the
    aux gradient stochastic in a way unrelated to the objective — the update direction would differ
    run to run for reasons that have nothing to do with the molecule.
    """
    saved = []
    for m in model.modules():
        if isinstance(m, torch.nn.modules.dropout._DropoutNd):
            saved.append((m, m.p))
            m.p = 0.0
    try:
        yield model
    finally:
        for m, p in saved:
            m.p = p
