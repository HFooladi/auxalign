# Ported from ../MolTTT/molttt/core/meta_objective.py @ 2026-11-25 (MetaLearningObjective:
# functional_call inner loop, a plain dict of adapted tensors, `create_graph=not first_order` as the
# single order switch, and its (B,1)-vs-(B,) squeeze guard).
#
# Divergences, each one measured rather than preferred:
#
#  1. SECOND ORDER IS THE DEFAULT (MolTTT ships `first_order: true`). Under first order the aux
#     head receives NO gradient at all -- `p.grad is None`, not merely small -- in both the vmapped
#     and the reference path, verified before this file was written and pinned by
#     `test_first_order_starves_the_aux_head`. MolTTT patched around it with a pre-adaptation aux
#     term at lambda=0.1; here the aux head is the ONLY component the outer loop can shape, because
#     the auxiliary target is fixed by the paper's design (cLogP, not a learned task), so starving
#     it removes the whole point. First order stays available and `SunSpec` refuses it at lambda=0.
#
#  2. DROPOUT IS DISABLED IN THE INNER LOOP AND LEFT ALONE IN THE OUTER FORWARD. MolTTT pins only
#     its Performer omegas and leaves dropout live everywhere, while its own test-time loop
#     disables it. Anything redrawn per forward makes the K inner gradients mutually inconsistent
#     -- the lesson their omega fix records (-0.056 MAE -> 0.000 on ESOL once pinned) -- and the
#     test-time loop this one rehearses is dropout-free (`TTTConfig.disable_dropout`, and the
#     paper's "Dropout was disabled during adaptation"). So the inner loop runs dropout-free.
#
#     The OUTER forward keeps whatever dropout the model was built with, which is the less obvious
#     half and the one that matters for the comparison this regime exists to make. Disabling it
#     throughout would have left `meta` training without the mlp's 0.25 dropout while `joint`
#     trains with it, so every meta-vs-joint difference would carry a regularisation confound that
#     has nothing to do with meta-learning. It also makes `steps = 0` collapse to `joint` exactly,
#     which is the test that proves the wiring.
#
#  3. THE INNER OPTIMIZER IS PLAIN GRADIENT DESCENT, p <- p - eta * g, which is MTTT's choice
#     (Sun et al. 2023, eta = 1 fixed) and MolTTT's. It is a DECLARED MISMATCH with this repo's
#     test-time loop, which uses SGD momentum 0.9 and `clip_grad_norm_` at 1.0 (`ttt/adapt.py`):
#     momentum carries state and `clip_grad_norm_` is in-place, so neither is differentiable.
#     MolTTT's screen is the evidence that the mismatch matters -- the same checkpoints scored
#     -0.097 mean dMAE evaluated with the trained-for inner loop and +0.039 with a different one --
#     so `meta_steps` and `meta_lr` go on every row and the headline is read at the matched cell.
#
#  4. EARLY STOPPING IS NOT CHANGED. MolTTT monitors the un-adapted model while training the
#     adapted one; its meta runs stopped at epoch 4-20 of 500 and carried the worst baseline MAE of
#     all ten arms it screened. Here the stopping rule stays the paper's (main-task validation MAE),
#     so Table S2's criterion row holds for all three regimes, and the post-adaptation validation
#     MAE is recorded instead so the same failure would be visible rather than inherited.
"""The `meta` training regime: train the encoder to be *adaptable*, not merely accurate.

`probe` and `joint` both train a model that is then adapted at test time, but neither one ever
*rehearses* the adaptation. This objective does, following Sun et al. (2023), "Learning to (Learn
at Test Time)", whose formulation is exactly this: *"directly optimizing the final prediction loss
on the main task after T steps of TTT"*.

One molecule is one episode, which is `instance_ttt`'s unit and MTTT's (*"the outer loop calculates
L_T individually for each labeled training instance"*). For each training molecule:

    theta' <- theta_enc,   then K times:  theta' <- theta' - eta * grad L_aux(a(f(x; theta')), z(x))
    outer contribution:    L_main(h(f(x; theta')), y)

and the outer step updates the encoder, the main head **and** the aux head on the mean of those
contributions, plus `lambda * L_aux` at the *un-adapted* encoder when `aux_weight > 0`.

The inner stage is Algorithm 1's loop with the same K and eta and the same "only the encoder
moves", so the regime adds no new adaptation semantics -- only a new place the loop is run.

**WHY THE AUX LOSS IS COMPUTED FROM AN EMBEDDING RATHER THAN THROUGH `task.loss`.** The inner loop
needs the trunk called *functionally*, at adapted parameters that are not the module's own, and
`task.loss(model, batch)` goes through `model.forward_aux` and therefore through the module's real
parameters. So the inner loss is assembled here from `trunk -> aux head -> MSE`, which restricts
this regime to `scalar_mse` tasks -- `_check_task` enforces it. That is a real restriction and also
the correct one: the Tier-C/D tasks draw fresh noise inside `loss()` (`tier_c_ssl.py`), which is
divergence 2's hazard in its sharpest form -- K inner gradients against K different targets.

**TWO PATHS, AND THEY ARE CHECKED AGAINST EACH OTHER.** `_outer_reference` is a plain Python loop
over molecules and is the oracle. `_outer_vmapped` is the same computation under
`torch.func.vmap(torch.func.grad(...))` and is ~12x faster at the paper's trunk shape (measured:
K=4, 16 ms against 196 ms for a batch of 64 at 1,311,744 trunk parameters). They agree to float
tolerance, which `test_vmap_matches_the_reference_loop` pins. The vmap path pays a one-off
compile cost on its first call (~8 s) that amortizes away over an epoch.

Graph encoders are **not** supported yet: `vmap` over `index_add_` with a variable atom count per
molecule is a separate problem, and the reference loop is too slow for a sweep. `SunSpec` refuses
the combination rather than silently running the slow path.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.func import functional_call, grad, vmap

from .models.trunks import GRAPH_ENCODERS
from .ttt.session import dropout_disabled

#: Paths `meta_outer_loss` can take. "auto" picks `vmap` for the mlp and refuses otherwise.
META_PATHS = ("auto", "vmap", "reference")


@dataclass
class MetaConfig:
    """The inner loop, plus the outer loop's one free weight.

    `steps` and `lr` are deliberately named to mirror `TTTConfig.steps`/`.lr`: they are the same
    K and eta, run at training time. `steps = 0` makes the objective collapse to the existing
    regimes exactly (`joint` at `aux_weight > 0`, `probe` at `aux_weight == 0`), which is the
    cheapest available proof that the wiring is right and is what MTTT means by *"when the inner
    loop is trivial ... learning to learn collapses to regular (non-meta) learning"*.
    """

    steps: int = 4
    lr: float = 1e-3
    #: False = differentiate through the inner steps (MTTT). True starves the aux head; see
    #: divergence 1. `SunSpec` refuses `first_order=True` at `aux_weight == 0`.
    first_order: bool = False
    #: lambda on the aux loss at the UN-adapted encoder. 0.0 is pure MTTT and the default.
    #: NOTE (docs/22): 0.0 is the one setting no published meta-TTT work uses with a FIXED
    #: auxiliary target. MT3 carries gamma = 0.1 on exactly this term, for exactly the reason
    #: measured here; MTTT alone omits it, and MTTT *learns* its auxiliary task.
    aux_weight: float = 0.0
    #: Epochs of plain `joint` training before the meta objective takes over, i.e. the two-stage
    #: recipe of Point-TTA, Highlight-TTA and Drug-TTA, each of which initialises meta-training
    #: from a jointly-trained model rather than from scratch (docs/22 recipe item 2). 0 keeps the
    #: single-stage behaviour every row written before 2026-11-26 was measured with.
    warm_start_epochs: int = 0
    path: str = "auto"

    def __post_init__(self) -> None:
        if self.steps < 0:
            raise ValueError(f"meta steps must be >= 0, got {self.steps}")
        if self.warm_start_epochs < 0:
            raise ValueError(f"meta warm_start_epochs must be >= 0, got {self.warm_start_epochs}")
        if self.warm_start_epochs and self.aux_weight == 0.0:
            raise ValueError(
                "meta warm_start_epochs > 0 with aux_weight=0.0 is incoherent: the warm start IS "
                "joint training, and at lambda = 0 the 'joint' phase has no auxiliary term at all, "
                "so it would be plain main-task training that leaves the auxiliary head at its "
                "random init -- the opposite of the warm start's purpose, which is to hand the "
                "meta objective an auxiliary head that already predicts its target. Give "
                "aux_weight > 0, or set warm_start_epochs=0."
            )
        if self.path not in META_PATHS:
            raise ValueError(f"unknown meta path {self.path!r}; have {META_PATHS}")
        if self.first_order and self.aux_weight == 0.0:
            raise ValueError(
                "meta first_order=True with aux_weight=0.0 leaves the auxiliary head with NO "
                "gradient at all (verified: p.grad is None), so it never trains and the inner "
                "loop descends a randomly-initialised head. Either set first_order=False "
                "(the default, and what Sun et al. 2023 do) or give aux_weight > 0."
            )


def _check_task(task, encoder: str) -> None:
    if encoder in GRAPH_ENCODERS:
        raise NotImplementedError(
            f"the meta regime does not support the graph encoders yet (got {encoder!r}). The "
            "per-sample inner loop is vectorised with torch.func.vmap, and vmap over the "
            "message-passing index_add_ with a variable atom count per molecule is unsolved here; "
            "the reference loop is correct but too slow for a sweep. Use encoders: [mlp]."
        )
    if not getattr(task, "scalar_mse", False) or not getattr(task, "needs_head", False):
        raise ValueError(
            f"the meta regime needs a scalar-MSE aux task with a head, and {task.name!r} is not "
            "one (scalar_mse="
            f"{getattr(task, 'scalar_mse', None)}, needs_head={getattr(task, 'needs_head', None)}"
            "). The inner loop must compute the aux loss from a functionally-called trunk, which "
            "bypasses task.loss(); and a task that draws fresh noise per call would give the K "
            "inner steps K different targets."
        )


def _targets(task, batch) -> torch.Tensor:
    """The aux target as a flat (B,) tensor in the model's dtype.

    The squeeze is MolTTT's bug guard, worth keeping: a (B, 1) target against a (B,) prediction
    broadcasts to (B, B) inside the MSE and computes a silently wrong, much larger loss.
    """
    z = task.batch_targets(batch)
    return z.reshape(-1)


def meta_outer_loss(model, task, batch, cfg: MetaConfig, *, encoder: str = "mlp"):
    """The scalar the outer optimizer descends, plus per-batch diagnostics.

    Returns `(loss, diag)`. `diag` carries `inner_aux_first` / `inner_aux_last` (the inner loss
    before the first and after the last step, averaged over the batch) and `outer_main`, so the
    training curve can show whether the inner loop is doing anything at all.
    """
    _check_task(task, encoder)
    path = cfg.path
    if path == "auto":
        path = "reference" if cfg.steps == 0 else "vmap"

    if path == "vmap":
        return _outer_vmapped(model, task, batch, cfg)
    return _outer_reference(model, task, batch, cfg)


def _inner_loss_from_embed(model, name, emb, z) -> torch.Tensor:
    pred = model.forward_aux_from_embed(emb, name).reshape(-1)
    return ((pred - z) ** 2).mean()


def _outer_reference(model, task, batch, cfg: MetaConfig):
    """One Python iteration per molecule. The oracle `_outer_vmapped` is checked against."""
    x, y = batch.inp, batch.y
    z = _targets(task, batch)
    p0 = {k: v for k, v in model.trunk.named_parameters()}
    n = x.shape[0]

    # Predictions are COLLECTED and reduced once at the end, rather than accumulating a running
    # sum of per-molecule losses. The two are the same number in exact arithmetic and not in
    # float: a sequential sum of n terms differs from one vectorised `.mean()` in the last few
    # digits, which was enough to break the `steps = 0` collapse against `joint` at the sixth
    # significant figure. Reducing the same way `joint` does makes that invariant exact.
    preds: list[torch.Tensor] = []
    first_sum, last_sum = x.new_zeros(()), x.new_zeros(())
    for i in range(n):
        xi, zi = x[i : i + 1], z[i : i + 1]
        p = dict(p0)
        # Inner loop only: dropout off, so the K gradients are mutually consistent and match the
        # test-time loop. The outer forward below is deliberately outside this block.
        with dropout_disabled(model):
            for k in range(cfg.steps):
                emb = functional_call(model.trunk, p, (xi,))
                li = _inner_loss_from_embed(model, task.name, emb, zi)
                if k == 0:
                    first_sum = first_sum + li.detach()
                g = torch.autograd.grad(li, list(p.values()), create_graph=not cfg.first_order)
                p = {
                    key: v - cfg.lr * (gi.detach() if cfg.first_order else gi)
                    for (key, v), gi in zip(p.items(), g, strict=True)
                }
            if cfg.steps:
                last_sum = (
                    last_sum
                    + _inner_loss_from_embed(
                        model, task.name, functional_call(model.trunk, p, (xi,)), zi
                    ).detach()
                )
        emb = functional_call(model.trunk, p, (xi,))
        preds.append(model.forward_main_from_embed(emb).reshape(-1))

    main = ((torch.cat(preds) - y) ** 2).mean()
    return _finish(model, task, batch, cfg, main, first_sum / n, last_sum / n)


def _outer_vmapped(model, task, batch, cfg: MetaConfig):
    """The same computation, vectorised over the batch with `vmap(grad(...))`.

    `torch.func.grad` builds a differentiable graph by default, so the composition is second-order
    without `create_graph`; `first_order` is expressed by detaching the inner gradient, which is
    what makes the aux head's gradient vanish entirely (divergence 1).
    """
    x, y = batch.inp, batch.y
    z = _targets(task, batch)
    trunk, name = model.trunk, task.name
    p0 = {k: v for k, v in trunk.named_parameters()}
    aux_p = {k: v for k, v in model.aux_heads[name].named_parameters()}
    main_p = {k: v for k, v in model.main_head.named_parameters()}
    aux_head, main_head = model.aux_heads[name], model.main_head

    def inner(p, ap, xi, zi):
        emb = functional_call(trunk, p, (xi.unsqueeze(0),))
        pred = functional_call(aux_head, ap, (emb,)).reshape(-1)
        return ((pred - zi.reshape(-1)) ** 2).mean()

    grad_inner = grad(inner, argnums=0)

    def adapt(xi, zi):
        """Stage 1: the inner loop alone, returning the adapted parameters."""
        p = dict(p0)
        first = inner(p, aux_p, xi, zi).detach() if cfg.steps else xi.new_zeros(())
        for _ in range(cfg.steps):
            g = grad_inner(p, aux_p, xi, zi)
            if cfg.first_order:
                g = {k: v.detach() for k, v in g.items()}
            p = {k: v - cfg.lr * g[k] for k, v in p.items()}
        last = inner(p, aux_p, xi, zi).detach() if cfg.steps else xi.new_zeros(())
        return p, first, last

    def outer(p, xi):
        """Stage 2: the PREDICTION at the adapted parameters, not the loss.

        Returning the prediction rather than the per-molecule loss lets the reduction happen once,
        outside vmap, exactly as `joint` reduces -- see `_outer_reference`'s note on why the
        accumulation order is not a detail.
        """
        emb = functional_call(trunk, p, (xi.unsqueeze(0),))
        return functional_call(main_head, main_p, (emb,)).reshape(())

    # TWO vmapped stages rather than one, so dropout can differ between them (divergence 2):
    # stage 1 is wrapped dropout-free, stage 2 is not and so draws a mask per molecule, exactly as
    # a normal training batch does. `randomness="different"` is what permits that under vmap; it
    # is a no-op when the model has no dropout.
    with dropout_disabled(model):
        adapted, first, last = vmap(adapt)(x, z)
    pred = vmap(outer, randomness="different")(adapted, x)
    main = ((pred.reshape(-1) - y) ** 2).mean()
    return _finish(model, task, batch, cfg, main, first.mean(), last.mean())


def _finish(model, task, batch, cfg: MetaConfig, main, inner_first, inner_last):
    """Add the lambda term at the un-adapted encoder and assemble the diagnostics.

    This term alone goes through `task.loss`, because it is evaluated at the module's own
    parameters -- so the task keeps ownership of its loss everywhere it can.
    """
    loss = main
    aux_raw = 0.0
    if cfg.aux_weight:
        l_aux = task.loss(model, batch).loss
        loss = loss + cfg.aux_weight * l_aux
        aux_raw = float(l_aux.detach())
    return loss, {
        "outer_main": float(main.detach()),
        "inner_aux_first": float(inner_first),
        "inner_aux_last": float(inner_last),
        "aux_raw": aux_raw,
    }
