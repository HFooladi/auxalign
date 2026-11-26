# Loop structure ported from ../focalign/focalign/train.py @ 2026-08-02 (samplers, eval, the
# epoch-tag convention -1 = init / -2 = final-restored). Divergence: no gradient-combination
# dispatch — there is one main task here — and a separate `fit_aux_heads` stage, which focalign has
# no analogue of and which turns out to be load-bearing (see AUX_HEAD_REGIMES below).
"""Training, and the three aux-head regimes.

**Why `fit_aux_heads` exists.** The alignment turns on ``h = cos(∇_θ ŷ, ∇_θ ẑ)``, and for linear
heads over a shared trunk ``∇_θ ŷ = w_main·J`` and ``∇_θ ẑ = w_aux·J``. With a *randomly
initialized* aux head, ``w_aux`` is independent of ``w_main``, so the two trunk gradients are
near-orthogonal **no matter how related the two targets are** — measured at 0.12 for `oracle_label`,
whose target is literally the main label. An uncalibrated aux head therefore reports ≈0 alignment
for every task, informative or not.

That is not a nuisance, it is a candidate explanation for the prior nulls: MolTTT's `recipe=probing`
froze the SSL head as well as the encoder, so its 422-fold null was measured in exactly this regime
(its own results doc names `recipe=joint` as "the single highest-value follow-up"). So the regime is
an explicit, recorded axis with three values:

``random``
    Aux head left at initialization. The MolTTT-probing replication arm. Expected ≈0 everywhere.
``probe`` (default)
    Aux head fit by least squares on the **frozen** trunk, train fold only. The trunk is shaped by
    the main task alone — the transplant-relevant condition, since MolTTT/BindTTT adapt an
    already-trained property model — but the aux head can actually predict its target.
``joint``
    Trunk trained on ``L_main + λ·L_aux``. The aux objective shapes the representation. Reported
    separately because a jointly-trained model's alignment is partly an artifact of having optimized
    both objectives (focalign §5c), so it cannot carry the headline claim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn

from .batching import make_batch, model_dtype
from .evaluate import regression_metrics
from .harness.records import AUX_HEAD_REGIMES
from .meta import MetaConfig, meta_outer_loss


@dataclass
class TrainConfig:
    epochs: int = 60
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 0.0
    patience: int = 15
    aux_head_regime: str = "probe"
    aux_weight: float = 1.0  # only used when regime == "joint"
    # The inner loop, used only when regime == "meta". None there is a programming error rather
    # than a default, so `train_model` raises instead of silently training something else.
    meta: MetaConfig | None = None
    device: str = "cpu"
    seed: int = 0
    probe_epochs: int = 0  # >0 fits aux heads by SGD instead of least squares (nonlinear heads)
    # Put the main head at its exact least-squares optimum after trunk training. See fit_main_head:
    # an unconverged main head depresses every `h` for reasons unrelated to the aux task.
    refit_main_head: bool = True
    # Refit the AUX head by ridge on the frozen trunk after training, the way `probe` always does.
    # The ablation `docs/21` §7 asks for: under `meta` at lambda = 0 the auxiliary head is shaped
    # only by the second-order path and ends up the worst cLogP predictor of any arm (0.63-0.67 of
    # its floor). Both the head and the trunk moved, and the records cannot separate them. Refitting
    # the head on the FROZEN meta trunk does: if the gain returns, the drift was in the head.
    # Default False -- this is not part of the published recipe, and `probe` reaches
    # `fit_aux_heads` by its own branch regardless.
    refit_aux_head: bool = False


@dataclass
class TrainResult:
    model: nn.Module
    history: list[dict] = field(default_factory=list)
    best_epoch: int = -1
    val: dict = field(default_factory=dict)
    test: dict = field(default_factory=dict)
    aux_fit: dict = field(default_factory=dict)
    # The main head's selected ridge. Recorded because alignment is monotone in BOTH heads' ridge
    # (Phase 0 §5 and notebook 03 §4a: with lambda_main = 1e-4 twelve orders of lambda_aux only
    # reach |h| ~ 0.22, with lambda_main >= 1 it reaches 0.98-1.00), so a cell is only interpretable
    # against its own (lambda_main, lambda_aux). `fit_main_head` always computed this; nothing ever
    # kept it.
    main_fit: dict = field(default_factory=dict)


def _iter_batches(endpoint, rows, encoder, device, batch_size, rng, dtype, shuffle=True):
    rows = np.asarray(rows)
    order = rng.permutation(len(rows)) if shuffle else np.arange(len(rows))
    for start in range(0, len(rows), batch_size):
        yield make_batch(
            endpoint, rows[order[start : start + batch_size]], encoder, device, dtype=dtype
        )


@torch.no_grad()
def predict(model, endpoint, which: str, encoder: str, device: str, batch_size: int = 512):
    """Main-head predictions for a split, in **standardized** units."""
    was_training = model.training
    model.eval()
    rows = endpoint.idx(which)
    out = []
    for start in range(0, len(rows), batch_size):
        batch = make_batch(
            endpoint, rows[start : start + batch_size], encoder, device, dtype=model_dtype(model)
        )
        out.append(model.forward_main(batch.inp).cpu().numpy())
    if was_training:
        model.train()
    return np.concatenate(out) if out else np.zeros(0)


def evaluate_split(model, endpoint, which: str, encoder: str, device: str) -> dict:
    """Regression metrics in the endpoint's **raw** units.

    Raw units, not standardized: each split has its own train-fold variance, so a z-scored MAE is
    not comparable across splits — and cross-split comparison is the entire point of the design.
    """
    pred = endpoint.inverse_y(predict(model, endpoint, which, encoder, device))
    true = endpoint.inverse_y(endpoint.y[endpoint.idx(which)])
    return regression_metrics(true, pred)


@torch.no_grad()
def _trunk_embeddings(model, endpoint, rows, encoder, device, batch_size: int = 512):
    was_training = model.training
    model.eval()
    chunks = []
    for start in range(0, len(rows), batch_size):
        batch = make_batch(
            endpoint, rows[start : start + batch_size], encoder, device, dtype=model_dtype(model)
        )
        chunks.append(model.embed(batch.inp))
    if was_training:
        model.train()
    return torch.cat(chunks)


# Log grid for the head ridge, selected on validation. Spans "numerical epsilon" to "shrink almost
# to the mean" because which end is right depends entirely on n_train vs trunk width. The top end
# reaches 1e5 so the selection is not clipped on small folds with a wide trunk — at 1e2 it was, and
# a boundary-hit selection is not a selection.
RIDGE_GRID = (1e-8, 1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5)


def _with_intercept(Z: torch.Tensor) -> torch.Tensor:
    return torch.cat([Z, torch.ones(Z.shape[0], 1, dtype=Z.dtype, device=Z.device)], dim=1)


def _ridge_solve(Z: torch.Tensor, t: torch.Tensor, alpha_rel: float) -> torch.Tensor:
    """Ridge least squares with an intercept. Returns stacked ``[W; b]``.

    ``alpha_rel`` is **relative to the feature scale** (multiplied by ``trace(ZᵀZ)/d``), so the same
    value means the same amount of shrinkage whether the trunk emits embeddings of magnitude 0.01 or
    100 — which they do, across encoders and widths.
    """
    Zb = _with_intercept(Z)
    d = Zb.shape[1]
    scale = float(torch.diagonal(Zb.T @ Zb).mean())
    reg = alpha_rel * max(scale, 1e-12) * torch.eye(d, dtype=Zb.dtype, device=Zb.device)
    return torch.linalg.solve(Zb.T @ Zb + reg, Zb.T @ t)


def ridge_fit_selected(Z_tr, t_tr, Z_val, t_val, grid=RIDGE_GRID) -> tuple[torch.Tensor, dict]:
    """Ridge fit whose strength is **chosen on validation**, not hardcoded.

    A fixed tiny ridge is a numerical epsilon, not a regularizer, and it fails exactly when the head
    fit matters most: with ``n_train < trunk_width`` the normal equations are rank-deficient and the
    solution explodes along the null space. Measured on a 128-molecule fold with a 512-wide trunk,
    a 1e-6 ridge turned a test MAE of 0.51 into 2.49 — and, worse for this repo, it made the
    `null_random` **floor** control report a cosine of +0.90, because the main and aux heads were
    both dominated by the same blown-up null-space directions rather than by their targets.

    Selecting on validation removes the constant entirely. The solve is closed-form, so trying nine
    values costs nine small linear systems.

    Returns ``(weights, info)`` where `info` records the chosen alpha and the
    ``n_train / n_features`` ratio, so an underdetermined cell stays visible in the records.
    """
    best_w, best_alpha, best_mse = None, None, float("inf")
    for alpha in grid:
        w = _ridge_solve(Z_tr, t_tr, alpha)
        mse = float(((_with_intercept(Z_val) @ w - t_val) ** 2).mean())
        if mse < best_mse:
            best_w, best_alpha, best_mse = w, alpha, mse
    n_feat = Z_tr.shape[1] + 1
    return best_w, {
        "head_alpha": best_alpha,
        "head_val_mse": best_mse,
        "n_train_per_feature": float(Z_tr.shape[0]) / n_feat,
        "underdetermined": bool(Z_tr.shape[0] < n_feat),
    }


def _branch_depth_of(head: nn.Module) -> int | None:
    """How many task-private blocks sit in front of this head's readout, or None.

    ``None`` means "not a branch this repo built" — a task that supplied its own multi-layer head
    (ecfp, autoencode, bit_mlm, contrastive, rdkit2d_pca8). Those keep the fitting path they always
    had; dispatching the two-stage fit on "is a Sequential" instead would have silently switched
    them from SGD to ridge, which is precisely the kind of change that gets reported as a task
    difference later (Phase 0 §4).
    """
    if isinstance(head, nn.Linear):
        return 0
    return getattr(head, "_auxalign_branch_depth", None)


def _final_linear(head: nn.Module) -> nn.Linear:
    """The readout — the head itself when it is a bare ``nn.Linear``, else the branch's last one."""
    if isinstance(head, nn.Linear):
        return head
    for m in reversed(list(head.children())):
        if isinstance(m, nn.Linear):
            return m
    raise TypeError(f"no linear readout in head of type {type(head).__name__}")


@torch.no_grad()
def _branch_features(model, head: nn.Module, Z: torch.Tensor) -> torch.Tensor:
    """``Z`` pushed through the branch's hidden blocks, stopping before the readout.

    The identity for a bare ``nn.Linear``, so at ``branch_depth = 0`` the ridge is still fit on the
    trunk embedding exactly as before. Forces eval mode for the same reason `_trunk_embeddings`
    does: the branch carries Dropout, and a ridge fit on stochastic features is not a fit.
    """
    if isinstance(head, nn.Linear):
        return Z
    layers = list(head.children())
    cut = max(i for i, m in enumerate(layers) if isinstance(m, nn.Linear))
    was_training = model.training
    model.eval()
    try:
        for m in layers[:cut]:
            Z = m(Z)
    finally:
        if was_training:
            model.train()
    return Z


def fit_main_head(model, endpoint, cfg: TrainConfig, encoder: str) -> dict:
    """Put the main head at its exact least-squares optimum on the frozen trunk.

    Called after trunk training. It matters for the measurement, not for accuracy: ``h`` is the
    cosine between ``w_main·J`` and ``w_aux·J``, so a main head left short of its optimum drags
    every ``h`` down by an amount that has nothing to do with the aux task. With `oracle_label` —
    whose target *is* the main label — a random main head gives h ≈ 0.12 and an LS-fit aux head
    against a random main head still only gives 0.15, while both at their optimum give ≈ 1.0.

    So the rig's ceiling control only reads as a ceiling when both heads are converged. Refitting
    removes optimizer noise from every alignment number rather than leaving it as a per-run
    confound.
    """
    Z = _trunk_embeddings(model, endpoint, endpoint.train, encoder, cfg.device)
    Zv = _trunk_embeddings(model, endpoint, endpoint.val, encoder, cfg.device)

    def _t(rows):
        return torch.from_numpy(endpoint.y[rows].astype(np.float32)).to(Z.device, Z.dtype)[:, None]

    head = model.main_head
    Zb = _branch_features(model, head, Z)
    Zvb = _branch_features(model, head, Zv)
    w, info = ridge_fit_selected(Zb, _t(endpoint.train), Zvb, _t(endpoint.val))
    readout = _final_linear(head)
    with torch.no_grad():
        readout.weight.copy_(w[:-1].T)
        readout.bias.copy_(w[-1])
    return info


def fit_aux_heads(
    model, tasks, endpoint, cfg: TrainConfig, encoder: str, alpha_grid=RIDGE_GRID
) -> dict:
    """Fit each aux head on the **frozen** trunk, train fold only.

    `alpha_grid` defaults to the full validation-selected grid. Passing a single value pins every
    head to the same ridge, which is the α-matched control Phase 2 runs: alignment is strongly
    monotone in α (Phase 0 §5), α is selected per cell, so a cross-task spread in `h` is otherwise
    confounded with a cross-task spread in the selected ridge.

    A single linear head with an MSE target has a closed-form least-squares solution, so it is
    solved directly rather than by SGD — exact, deterministic, and free of a learning rate that
    would become another confound in a study about gradients. Heads that are nonlinear (an MLP) or
    non-MSE (BCE, cross-entropy) fall back to a short SGD fit; headless Tier-D tasks are skipped.

    Returns per-task fit diagnostics, including train/test aux loss against the trivial floor, so a
    task that could not be fit at all is visible in the record rather than silently reporting ≈0
    alignment for the wrong reason.
    """
    info: dict[str, dict] = {}
    Z = _trunk_embeddings(model, endpoint, endpoint.train, encoder, cfg.device)
    Zv = _trunk_embeddings(model, endpoint, endpoint.val, encoder, cfg.device)

    for task in tasks:
        # nn.ModuleDict has no .get(); a headless Tier-D task simply has no entry.
        head = model.aux_heads[task.name] if task.name in model.aux_heads else None
        if head is None:
            info[task.name] = {"fit": "skipped", "reason": "headless (Tier D)"}
            continue

        # A linear head with an MSE target has a closed-form ridge optimum, so it is solved directly
        # with the ridge chosen on validation: exact, deterministic, and free of a learning rate
        # that would be another confound in a study about gradients.
        fit_info: dict = {}
        sgd_info: dict = {}
        bd = _branch_depth_of(head)
        if bd is not None and task.mse_head:
            # One protocol at every split point: shape the branch's hidden blocks by SGD on the
            # frozen trunk, then put the readout at its exact ridge optimum on the branch's
            # penultimate features. At bd == 0 the first stage is empty and this is bitwise the
            # closed-form fit that ran before branches existed. Letting a branched head fall
            # through to plain SGD instead would make "deeper branch" and "different fitting
            # method" the same knob — the `delaney4` retraction in Phase 0 §4.
            method = "least-squares"
            if bd > 0:
                sgd_info = _sgd_fit_head(model, task, endpoint, cfg, encoder)
                method = "sgd+least-squares"
            t = torch.from_numpy(task.targets[endpoint.train]).to(Z.device, Z.dtype)
            tv = torch.from_numpy(task.targets[endpoint.val]).to(Z.device, Z.dtype)
            Zb = _branch_features(model, head, Z)
            Zvb = _branch_features(model, head, Zv)
            w, fit_info = ridge_fit_selected(Zb, t, Zvb, tv, grid=alpha_grid)
            readout = _final_linear(head)
            with torch.no_grad():
                readout.weight.copy_(w[:-1].T)
                readout.bias.copy_(w[-1])
        else:
            sgd_info = _sgd_fit_head(model, task, endpoint, cfg, encoder)
            method = "sgd"

        info[task.name] = {
            "fit": method,
            **sgd_info,
            **fit_info,
            **_aux_loss_report(model, task, endpoint, cfg, encoder),
        }
    return info


def _sgd_fit_head(model, task, endpoint, cfg: TrainConfig, encoder: str) -> dict:
    """Short Adam fit of one aux head with the trunk frozen.

    Returns its own loss trajectory. Under `probe` there is no aux training curve anywhere -- the
    aux head never enters the trunk optimizer -- so at `branch_depth > 0`, where this stage shapes
    the branch's hidden blocks, these three numbers are the ONLY evidence in the record that the
    aux head was fitted at all. It used to return the bare string "sgd" and throw them away.

    First and last are per-epoch means over the train fold, so they are directly comparable; the
    caller pairs them with `aux_loss_val` and `aux_floor_val` from `_aux_loss_report`, which is
    what says whether the fit generalized rather than merely descended.
    """
    head = model.aux_heads[task.name]
    epochs = max(cfg.probe_epochs, 15)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    rng = np.random.default_rng(cfg.seed + 7)
    trunk_flags = [p.requires_grad for p in model.trunk_params]
    for p in model.trunk_params:
        p.requires_grad_(False)
    model.eval()  # frozen trunk: dropout off, so the head fits the deterministic representation
    per_epoch: list[float] = []
    try:
        for _ in range(epochs):
            seen = []
            for batch in _iter_batches(
                endpoint,
                endpoint.train,
                encoder,
                cfg.device,
                cfg.batch_size,
                rng,
                model_dtype(model),
            ):
                opt.zero_grad(set_to_none=True)
                loss = task.loss(model, batch).loss
                loss.backward()
                opt.step()
                seen.append(float(loss.detach()))
            per_epoch.append(float(np.mean(seen)) if seen else float("nan"))
    finally:
        for p, flag in zip(model.trunk_params, trunk_flags, strict=True):
            p.requires_grad_(flag)
    return {
        "head_sgd_loss_first": per_epoch[0] if per_epoch else float("nan"),
        "head_sgd_loss_last": per_epoch[-1] if per_epoch else float("nan"),
        "head_sgd_epochs": len(per_epoch),
    }


@torch.no_grad()
def _aux_loss_report(model, task, endpoint, cfg: TrainConfig, encoder: str) -> dict:
    """Aux loss on train, val and test against the trivial-predictor floor.

    ``aux_informative`` is the flag headline tables filter on. BindTTT's denoising aux sat at its
    floor, which made its null ambiguous — recording this separates "the gradient is misaligned"
    from "there was nothing to learn".

    **``aux_informative_val`` is the one a task selection may filter on.** The test-fold flag reads
    the fold the TTT outcome is later scored on, so using it to choose candidates puts the test fold
    back into the choice by the side door — which is the whole thing `probe_which="val"` exists to
    prevent. Both are recorded; which one a caller uses is a claim about what it is blind to.
    """
    was_training = model.training
    model.eval()
    out = {}
    for which in ("train", "val", "test"):
        rows = endpoint.idx(which)
        losses, weights = [], []
        for start in range(0, len(rows), 256):
            batch = make_batch(
                endpoint, rows[start : start + 256], encoder, cfg.device, dtype=model_dtype(model)
            )
            with torch.enable_grad():  # some tasks build a graph internally; we only read the value
                losses.append(float(task.loss(model, batch).loss.detach()))
            weights.append(len(batch))
        out[f"aux_loss_{which}"] = (
            float(np.average(losses, weights=weights)) if losses else float("nan")
        )
    if was_training:
        model.train()

    def _informative(loss_key: str, floor_value: float) -> bool:
        return bool(
            np.isfinite(floor_value)
            and np.isfinite(out[loss_key])
            and out[loss_key] < 0.9 * floor_value
        )

    floor = task.trivial_floor(endpoint)
    out["aux_floor"] = floor.value
    out["aux_floor_predictor"] = floor.predictor
    out["aux_informative"] = _informative("aux_loss_test", floor.value)

    # The blind twin. The trivial predictor is still fit on train — only the fold it is scored on
    # moves — so this is the same question asked without touching the test fold.
    floor_val = task.trivial_floor(endpoint, "val")
    out["aux_floor_val"] = floor_val.value
    out["aux_informative_val"] = _informative("aux_loss_val", floor_val.value)
    return out


@torch.no_grad()
def _val_losses(model, endpoint, tasks, cfg: TrainConfig, encoder: str, *, joint: bool) -> dict:
    """The validation half of the per-epoch curve: main MSE and the unweighted aux sum.

    `val_mae` has been on every history row from the start, but it is in RAW units while the main
    training loss is in STANDARDIZED ones, so the two curves could never be read against each
    other -- and there was no val-fold aux number at all, at any epoch. That second gap is why a
    descending `train_loss_aux` has never been evidence the aux task was *learned*: a wide trunk
    drives it down for `null_random` as readily as for `clogp` (0.99 -> 0.09 on both, measured), and
    only the val fold, read against `aux_floor_val`, separates learning from memorization.

    `val_loss_aux` is the UNWEIGHTED sum over the objective tasks, matching `train_loss_aux`, so
    the two remain comparable across the `aux_weight` axis. NaN under probe/random for the same
    reason `train_loss_aux` is: there was no aux term, which is not the statement that it was zero.

    **The RNG is saved and restored around the pass.** Under `eval()` no dropout mask is drawn, but
    `denoise_feat`, `contrastive` and `mask_atom` draw fresh noise inside `task.loss` itself, so
    without this a per-epoch measurement would advance the generator and move every trained trunk
    the day it landed -- measurement mutating the thing it measures, which this repo forbids.
    """
    was_training = model.training
    device = next(model.parameters()).device
    cpu_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    model.eval()
    rows = np.asarray(endpoint.val, dtype=int)
    main_tot, aux_tot, n = 0.0, 0.0, 0
    try:
        for start in range(0, len(rows), 256):
            batch = make_batch(
                endpoint, rows[start : start + 256], encoder, cfg.device, dtype=model_dtype(model)
            )
            w = len(batch)
            main_tot += float(((model.forward_main(batch.inp) - batch.y) ** 2).mean()) * w
            if joint:
                with torch.enable_grad():  # some tasks build a graph internally; we only read it
                    aux_tot += sum(float(t.loss(model, batch).loss.detach()) for t in tasks) * w
            n += w
    finally:
        if was_training:
            model.train()
        torch.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)

    if not n:
        return {"val_loss_main": float("nan"), "val_loss_aux": float("nan")}
    return {
        "val_loss_main": main_tot / n,
        "val_loss_aux": (aux_tot / n) if joint else float("nan"),
    }


def train_model(
    endpoint, model, tasks=(), *, encoder: str = "mlp", cfg: TrainConfig | None = None
) -> TrainResult:
    """Train the trunk + main head, then bring the aux heads to the configured regime.

    Under `random` and `probe` the trunk sees only the main loss, so the representation is exactly
    the one a deployed property model would have — which is what makes any alignment measured on it
    transplantable. Under `joint` the aux loss shapes the trunk too.
    """
    cfg = cfg or TrainConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    device = cfg.device
    model.to(device)

    # Validated FIRST: deriving `joint` before the membership check left an unknown regime
    # silently non-joint for one line, which is the shape of a bug rather than a behaviour.
    if cfg.aux_head_regime not in AUX_HEAD_REGIMES:
        raise ValueError(
            f"unknown aux_head_regime {cfg.aux_head_regime!r}; have {AUX_HEAD_REGIMES}"
        )
    joint = cfg.aux_head_regime == "joint"
    meta = cfg.aux_head_regime == "meta"
    if meta and cfg.meta is None:
        raise ValueError("aux_head_regime='meta' needs cfg.meta set to a MetaConfig")
    if meta and len(tasks) != 1:
        raise ValueError(
            f"the meta regime trains the trunk through ONE objective's inner loop, so it needs "
            f"exactly one task; got {len(tasks)}. The driver groups objectives for `joint` the "
            f"same way (sun.TRUNK_SEES_AUX)."
        )
    # Under meta the aux head is reached only through the inner loop's gradient, so it must be in
    # the optimizer exactly as it is under joint.
    if joint or meta:
        trainable = [p for p in model.parameters() if p.requires_grad]
    else:
        trainable = model.trunk_params + model.head_params(None)
    opt = torch.optim.Adam(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)

    history: list[dict] = []
    best = {"val_mae": float("inf"), "epoch": -1, "state": None}
    since_improve = 0

    # The two-stage recipe (docs/22 item 2): the first `warm_start_epochs` epochs are plain joint
    # training, and the meta objective takes over after them. Zero everywhere unless asked for.
    warm = cfg.meta.warm_start_epochs if meta else 0
    if warm >= cfg.epochs:
        # Otherwise every epoch is a warm-start epoch, `best["state"]` stays None, nothing is
        # restored, and the function returns a JOINT model from a call labelled `meta` -- the same
        # silent mislabelling the reset at the top of the loop exists to prevent, reached by a
        # different route. `SunSpec` refuses this too; this is the invariant at its own level.
        raise ValueError(
            f"meta warm_start_epochs={warm} with epochs={cfg.epochs} leaves no epoch for the meta "
            f"objective, so the result would be a joint model returned under aux_head_regime="
            f"'meta'."
        )

    for epoch in range(cfg.epochs):
        # THE TRAP THIS CLOSES. Early stopping restores the best state dict, so if the warm start
        # competed for `best` on equal terms a meta run could return the JOINT model it started
        # from -- an arm labelled `meta` that is secretly `joint`, with no symptom in any recorded
        # field. So the warm start neither sets `best` nor advances the patience counter (below),
        # and both are reset here, once, at the switch. The warm start is an INITIALISATION, which
        # is what the three papers that use it treat it as, not a candidate for selection.
        if warm and epoch == warm:
            best = {"val_mae": float("inf"), "epoch": -1, "state": None}
            since_improve = 0
        # Plain joint for the warm-start epochs: the SAME branch below, reached by turning the meta
        # flag off for this epoch rather than by copying the loss. `joint` is already True-equivalent
        # here because `meta` requires aux_weight > 0 to warm-start at all.
        meta_epoch = meta and epoch >= warm
        model.train()
        losses, main_losses, aux_losses = [], [], []
        meta_diag: list[dict] = []
        for batch in _iter_batches(
            endpoint, endpoint.train, encoder, device, cfg.batch_size, rng, model_dtype(model)
        ):
            opt.zero_grad(set_to_none=True)
            if meta_epoch:
                # The outer loss IS the main loss, but measured after the inner loop rather than
                # at the trained parameters, so `main` below is not comparable to the other
                # regimes' `train_loss_main` -- it is the post-adaptation value. The curve records
                # the inner loop's own trajectory beside it (`inner_aux_first`/`_last`).
                loss, mdiag = meta_outer_loss(model, tasks[0], batch, cfg.meta, encoder=encoder)
                main = loss.detach() - cfg.meta.aux_weight * mdiag["aux_raw"]
                aux_raw = mdiag["aux_raw"] if cfg.meta.aux_weight else float("nan")
                meta_diag.append(mdiag)
                loss.backward()
                opt.step()
                losses.append(float(loss.detach()))
                main_losses.append(float(main))
                aux_losses.append(aux_raw)
                continue
            main = ((model.forward_main(batch.inp) - batch.y) ** 2).mean()
            loss = main
            # A warm-start epoch under `meta` IS a joint epoch, and reaches this branch for that
            # reason: `cfg.aux_weight` and `cfg.meta.aux_weight` are the same lambda (sun.py passes
            # one into the other), so the warm start descends exactly the objective the `joint`
            # regime would at this lambda.
            joint_epoch = joint or (meta and not meta_epoch)
            # NaN rather than 0.0 under probe: there was no aux term, which is a different
            # statement from "the aux loss was zero".
            aux_raw = 0.0 if joint_epoch else float("nan")
            if joint_epoch:
                for task in tasks:
                    l_aux = task.loss(model, batch).loss
                    loss = loss + cfg.aux_weight * l_aux
                    # Read from the SAME call that is being descended -- never a second one.
                    # `test_joint_regime.test_joint_trains_against_exactly_one_aux_loss` counts a
                    # set of names, so a duplicated call would pass it, and `denoise_feat` /
                    # `contrastive` / `mask_atom` draw fresh noise per call, so a second value
                    # would not be the value the optimizer saw.
                    aux_raw += float(l_aux.detach())
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
            main_losses.append(float(main.detach()))
            aux_losses.append(aux_raw)

        val = evaluate_split(model, endpoint, "val", encoder, device)
        history.append(
            {
                "epoch": epoch,
                # The combined objective, unchanged in meaning from before the split existed.
                "train_loss": float(np.mean(losses)),
                # The two components. `train_loss_aux` is the UNWEIGHTED sum, because `w * L_aux` at
                # w=10 is ten times larger than at w=1 for reasons that are not learning -- the
                # weighted column cannot be read across the aux_weight axis. The identity
                # `train_loss == train_loss_main + aux_weight * train_loss_aux` therefore holds to
                # float tolerance, and is what pins that the recorded aux value is the descended one.
                "train_loss_main": float(np.mean(main_losses)),
                "train_loss_aux": float(np.mean(aux_losses)),
                # The val-fold twin of the two lines above, in the SAME units. `val_mae` and
                # friends below are in raw units and answer a different question.
                **_val_losses(model, endpoint, tasks, cfg, encoder, joint=joint or meta),
                # Only under meta, and only then: the inner loop's own trajectory. Without these
                # a reader cannot tell a meta run whose inner loop did nothing from one whose
                # inner loop worked and did not help.
                **(
                    {
                        "inner_aux_first": float(
                            np.mean([d["inner_aux_first"] for d in meta_diag])
                        ),
                        "inner_aux_last": float(np.mean([d["inner_aux_last"] for d in meta_diag])),
                    }
                    if meta_diag
                    else {}
                ),
                **{f"val_{k}": v for k, v in val.items()},
            }
        )

        # A warm-start epoch is neither selectable nor countable: see the reset at the top of the
        # loop. Without this `continue` a warm start longer than `patience` would end the run
        # before the meta objective ran for a single epoch, and the row would look like an
        # ordinary early stop.
        if warm and epoch < warm:
            continue

        if val["mae"] < best["val_mae"] - 1e-6:
            best = {
                "val_mae": val["mae"],
                "epoch": epoch,
                "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
            }
            since_improve = 0
        else:
            since_improve += 1
            if since_improve >= cfg.patience:
                break

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    main_fit: dict = {}
    if cfg.refit_main_head:
        main_fit = fit_main_head(model, endpoint, cfg, encoder)

    aux_fit: dict = {}
    if tasks:
        if cfg.aux_head_regime == "probe" or cfg.refit_aux_head:
            # The row's `fit` field then reads "least-squares"/"sgd+least-squares" rather than the
            # regime name, so a refit cell is self-identifying even before the provenance guard.
            aux_fit = fit_aux_heads(model, tasks, endpoint, cfg, encoder)
        else:
            aux_fit = {
                t.name: {
                    "fit": cfg.aux_head_regime,
                    **_aux_loss_report(model, t, endpoint, cfg, encoder),
                }
                for t in tasks
            }

    return TrainResult(
        model=model,
        history=history,
        best_epoch=int(best["epoch"]),
        val=evaluate_split(model, endpoint, "val", encoder, device),
        test=evaluate_split(model, endpoint, "test", encoder, device),
        aux_fit=aux_fit,
        main_fit=main_fit,
    )


def residuals(model, endpoint, encoder: str, device: str) -> np.ndarray:
    """Per-row main-task residual ``ŷ − y`` in standardized units, over **all** rows.

    What `oracle_residual` consumes. Computed over every row, not just test, because the control
    needs a target for the train fold too in order to fit its own head.
    """
    was_training = model.training
    model.eval()
    out = np.zeros(len(endpoint.smiles), dtype=np.float64)
    all_rows = np.arange(len(endpoint.smiles))
    with torch.no_grad():
        for start in range(0, len(all_rows), 512):
            sel = all_rows[start : start + 512]
            batch = make_batch(endpoint, sel, encoder, device, dtype=model_dtype(model))
            out[sel] = model.forward_main(batch.inp).cpu().numpy() - endpoint.y[sel]
    if was_training:
        model.train()
    return out


def finalize_aux_tasks(model, tasks, endpoint, cfg: TrainConfig, encoder: str) -> dict:
    """Run every task's post-training hook, then refit the heads whose targets just changed.

    The ordering trap this exists to close: a `needs_trained_model` task (`oracle_residual`) is
    built with a **zero placeholder** target so its head can be shaped before training. If the head
    is fit while that placeholder is still in place, least squares returns `W = 0` exactly — and a
    zero head has `∇ẑ = W·J = 0`, so the aux gradient vanishes and TTT cannot move the prediction at
    all. Measured: `mean_abs_pred_shift` of 1e-8, i.e. the *cheating upper bound* reporting that
    nothing is on the table, which is precisely backwards.

    Only `needs_trained_model` heads are refit. Refitting the others would be either a no-op (the
    closed-form ridge is idempotent) or a silent doubling of the SGD budget for the heads fit that
    way, and neither is worth doing by accident.
    """
    for t in tasks:
        t.prepare(model, endpoint, encoder, cfg.device)
    changed = [t for t in tasks if getattr(t, "needs_trained_model", False)]
    return fit_aux_heads(model, changed, endpoint, cfg, encoder) if changed else {}
