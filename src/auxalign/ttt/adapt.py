"""Level (c): actually run the TTT steps and measure what happens to the main loss.

This is ground truth. Levels (a) and (b) are proxies for it, and MolTTT measured only
Spearman ≈ −0.4 between the proxy and the outcome — good enough to be a mechanism, nowhere near
good enough to substitute for the measurement. Every alignment claim in this repo has to be cashed
out here before it means anything.

Three arms, because they answer different questions:

``instance``
    Adapt on one molecule, predict it, restore. Governed by the per-sample cosine (level a).
``batch``
    Adapt on the whole shifted set at once, then predict all of it from the adapted state.
    Governed by the aggregate cosine (level b). This is what MolTTT's BatchTTT did, and it is the
    arm where a coherent per-assay offset can be learned.
``online``
    Like ``instance``, but never resets: each molecule's adaptation step carries into the next.
    Ported from ``https://github.com/yueatsprograms/ttt_cifar_release`` `test_calls/test_adapt.py`
    (its ``--online`` mode) @ 2026-08-24. Divergences: molecular aux losses instead of rotation
    self-supervision, no confidence-threshold gating (that paper's separate selective-adaptation
    extension), and the whole stream is wrapped in one restore-on-exit session rather than never
    restoring, so the passed-in model is bitwise unmutated after the call returns like the other
    two arms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..batching import make_batch, model_dtype
from ..evaluate import regression_metrics
from .session import dropout_disabled, make_optimizer, ttt_session


@dataclass
class TTTConfig:
    steps: int = 3
    optimizer: str = "sgd"
    lr: float = 1e-3
    momentum: float = 0.9
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    adapt_aux_head: bool = False
    disable_dropout: bool = True
    batch_chunk: int = 128
    device: str = "cpu"


def _run_steps(model, task, batch, params, opt, cfg: TTTConfig) -> dict:
    """Run `cfg.steps` steps of an already-built optimizer on the aux loss."""
    losses, grad_norms = [], []
    for _ in range(cfg.steps):
        opt.zero_grad(set_to_none=True)
        loss = task.loss(model, batch).loss
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        losses.append(float(loss.detach()))
        grad_norms.append(float(gn))
    return {"aux_losses": losses, "grad_norms": grad_norms}


def _inner_loop(model, task, batch, params, cfg: TTTConfig) -> dict:
    """Run `cfg.steps` optimizer steps on the aux loss, with a fresh optimizer. Per-step diagnostics."""
    opt = make_optimizer(cfg.optimizer, cfg.lr, cfg.momentum, cfg.weight_decay)(params)
    return _run_steps(model, task, batch, params, opt, cfg)


@torch.no_grad()
def _predict(model, batch) -> np.ndarray:
    return model.forward_main(batch.inp).detach().cpu().numpy()


def instance_ttt(model, task, endpoint, rows, encoder: str, cfg: TTTConfig) -> dict:
    """Per-molecule adaptation with a full reset between molecules.

    Each molecule sees a model in exactly the post-training state, so its result is independent of
    what order the test set happened to be in.
    """
    rows = np.asarray(rows, dtype=int)
    dtype = model_dtype(model)
    base, adapted, diag = [], [], []

    was_training = model.training
    for i in rows:
        batch = make_batch(endpoint, [int(i)], encoder, cfg.device, dtype=dtype)
        model.eval()
        base.append(float(_predict(model, batch)[0]))

        aux_name = task.name if cfg.adapt_aux_head else None
        with ttt_session(model, adapt_aux_head=aux_name) as params:
            model.train()
            with dropout_disabled(model) if cfg.disable_dropout else _null():
                with torch.enable_grad():
                    d = _inner_loop(model, task, batch, params, cfg)
            model.eval()
            adapted.append(float(_predict(model, batch)[0]))
        diag.append(d)

    model.train() if was_training else model.eval()
    return _score(endpoint, rows, np.array(base), np.array(adapted), diag, arm="instance", cfg=cfg)


def online_ttt(model, task, endpoint, rows, encoder: str, cfg: TTTConfig) -> dict:
    """Per-molecule adaptation with no reset: each molecule's update carries into the next.

    One optimizer is built for the whole stream rather than rebuilt per molecule, so its state
    (momentum, if any) carries over too -- the same choice the original TTT release makes for its
    `--online` mode (`optimizer_ssh` is built once, before the loop). Each molecule is adapted from
    wherever the stream has carried the trunk to, then predicted from that now-adapted state, in the
    same adapt-then-predict order as `instance_ttt`; the only difference is that nothing is undone
    in between. The whole stream is still wrapped in one `ttt_session`, so the passed-in `model` is
    bitwise unmutated once this function returns, just as it is for the other two arms.
    """
    rows = np.asarray(rows, dtype=int)
    dtype = model_dtype(model)

    was_training = model.training
    model.eval()
    base = []
    for i in rows:
        batch = make_batch(endpoint, [int(i)], encoder, cfg.device, dtype=dtype)
        base.append(float(_predict(model, batch)[0]))

    adapted, diag = [], []
    aux_name = task.name if cfg.adapt_aux_head else None
    with ttt_session(model, adapt_aux_head=aux_name) as params:
        opt = make_optimizer(cfg.optimizer, cfg.lr, cfg.momentum, cfg.weight_decay)(params)
        for i in rows:
            batch = make_batch(endpoint, [int(i)], encoder, cfg.device, dtype=dtype)
            model.train()
            with dropout_disabled(model) if cfg.disable_dropout else _null():
                with torch.enable_grad():
                    d = _run_steps(model, task, batch, params, opt, cfg)
            model.eval()
            adapted.append(float(_predict(model, batch)[0]))
            diag.append(d)

    model.train() if was_training else model.eval()
    return _score(endpoint, rows, np.array(base), np.array(adapted), diag, arm="online", cfg=cfg)


def batch_ttt(model, task, endpoint, rows, encoder: str, cfg: TTTConfig) -> dict:
    """Adapt once on the whole set, then predict every molecule from the adapted state.

    The set is a *coherent* shifted island — MolTTT's spatial statistics showed held-out assays sit
    closer to each other than to train in 97% of folds — which is the structural precondition this
    arm needs. It is also the arm where MolTTT found the update degenerates into a rigid per-assay
    offset whose sign it cannot get right.
    """
    rows = np.asarray(rows, dtype=int)
    dtype = model_dtype(model)

    was_training = model.training
    model.eval()
    base = np.concatenate(
        [
            _predict(
                model,
                make_batch(
                    endpoint, rows[s : s + cfg.batch_chunk], encoder, cfg.device, dtype=dtype
                ),
            )
            for s in range(0, len(rows), cfg.batch_chunk)
        ]
    )

    aux_name = task.name if cfg.adapt_aux_head else None
    with ttt_session(model, adapt_aux_head=aux_name) as params:
        model.train()
        with dropout_disabled(model) if cfg.disable_dropout else _null():
            with torch.enable_grad():
                opt = make_optimizer(cfg.optimizer, cfg.lr, cfg.momentum, cfg.weight_decay)(params)
                losses, grad_norms = [], []
                for _ in range(cfg.steps):
                    opt.zero_grad(set_to_none=True)
                    total = 0.0
                    for s in range(0, len(rows), cfg.batch_chunk):
                        sel = rows[s : s + cfg.batch_chunk]
                        b = make_batch(endpoint, sel, encoder, cfg.device, dtype=dtype)
                        # Scale by the chunk's share so chunks of unequal size contribute
                        # proportionally rather than each counting once.
                        loss = task.loss(model, b).loss * (len(sel) / len(rows))
                        loss.backward()
                        total += float(loss.detach())
                    gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    opt.step()
                    losses.append(total)
                    grad_norms.append(float(gn))
        model.eval()
        adapted = np.concatenate(
            [
                _predict(
                    model,
                    make_batch(
                        endpoint, rows[s : s + cfg.batch_chunk], encoder, cfg.device, dtype=dtype
                    ),
                )
                for s in range(0, len(rows), cfg.batch_chunk)
            ]
        )

    model.train() if was_training else model.eval()
    diag = [{"aux_losses": losses, "grad_norms": grad_norms}]
    return _score(endpoint, rows, base, adapted, diag, arm="batch", cfg=cfg)


class _null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


def _score(endpoint, rows, base_pred, adapted_pred, diag, *, arm: str, cfg: TTTConfig) -> dict:
    """Baseline vs adapted, in raw units, plus the tail asymmetry.

    ``delta_mae`` is negative when TTT helps. The benefit/harm tail split is reported because a
    coin-flip direction with a heavier harm tail is a *worse* outcome than a clean null and reads
    identically in the mean — MolTTT found exactly that (49.5% improved, harm tail 1.3x heavier).
    """
    true = endpoint.inverse_y(endpoint.y[rows])
    b = endpoint.inverse_y(base_pred)
    a = endpoint.inverse_y(adapted_pred)

    base_m = regression_metrics(true, b)
    ttt_m = regression_metrics(true, a)
    per_mol = np.abs(a - true) - np.abs(b - true)  # negative = adaptation helped this molecule

    helped = per_mol < 0
    return {
        "arm": arm,
        "steps": cfg.steps,
        "lr": cfg.lr,
        "n": int(len(rows)),
        "base_mae": base_m["mae"],
        "ttt_mae": ttt_m["mae"],
        "delta_mae": ttt_m["mae"] - base_m["mae"],
        "frac_helped": float(helped.mean()),
        "benefit_tail": float(-per_mol[helped].mean()) if helped.any() else 0.0,
        "harm_tail": float(per_mol[~helped].mean()) if (~helped).any() else 0.0,
        "mean_abs_pred_shift": float(np.abs(a - b).mean()),
        "per_molecule_delta": per_mol,
        "rows": rows,
        "aux_loss_first": float(np.mean([d["aux_losses"][0] for d in diag]))
        if diag and diag[0]["aux_losses"]
        else float("nan"),
        "aux_loss_last": float(np.mean([d["aux_losses"][-1] for d in diag]))
        if diag and diag[0]["aux_losses"]
        else float("nan"),
    }
