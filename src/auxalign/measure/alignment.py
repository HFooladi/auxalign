"""Levels (a) and (b) of the measurement: per-sample and aggregate gradient alignment.

**Two backward passes, never more.** For MSE main loss ``∇L_main = 2·r_main·∇ŷ``, so

    cos(∇L_main, ∇L_aux) ≡ sign(r_main) · g,     g := cos(∇ŷ, ∇L_aux)

and only ``∇ŷ`` and ``∇L_aux`` ever need to be materialized. When the aux task additionally declares
``scalar_mse``, ``∇L_aux = 2·r_aux·∇ẑ`` gives ``g ≡ sign(r_aux)·h``, so the Jacobian-geometry term
is recovered as ``h = sign(r_aux)·g`` **algebraically** rather than by a third backward pass. Test 3
pins that against a directly-computed ``∇ẑ``; it is an identity, not an approximation.

Everything here is measurement-only: `torch.autograd.grad`, eval mode, and a fixed measurement RNG,
so probing can never perturb the run it is observing.
"""

from __future__ import annotations

import numpy as np
import torch

from ..batching import make_batch
from .grads import (
    GradientAccumulator,
    cosine,
    eval_mode,
    flat_grad,
    flat_grad_by_layer,
    norms,
    sign,
    temporarily_require_grad,
)

# The measurement RNG is fixed and separate from the run's: a probe must never advance the stream
# that drives training, or adding a diagnostic would silently change the experiment.
MEASURE_SEED = 12345


def _main_terms(model, batch):
    """``(ŷ, r_main)`` for a batch, with the graph retained for a later backward."""
    y_hat = model.forward_main(batch.inp)
    return y_hat, (y_hat - batch.y)


def sample_alignment(
    model,
    task,
    endpoint,
    idx,
    encoder: str,
    device: str,
    with_layers: bool = False,
    dtype=torch.float32,
) -> dict:
    """Alignment for **one** molecule. Returns the full per-sample record.

    Keys: ``cos_full``, ``g``, ``h``, ``s_main``, ``s_aux``, ``r_main``, ``r_aux``, ``main_loss``,
    ``aux_loss``, ``norm_yhat``, ``norm_aux``, and ``cos_by_layer`` when requested.

    ``h`` and ``s_aux`` are NaN for any task that did not declare ``scalar_mse`` — the decomposition
    simply does not hold there, and reporting a number would be a category error.
    """
    params = [p for _, p in model.named_trunk_params]
    named = model.named_trunk_params
    batch = make_batch(endpoint, [idx], encoder, device, dtype=dtype)

    # `eval_mode` here as well as in `probe_samples`: it is idempotent, and without it a caller that
    # probes a model left in train mode measures dropout noise rather than geometry. That is not
    # hypothetical — with dropout live, `h` misses the closed form `cos_M(w_main, w_aux)` by up to
    # 0.67, and nothing in the returned record marks the number as meaningless.
    with eval_mode(model), temporarily_require_grad(params):
        y_hat, r_main = _main_terms(model, batch)
        r_main_v = float(r_main[0].detach())
        if with_layers:
            g_yhat, g_yhat_layers = flat_grad_by_layer(y_hat.sum(), named, retain_graph=False)
        else:
            g_yhat = flat_grad(y_hat.sum(), params, retain_graph=False)
            g_yhat_layers = None

        out = task.loss(model, batch)
        if with_layers:
            g_aux, g_aux_layers = flat_grad_by_layer(out.loss, named, retain_graph=False)
        else:
            g_aux = flat_grad(out.loss, params, retain_graph=False)
            g_aux_layers = None

        resid = task.residual(out)
        r_aux_v = (
            float(resid.reshape(-1)[0].detach())
            if (resid is not None and task.scalar_mse)
            else float("nan")
        )

    g = cosine(g_yhat, g_aux)
    s_main = sign(r_main_v)
    rec = {
        "cos_full": s_main * g,
        "g": g,
        "s_main": s_main,
        "r_main": r_main_v,
        "main_loss": r_main_v**2,
        "aux_loss": float(out.loss.detach()),
        "norm_yhat": norms(g_yhat),
        "norm_aux": norms(g_aux),
        "decomp_exact": bool(task.scalar_mse),
    }
    if task.scalar_mse and np.isfinite(r_aux_v):
        s_aux = sign(r_aux_v)
        rec["s_aux"] = s_aux
        rec["r_aux"] = r_aux_v
        # h = cos(∇ŷ, ∇ẑ), recovered algebraically: ∇L_aux = 2·r_aux·∇ẑ, so g = sign(r_aux)·h.
        rec["h"] = s_aux * g
    else:
        rec["s_aux"] = float("nan")
        rec["r_aux"] = float("nan")
        rec["h"] = float("nan")

    if with_layers:
        rec["cos_by_layer"] = {
            k: s_main * cosine(g_yhat_layers[k], g_aux_layers[k]) for k in g_yhat_layers
        }
    return rec


def probe_samples(
    model,
    task,
    endpoint,
    encoder: str,
    device: str,
    *,
    which: str = "test",
    cap: int = 2048,
    with_layers: bool = False,
    seed: int = MEASURE_SEED,
    dtype=torch.float32,
) -> list[dict]:
    """Level (a) over a whole split, one record per molecule.

    Subsamples to `cap` molecules with the fixed measurement RNG when the split is larger. The
    subsample is recorded per row (`row`) so a downstream cluster bootstrap can look up scaffolds.
    """
    idx = endpoint.idx(which)
    rng = np.random.default_rng(seed)
    if len(idx) > cap:
        idx = np.sort(rng.choice(idx, size=cap, replace=False))

    out = []
    with eval_mode(model):
        for i in idx:
            rec = sample_alignment(
                model, task, endpoint, int(i), encoder, device, with_layers=with_layers, dtype=dtype
            )
            rec["row"] = int(i)
            rec["scaffold"] = endpoint.scaffolds[i] if endpoint.scaffolds else ""
            rec["sim_bin"] = int(endpoint.sim_bin[i]) if endpoint.sim_bin is not None else -1
            rec["sim_to_train"] = (
                float(endpoint.sim_to_train[i])
                if endpoint.sim_to_train is not None
                else float("nan")
            )
            out.append(rec)
    return out


def batch_alignment(
    model, task, endpoint, rows, encoder: str, device: str, chunk: int = 128, dtype=torch.float32
) -> dict:
    """Level (b): ``cos(Σ_i ∇L_main_i, Σ_i ∇L_aux_i)`` over `rows`.

    The quantity that governs batch-TTT, where the whole shifted set is adapted on at once. Computed
    by accumulating chunk-sums rather than per-sample gradients: the backward of a **summed** loss
    over a chunk is already ``Σ_i ∇L_i``, so a chunk costs the same two passes a single molecule
    does and the result is exact, not an approximation.
    """
    params = [p for _, p in model.named_trunk_params]
    rows = np.asarray(rows, dtype=int)
    acc_main = GradientAccumulator(params)
    acc_aux = GradientAccumulator(params)
    total_main_loss = 0.0
    total_aux_loss = 0.0
    n_chunks = 0

    with eval_mode(model), temporarily_require_grad(params):
        for start in range(0, len(rows), chunk):
            sel = rows[start : start + chunk]
            batch = make_batch(endpoint, sel, encoder, device, dtype=dtype)

            _, r_main = _main_terms(model, batch)
            main_loss = (r_main**2).sum()
            acc_main.add_flat(flat_grad(main_loss, params))
            total_main_loss += float(main_loss.detach())

            out = task.loss(model, batch)
            # Aux losses are means over their own batch; rescale to a sum so chunks of unequal size
            # contribute proportionally rather than each counting once.
            aux_sum = out.loss * len(sel)
            acc_aux.add_flat(flat_grad(aux_sum, params))
            total_aux_loss += float(aux_sum.detach())
            n_chunks += 1

    gm, ga = acc_main.flat(), acc_aux.flat()
    return {
        "cos_batch": cosine(gm, ga),
        "norm_main_batch": norms(gm),
        "norm_aux_batch": norms(ga),
        "main_loss_mean": total_main_loss / max(len(rows), 1),
        "aux_loss_mean": total_aux_loss / max(len(rows), 1),
        "n": int(len(rows)),
        "n_chunks": n_chunks,
    }


def batch_alignment_by_bin(
    model, task, endpoint, encoder: str, device: str, min_n: int = 10, **kw
) -> list[dict]:
    """Level (b) per similarity bin — batch-TTT adapts on a coherent shifted set, and a bin is one.

    Bins below `min_n` report ``cos_batch=None`` rather than a number: a gradient summed over a
    handful of molecules is noise, and quietly reporting it is how a far-OOD "effect" gets
    manufactured.
    """
    if endpoint.sim_bin is None:
        raise RuntimeError("endpoint has no similarity bins; call annotate_shift() first")
    test = endpoint.test
    out = []
    for b in sorted({int(v) for v in endpoint.sim_bin[test]}):
        rows = test[endpoint.sim_bin[test] == b]
        rec = {
            "sim_bin": b,
            "n": int(len(rows)),
            "mean_sim": float(endpoint.sim_to_train[rows].mean()),
        }
        if len(rows) < min_n:
            rec.update(cos_batch=None, skip_reason=f"bin has {len(rows)} < {min_n} molecules")
        else:
            rec.update(batch_alignment(model, task, endpoint, rows, encoder, device, **kw))
            rec["sim_bin"] = b
        out.append(rec)
    return out


def geometry_only(
    model, task, endpoint, idx, encoder: str, device: str, dtype=torch.float32
) -> dict:
    """The label-free half: ``h``, ``s_aux`` and ``gate = s_aux·h`` for one molecule.

    Deliberately never touches ``batch.y``. This is what a deployed gate could actually compute at
    test time, so keeping it in its own function makes accidental label use a code change rather
    than an oversight.
    """
    if not task.scalar_mse:
        raise ValueError(
            f"{task.name!r} is not scalar_mse; the h/gate decomposition does not apply"
        )
    params = [p for _, p in model.named_trunk_params]
    batch = make_batch(endpoint, [idx], encoder, device, dtype=dtype)
    with eval_mode(model), temporarily_require_grad(params):
        y_hat = model.forward_main(batch.inp)
        g_yhat = flat_grad(y_hat.sum(), params)
        out = task.loss(model, batch)
        z_hat = out.pred.reshape(-1)[0]
        g_zhat = flat_grad(z_hat, params)
        r_aux = float(task.residual(out).reshape(-1)[0].detach())
    h = cosine(g_yhat, g_zhat)
    s_aux = sign(r_aux)
    return {"h": h, "s_aux": s_aux, "gate": s_aux * h, "r_aux": r_aux, "y_hat": float(y_hat[0])}


def summarize(records: list[dict]) -> dict:
    """Fold-level summary of level-(a) records.

    Reports ``mean_cosine`` alongside ``rho_sign`` and ``mean_h`` — the mechanism split — plus
    ``frac_positive``, which is the statistic MolTTT's null was actually about (50.9% positive over
    422 folds, i.e. a coin flip).
    """
    if not records:
        return {}
    cos = np.array([r["cos_full"] for r in records], dtype=np.float64)
    g = np.array([r["g"] for r in records], dtype=np.float64)
    s_main = np.array([r["s_main"] for r in records], dtype=np.float64)
    s_aux = np.array([r["s_aux"] for r in records], dtype=np.float64)
    h = np.array([r["h"] for r in records], dtype=np.float64)
    aux_loss = np.array([r["aux_loss"] for r in records], dtype=np.float64)

    out = {
        "n": len(records),
        "mean_cosine": float(cos.mean()),
        "median_cosine": float(np.median(cos)),
        "frac_positive": float((cos > 0).mean()),
        "mean_g": float(g.mean()),
        "mean_s_main": float(s_main.mean()),
        "mean_aux_loss": float(aux_loss.mean()),
        "decomp_exact": bool(records[0].get("decomp_exact", False)),
    }
    if np.isfinite(h).all():
        out["mean_h"] = float(h.mean())
        out["rho_sign"] = float((s_main * s_aux).mean())
        out["mean_gate"] = float((s_aux * h).mean())
        out["frac_gate_positive"] = float((s_aux * h > 0).mean())
    else:
        out["mean_h"] = float("nan")
        out["rho_sign"] = float("nan")
        out["mean_gate"] = float("nan")
        out["frac_gate_positive"] = float("nan")
    return out
