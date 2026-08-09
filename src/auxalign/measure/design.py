"""The a-priori design score — can an aux task be ranked *before* it is run?

Phases 0–3 established that `clogp` aligns on AqSolDB and Tier-C SSL does not. What they did not
establish is **why**, and therefore what to reach for on a new endpoint. The Phase-3 transplant
recommendation ("predict the endpoint's dominant physicochemical descriptor") is an extrapolation
from one endpoint; this module is the machinery for replacing it with a scored, falsifiable rule.

**What re-analysis of the Phase-1 records showed.** `CLAUDE.md` says `h` belongs to the trunk and
`rho_sign` to the aux task. The first half is wrong as stated. For linear heads on a shared trunk
``∇_θ ŷ = Jᵀw_main`` and ``∇_θ ẑ = Jᵀw_aux`` with ``J = ∂z/∂θ``, so

    h  =  cos(Jᵀw_main, Jᵀw_aux)  =  cos_M(w_main, w_aux),      M := J Jᵀ

`J` (hence `M`) is a trunk object, but `w_aux` is **task-specific**: `h` is a Mahalanobis cosine
between the two *head* vectors under the trunk metric, and within a fixed trunk it varies across
tasks at least as much as `rho_sign` does. The two factors also dissociate — `mw` has `rho_sign`
within 2% of `clogp`'s and aligns 4× worse, while `null_random` has the *largest* `|h|` in the
ladder and no alignment at all. Neither factor alone is the design rule.

**The live confound this module must not paper over.** Phase 0 §5 measured `h` as strongly monotone
in the aux head's ridge (+0.12 at α=1e-8 to +0.94 at α=1e4, same trunk, same task), and α is
validation-selected per cell. So a cross-task `h` spread may be a ridge artifact rather than target
geometry. Every predictor here is therefore recorded alongside `head_alpha`, and the phase-2 sweep
runs an α-matched arm. Nothing in this file decides which predictor wins — it computes all of them
and the selection happens in the analysis, on the records.

**Three estimators of `h`, and only two of them are predictions.**

``h_closed``
    ``cos_M(w_main, w_aux)`` with `M` assembled exactly. This is an **identity, not a prediction**:
    it must equal the measured `h` to numerical precision, and its only job is to verify the algebra
    and the code (Gate 2a). Reporting it as a finding would be reporting that arithmetic works.
    Materializing `J` costs `d` backward passes and `d × n_trunk_params` floats, so it is a
    small-trunk verification path, guarded by `max_elems`, never a sweep measurement.
``h_euclid``
    ``cos(w_main, w_aux)`` — the same cosine with the metric dropped. No gradients at all, just the
    two fitted head vectors. If this tracks `h`, aux-task selection costs one ridge solve per
    candidate.
``h_rep``
    ``cos(Z_cᵀ y_c, Z_cᵀ t_c)`` on centred train embeddings — no head fit either. This is the
    α → ∞ limit of the ridge solution (Phase 0 §5: as α grows, `w_aux → Zᵀt` and `w_main → Zᵀy`,
    which are parallel when the targets correlate), so it is the cheapest possible statement of
    "does this target project onto the representation the way the label does".

    **Measured and found wanting — kept for reproducibility, not recommended.** Because it is the
    α → ∞ limit and the heads actually sit at a validation-selected median α of 1e-2, it is
    saturated: median ``|h_rep|`` 0.933 with 47% of cells above 0.95, against a measured ``|h|``
    median of 0.077. It is also beaten on *rank* by `h_euclid` (Spearman against measured `h`:
    +0.646 vs +0.778 unsigned, +0.827 vs +0.855 signed, 48 trunks). Its one virtue, needing no head
    fit, buys nothing a closed-form ridge solve does not buy better. See
    `docs/04_phase2_results.md` §8.1; prefer `h_euclid`.

`h_euclid` and `h_rep` are the candidate design rules. How much of `h` survives dropping `M` is
exactly the research question — and the answer on two endpoints is "enough to rank, via `h_euclid`;
not enough to select an aux task a priori" (§7, §8).

Measurement never mutates state: gradients are read with `torch.autograd.grad` via `flat_grad`, and
the model is restored to its entry mode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from ..batching import make_batch, model_dtype
from .decompose import corr_pair
from .grads import EPS, eval_mode, flat_grad, temporarily_require_grad

# Materializing J costs d × n_trunk_params floats. A 512-wide MLP trunk with ~1e6 parameters is
# already 5e8 entries, so the exact-metric path refuses to run rather than exhausting the device.
# The verification it supports is a *rig check* and belongs on a small trunk by design.
MAX_JACOBIAN_ELEMS = 2e8


def head_vectors(model, aux_name: str) -> tuple[np.ndarray, np.ndarray] | None:
    """``(w_main, w_aux)`` as flat float64 vectors, or None when the pair is not comparable.

    Returns None for a headless (Tier-D) task, a non-`nn.Linear` head, or a multi-output aux head —
    the same boundary `scalar_mse` marks. A 4-dimensional target has no single `w_aux` to take a
    cosine with, and quietly collapsing one (by norm, by first row) would invent a number.
    """
    main = getattr(model, "main_head", None)
    if main is None or not hasattr(main, "weight"):
        return None
    if aux_name not in model.aux_heads:
        return None
    aux = model.aux_heads[aux_name]
    if not hasattr(aux, "weight") or aux.weight.dim() != 2 or aux.weight.shape[0] != 1:
        return None
    w_main = main.weight.detach().double().reshape(-1).cpu().numpy()
    w_aux = aux.weight.detach().double().reshape(-1).cpu().numpy()
    if w_main.shape != w_aux.shape:
        return None
    return w_main, w_aux


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= EPS or nb <= EPS:
        return float("nan")
    return float(a @ b / (na * nb))


def mahalanobis_cosine(a: np.ndarray, b: np.ndarray, M: np.ndarray) -> float:
    """``cos_M(a, b) = aᵀMb / sqrt(aᵀMa · bᵀMb)``, the metric form of the cosine.

    With ``M = J Jᵀ`` this is exactly ``cos(Jᵀa, Jᵀb)`` — the identity `h_closed` checks.
    """
    Ma, Mb = M @ a, M @ b
    qa, qb = float(a @ Ma), float(b @ Mb)
    if qa <= EPS or qb <= EPS:
        return float("nan")
    return float(a @ Mb / np.sqrt(qa * qb))


def embedding_jacobian(model, endpoint, row: int, encoder: str, device: str) -> np.ndarray:
    """``J = ∂z/∂θ`` for one molecule, shape ``(hidden, n_trunk_params)``.

    One backward pass per embedding coordinate. Only used to assemble the exact metric for the
    Gate-2a identity check, which is why it guards its own size instead of silently succeeding on a
    trunk where the result would not fit.
    """
    params = [p for _, p in model.named_trunk_params]
    n_params = sum(p.numel() for p in params)
    d = int(model.hidden)
    if d * n_params > MAX_JACOBIAN_ELEMS:
        raise MemoryError(
            f"exact trunk metric needs {d} x {n_params} = {d * n_params:.3g} entries, over the "
            f"{MAX_JACOBIAN_ELEMS:.3g} guard. This path is a small-trunk rig check (Gate 2a); the "
            "sweep uses h_euclid / h_rep, which need no Jacobian at all."
        )
    batch = make_batch(endpoint, [int(row)], encoder, device, dtype=model_dtype(model))
    rows = []
    with eval_mode(model), temporarily_require_grad(params):
        z = model.embed(batch.inp).reshape(-1)
        for a in range(d):
            rows.append(flat_grad(z[a], params, retain_graph=(a < d - 1)).double().cpu().numpy())
    return np.stack(rows)


def trunk_metric(model, endpoint, rows, encoder: str, device: str) -> np.ndarray:
    """``M = mean_i J_i J_iᵀ`` over `rows`, shape ``(hidden, hidden)``.

    Averaging over molecules gives the metric the *fold* induces. For the single-molecule identity
    check pass one row — then `M = J Jᵀ` exactly and `cos_M(w_main, w_aux)` reproduces that
    molecule's measured `h`.
    """
    acc = None
    rows = np.atleast_1d(np.asarray(rows, dtype=int))
    for r in rows:
        J = embedding_jacobian(model, endpoint, int(r), encoder, device)
        G = J @ J.T
        acc = G if acc is None else acc + G
    return acc / len(rows)


def metric_apply(model, endpoint, rows, encoder: str, device: str, vecs) -> np.ndarray:
    """``E_rows[J Jᵀ] v`` for each `v` in `vecs`, **without ever materializing J**.

    The trick that makes the metric affordable at production width. ``M v = J (Jᵀ v)``, and both
    halves are reachable in two backward passes: ``Jᵀv = ∇_θ (vᵀz)`` is one, and mapping it back
    through `J` is a Jacobian-vector product, obtained by differentiating ``⟨∇_θ(cᵀz), Jᵀv⟩``
    w.r.t. the dummy coefficient vector `c` — the standard double-backward JVP, which needs no
    forward-mode support and so works for the graph encoders too.

    Cost is 2 backward passes per (molecule, vector) against `hidden` for the explicit Jacobian: at
    hidden=512 that is a 256× saving, and it is what lets `h_closed` be a real column in the sweep
    rather than a small-trunk-only rig check.
    """
    params = [p for _, p in model.named_trunk_params]
    vecs = np.atleast_2d(np.asarray(vecs, dtype=np.float64))
    rows = np.atleast_1d(np.asarray(rows, dtype=int))
    dt = model_dtype(model)
    acc = np.zeros_like(vecs)

    with eval_mode(model), temporarily_require_grad(params):
        for r in rows:
            batch = make_batch(endpoint, [int(r)], encoder, device, dtype=dt)
            for k, v in enumerate(vecs):
                c = torch.zeros(int(model.hidden), device=device, dtype=dt, requires_grad=True)
                z = model.embed(batch.inp).reshape(-1)
                # ∇_θ(cᵀz) = Jᵀc, kept differentiable in c because it is linear in c.
                # `allow_unused` for the same reason `flat_grad` needs it: the graph encoders carry
                # trunk parameters the embedding path does not reach, and a parameter an objective
                # never touches contributes exactly zero rather than being an error. Without it the
                # D-MPNN half of the sweep dies on the first trunk.
                jt_c = torch.autograd.grad(
                    (c * z).sum(), params, create_graph=True, allow_unused=True
                )
                vt = torch.as_tensor(v, device=device, dtype=dt)
                jt_v = flat_grad((vt * z).sum(), params, retain_graph=True)
                terms = [
                    (a.reshape(-1) * b).sum()
                    for a, b in zip(jt_c, _split_like(jt_v, params), strict=True)
                    if a is not None
                ]
                if not terms:
                    continue  # no reachable parameter: M v is zero, and acc is already zero
                acc[k] += torch.autograd.grad(sum(terms), c)[0].detach().double().cpu().numpy()
    return acc / len(rows)


def _split_like(flat: torch.Tensor, params) -> list[torch.Tensor]:
    out, i = [], 0
    for p in params:
        k = p.numel()
        out.append(flat[i : i + k])
        i += k
    return out


def h_closed(model, task, endpoint, rows, encoder: str, device: str) -> float:
    """``cos_M(w_main, w_aux)`` via :func:`metric_apply` — the identity, at production width.

    Must reproduce the measured `h` to numerical precision. It is Gate 2a's statistic, and a
    discrepancy means the algebra or the code is wrong, never that the aux task is interesting.
    """
    hv = head_vectors(model, task.name)
    if hv is None:
        return float("nan")
    w_main, w_aux = hv
    Mw = metric_apply(model, endpoint, rows, encoder, device, np.stack([w_main, w_aux]))
    qa, qb = float(w_main @ Mw[0]), float(w_aux @ Mw[1])
    if qa <= EPS or qb <= EPS:
        return float("nan")
    return float(w_main @ Mw[1] / np.sqrt(qa * qb))


@torch.no_grad()
def train_embeddings(model, endpoint, encoder: str, device: str, which: str = "train"):
    """Pooled trunk embeddings as float64 numpy, shape ``(n, hidden)``.

    ``which="all"`` covers every row in endpoint order — what a task needs when it must supply a
    target for train, val and test alike.
    """
    rows = np.arange(len(endpoint.smiles)) if which == "all" else endpoint.idx(which)
    out = []
    with eval_mode(model):
        for start in range(0, len(rows), 512):
            batch = make_batch(
                endpoint, rows[start : start + 512], encoder, device, dtype=model_dtype(model)
            )
            out.append(model.embed(batch.inp).double().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, int(model.hidden)))


def _scalar_targets(task) -> np.ndarray | None:
    """The task's standardized target as a flat vector, or None if it is not one-dimensional."""
    try:
        t = task.targets
    except RuntimeError:
        return None
    t = np.asarray(t, dtype=np.float64)
    if t.ndim == 2 and t.shape[1] == 1:
        return t[:, 0]
    if t.ndim == 1:
        return t
    return None


@dataclass
class DesignContext:
    """Per-trunk quantities every task's predictors need, computed once.

    Without this, `h_rep` re-embeds the whole train fold and `target_stats` recomputes the RDKit
    descriptor basis **for every aux task** — on AqSolDB that is a ~8000-molecule forward pass and
    ~10000 RDKit parses repeated 60 times per trunk, and it dominated the sweep (6 measured cells in
    10 minutes, extrapolating to ~50 hours). Both are functions of the trunk and the endpoint alone.
    """

    Zc_train: np.ndarray  # column-centred train embeddings
    descriptors: np.ndarray  # (N, k) the Tier-A scalar descriptors
    descriptor_names: list[str]


def build_context(model, endpoint, encoder: str, device: str) -> DesignContext:
    from ..auxtasks.tier_a_computable import _SCALARS, _per_molecule

    Z = train_embeddings(model, endpoint, encoder, device)
    Zc = Z - Z.mean(axis=0, keepdims=True) if len(Z) else Z
    names = list(_SCALARS)
    cols = [_per_molecule(endpoint.smiles, _SCALARS[n][0]) for n in names]
    return DesignContext(Zc_train=Zc, descriptors=np.stack(cols, axis=1), descriptor_names=names)


def h_representation(model, task, endpoint, encoder: str, device: str, ctx=None) -> float:
    """``h_rep = cos(Z_cᵀ y_c, Z_cᵀ t_c)`` on column-centred train embeddings.

    Centring matches the intercept the ridge heads carry, so this is the honest α → ∞ limit of
    `cos(w_main, w_aux)` rather than an uncentred approximation of it.

    Caveat for reading the sweep: this statistic degenerates when the trunk Jacobian is near
    rank-1 — the condition `CLAUDE.md` §6 flags as device- and width-sensitive. On a 240-molecule
    synthetic trunk it returned ≈ −1.0 for *every* task, informative or not, which is a property of
    the trunk rather than of any target.
    """
    t = _scalar_targets(task)
    if t is None:
        return float("nan")
    Zc = ctx.Zc_train if ctx is not None else None
    if Zc is None:
        Z = train_embeddings(model, endpoint, encoder, device)
        Zc = Z - Z.mean(axis=0, keepdims=True) if len(Z) else Z
    if len(Zc) == 0:
        return float("nan")
    tr = endpoint.train
    y = np.asarray(endpoint.y, dtype=np.float64)[tr]
    return _cos(Zc.T @ (y - y.mean()), Zc.T @ (t[tr] - t[tr].mean()))


def _descriptor_basis(endpoint, exclude, ctx=None) -> tuple[np.ndarray, list[str]]:
    """The Tier-A scalar descriptors as a design matrix, minus `exclude`.

    Used to ask whether a target carries information about the label that the *other* computable
    descriptors do not already carry — a task that is merely a proxy for `clogp` should not be
    credited twice.
    """
    drop = {exclude} if isinstance(exclude, str) else set(exclude)
    if ctx is not None:
        keep = [i for i, n in enumerate(ctx.descriptor_names) if n not in drop]
        return ctx.descriptors[:, keep], [ctx.descriptor_names[i] for i in keep]

    from ..auxtasks.tier_a_computable import _SCALARS, _per_molecule

    names = [n for n in _SCALARS if n not in drop]
    cols = [_per_molecule(endpoint.smiles, _SCALARS[n][0]) for n in names]
    return np.stack(cols, axis=1), names


def _residualize(v: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Residual of `v` after least-squares regression on `X` (intercept included)."""
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    coef, *_ = np.linalg.lstsq(Xb, v, rcond=None)
    return v - Xb @ coef


def target_stats(task, endpoint, ctx=None) -> dict:
    """The label-side factors: informativeness (F1), unique informativeness, and shift (F3).

    All three are computable in the deployment condition — F1 needs the **train** labels, which a
    deployed model has; F3 needs no labels at all, only unlabeled test molecules. Nothing here reads
    `y[test]`.
    """
    t = _scalar_targets(task)
    if t is None:
        return {
            "corr_train_pearson": float("nan"),
            "corr_train_spearman": float("nan"),
            "partial_corr_train": float("nan"),
            "target_shift": float("nan"),
            "target_shift_abs": float("nan"),
        }
    tr, te = endpoint.train, endpoint.test
    y = np.asarray(endpoint.y, dtype=np.float64)
    c = corr_pair(t[tr], y[tr])

    # F1', unique information: partial correlation after the other Tier-A descriptors.
    try:
        drop = {task.name, *getattr(task, "basis_exclude", ())}
        X, _ = _descriptor_basis(endpoint, exclude=drop, ctx=ctx)
        Xtr = X[tr]
        partial = corr_pair(_residualize(t[tr], Xtr), _residualize(y[tr], Xtr))["pearson"]
    except Exception:
        partial = float("nan")

    # F3, label-free: how far the test fold has moved along this target's own axis, in train-fold
    # standard deviations. Phase 1 conjectured that shift *direction* matters more than shift
    # magnitude (umap is more shifted than mw, yet mw gave clogp the larger alignment); this is the
    # quantity that conjecture is about, and it was never measured.
    sd = float(t[tr].std())
    shift = float((t[te].mean() - t[tr].mean()) / sd) if sd > EPS else float("nan")

    return {
        "corr_train_pearson": c["pearson"],
        "corr_train_spearman": c["spearman"],
        "partial_corr_train": float(partial),
        "target_shift": shift,
        "target_shift_abs": abs(shift) if np.isfinite(shift) else float("nan"),
    }


def design_predictors(
    model, task, endpoint, encoder: str, device: str, *, exact_metric_rows=None, ctx=None
) -> dict:
    """Every a-priori predictor for one (trunk, aux task) pair.

    Deliberately returns all candidate forms rather than a single score. Which combination predicts
    the measured alignment is Phase 2a's question, answered on the records with clustered statistics
    — hardcoding a winner here would decide it by assertion.

    `exact_metric_rows` opts into the expensive `h_closed` identity check; leave it None in sweeps.
    """
    out: dict = {
        "h_euclid": float("nan"),
        "h_closed": float("nan"),
        "w_cos_norm_ratio": float("nan"),
    }

    hv = head_vectors(model, task.name)
    if hv is not None:
        w_main, w_aux = hv
        out["h_euclid"] = _cos(w_main, w_aux)
        nm, na = float(np.linalg.norm(w_main)), float(np.linalg.norm(w_aux))
        out["w_cos_norm_ratio"] = na / nm if nm > EPS else float("nan")
        if exact_metric_rows is not None:
            M = trunk_metric(model, endpoint, exact_metric_rows, encoder, device)
            out["h_closed"] = mahalanobis_cosine(w_main, w_aux, M)

    out["h_rep"] = h_representation(model, task, endpoint, encoder, device, ctx=ctx)
    out.update(target_stats(task, endpoint, ctx=ctx))
    return out


# Candidate score forms. `h_*` predicts the geometry factor, `rho_*` the residual-sign factor, and
# their product predicts the signed cosine, because `cos = rho_sign · h` exactly. Each form is
# scored on the records; none is privileged here.
SCORE_FORMS = {
    "euclid_corr": ("h_euclid", "corr_train_pearson"),
    "euclid_partial": ("h_euclid", "partial_corr_train"),
    "rep_corr": ("h_rep", "corr_train_pearson"),
    "rep_partial": ("h_rep", "partial_corr_train"),
}


def design_score(preds: dict, form: str = "euclid_corr", *, use_shift: bool = False) -> float:
    """Predicted signed cosine for one candidate form.

    `use_shift` multiplies in F3, the label-free shift along the target's axis, squashed through
    `tanh` so an extreme fold cannot dominate the ranking by magnitude alone.
    """
    if form not in SCORE_FORMS:
        raise ValueError(f"unknown score form {form!r}; have {sorted(SCORE_FORMS)}")
    h_key, rho_key = SCORE_FORMS[form]
    h, rho = preds.get(h_key, np.nan), preds.get(rho_key, np.nan)
    score = float(h) * float(rho)
    if use_shift:
        d = preds.get("target_shift", np.nan)
        score *= float(np.tanh(abs(d))) if np.isfinite(d) else np.nan
    return score
