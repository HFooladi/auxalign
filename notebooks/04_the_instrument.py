# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: auxalign (.venv)
#     language: python
#     name: auxalign
# ---

# %% [markdown]
# # 04 — The instrument: what "alignment" actually measures
#
# Third in the decision-audit series (`02_data_and_splits.py`, `03_training_and_heads.py`).
#
# Notebook 03 ended with a warning: an alignment number is meaningless without knowing which head
# regime produced it. This notebook is about the measurement itself — what is computed, what is
# *verified* rather than assumed, and the four decisions that determine whether the number means
# anything.
#
# | § | Decision | If you choose otherwise |
# |---|---|---|
# | 2 | Verify the identity numerically, every run | The theory becomes an assumption |
# | 3 | Probe in `eval_mode` | Dropout noise, and $h$ misses its closed form by up to **0.67** |
# | 4 | Measurement never mutates state | Probing changes the run it is probing |
# | 5 | Report **three** levels, never one | (a) and (b) are different numbers; only (c) is ground truth |
#
# §5 is the one that matters most for reading the paper, and the one most often skipped in this
# literature.
#
# Runs on CPU in ~2 minutes.

# %%
from __future__ import annotations

import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")

from auxalign.auxtasks import registry
from auxalign.batching import make_batch
from auxalign.data.loaders import load_endpoint
from auxalign.measure.alignment import batch_alignment, probe_samples, sample_alignment, summarize
from auxalign.measure.design import h_closed
from auxalign.measure.grads import (
    cosine,
    flat_grad,
    grads_unchanged,
    snapshot_grads,
    temporarily_require_grad,
)
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, finalize_aux_tasks, fit_aux_heads, train_model
from auxalign.ttt.adapt import TTTConfig, instance_ttt
from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size

C = apply_publication_style(context="notebook")
DEV = "cpu"
TASKS = ["clogp", "mw", "null_random", "oracle_label", "oracle_residual"]

ep = load_endpoint("caco2_wang", split="scaffold", seed=0)
tasks = [registry.get(t) for t in TASKS]
for t in tasks:
    t.fit(ep, "mlp")
model = build_model("mlp", tasks, in_dim=ep.n_features, hidden=512, seed=0)
cfg = TrainConfig(device=DEV, seed=0, epochs=60, patience=12)  # refit_main_head=True by default now
train_model(ep, model, tasks, encoder="mlp", cfg=cfg)
fit_aux_heads(model, tasks, ep, cfg, "mlp")
finalize_aux_tasks(model, tasks, ep, cfg, "mlp")
print(f"trunk trained, both heads calibrated; {sum(p.numel() for p in model.trunk_params):,} "
      "trunk parameters")

# %% [markdown]
# ## 1. What is being measured, and why it needs only two backward passes
#
# TTT descends $\mathcal{L}_{\text{aux}}$ and hopes $\mathcal{L}_{\text{main}}$ falls too. Whether it
# does is governed, to first order, by the angle between the two gradients.
#
# For an MSE main loss $\mathcal{L}_{\text{main}} = (\hat y - y)^2$ we have
# $\nabla_\theta \mathcal{L}_{\text{main}} = 2 r_{\text{main}} \nabla_\theta \hat y$. The scalar
# $2r_{\text{main}}$ cannot rotate a vector, only scale and possibly flip it — so
#
# $$\cos(\nabla\mathcal{L}_{\text{main}}, \nabla\mathcal{L}_{\text{aux}}) \;\equiv\;
#   \mathrm{sign}(r_{\text{main}})\cdot \underbrace{\cos(\nabla\hat y,
#   \nabla\mathcal{L}_{\text{aux}})}_{g}$$
#
# and when the auxiliary task is additionally a **scalar MSE regression**,
# $\nabla\mathcal{L}_{\text{aux}} = 2 r_{\text{aux}} \nabla \hat z$, so $g$ splits again:
#
# $$\cos \;\equiv\; \mathrm{sign}(r_{\text{main}})\cdot\mathrm{sign}(r_{\text{aux}})\cdot
#   \underbrace{\cos(\nabla\hat y, \nabla\hat z)}_{h}$$
#
# Three named quantities come out, and they answer different questions:
#
# | | what it is | depends on |
# |---|---|---|
# | $h$ | pure Jacobian geometry | trunk **and** aux head — label-free, target-free |
# | $\rho_{\mathrm{sign}}$ | $\mathrm{mean}(\mathrm{sign}(r_{\text{main}})\,\mathrm{sign}(r_{\text{aux}}))$ | the aux **task** — the shift mechanism |
# | $\mathrm{gate}$ | $\mathrm{sign}(r_{\text{aux}})\cdot h$ | **computable at test time** — the deployable candidate |
#
# The practical payoff is that $\nabla\hat z$ never has to be computed: $h$ is recovered
# *algebraically* as $\mathrm{sign}(r_{\text{aux}})\cdot g$. Two backward passes per molecule, not
# three.

# %% [markdown]
# ## 2. Decision — verify the identity numerically rather than trusting the algebra
#
# The algebra above is correct on paper. Whether the *code* implements it is a separate question, and
# one that batching, dropout, head wiring or a target sign can silently break. So it is checked, in
# float64, at a tolerance a nearly-right implementation would fail.

# %%
task = next(t for t in tasks if t.name == "clogp")
params = [p for _, p in model.named_trunk_params]
model_f64 = model.double()

rows_check = [int(i) for i in ep.test[:8]]
worst = 0.0
print(f"{'row':>5s}{'cos direct':>13s}{'s_main*s_aux*h':>17s}{'|diff|':>12s}")
for i in rows_check:
    batch = make_batch(ep, [i], "mlp", DEV, dtype=torch.float64)
    with temporarily_require_grad(params):
        y_hat = model_f64.forward_main(batch.inp)
        g_yhat = flat_grad(y_hat.sum(), params)
        out = model_f64.aux_heads and task.loss(model_f64, batch)
        g_aux = flat_grad(out.loss, params, retain_graph=True)
        z_hat = out.pred.reshape(-1)[0]
        g_zhat = flat_grad(z_hat, params)
        r_main = float((y_hat - batch.y)[0].detach())
        r_aux = float(task.residual(out).reshape(-1)[0].detach())
    if abs(r_main) < 1e-8 or abs(r_aux) < 1e-8:
        continue
    cos_direct = cosine(2.0 * r_main * g_yhat, g_aux)   # the honest, three-pass computation
    predicted = np.sign(r_main) * np.sign(r_aux) * cosine(g_yhat, g_zhat)
    worst = max(worst, abs(cos_direct - predicted))
    print(f"{i:>5d}{cos_direct:>13.9f}{predicted:>17.9f}{abs(cos_direct - predicted):>12.2e}")
model_f64 = model.float()
print(f"\nworst disagreement over {len(rows_check)} molecules: {worst:.2e}")
print("The test suite pins this at 1e-12 in float64 (tests/test_identity.py).")

# %% [markdown]
# ### 2a. $h$ has a closed form, and that is checkable too
#
# For linear heads $\nabla_\theta \hat y = J^\top w_{\text{main}}$ and
# $\nabla_\theta \hat z = J^\top w_{\text{aux}}$, so
#
# $$h \;=\; \cos(J^\top w_{\text{main}},\, J^\top w_{\text{aux}}) \;=\; \cos_M(w_{\text{main}},
# w_{\text{aux}}), \qquad M := J J^\top$$
#
# a **Mahalanobis cosine between the two head vectors under a metric supplied by the trunk**. `M` is
# `hidden × hidden`, and `M v` costs two backward passes rather than materialising `J`.
#
# This is not decoration. It is why the decomposition is checkable rather than assumed, and it is
# what shows that $h$ **is** task-dependent — `w_aux` is the task's own vector, so $h$ varies across
# tasks on a fixed trunk.

# %% [markdown]
# The comparison has to be made **per molecule**. `M = J J^\top` is built from the Jacobian at a
# given input, so `h_closed` over 80 rows is the geometry of the *pooled* Jacobian — a different
# quantity from the average of 80 single-molecule $h$ values. Comparing those two is an easy mistake
# and it makes the check look like it fails by ~0.02 when in fact it holds to 1e-15.

# %%
print(f"{'task':<16s}{'row':>6s}{'h (backward pass)':>20s}{'h_closed (Mahalanobis)':>24s}{'|diff|':>10s}")
worst_h = 0.0
for t in tasks:
    if not t.scalar_mse:
        continue
    for i in [int(x) for x in ep.test[:3]]:
        rec = sample_alignment(model, t, ep, i, "mlp", DEV)
        clo = h_closed(model, t, ep, np.array([i]), "mlp", DEV)
        worst_h = max(worst_h, abs(abs(rec["h"]) - abs(clo)))
        print(f"{t.name:<16s}{i:>6d}{rec['h']:>20.9f}{clo:>24.9f}{abs(abs(rec['h']) - abs(clo)):>10.2e}")
print(f"\nworst |diff| = {worst_h:.2e}   (the sweep-wide gate holds this to 9.4e-08 over 1020 cells)")
print("`h` differs across tasks on ONE trunk — it is not a property of the trunk alone.")

# %% [markdown]
# ## 3. Decision — probe in `eval_mode`
#
# The trunk has dropout. If the model is left in training mode, every backward pass sees a different
# random mask, so $\nabla\hat y$ and $\nabla\hat z$ are taken through *different networks*.
#
# Nothing errors. The number is just wrong, and nothing in the record marks it as wrong.

# %%
from auxalign.measure.grads import eval_mode  # noqa: E402

t = next(x for x in tasks if x.name == "clogp")
rows_d = [int(i) for i in ep.test[:60]]


def h_manual(i, train_mode: bool):
    """Per-molecule h computed with the model in train or eval mode."""
    batch = make_batch(ep, [i], "mlp", DEV)
    model.train(train_mode)
    with temporarily_require_grad(params):
        y_hat = model.forward_main(batch.inp)
        g_y = flat_grad(y_hat.sum(), params)
        o = t.loss(model, batch)
        g_a = flat_grad(o.loss, params, retain_graph=True)
        r_a = float(t.residual(o).reshape(-1)[0].detach())
    model.eval()
    return np.sign(r_a) * cosine(g_y, g_a)


truth = np.array([h_closed(model, t, ep, np.array([i]), "mlp", DEV) for i in rows_d])
h_eval = np.array([h_manual(i, False) for i in rows_d])
h_train = np.array([h_manual(i, True) for i in rows_d])

print(f"eval  mode: max |h - h_closed| = {np.abs(h_eval - truth).max():.2e}")
print(f"TRAIN mode: max |h - h_closed| = {np.abs(h_train - truth).max():.2e}")
print(f"            median |error|     = {np.median(np.abs(h_train - truth)):.4f}")

# %%
fig, ax = plt.subplots(figsize=figure_size(width="two-thirds", aspect=0.55))
lim = float(max(np.abs(truth).max(), np.abs(h_train).max())) * 1.15
ax.plot([-lim, lim], [-lim, lim], color=NEUTRAL, lw=1.2, ls="--", zorder=1,
        label="exact agreement")
ax.scatter(truth, h_eval, s=30, color=CATEGORICAL_COLORS[2], zorder=3,
           label=f"eval mode (max err {np.abs(h_eval - truth).max():.1e})")
ax.scatter(truth, h_train, s=30, color=CATEGORICAL_COLORS[1], alpha=0.8, zorder=2,
           label=f"train mode, dropout live (max err {np.abs(h_train - truth).max():.2f})")
ax.set_xlabel(r"$h$ from the closed form $\cos_M(w_{main}, w_{aux})$")
ax.set_ylabel(r"$h$ from two backward passes")
ax.set_xlim(-lim, lim)
ax.set_ylim(-lim, lim)
ax.set_title("Dropout does not add noise to the measurement — it replaces it", loc="left")
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# The eval-mode points lie **on** the identity line — the two-backward-pass measurement and the
# closed form agree to machine precision, per molecule. The train-mode points scatter off it, because
# each molecule's two gradients were taken through different sub-networks.
#
# > **Recorded consequence:** with dropout live, $h$ missed its closed form by up to **0.67** — on a
# > quantity bounded in $[-1, 1]$. `eval_mode` is therefore applied inside `sample_alignment` itself,
# > not left to the caller, because a caller who forgets gets a plausible-looking number.

# %% [markdown]
# ## 4. Decision — measurement never mutates state
#
# Gradients are read with `torch.autograd.grad`, never `.backward()`, so `.grad` buffers and
# optimizer state are untouched. The measurement RNG is a fixed `default_rng(12345)`.
#
# This is what makes it safe to probe *inside* a training loop: probing cannot change the run it is
# probing.

# %%
# Give the model non-trivial .grad buffers, as a mid-training model would have.
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
b = make_batch(ep, [int(i) for i in ep.train[:32]], "mlp", DEV)
((model.forward_main(b.inp) - b.y) ** 2).mean().backward()
before = snapshot_grads(model)
n_with_grad = sum(1 for v in before.values() if v is not None)

_ = probe_samples(model, task, ep, "mlp", DEV, cap=40)
_ = batch_alignment(model, task, ep, np.asarray(ep.test[:64], dtype=int), "mlp", DEV)

print(f"parameters carrying a .grad buffer: {n_with_grad}")
print(f"unchanged after probing:            {grads_unchanged(model, before)}")
opt.zero_grad(set_to_none=True)

r1 = summarize(probe_samples(model, task, ep, "mlp", DEV, cap=40))["mean_cosine"]
r2 = summarize(probe_samples(model, task, ep, "mlp", DEV, cap=40))["mean_cosine"]
print(f"probe twice, identical result:      {r1 == r2}  ({r1:.9f})")

# %% [markdown]
# ## 5. Decision — report **three** measurement levels, never one
#
# This is the most important section in the notebook. There are three different things that could be
# called "does the auxiliary task help", they are **not** the same number, and reporting one as if it
# were another is how the earlier projects convinced themselves too early.
#
# | level | quantity | governs |
# |---|---|---|
# | (a) | per-sample $\cos(\nabla\mathcal{L}_{\text{main}}, \nabla\mathcal{L}_{\text{aux}})$ | instance-TTT |
# | (b) | $\cos(\sum_i \nabla\mathcal{L}_{\text{main},i}, \sum_i \nabla\mathcal{L}_{\text{aux},i})$ | batch-TTT |
# | (c) | realized $\Delta$MAE after $K$ real TTT steps | **ground truth** |
#
# ### 5a. (b) is not the mean of (a)

# %%
rows_b = np.asarray(ep.test, dtype=int)
per_sample = probe_samples(model, task, ep, "mlp", DEV, cap=len(rows_b))
mean_a = float(np.nanmean([r["cos_full"] for r in per_sample]))
level_b = batch_alignment(model, task, ep, rows_b, "mlp", DEV)["cos_batch"]
print(f"level (a), mean of per-sample cosines : {mean_a:+.4f}")
print(f"level (b), cosine of summed gradients : {level_b:+.4f}")
print(f"ratio                                 : {level_b / mean_a:.2f}x")

# %% [markdown]
# They differ, and they differ *systematically*: summing first lets coherent directions reinforce
# while averaging cosines washes that out. A test pins that these are computed differently, because
# the temptation to reuse one for the other is real.
#
# ### 5b. A small-batch cosine cannot resolve the effects under study
#
# Level (b) is estimated from a finite batch, and the estimate is noisy. The question is whether that
# noise is small compared with the effects being measured — which run from 0.001 to 0.05.

# %%
# The test fold holds only 91 molecules, so a batch-size sweep on it saturates immediately. This is
# a property of the *estimator*, not of the shift, so it is measured on the larger training fold.
pool = np.asarray(ep.train, dtype=int)
sizes = [8, 16, 32, 64, 128, 256, 512, len(pool)]
rng = np.random.default_rng(0)
cos_by_size, err_by_size = [], []
full_pool = batch_alignment(model, task, ep, pool, "mlp", DEV)["cos_batch"]
for s in sizes:
    reps = [
        batch_alignment(model, task, ep, rng.choice(pool, min(s, len(pool)), replace=False),
                        "mlp", DEV)["cos_batch"]
        for _ in range(6)
    ]
    cos_by_size.append(np.mean(reps))
    err_by_size.append(np.std(reps))
    print(f"  batch {s:>4d}: cos_batch = {np.mean(reps):+.4f} ± {np.std(reps):.4f}")
print(f"\n  whole {len(pool)}-molecule pool: {full_pool:+.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.38))
axes[0].errorbar(sizes, cos_by_size, yerr=err_by_size, fmt="o-", lw=2, ms=5,
                 color=CATEGORICAL_COLORS[0], capsize=3, label="level (b), batch cosine")
axes[0].axhline(full_pool, color=NEUTRAL, lw=1.4, ls=":",
                label=f"whole pool ({full_pool:+.3f})")
axes[0].set_xscale("log")
axes[0].set_xlabel("molecules in the batch (training fold)")
axes[0].set_ylabel("cosine")
axes[0].set_title("(b): the estimate is noisy at small batch and converges with size",
                  loc="left", fontsize=9)
axes[0].legend(frameon=False, fontsize=7)

cosv = np.array([r["cos_full"] for r in per_sample], dtype=float)
axes[1].hist(cosv[np.isfinite(cosv)], bins=40, color=CATEGORICAL_COLORS[3])
axes[1].axvline(mean_a, color=CATEGORICAL_COLORS[1], lw=1.8,
                label=f"mean (a) = {mean_a:+.3f}")
axes[1].axvline(level_b, color=CATEGORICAL_COLORS[0], lw=1.8, ls="--",
                label=f"(b) = {level_b:+.3f}")
axes[1].set_xlabel(r"per-molecule $\cos(\nabla L_{main}, \nabla L_{aux})$")
axes[1].set_ylabel("molecules")
axes[1].set_title("the per-molecule distribution the means come from", loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=7)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# It is not. At batch 16–64 the run-to-run spread is **±0.015 to ±0.026** around a pool value of
# +0.0005, and individual estimates land on either side of zero. Those error bars are as large as
# most of the effects this project reports. A level-(b) number from a small batch is therefore not
# evidence of anything, and it is not comparable across runs with different batch sizes.
#
# > **Related, and separately recorded:** minibatch noise also *biases* cosines toward zero — a
# > sibling project measured a graph encoder at 0.040 with batch 64 against 0.114 with batch 512.
# > This cell shows the variance half of the problem, on a training fold whose pooled alignment is
# > genuinely ≈ 0; it does not reproduce the bias half, which needs a setting with a large true
# > effect.
#
# ### 5c. And neither of them is the ground truth
#
# Levels (a) and (b) are *proxies*. What actually matters is whether error goes down after real
# adaptation steps. A predecessor project measured Spearman(alignment, $\Delta$MAE) $\approx -0.4$ —
# real, but far from determinative.
#
# So the project measures (c) directly, and the paper's headline uses **only** (c).

# %%
ttt_cfg = TTTConfig(steps=10, lr=1e-3, device=DEV)
res_c = instance_ttt(model, task, ep, rows_b[:120], "mlp", ttt_cfg)
delta = np.asarray(res_c["per_molecule_delta"], dtype=float)
cos_c = np.array([per_sample[list(rows_b).index(i)]["cos_full"] for i in res_c["rows"]], dtype=float)
ok = np.isfinite(cos_c) & np.isfinite(delta)
from scipy.stats import spearmanr  # noqa: E402

rho = spearmanr(cos_c[ok], delta[ok]).statistic
print(f"level (c): delta_mae = {res_c['delta_mae']:+.5f}, {100*res_c['frac_helped']:.0f}% helped")
print(f"Spearman(level (a) cosine, per-molecule delta) = {rho:+.3f}")

# %%
gate = np.array(
    [per_sample[list(rows_b).index(i)]["s_aux"] * per_sample[list(rows_b).index(i)]["h"]
     for i in res_c["rows"]], dtype=float
)
okg = np.isfinite(gate) & np.isfinite(delta)
rho_gate = spearmanr(gate[okg], delta[okg]).statistic

fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.40), sharey=True)
for ax_, xv, lab, r_, col in [
    (axes[0], cos_c[ok], r"level (a) cosine  —  needs the label", rho, CATEGORICAL_COLORS[0]),
    (axes[1], gate[okg], r"gate $= \mathrm{sign}(r_{aux})\cdot h$  —  label-free", rho_gate,
     CATEGORICAL_COLORS[1]),
]:
    d_ = delta[ok] if ax_ is axes[0] else delta[okg]
    ax_.axhline(0, color=NEUTRAL, lw=1.0)
    ax_.axvline(0, color=NEUTRAL, lw=1.0)
    ax_.scatter(xv, d_, s=22, color=col, alpha=0.75)
    ax_.set_xlabel(lab)
    ax_.set_title(rf"Spearman $= {r_:+.3f}$", loc="left", fontsize=9)
    ax_.spines[["top", "right"]].set_visible(False)
    ax_.grid(alpha=0.25)
axes[0].set_ylabel(r"realized per-molecule $\Delta$MAE (negative = helped)")
# Centred, not flush-left: a left-anchored suptitle sits at the same x as the rotated
# y-axis label and the two cross.
fig.suptitle("Level (a) predicts the outcome well — its label-free half does not", fontsize=10)
fig.tight_layout()
plt.show()
print(f"the predictive power sits in sign(r_main), which is exactly what is unavailable at test time")

# %% [markdown]
# ### 5d. The $K = 0$ invariant
#
# Before believing any level-(c) number, one thing must hold exactly: **zero adaptation steps must
# change nothing**. Not approximately — bitwise.

# %%
zero = instance_ttt(model, task, ep, rows_b[:60], "mlp", TTTConfig(steps=0, lr=1e-3, device=DEV))
print(f"K=0: delta_mae = {zero['delta_mae']!r}")
print(f"     exactly zero: {zero['delta_mae'] == 0.0}")
print(f"     max |per-molecule delta| = {np.abs(np.asarray(zero['per_molecule_delta'])).max()!r}")

# %% [markdown]
# > **Why this is worth a test of its own.** A predecessor could only assert ~1e-4 here, because its
# > encoder carried unpinned random buffers that perturbed every prediction even at zero steps. Once
# > that is true, *"the predictions changed, therefore adaptation happened"* becomes unfalsifiable.
# > Our encoders have no such buffer, so the exact invariant is available — and it is pinned as
# > test 12.
#
# ## 6. The controls, in one place
#
# Nothing above is interpretable without knowing where zero and one are.

# %%
print(f"{'control':<18s}{'mean cos':>11s}{'mean |h|':>11s}   must be")
for name, expect in [("null_random", "cos ~ 0  (the floor)"),
                     ("oracle_label", "|h| = 1  (the ceiling)"),
                     ("oracle_residual", "the headroom bound")]:
    t_ = next(x for x in tasks if x.name == name)
    s = summarize(probe_samples(model, t_, ep, "mlp", DEV, cap=100))
    print(f"{name:<18s}{s['mean_cosine']:>11.4f}{abs(s['mean_h']):>11.4f}   {expect}")

# %% [markdown]
# `oracle_label` reading exactly 1 is the end-to-end wiring check: targets, batching, head fitting and
# gradient extraction all have to be right for it to land there. Notebook 03 §3 showed it reads ~0.2
# when the heads are uncalibrated — so this single number covers a lot of ground.
#
# ## 7. What this stage hands downstream
#
# | Decision | Counterfactual | Measured consequence |
# |---|---|---|
# | verify the identity each run | trust the algebra | a wiring bug becomes a "finding" |
# | probe in `eval_mode` | leave the model in train mode | $h$ misses its closed form by up to 0.67 |
# | `autograd.grad`, fixed RNG | `.backward()` | probing perturbs the run being probed |
# | report (a), (b) **and** (c) | report whichever is largest | (b)/(a) differ by a factor here; only (c) is ground truth |
# | assert $K=0 \Rightarrow \Delta = 0$ exactly | tolerate ~1e-4 | "predictions changed" becomes unfalsifiable |
#
# > The single sentence to carry forward: **alignment is a proxy, and the paper's headline does not
# > use it.** The capture-versus-correlation result is measured entirely at level (c).
#
# **Next:** `05_test_time_training.py` — what actually happens during adaptation, why the main head
# is frozen, and where the over-adaptation cliff is.
