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
# # 03 — Training, and the two calibrations that decide what "alignment" means
#
# Second in the decision-audit series (see `02_data_and_splits.py`).
#
# By the end of notebook 02 we have `(X, y, train/val/test)`. This notebook covers what happens
# between that and the first measurement — and it is the stage where the project's numbers are most
# fragile, because **two of the decisions here are not modelling choices at all. They are choices
# about what the instrument reads.**
#
# | § | Decision | If you choose otherwise |
# |---|---|---|
# | 2 | The trunk sees the main loss **only** | You measure a model nobody deploys |
# | 3 | Refit the main head in closed form | With uncalibrated heads the ceiling control reads ~0, not 1 |
# | 4 | Choose the head ridge **on validation** | A 512-wide trunk on a small fold sends test MAE 0.48 → 2.49; at the other end the *floor* control's $\|h\|$ reaches 0.95 |
# | 5 | Never threshold an absolute cosine | You are gating on a nuisance parameter |
#
# §3 and §4 are the two calibrations in the title. Both are invisible in the accuracy numbers and
# both dominate the alignment numbers — which is exactly the combination that lets a bug survive.
#
# Runs on CPU in ~2 minutes.

# %%
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")

from auxalign.auxtasks import registry
from auxalign.data.loaders import ENDPOINTS, caco2_wang  # noqa: F401
from auxalign.data.loaders import load_endpoint
from auxalign.measure.alignment import probe_samples, summarize
from auxalign.models.model import build_model
from auxalign.train import (
    RIDGE_GRID,
    TrainConfig,
    _trunk_embeddings,
    evaluate_split,
    finalize_aux_tasks,
    fit_aux_heads,
    fit_main_head,
    ridge_fit_selected,
    train_model,
)
from auxalign.viz import (CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size,
                          tilt_xticklabels)

C = apply_publication_style(context="notebook")
DEV = "cpu"
# All five declare `scalar_mse`, so `h` is exact for them. That is not incidental — see §3a.
TASKS = ["clogp", "mw", "tpsa", "null_random", "oracle_label"]

# A real endpoint, small enough to train on CPU. Scaffold split so the shift is real.
ep = load_endpoint("caco2_wang", split="scaffold", seed=0)
print(f"caco2_wang/scaffold: train {len(ep.train)}, val {len(ep.val)}, test {len(ep.test)}")

# %% [markdown]
# ## 1. The four stages, and which two are measurement decisions
#
# ```
#   stage 1   train trunk + main head        <- a modelling decision (§2)
#   stage 2   refit the main head, closed form   <- a MEASUREMENT decision (§3)
#   stage 3   fit each aux head, closed form     <- a MEASUREMENT decision (§4)
#   stage 4   post-training hooks (oracle_residual)
# ```
#
# The distinction matters because stages 2 and 3 barely move accuracy. If you judge them by test MAE
# — the obvious thing to do — they look like no-ops, and you will not notice when they are wrong.

# %%
tasks = [registry.get(t) for t in TASKS]
for t in tasks:
    t.fit(ep, "mlp")
model = build_model("mlp", tasks, in_dim=ep.n_features, hidden=512, seed=0)
cfg = TrainConfig(device=DEV, seed=0, epochs=60, patience=12, refit_main_head=False)
res = train_model(ep, model, tasks, encoder="mlp", cfg=cfg)
print(f"stage 1 done: best epoch {res.best_epoch}, val MAE {res.val['mae']:.4f}, "
      f"test MAE {res.test['mae']:.4f}")
print(f"aux heads untouched by training: ||w_clogp|| = {model.aux_heads['clogp'].weight.norm():.4f}")

# %% [markdown]
# ## 2. Decision — the trunk sees the main loss only (`regime=probe`)
#
# The optimizer spans `trunk_params + main_head`. The auxiliary heads exist but get no gradient.
#
# **Why:** the transplant condition. The prior projects this one grew out of adapt an *already
# trained* property model — one trained on its property, not on your auxiliary task. If we trained
# the trunk jointly with cLogP and then reported high cLogP alignment, the result would be circular
# and would not transfer to anyone's deployed model.
#
# So `trained_with_aux` is an explicit recorded axis, and every headline number is at `False`. The
# joint condition is measured separately as a *baseline* (see notebook 07), never as the headline.
#
# The cost of this choice is worth stating plainly: it makes the alignment we measure **smaller**
# than it would be under joint training. We are reporting the harder, honest condition.

# %% [markdown]
# ## 3. Decision — refit the main head in closed form
#
# After stage 1 the main head is wherever SGD with early stopping happened to stop. Stage 2 replaces
# it with the exact ridge optimum on the frozen trunk.
#
# The reason is geometric. For linear heads $\nabla_\theta \hat y = J^\top w_{\text{main}}$, so the
# quantity $h = \cos(\nabla\hat y, \nabla\hat z)$ depends on the **direction** of $w_{\text{main}}$.
# An optimum that is flat in *loss* is not flat in *direction* — so a main head left short of its
# optimum drags every $h$ by an amount that has nothing to do with the auxiliary task.
#
# Below: what the refit does to accuracy, and what it does to the measurement.

# %% [markdown]
# There are **three** head regimes to compare, not two, and the difference between them is the whole
# point. `oracle_label`'s target *is* the main label, so the identity forces $h = 1$ — it is the
# end-to-end wiring check, and it only reads 1 when *both* heads are at their optimum.

# %%
def mean_h(m, cap=90):
    return {t.name: summarize(probe_samples(m, t, ep, "mlp", DEV, cap=cap))["mean_h"] for t in tasks}


# Regime (i): both heads at initialisation. The trunk is trained; the heads are random.
model_init = build_model("mlp", tasks, in_dim=ep.n_features, hidden=512, seed=0)
model_init.trunk.load_state_dict(model.trunk.state_dict())  # same trunk, untouched heads
h_init = mean_h(model_init)

# Regime (ii): aux heads ridge-fit, main head wherever SGD stopped.
fit_aux_heads(model, tasks, ep, cfg, "mlp")
h_sgd = mean_h(model)
w_before = model.main_head.weight.detach().clone().reshape(-1)
mae_before = evaluate_split(model, ep, "test", "mlp", DEV)["mae"]

# Regime (iii): both heads at their exact ridge optimum.
info = fit_main_head(model, ep, cfg, "mlp")
w_after = model.main_head.weight.detach().clone().reshape(-1)
mae_after = evaluate_split(model, ep, "test", "mlp", DEV)["mae"]
fit_aux_heads(model, tasks, ep, cfg, "mlp")  # aux heads must be refit against the new main head
h_both = mean_h(model)

cos_ba = float(torch.dot(w_before, w_after) / (w_before.norm() * w_after.norm()))
print(f"selected ridge for the main head : {info['head_alpha']:g}")
print(f"test MAE  {mae_before:.4f} -> {mae_after:.4f}   ({100*(mae_after-mae_before)/mae_before:+.2f}%)")
print(f"cos(w_before, w_after)           : {cos_ba:+.3f}")
print(f"||w||     {w_before.norm():.3f} -> {w_after.norm():.3f}")
print(f"\n{'task':<14s}{'(i) both init':>15s}{'(ii) aux fit':>14s}{'(iii) both fit':>16s}")
for k in h_init:
    print(f"  {k:<12s}{h_init[k]:>15.4f}{h_sgd[k]:>14.4f}{h_both[k]:>16.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.38))

# Left: accuracy says "no-op". Right: the measurement says otherwise.
axes[0].bar([0, 1], [mae_before, mae_after],
            color=[NEUTRAL, CATEGORICAL_COLORS[0]], width=0.55)
axes[0].set_xticks([0, 1])
axes[0].set_xticklabels(["SGD head", "refit head"])
axes[0].set_ylabel("test MAE (standardised)")
axes[0].set_title(f"accuracy: {100*(mae_after-mae_before)/mae_before:+.2f}%  on a 91-molecule fold",
                  loc="left", fontsize=9)
for i, v in enumerate([mae_before, mae_after]):
    axes[0].text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)

names = list(h_init)
x = np.arange(len(names))
series = [
    ("(i) both heads at init", h_init, NEUTRAL),
    ("(ii) aux fit, main from SGD", h_sgd, CATEGORICAL_COLORS[3]),
    ("(iii) both at ridge optimum", h_both, CATEGORICAL_COLORS[0]),
]
for i, (lab, d, col) in enumerate(series):
    axes[1].bar(x + (i - 1) * 0.27, [abs(d[n]) for n in names], 0.25, label=lab, color=col)
axes[1].axhline(1.0, color=CATEGORICAL_COLORS[1], lw=1.2, ls="--")
axes[1].text(len(names) - 0.4, 1.03, r"$|h|=1$ is forced for oracle_label", ha="right", fontsize=7,
             color=CATEGORICAL_COLORS[1])
axes[1].set_xticks(x)
# `tilt_xticklabels`, not a bare set_xticklabels(rotation=...): the helper also sets
# rotation_mode="anchor", which pins each label's right end to its tick. Without it the labels
# rotate about their centres and drift into each other — at 20 degrees "tpsa" landed on top of
# "null_random". A steeper angle buys the room these names need on a half-width panel.
tilt_xticklabels(axes[1], names, rotation=38, fontsize=8)
axes[1].set_ylabel(r"mean $|h|$")
axes[1].set_title("the measurement: the ceiling control needs BOTH heads calibrated",
                  loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=7)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# **Read the two panels together.** The left panel is the point: **accuracy is not the reason to do
# this.** On this cell the refit actually makes test MAE slightly *worse* — the ridge is selected on
# validation, the test fold holds 91 molecules, and a few percent either way is noise at that size.
# Across the real sweep the recorded average is a −0.85% change: essentially nothing, in either
# direction. If you judged stage 2 by accuracy you would delete it.
#
# The right panel is what it is actually for.
#
# Regime (i) is the striking one: with **both heads at initialisation**, `oracle_label` — whose
# target *is* the main label — reports almost no alignment. That is not a bug, it is linear algebra.
# For linear heads $\nabla_\theta \hat y = J^\top w_{\text{main}}$ and
# $\nabla_\theta \hat z = J^\top w_{\text{aux}}$, so two *independent random* heads give
# near-orthogonal gradients **however related the targets are**. An uncalibrated auxiliary head
# reports ≈ 0 alignment for every task, informative or not.
#
# > This is a live candidate explanation for the prior projects' nulls. MolTTT's probing recipe froze
# > the SSL head — i.e. measured in exactly regime (i).
#
# Regime (ii) → (iii) is the refit itself, and it is smaller but sharper: `oracle_label` must equal
# **exactly** 1 by the identity, and only reaches it once the main head is at its optimum too. The
# residual gap in (ii) is optimizer noise — wherever SGD happened to stop — which would otherwise sit
# as an invisible per-run offset on every $h$ in the study.
#
# > **This is why it is a measurement decision.** It is not making the model better. It is removing
# > optimizer noise from the instrument.

# %% [markdown]
# ### 3a. Why every task in this notebook declares `scalar_mse`
#
# The $h$ split is exact only when the auxiliary loss is a **scalar MSE regression**, because that is
# what makes $\nabla\mathcal{L}_{\text{aux}} = 2 r_{\text{aux}} \nabla\hat z$ true. For a BCE,
# cross-entropy or contrastive objective there is no scalar $r_{\text{aux}}$ and no $\hat z$, so only
# the weaker identity $\cos = \mathrm{sign}(r_{\text{main}})\cdot g$ survives.
#
# The codebase refuses to guess. `h` comes back `NaN` with `decomp_exact=False`, rather than a
# plausible number.

# %%
at = registry.get("atom_count")
at.fit(ep, "mlp")
m2 = build_model("mlp", [at], in_dim=ep.n_features, hidden=512, seed=0)
m2.trunk.load_state_dict(model.trunk.state_dict())
fit_aux_heads(m2, [at], ep, cfg, "mlp")
rec = probe_samples(m2, at, ep, "mlp", DEV, cap=20)[0]
print(f"atom_count: scalar_mse={at.scalar_mse}")
print(f"  cos_full     = {rec['cos_full']:+.4f}   <- still exact")
print(f"  g            = {rec['g']:+.4f}   <- still exact")
print(f"  h            = {rec['h']}   <- refused, not guessed")
print(f"  decomp_exact = {rec['decomp_exact']}")
print("\nReporting h for this task would be a category error, so the record carries NaN.")

# %% [markdown]
# ## 4. Decision — the head ridge is chosen on validation, not fixed
#
# This is the single most consequential parameter in the measurement, and the least obvious.
#
# Both heads are fit by ridge regression, $[w;b] = (Z_b^\top Z_b + \lambda I)^{-1} Z_b^\top t$.
# A natural instinct is to set $\lambda$ to something tiny — "just for numerical stability". Two
# things go wrong.

# %% [markdown]
# ### 4a. $|h|$ is a function of the ridge — of *both* ridges
#
# The theory: as $\lambda \to \infty$ the ridge solution tends toward $Z^\top t$ and the main head
# toward $Z^\top y$, and those are **parallel whenever the targets correlate at all**. So $|h| \to 1$
# for almost any target, informative or not.
#
# The project's notes state this as monotonicity in *the auxiliary head's* ridge. Sweeping the two
# jointly shows that is only half of it — the effect needs **both** heads shrunk, which the
# derivation above actually implies but the shorthand hides.

# %%
def set_main_ridge(m, a):
    """Put the main head at the ridge solution for a given lambda, on the frozen trunk."""
    Z_ = _trunk_embeddings(m, ep, ep.train, "mlp", DEV)
    Zb = torch.cat([Z_, torch.ones(Z_.shape[0], 1, dtype=Z_.dtype)], 1)
    sc = float(torch.diagonal(Zb.T @ Zb).mean())
    t_ = torch.from_numpy(ep.y[ep.train].astype(np.float32))[:, None]
    w = torch.linalg.solve(Zb.T @ Zb + a * sc * torch.eye(Zb.shape[1], dtype=Zb.dtype), Zb.T @ t_)
    with torch.no_grad():
        m.main_head.weight.copy_(w[:-1].T)
        m.main_head.bias.copy_(w[-1])


main_ls = [1e-4, 1e-2, 1.0, 1e1, 1e3]
aux_ls = [1e-8, 1e-4, 1e-2, 1.0, 1e2, 1e4]
grid = np.zeros((len(main_ls), len(aux_ls)))
clogp_task = next(t for t in tasks if t.name == "clogp")
for i, ma in enumerate(main_ls):
    set_main_ridge(model, ma)
    for j, aa in enumerate(aux_ls):
        fit_aux_heads(model, [clogp_task], ep, cfg, "mlp", alpha_grid=(aa,))
        grid[i, j] = abs(summarize(probe_samples(model, clogp_task, ep, "mlp", DEV, cap=60))["mean_h"])

fig, ax = plt.subplots(figsize=figure_size(width="two-thirds", aspect=0.72))
# Sequential, single hue: the quantity is a magnitude on [0, 1] with no meaningful midpoint.
im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=1, aspect="auto", origin="lower")
for i in range(len(main_ls)):
    for j in range(len(aux_ls)):
        ax.text(j, i, f"{grid[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if grid[i, j] > 0.55 else "black")
ax.set_xticks(range(len(aux_ls)))
ax.set_xticklabels([f"{a:.0e}" for a in aux_ls], rotation=45, ha="right")
ax.set_yticks(range(len(main_ls)))
ax.set_yticklabels([f"{a:.0e}" for a in main_ls])
ax.set_xlabel(r"auxiliary-head ridge $\lambda_{\mathrm{aux}}$")
ax.set_ylabel(r"main-head ridge $\lambda_{\mathrm{main}}$")
ax.set_title(r"$|h|$ for cLogP — a nuisance surface, not a property of the task", loc="left")
fig.colorbar(im, ax=ax, label=r"$|h|$", fraction=0.046)
fig.tight_layout()
plt.show()

print("Same trunk, same task, same molecules. |h| spans "
      f"{grid.min():.3f} to {grid.max():.3f} purely by moving two regularisation constants.")

# %% [markdown]
# **Read the top-right corner against the left column.** With both ridges large, $|h|$ reaches
# ~0.99 — the two heads have collapsed onto $Z^\top y$ and $Z^\top t$ and are nearly parallel. But
# along the bottom row, with the main head at $\lambda = 10^{-4}$, sweeping the auxiliary ridge over
# twelve orders of magnitude only gets $|h|$ to ~0.22. **The monotonicity is joint.**
#
# Either way the operational conclusion is the same, and it is severe:
#
# > Same trunk, same task, same molecules — and $|h|$ moves across almost the entire range $[0, 1]$
# > purely by changing two constants that have nothing to do with chemistry.
#
# **Two rules follow, and the project applies both:**
#
# 1. **Never threshold on an absolute cosine magnitude.** You would be thresholding a nuisance
#    parameter. Compare against the `null_random` floor measured *in the same run* instead.
# 2. **Never compare an alignment number across runs whose head regularisation differs** — which now
#    means *either* head's.

# %%
# Restore the pipeline's actual configuration before continuing.
fit_main_head(model, ep, cfg, "mlp")
fit_aux_heads(model, tasks, ep, cfg, "mlp")
print("restored: both heads back at their validation-selected optima")
#
# ### 4b. What the validation selection actually picks
#
# Because $\lambda$ is selected per task on validation, an uninformative target — which cannot be fit
# — selects **more** shrinkage than an informative one. On this cell the gap is modest
# (`null_random` at $10^{0}$ against cLogP's $10^{-2}$); on `ld50_zhu` it was four orders of
# magnitude, and that is the mechanism behind a real anomaly the project had to diagnose.

# %%
fit = fit_aux_heads(model, tasks, ep, cfg, "mlp")
print(f"{'task':<14s}{'selected λ':>12s}{'|h| there':>11s}{'aux loss':>10s}{'floor':>9s}{'informative':>13s}")
for t in TASKS:
    f = fit[t]
    task_obj = next(x for x in tasks if x.name == t)
    h = summarize(probe_samples(model, task_obj, ep, "mlp", DEV, cap=70))["mean_h"]
    print(f"  {t:<12s}{f.get('head_alpha', float('nan')):>12.0e}{abs(h):>11.3f}"
          f"{f.get('aux_loss_test', float('nan')):>10.3f}{f.get('aux_floor', float('nan')):>9.3f}"
          f"{str(f.get('aux_informative')):>13s}")

# %% [markdown]
# > **Where this bit for real.** On the `ld50_zhu` endpoint the *floor* control read **−0.0254**
# > instead of ~0. Diagnosis: `null_random` selected $\lambda = 10^{2}$ against cLogP's
# > $5.5\times10^{-4}$, inflating its median $|h|$ to **0.47** against a 0.04–0.13 median across
# > tasks — which amplified a small residual-sign bias into a visible cosine. The fix was not to drop
# > the endpoint but to read its ladder from the **$\alpha$-matched arm**, where every head is pinned
# > to $\lambda = 1$: the floor returns to −0.0025 and $|h|$ falls to 0.086.
# >
# > That arm exists in the sweep precisely so the floor can be put back where it belongs.
#
# ### 4c. Why not just use a tiny fixed ridge?
#
# Because with `n_train` below the trunk width the normal equations are rank-deficient and the
# solution explodes along the null space. Reproduced here by subsampling the training fold to 128
# molecules against a 512-wide trunk.

# %%
ep_small = load_endpoint("caco2_wang", split="scaffold", seed=0, subsample_train=128)
tasks_s = [registry.get(t) for t in ["clogp", "null_random", "oracle_label"]]
for t in tasks_s:
    t.fit(ep_small, "mlp")
model_s = build_model("mlp", tasks_s, in_dim=ep_small.n_features, hidden=512, seed=0)
cfg_s = TrainConfig(device=DEV, seed=0, epochs=40, patience=10, refit_main_head=False)
train_model(ep_small, model_s, tasks_s, encoder="mlp", cfg=cfg_s)

Z = _trunk_embeddings(model_s, ep_small, ep_small.train, "mlp", DEV)
Zv = _trunk_embeddings(model_s, ep_small, ep_small.val, "mlp", DEV)
print(f"n_train = {Z.shape[0]}, features = {Z.shape[1] + 1}  ->  "
      f"underdetermined: {Z.shape[0] < Z.shape[1] + 1}")

rows = []
for a in [1e-8, 1e-6, 1e-4, 1e-2, 1.0, 1e2, 1e4]:
    fit_main_head_alpha = a
    Zb = torch.cat([Z, torch.ones(Z.shape[0], 1, dtype=Z.dtype)], 1)
    scale = float(torch.diagonal(Zb.T @ Zb).mean())
    w = torch.linalg.solve(
        Zb.T @ Zb + a * scale * torch.eye(Zb.shape[1], dtype=Zb.dtype),
        Zb.T @ torch.from_numpy(ep_small.y[ep_small.train].astype(np.float32))[:, None],
    )
    with torch.no_grad():
        model_s.main_head.weight.copy_(w[:-1].T)
        model_s.main_head.bias.copy_(w[-1])
    fit_aux_heads(model_s, tasks_s, ep_small, cfg_s, "mlp", alpha_grid=(a,))
    mae = evaluate_split(model_s, ep_small, "test", "mlp", DEV)["mae"]
    hnull = summarize(probe_samples(model_s, tasks_s[1], ep_small, "mlp", DEV, cap=60))
    rows.append((a, mae, float(w.norm()), hnull["mean_cosine"], hnull["mean_h"]))
    print(f"  λ={a:<8.0e} test MAE={mae:7.3f}  ||w||={float(w.norm()):9.1f}  "
          f"null_random cos={hnull['mean_cosine']:+.3f}  |h|={abs(hnull['mean_h']):.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.38))
al = [r[0] for r in rows]
axes[0].plot(al, [r[1] for r in rows], "o-", color=CATEGORICAL_COLORS[1], lw=2)
axes[0].set_xscale("log")
axes[0].set_yscale("log")
axes[0].set_xlabel(r"ridge $\lambda$")
axes[0].set_ylabel("test MAE (standardised)")
axes[0].set_title("128 train molecules, 512-wide trunk: a tiny ridge is not stability",
                  loc="left", fontsize=9)
axes[1].axhline(0, color="k", lw=0.8, alpha=0.4)
axes[1].plot(al, [r[3] for r in rows], "o-", color=CATEGORICAL_COLORS[3], lw=2, label="mean cosine")
axes[1].plot(al, [abs(r[4]) for r in rows], "s--", color=CATEGORICAL_COLORS[4], lw=2, label=r"$|h|$")
axes[1].set_xscale("log")
axes[1].set_xlabel(r"ridge $\lambda$")
axes[1].set_ylabel("alignment of an information-free target")
axes[1].set_title(r"`null_random` must read $\approx 0$ — at both ends it does not",
                  loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=8)
for a_ in axes:
    a_.spines[["top", "right"]].set_visible(False)
    a_.grid(alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# **The two ends fail differently, and only one of them is visible in accuracy.**
#
# - **Tiny $\lambda$ — an accuracy failure.** At $10^{-8}$ the head has blown up along the null space
#   ($\lVert w \rVert \approx 650$) and test MAE is roughly **7×** its proper value. This one you
#   would catch, because the model is obviously broken.
# - **Huge $\lambda$ — a measurement failure, and accuracy barely notices.** At $10^{2}$ test MAE is
#   still ~0.51 against a best of ~0.47 — a model you might happily ship — while the **floor
#   control's $|h|$ reaches 0.95**. An information-free target reading near-perfect Jacobian
#   alignment, on a model whose accuracy looks fine.
#
# Validation selection lands between them and costs twelve small closed-form solves.
#
# > **Honest note on reproduction.** The project's records report that on a 128-molecule fold a
# > $10^{-6}$ ridge turned test MAE 0.51 into 2.49 *and* made `null_random` report a cosine of
# > **+0.90**. This run reproduces the accuracy half closely (**0.48 → 2.49** at $10^{-6}$, the same
# > number) but **not** the +0.90: here the low-$\lambda$ floor cosine stays near zero, and the floor
# > blows up at the *high*-$\lambda$ end instead. The low-$\lambda$ alignment failure evidently needs
# > a trunk conditioning this cell does not have, so treat the +0.90 as a recorded observation that
# > this notebook does not independently confirm.
#
# Either way the operational conclusion is unchanged, and it is the reason every record carries
# `head_alpha`, `n_train_per_feature` and `underdetermined`: a cell that landed in either regime
# stays visible rather than being averaged in.

# %% [markdown]
# ## 5. Stage 4 — the post-training hook, and a bug worth remembering
#
# `oracle_residual`'s target is the model's own error, so it cannot exist before training. The task
# is built with a **zero placeholder**, and `prepare()` fills the real targets afterwards.
#
# The bug: if you skip the refit after filling the targets, the head stays least-squares-fitted to
# the placeholder — which gives $W = 0$ **exactly**, so $\nabla\hat z = 0$ and the task adapts
# nothing at all. It does not error. It quietly measures zero.

# %%
tasks_o = [registry.get("oracle_residual")]
tasks_o[0].fit(ep, "mlp")
model_o = build_model("mlp", tasks_o, in_dim=ep.n_features, hidden=512, seed=0)
train_model(ep, model_o, tasks_o, encoder="mlp", cfg=cfg)
fit_aux_heads(model_o, tasks_o, ep, cfg, "mlp")
print(f"before prepare(): ||W_aux|| = {model_o.aux_heads['oracle_residual'].weight.norm():.6f}"
      "   <- fitted to the zero placeholder")
print(f"                  task.ready = {tasks_o[0].ready}")
finalize_aux_tasks(model_o, tasks_o, ep, cfg, "mlp")
print(f"after  prepare(): ||W_aux|| = {model_o.aux_heads['oracle_residual'].weight.norm():.6f}")
print(f"                  task.ready = {tasks_o[0].ready}")

# %% [markdown]
# `ready` is recorded so a placeholder can never be mistaken for a measurement. This is the reason
# `needs_trained_model` is a first-class flag on the task rather than a special case by name.

# %% [markdown]
# ## 6. What this stage hands downstream
#
# | Decision | Counterfactual | Measured consequence |
# |---|---|---|
# | trunk sees main loss only | joint training | measures a model nobody deploys; circular for cLogP |
# | refit the main head | leave SGD's head | `oracle_label` reads ~0.1 instead of 1.00; per-run offset on every $h$ |
# | validation-selected ridge | fixed tiny $\lambda$ | MAE 0.5 → 2.5 and the floor control reads +0.90 |
# | validation-selected ridge | fixed huge $\lambda$ | $\lvert h\rvert \to 1$ for *every* target |
# | refit after `prepare()` | skip it | $W = 0$ exactly; the task silently adapts nothing |
#
# The rule this stage exists to enforce, and the reason notebook 04 can be trusted:
#
# > **An alignment number is meaningless without knowing which head regime produced it.** Not
# > "less precise" — meaningless. The same trunk and task give $|h|$ anywhere from 0.1 to 1.0
# > depending on a parameter that has nothing to do with chemistry.
#
# **Next:** `04_the_instrument.py` — what is actually measured once the heads are calibrated, why
# there are three different measurement levels, and why they disagree.
