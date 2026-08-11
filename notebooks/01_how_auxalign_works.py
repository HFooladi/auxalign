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
# # auxalign — how it works
#
# A guided tour of the machinery, for someone who has not read the code. Everything below **runs on
# CPU in a couple of minutes** on a small endpoint, so you can watch each stage produce its output
# rather than take my word for it. The results section at the end reads the real sweep files.
#
# ## The question
#
# Test-time training (TTT) adapts a model to an unlabeled test molecule by descending an
# **auxiliary** loss — something you can compute without the label, like "predict this molecule's
# cLogP". The hope is that the auxiliary gradient points somewhere the main loss also decreases.
#
# Three sibling projects found it does not, for generic self-supervised objectives. This repo asks a
# sharper version:
#
# > Is there an auxiliary task, computable without labels at test time, whose gradient aligns with
# > the main task's under chemical-space shift — and can that alignment be detected without labels?
#
# The short answers, established by the sweeps: **yes to the first, no to the second**, and the size
# of the "yes" is governed by one measurable quantity. This notebook shows how each of those claims
# is actually produced.

# %%
from __future__ import annotations

import json
import warnings
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")

from auxalign.harness.paths import REPO_ROOT
from auxalign.auxtasks import registry
from auxalign.data.loaders import load_endpoint
from auxalign.measure.alignment import probe_samples, sample_alignment, summarize
from auxalign.measure.decompose import decompose_alignment
from auxalign.models.model import build_model
from auxalign.train import (
    TrainConfig,
    evaluate_split,
    finalize_aux_tasks,
    fit_aux_heads,
    fit_main_head,
    train_model,
)
from auxalign.ttt.adapt import TTTConfig, instance_ttt
from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size

C = apply_publication_style(context="notebook")
# Not `Path.cwd().parent`: that heuristic only holds when the kernel was started inside
# notebooks/, and breaks the moment a notebook is executed from anywhere else (which
# `make notebooks-check` does). REPO_ROOT is derived from the installed package location.
REPO = Path(REPO_ROOT)
DEV = "cpu"  # deliberately: the GPUs are usually busy with sweeps, and this all fits on CPU
registry.available()
print(f"{len(registry.available())} aux tasks registered")

# %% [markdown]
# ## 1. The identity everything rests on
#
# For an MSE main loss, $\mathcal{L}_{\text{main}} = (\hat y - y)^2$, so
# $\nabla_\theta \mathcal{L}_{\text{main}} = 2 r_{\text{main}} \nabla_\theta \hat y$ with
# $r_{\text{main}} = \hat y - y$. The scalar $2 r_{\text{main}}$ cannot rotate a vector, only scale
# and flip it. So for **any** auxiliary loss:
#
# $$\cos(\nabla \mathcal{L}_{\text{main}}, \nabla \mathcal{L}_{\text{aux}}) \;\equiv\;
#   \operatorname{sign}(r_{\text{main}}) \cdot g, \qquad g := \cos(\nabla \hat y, \nabla \mathcal{L}_{\text{aux}})$$
#
# When the auxiliary task is *also* a scalar MSE regression, the same argument applies again and
# $g$ splits further:
#
# $$\boxed{\;\cos \;\equiv\; \operatorname{sign}(r_{\text{main}}) \cdot \operatorname{sign}(r_{\text{aux}}) \cdot h,
#   \qquad h := \cos(\nabla \hat y, \nabla \hat z)\;}$$
#
# Three named quantities, and the split is the point of the whole repo:
#
# | quantity | what it is | label needed at test time? |
# |---|---|---|
# | $h$ | pure Jacobian/head geometry | **no** |
# | $\operatorname{sign}(r_{\text{aux}})$ | is the aux prediction too high or too low | **no** — the aux target is computable |
# | $\operatorname{sign}(r_{\text{main}})$ | is the *main* prediction too high or too low | **yes** — this is the obstruction |
#
# The first two multiply to `gate = sign(r_aux)·h`, which is computable at test time. If the gate
# predicted whether adaptation helps, you would have a deployable rule. Section 8 shows it does not.

# %%
# A picture of the two paragraphs above: where the gradients come from, and what the cosine
# between them decomposes into.
fig = plt.figure(figsize=figure_size("notebook", width=1.0, aspect=0.42))
gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)
axL, axR = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

# --- left: the model, and the two gradients it produces ---
axL.set_xlim(-0.35, 10.6); axL.set_ylim(0, 6); axL.axis("off")
box = dict(boxstyle="round,pad=0.34", linewidth=1.4)
axL.text(1.15, 3.0, "molecule", ha="center", va="center", fontsize=8.5,
         bbox=dict(**box, fc="white", ec=NEUTRAL))
axL.text(3.5, 3.0, "trunk\n$z = f_\\theta(x)$", ha="center", va="center", fontsize=8.5,
         bbox=dict(**box, fc="#eeeeee", ec=NEUTRAL))
axL.text(6.6, 4.4, "main head\n$\\hat y = w_{main}^\\top z$", ha="center", va="center", fontsize=8.5,
         bbox=dict(**box, fc="white", ec=CATEGORICAL_COLORS[0]))
axL.text(6.6, 1.6, "aux head\n$\\hat z = w_{aux}^\\top z$", ha="center", va="center", fontsize=8.5,
         bbox=dict(**box, fc="white", ec=CATEGORICAL_COLORS[1]))
for y0, y1, c in ((3.0, 4.4, CATEGORICAL_COLORS[0]), (3.0, 1.6, CATEGORICAL_COLORS[1])):
    axL.annotate("", xy=(5.5, y1), xytext=(4.6, y0),
                 arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
axL.annotate("", xy=(2.4, 3.0), xytext=(1.9, 3.0),
             arrowprops=dict(arrowstyle="-|>", color=NEUTRAL, lw=1.6))
axL.text(9.15, 4.4, r"$\nabla_\theta \mathcal{L}_{main}$", ha="center", va="center",
         fontsize=9, color=CATEGORICAL_COLORS[0])
axL.text(9.15, 1.6, r"$\nabla_\theta \mathcal{L}_{aux}$", ha="center", va="center",
         fontsize=9, color=CATEGORICAL_COLORS[1])
for y, c in ((4.4, CATEGORICAL_COLORS[0]), (1.6, CATEGORICAL_COLORS[1])):
    axL.annotate("", xy=(8.3, y), xytext=(7.7, y),
                 arrowprops=dict(arrowstyle="-|>", color=c, lw=1.6))
axL.annotate("", xy=(9.15, 2.15), xytext=(9.15, 3.85),
             arrowprops=dict(arrowstyle="<|-|>", color=NEUTRAL, lw=1.2, ls=":"))
axL.text(9.62, 3.0, "cosine", rotation=90, ha="center", va="center", fontsize=8, color=NEUTRAL)
axL.text(3.5, 1.35, "gradients are taken\nw.r.t. the TRUNK only", ha="center", va="center",
         fontsize=7.2, color=NEUTRAL, style="italic")
axL.set_title("Where the two gradients come from", loc="left", fontsize=10)

# --- right: the same cosine, as an angle, and what the two sign factors do to it ---
axR.set_aspect("equal"); axR.axis("off")
axR.set_xlim(-1.35, 1.45); axR.set_ylim(-1.25, 1.35)
th = np.deg2rad(np.linspace(0, 360, 361))
axR.plot(np.cos(th), np.sin(th), color="0.85", lw=1.0)
a_main, a_aux = np.deg2rad(68), np.deg2rad(20)
axR.annotate("", xy=(np.cos(a_main), np.sin(a_main)), xytext=(0, 0),
             arrowprops=dict(arrowstyle="-|>", color=CATEGORICAL_COLORS[0], lw=2.2))
axR.annotate("", xy=(np.cos(a_aux), np.sin(a_aux)), xytext=(0, 0),
             arrowprops=dict(arrowstyle="-|>", color=CATEGORICAL_COLORS[1], lw=2.2))
arc = np.linspace(a_aux, a_main, 60)
axR.plot(0.42 * np.cos(arc), 0.42 * np.sin(arc), color=NEUTRAL, lw=1.2)
axR.text(0.56 * np.cos((a_aux + a_main) / 2), 0.56 * np.sin((a_aux + a_main) / 2),
         r"$h$", fontsize=11, color=NEUTRAL, ha="center", va="center")
axR.text(np.cos(a_main) + 0.04, np.sin(a_main) + 0.10, r"$\nabla_\theta \hat y$",
         color=CATEGORICAL_COLORS[0], fontsize=9)
axR.text(np.cos(a_aux) + 0.06, np.sin(a_aux) - 0.02, r"$\nabla_\theta \hat z$",
         color=CATEGORICAL_COLORS[1], fontsize=9)
# the flipped copies the two sign factors produce
for ang, c in ((a_main + np.pi, CATEGORICAL_COLORS[0]), (a_aux + np.pi, CATEGORICAL_COLORS[1])):
    axR.annotate("", xy=(np.cos(ang), np.sin(ang)), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="-|>", color=c, lw=1.4, ls=(0, (3, 3)), alpha=0.65))
axR.text(0, -1.16,
         "dashed = the same vector after a sign flip.\n"
         r"$r_{main}<0$ flips one, $r_{aux}<0$ flips the other;"
         "\nneither can rotate, only reverse.",
         ha="center", va="center", fontsize=7.2, color=NEUTRAL)
axR.set_title(r"$\cos = \mathrm{sign}(r_{main})\cdot\mathrm{sign}(r_{aux})\cdot h$",
              loc="left", fontsize=10)
fig.tight_layout()

# %% [markdown]
# The right panel is the whole trick. The two scalar residuals multiply their gradients, and a
# scalar can only **stretch or reverse** a vector — never rotate it. So the *angle* between the two
# gradients is fixed by geometry alone ($h$), and the residual signs can only decide whether the
# cosine comes out positive or negative. That is why $h$ is label-free and why the obstruction is
# isolated in a single sign.

# %% [markdown]
# ## 2. Data: one endpoint, several kinds of shift
#
# An `Endpoint` bundles molecules, targets, a train/val/test split, and shift bookkeeping. The split
# is what makes this a distribution-shift study rather than an i.i.d. one — `random` is the
# in-distribution control and the others hold out a *structured* part of chemical space.

# %%
SPLITS = ["random", "scaffold", "umap", "mw"]
eps = {s: load_endpoint("esol_measured", split=s, seed=0, featurizer="morgan") for s in SPLITS}

for s, ep in eps.items():
    d = ep.summary()
    print(
        f"{s:<9s} train {d['n_train']:>4d}  val {d['n_val']:>3d}  test {d['n_test']:>3d}   "
        f"test similarity to train {d['test_mean_sim']:.3f}"
    )

# %% [markdown]
# `test_mean_sim` is the mean Tanimoto similarity of each test molecule to its 5 nearest training
# molecules. It drops as the split gets harder — that is the shift, quantified. Below, the whole
# distribution rather than the mean:

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size("notebook", width=1.0, aspect=0.40))
for color, sp in zip(CATEGORICAL_COLORS, SPLITS):
    sim = np.sort(eps[sp].sim_to_train[eps[sp].test])
    axes[0].hist(sim, bins=28, histtype="step", linewidth=2, color=color,
                 label=f"{sp}  (mean {sim.mean():.2f})", density=True)
    # Empirical CDF of the same random variable: F(x) = P(similarity <= x).
    axes[1].step(sim, np.arange(1, sim.size + 1) / sim.size, where="post",
                 color=color, linewidth=2, label=sp)

axes[0].set_ylabel("density")
axes[0].set_title("Density", loc="left")
axes[0].legend(frameon=True, fontsize=7.5)

axes[1].axhline(0.5, color=NEUTRAL, lw=0.8, ls=":")
axes[1].set_ylabel(r"$P(\mathrm{similarity} \leq x)$")
axes[1].set_title("Empirical CDF", loc="left")
axes[1].set_ylim(0, 1.02)
axes[1].legend(frameon=True, fontsize=7.5, loc="lower right")
fig.suptitle("What 'distribution shift' means here", x=0.005, ha="left", fontsize=11)
# One shared x label: the full phrase under each panel collides in the middle.
fig.supxlabel("Tanimoto similarity of a test molecule to its 5 nearest training molecules",
              fontsize=9)
fig.tight_layout()

# %% [markdown]
# `random` sits far to the right: its test molecules look like its training molecules. `umap` and
# `mw` are shifted left — genuinely different chemistry. Every headline number in the project is
# computed on the **shifted** splits, with `random` kept as the control where the theory predicts
# nothing should happen.
#
# The CDF is the easier of the two to read, and it corrects something the means quietly imply.
# Reading a height off it gives the fraction of test molecules with no close analogue in training —
# $P(\text{sim} \leq 0.35)$ is 0.21 for `random` and 0.99 for `umap` — which is the population TTT is
# supposed to help.
#
# But the four splits are **not** simply ordered. Checking every pair for stochastic dominance
# (does $F_A(x) \geq F_B(x)$ hold at *every* $x$?) on this endpoint:
#
# ```
# umap ≥ scaffold : always        scaffold vs mw     : CROSSES
# umap ≥ random   : always        scaffold vs random : CROSSES
# mw   ≥ random   : always        umap vs mw         : CROSSES
# ```
#
# So `umap` really is uniformly the most shifted and `random` the least, but `scaffold` and `mw`
# **cross** — neither is uniformly more shifted than the other, even though their means differ
# (0.32 vs 0.30). They shift chemical space in different *ways*, not by different *amounts*: `mw`
# has a far-OOD tail that `scaffold` lacks (1.8% of its test molecules sit below 0.05 similarity,
# where `scaffold` has none), while `scaffold` has no near-duplicates at the top end.
#
# This is worth internalising before reading any result: a single summary statistic like
# `test_mean_sim` orders the splits, but the underlying distributions are not ordered, so "more
# shifted" is not a total order. The project later finds exactly this biting — the split that is
# most shifted *by similarity* is not the one where adaptation helps most, because what matters is
# whether the shift runs along an axis the auxiliary target can see.

# %% [markdown]
# ## 3. The model: one trunk, two kinds of head
#
# ```
#                     ┌──────────────► main_head  (Linear h→1) ──► ŷ    the property
#   molecule ──► trunk ┤
#      (fingerprint    └──────────────► aux_head[task] (Linear h→d) ──► ẑ  the auxiliary target
#       or graph)        z ∈ R^h
# ```
#
# Both heads are **plain linear layers on the same embedding** `z`. That is not a simplification for
# convenience — it is what makes the identity in §1 exact, because then
# $\nabla_\theta \hat y = J^\top w_{\text{main}}$ and $\nabla_\theta \hat z = J^\top w_{\text{aux}}$
# with the same Jacobian $J = \partial z/\partial\theta$.
#
# Every gradient in this repo is taken with respect to the **trunk parameters only**. Heads are
# excluded: a head only ever sees its own task's gradient, so including it would inflate the cosine
# with a term that cannot transfer to another task.

# %%
TASKS = ["clogp", "mw", "tpsa", "null_random", "oracle_label"]
ep = eps["mw"]  # a shifted split
tasks = [registry.get(t).fit(ep, "mlp") for t in TASKS]
model = build_model("mlp", tasks, in_dim=ep.n_features, hidden=64, seed=0)

print(f"trunk parameters : {model.n_trunk_params:,}")
print(f"embedding width  : {model.hidden}")
print(f"main head        : {model.main_head}")
print(f"aux heads        : {dict((k, tuple(v.weight.shape)) for k, v in model.aux_heads.items())}")

# %% [markdown]
# ## 4. Training, in four stages
#
# This is the part most easily misread, so each stage is run separately below.

# %% [markdown]
# ### Stage 1 — train the trunk and the main head, and *only* those
#
# The optimizer spans `trunk_params + main_head`. The auxiliary heads exist but receive **no
# gradient**: the trunk never sees an auxiliary loss. That is deliberate — it is the
# transplant-relevant condition, because a deployed property model was trained on its property, not
# on your auxiliary task.

# %%
cfg = TrainConfig(device=DEV, seed=0, epochs=40, patience=10, refit_main_head=False)
res = train_model(ep, model, tasks, encoder="mlp", cfg=cfg)
print(f"best epoch {res.best_epoch}, val MAE {res.val['mae']:.4f}, test MAE {res.test['mae']:.4f}")
print(f"aux head for clogp is still at init: ||w|| = {model.aux_heads['clogp'].weight.norm():.4f}")

# %% [markdown]
# ### Stage 2 — refit the main head in closed form
#
# The trunk is now frozen and the main head is replaced by the exact ridge optimum,
# $[w;b] = (Z_b^\top Z_b + \lambda I)^{-1} Z_b^\top y$, with $\lambda$ chosen on validation.
#
# This is a **measurement** decision, not a modelling one. It barely changes accuracy. What it fixes
# is that $h$ depends on the *direction* of $w_{\text{main}}$, and SGD with early stopping lands
# somewhere arbitrary on a flat optimum — so without this, every $h$ would carry an offset set by
# optimizer noise rather than by the auxiliary task.

# %%
w_before = model.main_head.weight.detach().clone().reshape(-1)
mae_before = evaluate_split(model, ep, "test", "mlp", DEV)["mae"]
fit_aux_heads(model, tasks, ep, cfg, "mlp")
h_before = {t.name: summarize(probe_samples(model, t, ep, "mlp", DEV, cap=120))["mean_h"] for t in tasks}

info = fit_main_head(model, ep, cfg, "mlp")  # <-- stage 2
w_after = model.main_head.weight.detach().clone().reshape(-1)
mae_after = evaluate_split(model, ep, "test", "mlp", DEV)["mae"]
fit_aux_heads(model, tasks, ep, cfg, "mlp")
h_after = {t.name: summarize(probe_samples(model, t, ep, "mlp", DEV, cap=120))["mean_h"] for t in tasks}

cos_ba = float(torch.dot(w_before, w_after) / (w_before.norm() * w_after.norm()))
print(f"selected ridge for the main head : {info['head_alpha']:g}")
print(f"cos(w_before, w_after)           : {cos_ba:+.3f}   <- the direction moves a lot")
print(f"||w||  {w_before.norm():.3f} -> {w_after.norm():.3f}")
print(f"test MAE {mae_before:.4f} -> {mae_after:.4f}  ({100 * (mae_after - mae_before) / mae_before:+.2f}%)   <- accuracy barely moves")
print("\nmean h, before -> after:")
for k in h_before:
    print(f"  {k:<14s} {h_before[k]:+.4f} -> {h_after[k]:+.4f}")

# %% [markdown]
# Look at `oracle_label`. Its auxiliary target **is** the main label, so $h$ must be exactly 1. It is
# only exactly 1 *after* the refit. Before, the rig's own ceiling control is off — and that error
# would propagate silently into every alignment number in the study.
#
# ### Stage 3 — fit each auxiliary head on the frozen trunk
#
# Same closed-form ridge, one solve per task, **each choosing its own $\lambda$ on validation**. The
# design matrix `Z` is computed once and shared, so all tasks see the identical trunk — otherwise a
# "task ranking" would partly be a trunk ranking.
#
# Why fit them at all: with a *random* auxiliary head, $\nabla\hat y$ and $\nabla\hat z$ are
# near-orthogonal **however related the targets are**. An uncalibrated head reports ≈ 0 alignment for
# every task, informative or not — which is a live candidate explanation for the prior nulls.

# %%
fit = fit_aux_heads(model, tasks, ep, cfg, "mlp")
print(f"{'task':<14s}{'method':<16s}{'ridge λ':>10s}{'aux loss':>10s}{'floor':>9s}{'informative':>13s}")
for t in TASKS:
    f = fit[t]
    a = f.get("head_alpha")
    print(
        f"{t:<14s}{f['fit']:<16s}{(f'{a:.0e}' if a else '—'):>10s}"
        f"{f.get('aux_loss_test', float('nan')):>10.3f}{f.get('aux_floor', float('nan')):>9.3f}"
        f"{str(f.get('aux_informative')):>13s}"
    )

# %% [markdown]
# Note `null_random` — an information-free target — selecting a ridge orders of magnitude larger than
# `clogp`'s. That is not a curiosity: maximal shrinkage drives $|h| \to 1$, which is the mechanism
# behind a floor anomaly the project had to diagnose on a third endpoint.
#
# `aux_informative` compares the auxiliary loss against a trivial-predictor floor. A task sitting at
# its own floor learned nothing, and its alignment is uninterpretable — this is recorded rather than
# used to silently drop tasks.
#
# ### Stage 4 — post-training hooks
#
# A few tasks cannot build their target until the model exists (`oracle_residual` needs the model's
# own errors). They are shaped with a zero placeholder, then `prepare()` fills the real target and
# their heads are refit. Skipping that refit was a real bug: the head stayed least-squares-fitted to
# the placeholder, giving `W = 0` exactly, so `∇ẑ = 0` and the task adapted nothing.

# %%
finalize_aux_tasks(model, tasks, ep, cfg, "mlp")
print("post-training hooks run; oracle_residual now carries real targets")

# %% [markdown]
# ## 5. Measurement level (a): per-molecule alignment
#
# For one molecule: take $\nabla_\theta \hat y$ and $\nabla_\theta \mathcal{L}_{\text{aux}}$ over the
# trunk, and report the cosine plus its decomposition. **Nothing mutates** — gradients are read with
# `torch.autograd.grad`, never `.backward()`, so `.grad` buffers and optimizer state are untouched
# and it is safe to probe inside a training loop.

# %%
recs = {t.name: probe_samples(model, t, ep, "mlp", DEV, cap=180) for t in tasks}
one = recs["clogp"][0]
print("one molecule, clogp:")
for k in ("cos_full", "g", "h", "s_main", "s_aux", "r_main", "r_aux"):
    print(f"  {k:<9s} {one[k]:+.4f}")
print(f"\n  check: s_main * s_aux * h = {one['s_main'] * one['s_aux'] * one['h']:+.6f}"
      f"   vs cos_full = {one['cos_full']:+.6f}")

d = decompose_alignment(recs["clogp"])
print(f"\nover {len(recs['clogp'])} molecules, max reconstruction error: {d['recon_err_h']:.2e}")

# %% [markdown]
# The decomposition is an *identity*, so it reconstructs to numerical zero. That check runs in every
# sweep — if it ever fails, the instrument is broken and nothing above it can be read.

# %%
order = ["oracle_label", "clogp", "mw", "tpsa", "null_random"]
s = {n: summarize(recs[n]) for n in order}

fig, axes = plt.subplots(1, 2, figsize=figure_size("notebook", width=1.0, aspect=0.40))

# oracle_label is a spike at exactly +1 (its target IS the label), so plotting it as a density
# flattens every other curve onto the axis. It is marked with a rule instead.
shown = ["clogp", "mw", "tpsa", "null_random"]
for color, name in zip(CATEGORICAL_COLORS, shown):
    axes[0].hist([r["cos_full"] for r in recs[name]], bins=26, histtype="step",
                 linewidth=2, color=color, label=name)
axes[0].axvline(0, color=NEUTRAL, lw=0.8, ls=":")
axes[0].axvline(1.0, color=NEUTRAL, lw=1.4, ls="--")
axes[0].annotate("oracle_label\nspike at +1", xy=(0.97, 0.99), xycoords=("data", "axes fraction"),
                 ha="right", va="top", fontsize=7.5, color=NEUTRAL,
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))
axes[0].set_xlim(-1.08, 1.15)
axes[0].set_xlabel(r"per-molecule $\cos(\nabla\mathcal{L}_{main}, \nabla\mathcal{L}_{aux})$")
axes[0].set_ylabel("molecules")
axes[0].set_title("Alignment, per molecule", loc="left")
axes[0].legend(frameon=True, fontsize=7.5, loc="upper left")
axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.28)  # headroom for the annotation

# The claim "you need BOTH factors" is a statement about a PRODUCT, so it is drawn on the plane
# whose axes are the two factors. Curves of constant |cos| are hyperbolae; a task is only aligned
# if it sits far from BOTH axes.
gx = np.linspace(0.02, 1.05, 260)
for level in (0.05, 0.15, 0.3, 0.6):
    axes[1].plot(gx, np.clip(level / gx, 0, 1.08), color="0.82", lw=0.9, zorder=0)
    if level / 1.0 < 1.0:
        axes[1].annotate(f"{level:g}", xy=(1.27, level / 1.27), fontsize=6.5,
                         color="0.55", ha="left", va="center", zorder=0)
for color, n in zip(CATEGORICAL_COLORS, order):
    hx, ry = abs(s[n]["mean_h"]), abs(s[n]["rho_sign"])
    axes[1].scatter([hx], [ry], s=64, color=color, zorder=3, edgecolor="white", linewidth=1.2)
    axes[1].annotate(n, (hx, ry), textcoords="offset points", xytext=(7, 5),
                     fontsize=7.5, color=color, zorder=4)
axes[1].set_xlim(0, 1.30); axes[1].set_ylim(0, 1.22)
axes[1].set_xlabel(r"$|h|$  (geometry, label-free)")
axes[1].set_ylabel(r"$|\rho_{sign}|$   — residual-sign co-variation")
axes[1].set_title("Both factors, or neither", loc="left")
axes[1].annotate("aligned\ncorner", xy=(0.93, 0.93), fontsize=7.5, color=NEUTRAL,
                 ha="center", va="center")
fig.tight_layout()

# %% [markdown]
# The right panel is the crux of the project. **Both factors are needed.** `null_random` carries a
# large $|h|$ and essentially no $|\rho_{sign}|$ — right geometry, no information — and lands at the
# floor. A task can equally carry information and still align poorly if its head points the wrong
# way. Neither factor alone is the design rule.
#
# One honest caveat about *this demo*: at width 64 on ~900 training molecules the trunk is close to
# rank-deficient, which inflates $|h|$ for every task — `null_random` included. That is a known
# failure mode (it is why the repo never thresholds an absolute cosine and always reads against the
# floor measured in the same run). On the real sweeps, at width 512 with 8–10k molecules, the same
# ordering holds with much smaller $|h|$.

# %% [markdown]
# ## 6. The controls that bracket the instrument
#
# Nothing here is interpretable without these three. They are not baselines to beat — they are the
# calibration that makes a middling number mean something.
#
# | control | target | must give | why |
# |---|---|---|---|
# | `null_random` | hashed noise, deterministic per molecule | cosine ≈ 0 | if it does not, the rig manufactures signal |
# | `oracle_label` | the main label itself | cosine ≈ +1 | end-to-end check that the whole chain is wired right |
# | `oracle_residual` | the model's own error $\hat y - y$ | the *ceiling* | says how much benefit is on the table at all |
#
# The two oracles need the label at test time, so they can never be deployed. The registry
# **enforces** that they are named `oracle*`/`probe*` so a results table cannot quote one as if it
# were a candidate method.

# %%
print(f"{'control':<16s}{'mean cosine':>13s}{'|h|':>8s}{'|rho|':>8s}")
for n in ("oracle_label", "clogp", "null_random"):
    print(f"{n:<16s}{s[n]['mean_cosine']:>+13.4f}{abs(s[n]['mean_h']):>8.3f}{abs(s[n]['rho_sign']):>8.3f}")

# %% [markdown]
# ## 7. Measurement level (c): what TTT actually does to one molecule
#
# Alignment is a **proxy**. The measurement that matters is whether the error goes down after real
# adaptation steps. `instance_ttt` snapshots the model, unfreezes the **trunk**, keeps the **main
# head frozen**, takes $K$ SGD steps on the auxiliary loss for one molecule, records the prediction,
# then restores the snapshot before the next molecule.
#
# Freezing the main head is load-bearing: letting it move would let the model satisfy the auxiliary
# objective by shifting its own output directly, which is not test-time training.

# %%
rows = np.asarray(ep.test[:96], dtype=int)
out = {}
for name in ("clogp", "null_random"):
    t = [x for x in tasks if x.name == name][0]
    out[name] = instance_ttt(model, t, ep, rows, "mlp",
                             TTTConfig(steps=10, lr=1e-3, optimizer="sgd", device=DEV))
    r = out[name]
    print(f"{name:<13s} ΔMAE {r['delta_mae']:+.4f}   helped {r['frac_helped']:.2f}   "
          f"benefit tail {r['benefit_tail']:.4f}  harm tail {r['harm_tail']:.4f}")

# %% [markdown]
# `frac_helped` and the two tails are reported alongside the mean deliberately. A coin-flip direction
# with a heavier harm tail is **worse** than a clean null and looks identical in the mean — one of
# the sibling projects found exactly that shape and nearly missed it.

# %%
# A histogram of ΔMAE throws away the pairing: every molecule has a BEFORE and an AFTER, and the
# interesting object is the trajectory between them. So: the actual adaptation, step by step.
#
# NOTE: this calls `instance_ttt` itself with K = 0, 1, ... rather than reimplementing the inner
# loop. A hand-rolled version of this plot was wrong — it silently dropped `disable_dropout=True`,
# `momentum=0.9` and `grad_clip=1.0` from TTTConfig, and the resulting "trajectories" were dropout
# noise rather than adaptation. Reuse the code path you are trying to illustrate.


def error_curve(task, row, ks=range(0, 11), lr=1e-3):
    """|prediction error| in raw units after K real TTT steps, for one molecule."""
    out = []
    for k in ks:
        r = instance_ttt(model, task, ep, [int(row)], "mlp",
                         TTTConfig(steps=int(k), lr=lr, optimizer="sgd", device=DEV))
        out.append(r["base_mae"] if k == 0 else r["ttt_mae"])
    return np.array(out)


rng = np.random.default_rng(12345)
show = [int(r) for r in rng.choice(rows, size=6, replace=False)]  # an unbiased handful
ks = list(range(0, 11))

fig, axes = plt.subplots(1, 3, figsize=figure_size("notebook", width=1.0, aspect=0.34),
                         gridspec_kw={"width_ratios": [1, 1, 1.15]})
curves = {}
for ax, task, name, color in ((axes[0], t_clogp := [x for x in tasks if x.name == "clogp"][0],
                              "clogp", CATEGORICAL_COLORS[0]),
                             (axes[1], t_null := [x for x in tasks if x.name == "null_random"][0],
                              "null_random", CATEGORICAL_COLORS[1])):
    cs = np.array([error_curve(task, r, ks) for r in show])
    curves[name] = cs
    for c in cs:
        ax.plot(ks, c, color=color, lw=1.5, alpha=0.7, marker="o", markersize=2.5)
    ax.plot(ks, cs.mean(0), color=color, lw=3.0)  # thick line = mean over these molecules
    ax.set_xlabel("TTT step $K$")
    down = int((cs[:, -1] < cs[:, 0]).sum())
    # The takeaway goes in the title. Floated over the curves it collided with the data, which is
    # how the previous version of this panel ended up unreadable.
    pct = 100 * (cs[:, -1].mean() / cs[:, 0].mean() - 1)
    ax.set_title(f"adapting on {name}\n{down}/{len(cs)} end lower · mean {pct:+.1f}%",
                 loc="left", fontsize=8.5)
axes[0].set_ylabel("absolute error $|\\hat y - y|$\n(raw units, lower is better)")
lo = min(curves[n].min() for n in curves); hi = max(curves[n].max() for n in curves)
for ax in axes[:2]:
    ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.16 * (hi - lo))
# The population view, as an ECDF so the two shapes are comparable (null_random is a spike).
for color, name in zip(CATEGORICAL_COLORS, ("clogp", "null_random")):
    d_ = np.sort(np.asarray(out[name]["per_molecule_delta"]))
    axes[2].step(d_, np.arange(1, d_.size + 1) / d_.size, where="post", color=color, lw=2,
                 label=f"{name}  ({100 * (d_ < 0).mean():.0f}% helped)")
axes[2].axvline(0, color=NEUTRAL, lw=0.8, ls=":")
axes[2].set_xlabel("per-molecule ΔMAE after 10 steps")
axes[2].set_ylabel(r"$P(\Delta\mathrm{MAE} \leq x)$")
axes[2].set_title("all molecules\n(thick line above = mean of the six)", loc="left", fontsize=8.5)
axes[2].legend(frameon=True, fontsize=7, loc="lower right")
fig.tight_layout()

# %% [markdown]
# ## 8. The label-free gate — and why it fails
#
# From §1, `gate = sign(r_aux)·h` is computable at test time; the full cosine additionally needs
# `sign(r_main)`, which needs the label. If the gate predicted the outcome you could decide
# *per molecule* whether to adapt.

# %%
by_row = {r["row"]: r for r in recs["clogp"]}
used = [int(i) for i in out["clogp"]["rows"] if int(i) in by_row]
delta = np.array([out["clogp"]["per_molecule_delta"][list(out["clogp"]["rows"]).index(i)] for i in used])
gate = np.array([by_row[i]["s_aux"] * by_row[i]["h"] for i in used])
cos = np.array([by_row[i]["cos_full"] for i in used])

from scipy.stats import spearmanr  # noqa: E402

print(f"Spearman(full cosine, ΔMAE) = {spearmanr(cos, delta).statistic:+.3f}   <- needs the label")
print(f"Spearman(gate,        ΔMAE) = {spearmanr(gate, delta).statistic:+.3f}   <- label-free")

# %% [markdown]
# On the full sweeps this is decisive: the full cosine predicts the outcome strongly, its label-free
# half predicts essentially nothing, and the gate's ROC AUC lands **below chance**. All of the
# predictive power sits in `sign(r_main)` — the sign of the model's own error, which is exactly what
# you do not have. That is the project's central negative result, and it reproduces the obstruction
# a sibling project found with a different task family and a 40× smaller effect.

# %% [markdown]
# ## 9. The results, from the real sweeps
#
# Everything above ran on one small endpoint so it would finish while you read. The actual claims
# come from `results/*.jsonl` — 6,696 TTT cells and 5,400 alignment cells across five endpoints, two
# encoders, five splits and three seeds.

# %%
ttt = [json.loads(x) for x in open(REPO / "results/phase3_ttt.jsonl")]
print(f"{len(ttt):,} TTT cells")
print("endpoints:", sorted({r['endpoint'] for r in ttt if not r.get('skip_reason')}))

# Displayed natively rather than through imshow: re-rasterising an already-raster PNG into a
# matplotlib axes resamples it at the notebook's DPI and visibly softens the type.
from IPython.display import Image, display  # noqa: E402

for name in ("fig_ceiling", "fig_overadapt"):
    f = REPO / f"paper/figures/generated/{name}.png"
    if f.exists():
        display(Image(filename=str(f), width=920))

# %% [markdown]
# **Top figure — the headline.** The *oracle* line is what adaptation could achieve if it knew the
# true residual; it is essentially flat across endpoints (9–13% of baseline error). The *cLogP* line
# is what a computable auxiliary task actually achieves, and it collapses as cLogP's correlation with
# the label falls. The shaded gap, annotated as a percentage, is how much of the available benefit is
# captured: **16% → 1%**.
#
# So TTT's usefulness here is not limited by the method, nor by "endpoint difficulty" — the ceiling
# is the same everywhere. It is limited by whether an auxiliary target correlated with the label
# exists, which you can measure before training anything.
#
# **Bottom figure — the safety result.** cLogP has a wide regime where it helps. The self-supervised
# and output-space objectives have **none**: they sit at zero at small step sizes and do severe damage
# at large ones (`null_random` costs +1.40 MAE at lr 1e-2, K=30). "Harmless" was an artifact of
# measuring at a single step size.

# %% [markdown]
# ## 10. Things the codebase encodes because they went wrong once
#
# These are worth knowing before changing anything — each is a real bug or retraction, not a
# hypothetical.
#
# | rule | what happened |
# |---|---|
# | `K=0 ⇒ ΔMAE == 0.0` exactly | "predictions changed, so adaptation happened" is not evidence |
# | the aux head must be calibrated | a random head reports ≈0 alignment for *every* task, even `oracle_label` |
# | never threshold an absolute cosine | alignment is strongly monotone in the head ridge — it spans +0.12 to +0.94 on one trunk |
# | every linear-MSE task is fit the same way | one task got SGD and another got ridge; the "task difference" was a fitting-method difference, and the claim was retracted |
# | a predictor built from a descriptor is not scored against it | `clogp_resid_y` scored ±1.0 *by construction* and inflated a headline fit from +0.31 to +0.54 |
# | cluster by scaffold; pool by trunk | per-molecule tests are anti-conservative here |
# | report an exclusion bound, not a count of significant cells | per-cell resolution is ±0.018 while the effects are 0.001–0.05 |
# | skips are recorded, never silent | a hole in the ladder must be visible |
#
# ## Where each piece lives
#
# ```
# src/auxalign/
#   data/       endpoint · splits · featurize · similarity      §2
#   models/     trunks · AuxAlignModel (one trunk, two heads)   §3
#   train.py    train_model · fit_main_head · fit_aux_heads     §4
#   auxtasks/   the ladder: base contract, tiers A–D, controls  §6
#   measure/    alignment · decompose · design · grads          §5
#   ttt/        session · adapt  (instance and batch arms)      §7
#   stats/      clustered (scaffold bootstrap) · pooled         §9
#   phase2.py · phase3.py · joint.py   the three sweeps
# ```
#
# An experiment is a **YAML config**, not a new script: `experiments/configs/*.yaml`, run with
# `uv run auxalign phase2 <config>` / `phase3` / `joint`. Records are append-only JSONL with a dedup
# key, so an interrupted sweep resumes exactly where it stopped and a finished one re-runs in zero
# work.
