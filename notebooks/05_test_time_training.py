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
# # 05 — Test-time training: the only measurement that is ground truth
#
# Fourth in the decision-audit series (`02` data, `03` training, `04` the instrument).
#
# Notebook 04 ended on the point that alignment is a *proxy*. This notebook is about level (c) — what
# actually happens when you take real gradient steps on an unlabeled test molecule — and the four
# decisions that determine whether the resulting number means anything.
#
# | § | Decision | If you choose otherwise |
# |---|---|---|
# | 2 | The **main head is frozen** | The model fits the aux loss by moving its own output; that is not TTT |
# | 3 | Reset between molecules (`instance` arm) | The result depends on test-set ordering |
# | 4 | Report the whole $(\mathrm{lr}, K)$ grid | "Harmless" is an artifact of measuring at one step size |
# | 5 | Report the **tail asymmetry**, not just the mean | A coin flip with a heavy harm tail looks like a clean null |
#
# §4 is the section that changes how you read every TTT paper.
#
# Runs on CPU in ~3 minutes; §4 and §5 read the real 15,480-cell sweep.

# %%
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

warnings.filterwarnings("ignore")

from auxalign.harness.paths import REPO_ROOT
from auxalign.auxtasks import registry
from auxalign.batching import make_batch, model_dtype
from auxalign.data.loaders import load_endpoint
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, finalize_aux_tasks, fit_aux_heads, train_model
from auxalign.ttt.adapt import TTTConfig, batch_ttt, instance_ttt
from auxalign.ttt.session import dropout_disabled, make_optimizer, ttt_session
from auxalign.viz import (CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size,
                          tilt_xticklabels)

C = apply_publication_style(context="notebook")
DEV = "cpu"
# Not `Path.cwd().parent`: that heuristic only holds when the kernel was started inside
# notebooks/, and breaks the moment a notebook is executed from anywhere else (which
# `make notebooks-check` does). REPO_ROOT is derived from the installed package location.
REPO = Path(REPO_ROOT)
SHIFTED = ("scaffold", "umap", "mw", "logp")

ep = load_endpoint("caco2_wang", split="scaffold", seed=0)
tasks = [registry.get(t) for t in ["clogp", "null_random", "oracle_residual"]]
for t in tasks:
    t.fit(ep, "mlp")
model = build_model("mlp", tasks, in_dim=ep.n_features, hidden=512, seed=0)
cfg = TrainConfig(device=DEV, seed=0, epochs=60, patience=12)
train_model(ep, model, tasks, encoder="mlp", cfg=cfg)
fit_aux_heads(model, tasks, ep, cfg, "mlp")
finalize_aux_tasks(model, tasks, ep, cfg, "mlp")
clogp = tasks[0]
rows = np.asarray(ep.test, dtype=int)
print(f"model ready; adapting on {len(rows)} held-out molecules")

# %% [markdown]
# ## 1. What one adaptation step is
#
# For a single unlabeled test molecule:
#
# 1. snapshot the model,
# 2. take $K$ SGD steps on $\mathcal{L}_{\text{aux}}$ — which needs no label,
# 3. predict,
# 4. **restore** the snapshot before the next molecule.
#
# `delta_mae` is negative when adaptation helps. Everything below is in the endpoint's raw units, so
# the numbers are comparable to the baseline MAE.

# %%
res = instance_ttt(model, clogp, ep, rows, "mlp", TTTConfig(steps=10, lr=1e-3, device=DEV))
print(f"base MAE {res['base_mae']:.4f} -> adapted {res['ttt_mae']:.4f}   "
      f"(delta {res['delta_mae']:+.5f}, {100*res['delta_mae']/res['base_mae']:+.2f}%)")
print(f"molecules helped: {100*res['frac_helped']:.0f}%")

# %% [markdown]
# ## 2. Decision — the main head is frozen
#
# `ttt_session` unfreezes the **trunk** and nothing else. The stated reason is that letting the main
# head move would allow the model to fit the auxiliary objective by shifting its own output directly,
# without the representation changing at all.
#
# That reason is correct, but it is **only true for some auxiliary tasks**, and working out which is
# worth doing because it tells you exactly where the safeguard is load-bearing.

# %%
def main_head_gets_gradient(task):
    """Does this auxiliary loss depend on the main head at all?"""
    b = make_batch(ep, [int(rows[0])], "mlp", DEV, dtype=model_dtype(model))
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mh = model.head_params(None)
    for p in mh:
        p.requires_grad_(True)
    try:
        loss = task.loss(model, b).loss
        g = torch.autograd.grad(loss, mh, allow_unused=True)
        norm = sum(float(x.norm()) for x in g if x is not None)
        return True, norm
    except RuntimeError as e:
        return False, str(e).split(":")[0]
    finally:
        for p in model.parameters():
            p.requires_grad_(True)


probe_tasks = []
for name in ["clogp", "feat_stat_match", "variance_min", "aug_consistency"]:
    t = registry.get(name)
    t.fit(ep, "mlp")
    # Tier-D tasks with a reference statistic need it captured after training. Without it the task
    # raises rather than silently degenerating into a feature-norm penalty — the same
    # refuse-rather-than-guess discipline as `oracle_residual`'s `ready` flag in notebook 03.
    if hasattr(t, "capture_reference"):
        t.capture_reference(model, ep, DEV)
    probe_tasks.append(t)

print(f"{'aux task':<20s}{'tier':<14s}{'needs_head':>11s}   gradient reaching the main head")
for t in probe_tasks:
    ok, info = main_head_gets_gradient(t)
    shown = f"||grad|| = {info:.4f}" if ok else "none - no path"
    print(f"{t.name:<20s}{t.tier:<14s}{str(t.needs_head):>11s}   {shown}")
vmin = next(t for t in probe_tasks if t.name == "variance_min")

# %% [markdown]
# **The safeguard is a no-op for most tasks and essential for two of them.**
#
# `clogp` predicts its target through its *own* auxiliary head, so
# $\partial \mathcal{L}_{\text{aux}} / \partial w_{\text{main}} = 0$ exactly — the main head is not
# in the computation graph and adapting it would change nothing. Autograd reports there is no path at
# all.
#
# `feat_stat_match` is Tier D and headless, but its loss is computed on the **embedding** moments, so
# it too never touches the main head. Tier membership is not the dividing line.
#
# The dividing line is whether the loss reads `forward_main`. `variance_min` and `aug_consistency`
# do — they are defined on the model's *output* — and there the main head is squarely in the graph.
# That is where the freeze is load-bearing. Below, the trunk is frozen entirely and only the main
# head adapts, on `variance_min`.

# %%
def ttt_variant(task, adapt_trunk: bool, adapt_main: bool, steps=10, lr=1e-2, n=91):
    """Instance-TTT with an arbitrary choice of adapted parameters."""
    sel = rows[:n]
    dtype = model_dtype(model)
    base, adapted = [], []
    for i in sel:
        b = make_batch(ep, [int(i)], "mlp", DEV, dtype=dtype)
        model.eval()
        with torch.no_grad():
            base.append(float(model.forward_main(b.inp)[0]))
        with ttt_session(model, adapt_trunk=adapt_trunk, adapt_main_head=adapt_main) as params:
            model.train()
            with dropout_disabled(model), torch.enable_grad():
                opt = make_optimizer("sgd", lr, 0.9, 0.0)(params)
                for _ in range(steps):
                    opt.zero_grad(set_to_none=True)
                    task.loss(model, b).loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
            model.eval()
            with torch.no_grad():
                adapted.append(float(model.forward_main(b.inp)[0]))
    true = ep.inverse_y(ep.y[sel])
    bm = np.abs(ep.inverse_y(np.array(base)) - true).mean()
    am = np.abs(ep.inverse_y(np.array(adapted)) - true).mean()
    shift = np.abs(ep.inverse_y(np.array(adapted)) - ep.inverse_y(np.array(base))).mean()
    return bm, am, am - bm, shift


variants = [
    ("trunk only (what runs)", True, False),
    ("trunk + main head", True, True),
    ("main head ONLY\n(trunk frozen)", False, True),
]
print("variance_min, lr 1e-2, K=10\n")
print(f"{'adapted parameters':<28s}{'base MAE':>10s}{'adapted':>10s}{'delta':>10s}{'|pred shift|':>14s}")
vres = []
for label, tr, mh in variants:
    bm, am, d, sh = ttt_variant(vmin, tr, mh)
    vres.append((label.replace("\n", " "), bm, am, d, sh))
    print(f"{label.replace(chr(10), ' '):<28s}{bm:>10.4f}{am:>10.4f}{d:>+10.4f}{sh:>14.4f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.38))
# Shortened for the axis; the full phrasing is in the prose above. At full length these ran
# under the adjacent panel and through its y-axis label.
_SHORT = {"trunk only (what runs)": "trunk only",
          "trunk + main head": "trunk + head",
          "main head ONLY (trunk frozen)": "head only"}
labs = [_SHORT.get(v[0], v[0]) for v in vres]
x = np.arange(len(labs))
cols = [CATEGORICAL_COLORS[2], CATEGORICAL_COLORS[1], CATEGORICAL_COLORS[4]]
b1 = axes[0].bar(x, [v[3] for v in vres], 0.55, color=cols)
axes[0].bar_label(b1, fmt="%+.4f", fontsize=7, padding=2)
axes[0].axhline(0, color="k", lw=0.8)
axes[0].set_xticks(x)
tilt_xticklabels(axes[0], labs, rotation=32, fontsize=7)
axes[0].set_ylabel(r"$\Delta$MAE (negative = helped)")
axes[0].set_title("outcome", loc="left", fontsize=9)

b2 = axes[1].bar(x, [v[4] for v in vres], 0.55, color=cols)
axes[1].bar_label(b2, fmt="%.3f", fontsize=7, padding=2)
axes[1].set_xticks(x)
tilt_xticklabels(axes[1], labs, rotation=32, fontsize=7)
axes[1].set_ylabel("mean |prediction shift|")
axes[1].set_title("how much the output moved", loc="left", fontsize=9)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="y", alpha=0.25)
# Centred, not flush-left: a left-anchored suptitle sits at the same x as the rotated
# y-axis label and the two cross.
fig.suptitle("variance_min: with the trunk frozen, the output still moves", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# The third bar is the diagnostic. The **trunk is entirely frozen** — the representation cannot
# change by construction — and yet the auxiliary loss is being reduced and the prediction is moving.
# Whatever that is, it is not adaptation of a representation.
#
# So a "trunk + main head" result on an output-space objective cannot be attributed to test-time
# training: it mixes the effect under study with one that needs no representation change at all. The
# project freezes the main head for this reason, and the choice is not tunable.
#
# > **A correction the notebook forced.** The codebase's docstring justifies the freeze in general
# > terms, as though the risk applied to every auxiliary task. It does not. For the head-based tasks
# > that carry the paper's headline (`clogp`, `atom_count`, …) the main head receives **exactly zero**
# > gradient, and the same is true of `feat_stat_match` despite it being headless — so `needs_head`
# > is not the dividing line either. The safeguard is load-bearing precisely for the objectives whose
# > loss reads `forward_main`: `variance_min` and `aug_consistency`. Everywhere else it is a
# > guarantee that costs nothing, which is a good reason to keep it, but not the reason the docstring
# > gives.

# %% [markdown]
# ## 3. Decision — reset between molecules
#
# The `instance` arm restores the snapshot after every molecule, so each result is independent of
# what order the test set happened to be in. The `batch` arm adapts once on the whole shifted set and
# then predicts everything.
#
# Both are legitimate, they answer different questions, and they give very different answers.

# %%
inst = instance_ttt(model, clogp, ep, rows, "mlp", TTTConfig(steps=10, lr=1e-3, device=DEV))
bat = batch_ttt(model, clogp, ep, rows, "mlp", TTTConfig(steps=10, lr=1e-3, device=DEV))
print(f"{'arm':<10s}{'delta MAE':>12s}{'% of base':>11s}{'frac helped':>13s}")
for name, r in [("instance", inst), ("batch", bat)]:
    print(f"{name:<10s}{r['delta_mae']:>+12.5f}{100*r['delta_mae']/r['base_mae']:>+11.2f}"
          f"{100*r['frac_helped']:>12.0f}%")

# %% [markdown]
# > **From the full sweep:** instance beats batch by **3.2×** on AqSolDB and by a smaller margin on
# > lipophilicity. The batch arm's update degenerates toward a single rigid offset applied to every
# > molecule — which is why a sibling project found it could not even get that offset's sign right.
# > The paper's headline uses the instance arm and says so.

# %% [markdown]
# ## 4. Decision — report the whole $(\mathrm{lr}, K)$ grid
#
# This is the section that should change how you read a TTT result.
#
# Auxiliary objectives are routinely reported as *neutral* when they fail to help — harmless to try.
# At the single setting these results are usually measured at, ours agree. The claim does not survive
# looking at the rest of the grid.
#
# The panel below comes from the real sweep: 5 endpoints, 4 shifted splits, 2 encoders, 3 seeds.

# %%
recs = [json.loads(x) for x in open(REPO / "results/phase3_ttt_v2.jsonl") if x.strip()]
grid = [
    r for r in recs
    if not r.get("skip_reason") and r["arm"] == "instance" and r["split"] in SHIFTED
    and r["endpoint"] in ("aqsoldb", "lipophilicity") and r.get("base_mae")
]
print(f"{len(grid)} instance cells on the two physicochemical endpoints")

fig, axes = plt.subplots(1, 3, figsize=figure_size(width="text", aspect=0.32), sharey=True)
lrs = sorted({r["lr"] for r in grid})
shades = ["#c6dbef", "#6baed6", "#08519c"]  # sequential: lr is an ordered variable
for ax, aux in zip(axes, ["clogp", "denoise_feat", "null_random"]):
    for lr, col in zip(lrs, shades):
        ks, vs = [], []
        for k in sorted({r["steps"] for r in grid}):
            sub = [r for r in grid if r["aux"] == aux and r["lr"] == lr and r["steps"] == k]
            if sub:
                ks.append(k)
                vs.append(100 * np.mean([r["delta_mae"] / r["base_mae"] for r in sub]))
        ax.plot(ks, vs, "o-", color=col, lw=2, ms=5, label=f"lr {lr:g}")
    ax.axhline(0, color="k", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel("adaptation steps $K$")
    ax.set_title(aux, loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
axes[0].set_ylabel(r"$\Delta$MAE, % of baseline" "\n" "(negative = helped)")
axes[2].legend(frameon=False, fontsize=7, loc="upper left")
# Centred, not flush-left: a left-anchored suptitle sits at the same x as the rotated
# y-axis label and the two cross.
fig.suptitle('"Harmless" is an artifact of measuring at one step size', fontsize=10)
fig.tight_layout()
plt.show()

for aux in ["clogp", "denoise_feat", "feat_stat_match", "null_random"]:
    mild = [r for r in grid if r["aux"] == aux and r["lr"] == 1e-3 and r["steps"] == 10]
    harsh = [r for r in grid if r["aux"] == aux and r["lr"] == 1e-2 and r["steps"] == 30]
    if mild and harsh:
        m = 100 * np.mean([r["delta_mae"] / r["base_mae"] for r in mild])
        h = 100 * np.mean([r["delta_mae"] / r["base_mae"] for r in harsh])
        print(f"  {aux:<18s} at (1e-3, K=10): {m:+7.2f}%     at (1e-2, K=30): {h:+9.2f}%")

# %% [markdown]
# **Read the middle and right panels.** `denoise_feat` and `null_random` sit flat at zero for small
# steps — the setting at which they would be reported as harmless — and then do severe damage as the
# step size rises. `null_random` is an **information-free target**; there is nothing in it to learn,
# and adapting on it hard is simply destructive.
#
# cLogP over-adapts eventually too. The distinction is that it has a **wide regime in which it
# helps** and the others have none.
#
# Two consequences:
#
# 1. A null reported at one $(\mathrm{lr}, K)$ is weak evidence about an auxiliary task — the
#    interesting behaviour is elsewhere in the grid. Our own best cLogP setting is
#    $(\mathrm{lr}=10^{-2}, K=3)$, which is **not** the one usually reported.
# 2. The safety claim that a poorly chosen auxiliary task is "at worst neutral" is **false**. It is
#    neutral only where the step size is too small for anything to happen.

# %% [markdown]
# ## 5. Decision — report the tail asymmetry, not just the mean
#
# A mean $\Delta$MAE of zero is compatible with two very different worlds: nothing happened, or half
# the molecules improved a lot and half got worse a lot. The second is far more dangerous in
# deployment and looks identical in the mean.
#
# So every cell records `frac_helped`, `benefit_tail` and `harm_tail`.

# %%
head = [r for r in recs
        if not r.get("skip_reason") and r["arm"] == "instance" and r["steps"] == 10
        and r["lr"] == 1e-3 and r["split"] in SHIFTED and r.get("base_mae")]
print(f"{'aux':<18s}{'frac helped':>12s}{'benefit tail':>14s}{'harm tail':>11s}{'harm/benefit':>14s}")
tails = []
for aux in ["clogp", "atom_count", "feat_stat_match", "denoise_feat", "null_random",
            "oracle_residual"]:
    sub = [r for r in head if r["aux"] == aux]
    if not sub:
        continue
    f = np.mean([r["frac_helped"] for r in sub])
    b = np.mean([r["benefit_tail"] for r in sub])
    h = np.mean([r["harm_tail"] for r in sub])
    tails.append((aux, f, b, h))
    print(f"{aux:<18s}{100*f:>11.1f}%{b:>14.4f}{h:>11.4f}{h/b if b else float('nan'):>14.2f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.38))
names = [t[0] for t in tails]
y = np.arange(len(names))[::-1]
axes[0].barh(y, [100 * t[1] for t in tails], 0.6, color=CATEGORICAL_COLORS[0])
axes[0].axvline(50, color=CATEGORICAL_COLORS[1], lw=1.4, ls="--")
axes[0].text(50.4, y.max() + 0.35, "coin flip", fontsize=7, color=CATEGORICAL_COLORS[1])
axes[0].set_yticks(y)
axes[0].set_yticklabels(names, fontsize=8)
axes[0].set_xlabel("% of molecules improved")
axes[0].set_xlim(40, max(60, max(100 * t[1] for t in tails) * 1.05))
axes[0].set_title("direction", loc="left", fontsize=9)

w = 0.36
axes[1].barh(y + w / 2, [t[2] for t in tails], w, color=CATEGORICAL_COLORS[2], label="benefit tail")
axes[1].barh(y - w / 2, [t[3] for t in tails], w, color=CATEGORICAL_COLORS[1], label="harm tail")
axes[1].set_yticks(y)
axes[1].set_yticklabels([])
axes[1].set_xlabel("mean |ΔMAE| among molecules in that tail")
axes[1].set_title("magnitude — a heavier harm tail is worse than a clean null",
                  loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=7)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(axis="x", alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# > **Why this is recorded rather than derived later:** a sibling project found 49.5% of molecules
# > improved with a harm tail 1.3× heavier than the benefit tail. In the mean that reads as a clean
# > null. In deployment it is a coin flip that loses more than it wins.
#
# ## 6. What this stage hands downstream
#
# | Decision | Counterfactual | Measured consequence |
# |---|---|---|
# | freeze the main head | let it adapt | the output moves without the representation changing at all |
# | reset between molecules | adapt once on the set | instance beats batch 3.2× on AqSolDB in the sweep |
# | report the whole grid | report one $(\mathrm{lr}, K)$ | "harmless" objectives become destructive at larger steps |
# | record the tails | report the mean | a coin flip with a heavy harm tail reads as a clean null |
#
# Together with notebook 04's $K=0$ invariant, this is what makes a level-(c) number trustworthy:
# adaptation provably did nothing at zero steps, the main head could not have cheated, and the number
# is reported at a setting whose neighbourhood is also shown.
#
# **Next:** `06_statistics.py` — turning 15,480 cells into claims, and the one filter that moves a
# headline by 20 percentage points.
