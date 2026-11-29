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
#     display_name: .venv
#     language: python
#     name: python3
# ---

# %% [markdown]
# # 07 — The results, and what every earlier decision did to them
#
# Last in the decision-audit series (`02` data, `03` training, `04` the instrument, `05` TTT,
# `06` statistics).
#
# Everything before this notebook was about making individual numbers trustworthy. This one states
# the four claims the paper actually makes, recomputes each from the sweep files, and — for each —
# names the earlier decisions it depends on and what happens if you get them wrong.
#
# | § | Claim | Strength |
# |---|---|---|
# | 2 | The oracle ceiling is flat; capture collapses with $\lvert r \rvert$ | **Headline** — two extremes and a floor |
# | 3 | The alignment cannot be detected without labels | **Solid negative** |
# | 4 | "Harmless" auxiliary tasks are only harmless at one step size | **Solid** |
# | 5 | TTT vs multi-task training | **Unresolved, and that is the finding** |
# | 6 | The gradient inner product adds nothing deployable | **Solid negative** |
#
# Reads the sweep files only; runs in under a minute.

# %%
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

from auxalign.harness.paths import REPO_ROOT
from auxalign.figures import CLOGP_DOMINANCE, headline_cells, load
from auxalign.stats.pooled import exclusion_bound
from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size

C = apply_publication_style(context="notebook")
# Not `Path.cwd().parent`: that heuristic only holds when the kernel was started inside
# notebooks/, and breaks the moment a notebook is executed from anywhere else (which
# `make notebooks-check` does). REPO_ROOT is derived from the installed package location.
REPO = Path(REPO_ROOT)
SHIFTED = ("scaffold", "umap", "mw", "logp")
PRETTY = {"aqsoldb": "AqSolDB", "lipophilicity": "Lipophilicity", "caco2_wang": "Caco-2",
          "ld50_zhu": "LD50", "clearance_microsome": "Clearance"}

records = load(REPO / "results/phase3_ttt_v2.jsonl")
cells, n_dropped = headline_cells(records)
order = sorted(CLOGP_DOMINANCE, key=lambda e: -CLOGP_DOMINANCE[e])
print(f"{len(cells):,} headline cells ({n_dropped} diverged and were dropped by the §6 rule)")

# %% [markdown]
# ## 1. The question, restated precisely
#
# > Is there an auxiliary task, computable without labels at test time, whose gradient aligns with a
# > molecular property task's under chemical-space shift — and can that alignment be detected without
# > labels?
#
# **Yes to the first, no to the second**, and the size of the "yes" is governed by one quantity you
# can measure before training anything.

# %% [markdown]
# ## 2. Headline — the ceiling is flat, the capture is not
#
# `oracle_residual` adapts on the model's *true* error. It needs the label, so it is not deployable —
# but it bounds what any auxiliary task could recover under the same arm, step budget and learning
# rate. cLogP is the same procedure on a target computable for an unlabeled molecule.
#
# **Capture** is cLogP $/$ oracle: the fraction of the available headroom a computable task collects.

# %%
rows = []
for ep in order:
    c = [r for r in cells if r["endpoint"] == ep and r["aux"] == "clogp"]
    o = [r for r in cells if r["endpoint"] == ep and r["aux"] == "oracle_residual"]
    base = float(np.mean([r["base_mae"] for r in c]))
    ec = exclusion_bound(c, value_key="delta_mae", n_boot=4000)
    eo = exclusion_bound(o, value_key="delta_mae", n_boot=4000)
    rows.append({
        "ep": ep, "dom": CLOGP_DOMINANCE[ep], "base": base,
        "clogp": -100 * ec["mean"] / base, "clogp_lo": -100 * ec["ci_hi"] / base,
        "clogp_hi": -100 * ec["ci_lo"] / base, "sig": ec["excludes_zero"],
        "oracle": -100 * eo["mean"] / base,
        "oracle_lo": -100 * eo["ci_hi"] / base, "oracle_hi": -100 * eo["ci_lo"] / base,
        "capture": 100 * ec["mean"] / eo["mean"] if eo["mean"] < 0 else float("nan"),
    })
print(f"{'endpoint':<16s}{'|r|':>6s}{'MAE':>7s}{'cLogP Δ%':>26s}{'oracle Δ%':>11s}{'capture':>10s}")
for r in rows:
    print(f"{PRETTY[r['ep']]:<16s}{r['dom']:>6.2f}{r['base']:>7.3f}"
          f"{r['clogp']:>9.2f} [{r['clogp_lo']:+.2f},{r['clogp_hi']:+.2f}]{'*' if r['sig'] else ' '}"
          f"{r['oracle']:>11.2f}{r['capture']:>9.1f}%")

# %%
fig, ax = plt.subplots(figsize=figure_size(width="text", aspect=0.46))
x = np.array([r["dom"] for r in rows])
oc = np.array([r["oracle"] for r in rows])
cl = np.array([r["clogp"] for r in rows])
ax.fill_between(x, cl, oc, color=NEUTRAL, alpha=0.13, zorder=1)
ax.errorbar(x, oc, yerr=[oc - [r["oracle_lo"] for r in rows], [r["oracle_hi"] for r in rows] - oc],
            fmt="o-", lw=2.2, ms=7, color=CATEGORICAL_COLORS[0], capsize=3,
            label="oracle (needs the label) — the ceiling", zorder=3)
ax.errorbar(x, cl, yerr=[cl - [r["clogp_lo"] for r in rows], [r["clogp_hi"] for r in rows] - cl],
            fmt="s-", lw=2.2, ms=6, color=CATEGORICAL_COLORS[1], capsize=3,
            label="cLogP (computable at test time)", zorder=3)
ax.axhline(0, color="k", lw=0.9)
for r in rows:
    ax.annotate(PRETTY[r["ep"]], (r["dom"], r["oracle"]), xytext=(0, 9),
                textcoords="offset points", ha="center", fontsize=7, color=NEUTRAL)
    if np.isfinite(r["capture"]):
        ax.annotate(f"{r['capture']:.0f}%", (r["dom"], (r["oracle"] + r["clogp"]) / 2),
                    xytext=(7, 0), textcoords="offset points", fontsize=7.5,
                    color=NEUTRAL, va="center")
ax.set_xlabel(r"$|r| = |\mathrm{corr}(\mathrm{cLogP}, y)|$ across the dataset")
ax.set_ylabel("MAE reduction, % of unadapted baseline\n(higher is better)")
ax.set_title("The available benefit does not change; the realized benefit collapses", loc="left")
ax.legend(frameon=False, fontsize=8, loc="center left")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(alpha=0.25)
fig.tight_layout()
plt.show()

print(f"oracle spans {min(r['oracle'] for r in rows):.2f}% to {max(r['oracle'] for r in rows):.2f}% "
      f"across a {max(x)/min(x):.0f}x range in |r| — no trend")
print(f"capture falls from {rows[0]['capture']:.1f}% to {rows[-1]['capture']:.1f}%")

# %% [markdown]
# **What the claim is, and is not.** The oracle line is flat: harder endpoints do not have *less* to
# gain, they have the same to gain, and the computable task fails to collect it. That kills the
# intuitive "difficult endpoints offer less headroom" story.
#
# But two of five cLogP intervals span zero, so the defensible claim is **the pair of extremes and a
# floor**, not a five-point law. And on the v2 trunks even the pair of extremes does not order by
# cLogP dominance: Caco-2 captures the most (23%) from rank 3 on that axis, which is the finding
# `docs/10` §2 records — the collapse was an artifact of always adapting on cLogP.
#
# **What this claim depends on:**
#
# | Decision | Notebook | If wrong |
# |---|---|---|
# | `log10` on clearance | 02 §6 | the oracle control fails (+0.03%) and the low end of the axis is unusable |
# | the divergence rule | 06 §6 | **Caco-2's oracle reads −20.3%, and the ceiling is not flat at all** |
# | $|r|$ measured across the dataset | 02 §2a | the axis is split-dependent and cannot be plotted |
# | the aux head calibrated | 03 §4 | every alignment number is a nuisance parameter |
#
# The second row is worth pausing on: **the flat-ceiling claim would be false without the divergence
# rule**, and the rule was stated before its effect was known. That is the single most
# reviewer-sensitive dependency in the paper, which is why notebook 06 shows it both ways.

# %% [markdown]
# ## 3. The alignment cannot be detected without labels
#
# The decomposition $\cos = \mathrm{sign}(r_{\text{main}})\cdot\mathrm{sign}(r_{\text{aux}})\cdot h$
# suggests a deployable rule: $\mathrm{sign}(r_{\text{aux}})\cdot h$ is computable at test time, so if
# it predicted whether adaptation helps a molecule, you could adapt selectively.

# %%
gate_cells = [r for r in cells if r["aux"] == "clogp" and np.isfinite(r.get("gate_auc", np.nan))]
print(f"{'quantity':<44s}{'pooled Spearman vs ΔMAE':>26s}")
for key, lab in [("spearman_cos_delta", "full cosine (needs sign(r_main) = the label)"),
                 ("spearman_gate_delta", "gate = sign(r_aux)·h (label-free)")]:
    v = [r for r in cells if r["aux"] == "clogp" and np.isfinite(r.get(key, np.nan))]
    e = exclusion_bound(v, value_key=key, n_boot=4000)
    print(f"{lab:<44s}{e['mean']:>+16.3f} [{e['ci_lo']:+.3f},{e['ci_hi']:+.3f}]")
auc = exclusion_bound(gate_cells, value_key="gate_auc", n_boot=4000)
print(f"\ngate ROC AUC: {auc['mean']:.3f} [{auc['ci_lo']:.3f}, {auc['ci_hi']:.3f}]  "
      f"(0.5 = chance; a useful gate needs ~0.65)")

# %% [markdown]
# The full cosine predicts the realized outcome strongly. Its **label-free half predicts essentially
# nothing**, and the gate's AUC sits at chance. All the predictive power is in
# $\mathrm{sign}(r_{\text{main}})$ — the sign of the model's own error, which is exactly what test
# time does not have.
#
# > **Practical consequence:** adapt uniformly with a well-chosen auxiliary task; do not gate per
# > molecule. This is a *negative* result and it is the most robust thing in the project — it does
# > not depend on the divergence rule, the normalization choice, or the endpoint axis.

# %% [markdown]
# ## 4. "Harmless" is an artifact of measuring at one step size

# %%
grid = [r for r in records if not r.get("skip_reason") and r["arm"] == "instance"
        and r["split"] in SHIFTED and r.get("base_mae")]
phys = [r for r in grid if r["endpoint"] in ("aqsoldb", "lipophilicity")]
print(f"{'aux':<18s}{'at (1e-3, K=10)':>18s}{'at (1e-2, K=30)':>18s}")
for aux in ["clogp", "atom_count", "feat_stat_match", "denoise_feat", "null_random"]:
    m = [r for r in phys if r["aux"] == aux and r["lr"] == 1e-3 and r["steps"] == 10]
    h = [r for r in phys if r["aux"] == aux and r["lr"] == 1e-2 and r["steps"] == 30]
    if m and h:
        print(f"{aux:<18s}{100*np.mean([r['delta_mae']/r['base_mae'] for r in m]):>+17.2f}%"
              f"{100*np.mean([r['delta_mae']/r['base_mae'] for r in h]):>+17.2f}%")

# %% [markdown]
# At the reported setting the self-supervised and output-space objectives all sit at zero — harmless.
# At a larger step size the information-free target costs **+142%** of baseline error. There is
# nothing in it to learn, and adapting on it hard is simply destructive.
#
# cLogP over-adapts eventually too; the difference is that it has a wide regime in which it helps and
# the others have none. **The safety claim that a poorly chosen auxiliary task is "at worst neutral"
# is false.**

# %% [markdown]
# ## 5. TTT versus multi-task training — unresolved, and that is the finding

# %%
J = [json.loads(x) for x in open(REPO / "results/joint_v2.jsonl") if x.strip()]
J = [r for r in J if not r.get("skip_reason") and r["split"] in SHIFTED]
for r in J:
    r["rel"] = 100.0 * r["joint_delta_mae"] / r["probe_mae"]
cellmap = {(r["endpoint"], r["split"], r["encoder"], r["seed"]): r
           for r in J if r["aux"] == "null_random"}

print(f"{'training objective':<20s}{'joint - probe (pooled)':>28s}{'paired vs null_random':>28s}")
for aux in ["clogp", "atom_count", "null_random"]:
    v = [r for r in J if r["aux"] == aux]
    e = exclusion_bound(v, value_key="rel", n_boot=4000)
    line = f"{aux:<20s}{e['mean']:>+10.2f}% [{e['ci_lo']:+.2f},{e['ci_hi']:+.2f}]" \
           f"{'*' if e['excludes_zero'] else ' '}"
    if aux != "null_random":
        paired = []
        for r in v:
            k = (r["endpoint"], r["split"], r["encoder"], r["seed"])
            if k in cellmap:
                q = dict(r)
                q["vs"] = 100.0 * (r["joint_mae"] - cellmap[k]["joint_mae"]) / r["probe_mae"]
                paired.append(q)
        p = exclusion_bound(paired, value_key="vs", n_boot=4000)
        line += f"{p['mean']:>+14.2f}% [{p['ci_lo']:+.2f},{p['ci_hi']:+.2f}]" \
                f"{'*' if p['excludes_zero'] else ' '}"
    print(line)

# %% [markdown]
# Multi-task training's point estimates are frequently larger than TTT's, but its intervals are
# 3–28× wider, because it is a **between-model** difference (two independently trained trunks, so it
# carries the full variance of a training run) while TTT's is **within-model and paired** (one model,
# scored before and after on the same molecules, so initialization and batch order cancel).
#
# **So we cannot recommend TTT over multi-task training, and the paper says so.**
#
# The null arm settles something, but not the thing it was built to settle. Training jointly on an
# information-free target *hurts*, by +0.93% of baseline — so a descriptor arm that lands near zero
# is not showing a chemical effect, it is showing the absence of the damage noise does. A second
# training objective is a regularizer here; a real descriptor is a less destructive one than noise.
# Only 297 of 800 multi-task cells improve on the probe at all.
#
# > **The methodological point that generalizes:** measuring TTT against *no adaptation* is cheap
# > because it is paired. Measuring it against *any retraining baseline* is not. A paper that reports
# > the first and asserts the second is over-claiming, by roughly the interval widths above.

# %% [markdown]
# ## 6. The gradient inner product adds nothing you can deploy
#
# Sun et al. (2020) correlate TTT improvement with the gradient **inner product**, not the cosine.
# The two differ by exactly the two gradient norms, and to first order the inner product *is* the
# predicted improvement. So it should be the better proxy.

# %%
inner = [json.loads(x) for x in open(REPO / "results/inner/phase3_inner.jsonl") if x.strip()]
inner = [r for r in inner if not r.get("skip_reason") and r["split"] in SHIFTED]
for r in inner:
    r["diff"] = abs(r["spearman_inner_delta"]) - abs(r["spearman_cos_delta"])
DEPLOY = ("clogp", "atom_count", "denoise_feat", "feat_stat_match", "null_random")
print(f"{'task set':<32s}{'|ρ_inner| - |ρ_cos|':>26s}{'inner wins':>13s}")
for lab, v in [("all six tasks", inner),
               ("DEPLOYABLE only (five tasks)", [r for r in inner if r["aux"] in DEPLOY]),
               ("oracle_residual only", [r for r in inner if r["aux"] == "oracle_residual"])]:
    e = exclusion_bound(v, value_key="diff", n_boot=4000)
    w = sum(1 for r in v if r["diff"] > 0)
    print(f"{lab:<32s}{e['mean']:>+10.4f} [{e['ci_lo']:+.4f},{e['ci_hi']:+.4f}]"
          f"{'*' if e['excludes_zero'] else ' '}{w:>7d}/{len(v)}")

attrib = [json.loads(x) for x in open(REPO / "results/inner_attrib/phase3_inner_attrib.jsonl")
          if x.strip()]
attrib = [r for r in attrib if not r.get("skip_reason")]
print(f"\n{'aux':<18s}{'cos':>8s}{'inner':>8s}{'|r_main| alone':>16s}{'magnitude alone':>17s}")
for aux in sorted({r["aux"] for r in attrib}):
    v = [r for r in attrib if r["aux"] == aux]
    g = lambda k: float(np.mean([r[k] for r in v]))  # noqa: E731
    print(f"{aux:<18s}{g('spearman_cos_delta'):>+8.3f}{g('spearman_inner_delta'):>+8.3f}"
          f"{g('spearman_absrmain_delta'):>+16.3f}{g('spearman_magnitude_delta'):>+17.3f}")

# %% [markdown]
# Pooled across all six tasks the inner product looks better. **Restricted to the five tasks you
# could actually use at test time it is indistinguishable from the cosine, and wins in fewer than
# half the cells.** The whole effect is `oracle_residual`.
#
# The attribution table says why. On the oracle, the **magnitude term alone** beats the cosine and
# nearly matches the full inner product; on every deployable task the magnitudes carry almost
# nothing. `oracle_residual`'s target *is* the residual, so $r_{\text{aux}} \approx r_{\text{main}}$
# and the inner product is $\propto r_{\text{main}}^2$ — it is reading *how wrong the model already
# is*, which is the label.
#
# > So the inner product **deepens** the §3 obstruction rather than rescuing it: the gate fails
# > because it needs $\mathrm{sign}(r_{\text{main}})$, and this needs $r_{\text{main}}$ with its
# > magnitude.

# %% [markdown]
# ## 7. The dependency map
#
# Which claims survive which decisions going the other way:
#
# | Decision (notebook) | §2 ceiling | §3 gate | §4 over-adaptation | §5 multi-task | §6 inner product |
# |---|---|---|---|---|---|
# | `log10` clearance (02 §6) | **breaks** | — | — | — | — |
# | grouped assignment (02 §4) | **breaks** | breaks | breaks | breaks | breaks |
# | train-only scalers (02 §5) | weakens | — | — | — | — |
# | main-head refit (03 §3) | — | weakens | — | — | — |
# | validation ridge (03 §4) | — | **breaks** | — | — | weakens |
# | `eval_mode` (04 §3) | — | **breaks** | — | — | breaks |
# | frozen main head (05 §2) | — | — | — | — | — |
# | divergence rule (06 §6) | **breaks** | — | — | — | — |
# | per-cell normalization (06 §7) | — | — | — | **breaks** | — |
#
# The `frozen main head` row is all dashes, and that is a finding rather than an omission. Notebook
# 05 §2 measured which auxiliary losses actually reach the main head: only `variance_min` and
# `aug_consistency` do, and neither appears in any headline claim. For every task that does appear,
# $\partial\mathcal{L}_{\text{aux}}/\partial w_{\text{main}} = 0$ exactly, so the safeguard changes
# nothing. It is a guarantee that costs nothing — worth keeping, but it is not holding up a result,
# and the codebase's docstring implies otherwise.
#
# Two readings of that table:
#
# 1. **The negative results are the robust ones.** §3 and §6 depend on the measurement being
#    calibrated, which is checkable, and on nothing about the endpoint axis or the outlier rule.
# 2. **The headline has one fragile dependency**: the divergence rule. It is four cells out of 1200,
#    it was stated in advance, its effect is reported both ways in the paper and in notebook 06 —
#    and a reviewer is entitled to ask about it. That is the question to be ready for.
#
# ## 8. What is deliberately not claimed
#
# - Anything about **bioactivity**. Never measured; it is the obvious next experiment and the paper
#   says so.
# - Anything about **endpoint "difficulty"**. Never operationalised — the axis is
#   auxiliary–label correlation, which is a different thing.
# - That **TTT beats multi-task training** (§5), or that the design rule is a *predictive* scoring
#   rule rather than a descriptive relationship.
# - That the five-point trend is a **law**. Two of five intervals span zero; the claim is the pair of
#   extremes and a floor.
