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
# # 06 — Statistics: turning 15,480 cells into claims
#
# Fifth in the decision-audit series (`02` data, `03` training, `04` the instrument, `05` TTT).
#
# By now every individual number is trustworthy. This notebook is about the step where they become a
# *claim* — and it is where the largest single swing in the whole project lives: **one filter moves a
# headline number by 20 percentage points.**
#
# | § | Decision | If you choose otherwise |
# |---|---|---|
# | 2 | Cluster molecules by Murcko scaffold | Anti-conservative in general — though on *these* folds it turns out to cost little (§2) |
# | 3 | Pool across cells, cluster by **trunk** | Per-cell significance mostly measures fold size |
# | 4 | Quote an **exclusion bound**, not "no effect" | An unfalsifiable null |
# | 5 | Apply Benjamini–Hochberg | Counting significant cells out of hundreds |
# | 6 | Drop diverged cells by a stated rule | **Caco-2's oracle reads −7.5% instead of +12.4%** |
# | 7 | Normalise each cell by its own baseline | The highest-error endpoint dominates the pool |
#
# Everything reads the real sweep files; it runs in well under a minute.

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
from auxalign.stats.clustered import bh_qvalues, cluster_bootstrap_ci
from auxalign.stats.pooled import (
    divergence_report,
    divergent,
    exclusion_bound,
    pool,
    resolution,
    significance_counts,
)
from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size

C = apply_publication_style(context="notebook")
# Not `Path.cwd().parent`: that heuristic only holds when the kernel was started inside
# notebooks/, and breaks the moment a notebook is executed from anywhere else (which
# `make notebooks-check` does). REPO_ROOT is derived from the installed package location.
REPO = Path(REPO_ROOT)
SHIFTED = ("scaffold", "umap", "mw", "logp")

records = load(REPO / "results/phase3_ttt.jsonl")
cells, n_dropped = headline_cells(records)
raw_cells, _ = headline_cells(records, drop_divergent=False)
print(f"{len(records):,} records; {len(raw_cells):,} at the headline configuration; "
      f"{len(cells):,} after the divergence rule")

# %% [markdown]
# ## 1. Two levels of dependence, two levels of clustering
#
# There are two places where the naive assumption "these are independent observations" fails, and
# they need different treatment:
#
# ```
#   within a cell :  molecules are not independent  ->  cluster by Murcko scaffold   (§2)
#   across cells  :  cells sharing a trunk are not  ->  cluster by trunk             (§3)
# ```
#
# Getting either wrong inflates significance. A predecessor project got the first one wrong and found
# 30 of 422 folds "significant" — and **zero** after clustering.

# %% [markdown]
# ## 2. Decision — cluster molecules by Murcko scaffold
#
# A congeneric series of 40 near-identical molecules contributes roughly *one* independent
# observation, not 40. Treating them as 40 shrinks the standard error by a factor of $\sqrt{40}$ that
# the data has not earned.
#
# The sweep records the effective sample size each cell retains after clustering, so how much the
# correction actually costs is measurable rather than assumed. Below, it is measured — and the answer
# is not the one the motivation predicts.

# %%
# `ess` is the effective sample size the clustering leaves; `n` is the molecule count. The ratio is
# how much of the apparent sample the data actually earns.
allc = [r for r in records if not r.get("skip_reason") and r.get("ess") and r.get("n")]
print(f"{'split':<10s}{'cells':>7s}{'median n':>10s}{'median ess':>12s}{'median ess/n':>14s}")
by_split = {}
for sp in ["random", "scaffold", "umap", "mw", "logp"]:
    v = [r for r in allc if r["split"] == sp]
    n = np.array([r["n"] for r in v], float)
    e = np.array([r["ess"] for r in v], float)
    by_split[sp] = e / n
    print(f"{sp:<10s}{len(v):>7d}{np.median(n):>10.0f}{np.median(e):>12.0f}{np.median(e/n):>14.2f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.38))
nn = np.array([r["n"] for r in allc], float)
ee = np.array([r["ess"] for r in allc], float)
axes[0].scatter(nn, ee, s=8, color=CATEGORICAL_COLORS[0], alpha=0.25)
lim = float(nn.max()) * 1.05
axes[0].plot([0, lim], [0, lim], color=NEUTRAL, ls="--", lw=1.2,
             label="if every molecule were independent")
axes[0].set_xlabel("molecules in the cell")
axes[0].set_ylabel("effective sample size")
axes[0].set_xlim(0, lim)
axes[0].set_title("close to the diagonal — the folds are scaffold-diverse", loc="left", fontsize=9)
axes[0].legend(frameon=False, fontsize=7)

for i, (sp, v) in enumerate(by_split.items()):
    xs = np.sort(v)
    col = NEUTRAL if sp == "random" else CATEGORICAL_COLORS[i - 1]
    axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), lw=1.8, color=col, label=sp)
axes[1].set_xlabel("effective sample size / molecules")
axes[1].set_ylabel("fraction of cells at or below")
axes[1].set_title("how much clustering costs, by split", loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=7, loc="upper left")
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# **An honest result that cuts against the motivation.** On *this* project's folds, scaffold
# clustering costs very little: median `ess/n` runs from **0.80** (UMAP) to **1.00** (scaffold). The
# correction that took a sibling project from 30 "significant" folds to zero is nearly free here.
#
# There is a mechanism, and it is almost definitional. A **scaffold split** assigns whole scaffold
# groups to folds, and with thousands of singleton scaffolds the test fold ends up with essentially
# one molecule per scaffold — so clustering by scaffold changes nothing, and `ess/n = 1.00` exactly.
# The splits where it does bite are the ones whose groups are *not* scaffolds: UMAP clusters (0.80)
# and property splits (0.86–0.92) can put congeneric molecules together in the test fold.
#
# So the right way to describe this safeguard in the paper is **cheap insurance**, not a load-bearing
# correction. It is applied because per-molecule tests are anti-conservative *in general* and because
# a future endpoint or split might have congeneric structure that these do not — not because it
# rescued this project's numbers. Saying otherwise would overstate what it did here.

# %% [markdown]
# ## 3. Decision — pool across cells, resampling **trunks**
#
# Even with correct within-cell intervals, a single cell cannot resolve the effects under study. Here
# is the arithmetic that forces pooling.

# %%
res = resolution(cells)
print(f"per-cell clustered CI half-width on ΔMAE: median {res['median_half_width']:.5f}, "
      f"90th pct {res['p90_half_width']:.5f}")
eff = [abs(np.mean([r["delta_mae"] for r in cells if r["aux"] == a])) for a in
       ("clogp", "atom_count", "null_random")]
print(f"typical effect sizes under study        : {min(eff):.5f} to {max(eff):.5f}")
print("\n=> a per-cell 'CI excludes zero' is at the noise floor, and counting such cells")
print("   largely measures how big the fold was.")

# %% [markdown]
# So every number in the paper is **pooled** across cells, with the bootstrap resampling *trunks* —
# the tuple `(endpoint, split, encoder, seed)` — because cells sharing a trunk share its geometry and
# are not independent replicates.

# %%
print(f"{'aux':<18s}{'cells':>7s}{'trunks':>8s}{'pooled ΔMAE':>14s}{'95% CI':>26s}")
for aux in ["clogp", "atom_count", "feat_stat_match", "denoise_feat", "null_random",
            "oracle_residual"]:
    v = [r for r in cells if r["aux"] == aux]
    e = exclusion_bound(v, value_key="delta_mae", n_boot=4000)
    star = "*" if e["excludes_zero"] else " "
    print(f"{aux:<18s}{e['n_cells']:>7d}{e['n_trunks']:>8d}{e['mean']:>+14.5f}"
          f"   [{e['ci_lo']:+.5f}, {e['ci_hi']:+.5f}]{star}")

# %% [markdown]
# ## 4. Decision — a null quotes the effect size it excludes
#
# "No alignment" is unfalsifiable. Every null in this project reports
# $\max(|\mathrm{CI}_{lo}|, |\mathrm{CI}_{hi}|)$ — the effect size the data actually rule out —
# alongside whether the interval excludes zero. The two answer different questions.

# %%
print(f"{'aux':<18s}{'excludes zero?':>16s}{'but rules out effects above':>30s}")
for aux in ["null_random", "denoise_feat", "feat_stat_match", "clogp"]:
    v = [r for r in cells if r["aux"] == aux]
    e = exclusion_bound(v, value_key="delta_mae", n_boot=4000)
    print(f"{aux:<18s}{str(e['excludes_zero']):>16s}{e['exclusion_bound']:>30.5f}")
print("\n'null_random shows no benefit' says nothing.")
print("'null_random's benefit is excluded above 0.0004 MAE' is falsifiable, and is what we report.")

# %% [markdown]
# ## 5. Decision — apply Benjamini–Hochberg across the family
#
# With hundreds of cells, some will clear $p<0.05$ by chance. Where per-cell counts are reported at
# all, the raw and FDR-controlled counts are printed side by side, because the gap between them *is*
# the diagnosis.

# %%
ladder = [json.loads(x) for x in open(REPO / "results/phase1_aqsoldb_ladder.jsonl") if x.strip()]
ladder = [r for r in ladder
          if not r.get("skip_reason") and r.get("mean_cosine") is not None and r["split"] in SHIFTED]
print(f"{'aux task':<18s}{'cells':>7s}{'CI excl. 0':>12s}{'p<0.05':>9s}{'BH q<0.05':>11s}")
rows_bh = []
for aux in sorted({r["aux"] for r in ladder}):
    v = [r for r in ladder if r["aux"] == aux]
    s = significance_counts(v)
    rows_bh.append((aux, s["n_cells"], s["ci_excludes_zero"], s["p_cluster_sig"], s["bh_q_sig"]))
    print(f"{aux:<18s}{s['n_cells']:>7d}{s['ci_excludes_zero']:>12d}{s['p_cluster_sig']:>9d}"
          f"{s['bh_q_sig']:>11d}")
tot = significance_counts(ladder)
print(f"\nwhole ladder: {tot['ci_excludes_zero']} of {tot['n_cells']} cells excluded zero; "
      f"{tot['bh_q_sig']} survive BH")
vanish = [r for r in rows_bh if r[2] > 0 and r[4] == 0]
print(f"{len(vanish)} tasks lose EVERY raw-significant cell under BH: "
      f"{', '.join(r[0] for r in vanish)}")

# %% [markdown]
# ## 6. Decision — the divergence rule
#
# **This is the largest single swing in the project, and it comes from four cells out of 1200.**
#
# A cell with $\Delta\text{MAE} > \text{base MAE}$ — the adapted model more than twice as wrong as the
# unadapted one — is a solver failure, not a measurement of the auxiliary task. The criterion is
# stated in advance and applied uniformly, because it is emphatically **not** neutral.

# %%
rep = divergence_report(raw_cells)
print(f"{rep['n_divergent']} of {rep['n_total']} headline cells diverged:\n")
print(f"{'endpoint':<22s}{'split':<10s}{'enc':<7s}{'seed':>5s}{'aux':<18s}{'base':>8s}{'delta':>9s}")
for c in rep["cells"]:
    print(f"{c['endpoint']:<22s}{c['split']:<10s}{c['encoder']:<7s}{c['seed']:>5d}  "
          f"{c['aux']:<16s}{c['base_mae']:>8.3f}{c['delta_mae']:>9.3f}")

# %%
eps_order = sorted(CLOGP_DOMINANCE, key=lambda e: -CLOGP_DOMINANCE[e])
with_div, without_div = [], []
for e_ in eps_order:
    for keep, store in ((False, with_div), (True, without_div)):
        c_, _ = headline_cells(records, drop_divergent=keep)
        o = [r for r in c_ if r["endpoint"] == e_ and r["aux"] == "oracle_residual"]
        b = float(np.mean([r["base_mae"] for r in o]))
        store.append(-100 * float(np.mean([r["delta_mae"] for r in o])) / b)

fig, ax = plt.subplots(figsize=figure_size(width="text", aspect=0.40))
x = np.arange(len(eps_order))
b1 = ax.bar(x - 0.2, with_div, 0.38, label="all cells kept", color=CATEGORICAL_COLORS[1])
b2 = ax.bar(x + 0.2, without_div, 0.38, label="diverged cells dropped (what runs)",
            color=CATEGORICAL_COLORS[2])
ax.bar_label(b1, fmt="%.1f", fontsize=7, padding=2)
ax.bar_label(b2, fmt="%.1f", fontsize=7, padding=2)
ax.axhline(0, color="k", lw=0.9)
ax.set_xticks(x)
ax.set_xticklabels(eps_order, rotation=15, ha="right", fontsize=8)
ax.set_ylabel("oracle ΔMAE, % of baseline\n(positive = adaptation helped)")
ax.set_title("Four cells in 1200 decide whether the ceiling control works at all", loc="left")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
plt.show()

for e_, a, b in zip(eps_order, with_div, without_div):
    if abs(a - b) > 0.5:
        print(f"  {e_:<22s} {a:+7.2f}%  ->  {b:+7.2f}%   (shift {b - a:+.2f} points)")

# %% [markdown]
# **Caco-2 moves from −7.5% to +12.4%** — from "adapting on the true residual makes things *worse*"
# to "the largest ceiling in the study". Clearance and LD50 move by 6 and 5 points. One diverged cell
# dominates a 40-cell mean because divergence is unbounded above while the effects are a few percent.
#
# > A filter that can do that must be a **criterion decided in advance**, reported with its count,
# > with every removed cell named, and shown both ways. It must never be a judgement made per
# > endpoint after seeing the result. That is why `divergent()` is a function with a docstring rather
# > than a line in an analysis script.
#
# Note also *what* diverged: all four are the graph encoder, and three of the four are
# `oracle_residual` — the task with by far the largest gradients, since its target is the model's own
# error. This is a solver failure with a mechanism, not an arbitrary outlier rule.

# %% [markdown]
# ## 7. Decision — normalise each cell by its own baseline before pooling
#
# The five endpoints have absolute MAEs differing by roughly 2×. Pooling a raw mean and dividing by a
# pooled baseline weights the result toward whichever endpoint has the largest error. Doing it per
# cell first weights them equally.
#
# On the multi-task arm this choice alone flips a conclusion.

# %%
J = [json.loads(x) for x in open(REPO / "results/joint_baseline.jsonl") if x.strip()]
J = [r for r in J if not r.get("skip_reason") and r["split"] in SHIFTED]
for r in J:
    r["rel"] = 100.0 * r["joint_delta_mae"] / r["probe_mae"]

print(f"{'aux':<14s}{'per-cell normalised':>32s}{'ratio of pooled means':>32s}")
for aux in ["clogp", "atom_count", "null_random"]:
    v = [r for r in J if r["aux"] == aux]
    a = exclusion_bound(v, value_key="rel", n_boot=4000)
    b_ = exclusion_bound(v, value_key="joint_delta_mae", n_boot=4000)
    base = float(np.mean([r["probe_mae"] for r in v]))
    sa = "*" if a["excludes_zero"] else " "
    sb = "*" if b_["excludes_zero"] else " "
    print(f"{aux:<14s}{a['mean']:>+9.2f}% [{a['ci_lo']:+.2f},{a['ci_hi']:+.2f}]{sa}"
          f"{100*b_['mean']/base:>+16.2f}% [{100*b_['ci_lo']/base:+.2f},{100*b_['ci_hi']/base:+.2f}]{sb}")
print("\n`atom_count` is indistinguishable from zero under the correct normalisation and")
print("'significant' under the wrong one. The difference is an artifact of endpoint scale.")

# %% [markdown]
# ## 8. What this stage hands downstream
#
# | Decision | Counterfactual | Measured consequence |
# |---|---|---|
# | scaffold clustering | per-molecule | cheap here (ess/n 0.80-1.00); load-bearing only where folds are congeneric |
# | pool, cluster by trunk | per-cell significance | per-cell half-width ≈ the effects themselves |
# | quote an exclusion bound | "no effect" | an unfalsifiable null |
# | Benjamini–Hochberg | raw counts | several ladder tasks lose *every* significant cell |
# | stated divergence rule | keep everything | Caco-2's oracle: −7.5% → **+12.4%** |
# | per-cell normalisation | ratio of pooled means | `atom_count` flips to "significant" |
#
# > The through-line: **every one of these decisions makes the reported result weaker.** That is how
# > you can tell they were chosen before seeing the answer rather than after.
#
# **Next:** `07_results.py` — the headline claims, and a trace from each one back to the decisions in
# notebooks 02–06.
