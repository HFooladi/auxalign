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
# # 02 — Data and splits: what enters the pipeline
#
# **Notebook 01 explains how the machinery works. This series audits the *decisions*.** Each section
# below is one choice that was made, the counterfactual computed live, and the effect that choice has
# on a number in the paper. Nothing is asserted that is not recomputed in front of you.
#
# This notebook covers the first stage: turning raw files into `(X, y, train/val/test)`. Five
# decisions live here, and **four of them can silently destroy a result**:
#
# | § | Decision | What it costs to get wrong |
# |---|---|---|
# | 2 | Curate every structure before anything else sees it | **9-11% of the test fold is already in train** (measured below) |
# | 3 | Which five endpoints, and why | The headline axis is `\|corr(cLogP, y)\|`; the wrong five gives no axis |
# | 5 | Whole groups to whichever fold is furthest short of quota | A **4-molecule test fold** (measured below) |
# | 6 | Fit every scaler on the train fold only | The shift you are studying gets scaled away |
# | 7 | `log10` the clearance target | The **ceiling control fails**, and the endpoint is unusable |
#
# Everything runs on CPU in about a minute.

# %%
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

warnings.filterwarnings("ignore")

from auxalign.harness.paths import REPO_ROOT
from auxalign.data.loaders import ENDPOINTS, load_endpoint
from auxalign.data.similarity import sim_to_train
from auxalign.data.splits import DEFAULT_FRAC, _grouped_assign
from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL, apply_publication_style, figure_size

C = apply_publication_style(context="notebook")
# Not `Path.cwd().parent`: that heuristic only holds when the kernel was started inside
# notebooks/, and breaks the moment a notebook is executed from anywhere else (which
# `make notebooks-check` does). REPO_ROOT is derived from the installed package location.
REPO = Path(REPO_ROOT)

PAPER_ENDPOINTS = ["aqsoldb", "lipophilicity", "caco2_wang", "ld50_zhu", "clearance_microsome"]
SHIFTED = ["scaffold", "umap", "mw", "logp"]
ALL_SPLITS = ["random"] + SHIFTED
print(f"{len(ENDPOINTS)} endpoints registered; {len(PAPER_ENDPOINTS)} used in the paper")

# %% [markdown]
# ## 1. What this stage has to produce, and why it is load-bearing
#
# Every downstream number is a function of one object: an `Endpoint` holding features `X`, targets
# `y`, and three index arrays. The paper's central claim is a **trend across endpoints** — the
# available adaptation headroom stays flat while the realized benefit collapses — so the five
# endpoints are not five replicates. They are five *points on an axis*, and the axis is chosen here.
#
# If the axis is mis-measured, the headline is a plot of noise. So we start by measuring it.

# %% [markdown]
# ## 2. Decision — every structure is curated before anything else sees it
#
# This step runs first and decides **which molecules exist**. Every number below — the axis, the
# splits, the scalers — is computed on whatever it leaves behind, so it is the one decision that can
# invalidate all the others at once.
#
# Each record is standardized (largest organic fragment, counterions stripped, neutralized,
# stereochemistry removed) and records describing the same structure are then resolved into one. The
# counterfactual is `curation="raw"`: take the source files exactly as they ship.
#
# The consequence is not subtle. Our featurizers see neither counterions nor chirality
# (`GetMorganGenerator` and `MurckoScaffoldSmiles` are both called without them), so an uncurated
# salt/free-base or enantiomer pair is **one input vector carrying two different labels** — and the
# sampler is free to put one in train and the other in test.

# %%
from auxalign.data.curate import standardize_one  # noqa: E402


def same_molecule_key(smiles):
    """A key on which two records of the *same compound* collide.

    Comparing the SMILES strings directly does not work, and that is the whole point: a salt and its
    free base are different strings, so a string check reports **no overlap** exactly where a chemist
    would see the same molecule twice. The leakage below is invisible without this step, which is why
    it went unnoticed. On the curated arm this is a no-op — the strings are already the key.
    """
    out = []
    for s in smiles:
        k, _ = standardize_one(s)
        out.append(k if k else s)
    return out


print(f"{'endpoint':<14}{'curation':<10}{'n':>7}{'dup structures':>16}{'test mols also in train':>26}")
for name in ["aqsoldb", "caco2_wang"]:
    for cur in ["raw", "v1"]:
        e = load_endpoint(name, split="random", seed=0, curation=cur)
        key = same_molecule_key(e.smiles)
        train = {key[i] for i in e.train}
        leak = sum(1 for i in e.test if key[i] in train)
        dup = len(key) - len(set(key))
        print(f"{name:<14}{cur:<10}{len(e.smiles):>7}{dup:>16}"
              f"{f'{leak} / {len(e.test)}  ({100 * leak / len(e.test):.0f}%)':>26}")

# %% [markdown]
# `random` is the **in-distribution control arm** — the baseline every shifted result is measured
# against — so leakage there inflates the reference the whole study is read relative to.
#
# ### 2a. The ordering trap, live
#
# The obvious implementation is "standardize, then drop anything with a non-organic element". It is
# wrong in both directions, and neither failure raises: RDKit's `ChargeParent` does not reject a
# compound it cannot handle, it returns a *plausible* one.

# %%
for smi, what in [
    ("[Cr].[F].[F].[F]", "chromium trifluoride"),
    ("N.N.Cl[Pt]Cl", "cisplatin"),
    ("[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1", "ferrocene"),
    ("CC(=O)[O-].[Na+]", "sodium acetate"),
]:
    from rdkit import Chem as _C
    from rdkit.Chem.MolStandardize import rdMolStandardize as _S

    naive = _C.MolToSmiles(_S.ChargeParent(_C.MolFromSmiles(smi)))
    kept, reason = standardize_one(smi)
    verdict = f"kept as {kept}" if kept else f"rejected ({reason})"
    print(f"  {what:<22} naive -> {naive:<14}   ours -> {verdict}")

# %% [markdown]
# The first three must not survive, and a naive pipeline keeps all of them: chromium trifluoride
# becomes `[Cr]`, cisplatin becomes *ammonia*, ferrocene becomes *cyclopentadiene* — each still
# carrying the label measured on the original compound. Requiring carbon catches the first two;
# ferrocene's `Fe(2+)` is a bare ion with **no bonds at all**, so only auditing the fragments that are
# about to be *discarded* catches it.
#
# Sodium acetate is the symmetric error: an element filter applied to the whole molecule throws it
# away along with 515 other ordinary AqSolDB carboxylates, whose parents are perfectly representable.
#
# > **The rule this leaves behind:** the fragment audit runs on the raw parse, *before* any
# > standardizer. Full accounting per endpoint — every rejection reason and count — is in
# > `docs/08_curation.md`; the appendix table is generated from the endpoints themselves.

# %% [markdown]
# ## 3. Decision — the five endpoints span `|corr(cLogP, y)|`, not "difficulty"
#
# The tempting framing is easy vs. hard endpoints. It was rejected because "difficulty" is not
# operationalized anywhere: a high-error endpoint might be hard to *predict* while still having
# plenty of adaptation headroom. What the pipeline can actually measure is how much of the label a
# **computable descriptor** explains — and that is what the auxiliary task has to work with.
#
# So the axis is `|corr(cLogP, y)|` **on the training fold** (never the test fold — that would be
# using held-out labels to choose an experiment). Below it is recomputed from the curated endpoints.

# %%
from rdkit import Chem  # noqa: E402
from rdkit.Chem import Crippen  # noqa: E402


def clogp_of(smiles_list):
    out = np.full(len(smiles_list), np.nan)
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = Crippen.MolLogP(m)
    return out


rows = []
for name in PAPER_ENDPOINTS:
    ep = load_endpoint(name, split="scaffold", seed=0)
    lp = clogp_of([ep.smiles[i] for i in ep.train])
    yt = ep.y[ep.train]
    ok = np.isfinite(lp)
    rows.append(
        {
            "endpoint": name,
            "n": len(ep.y),
            "n_train": len(ep.train),
            "n_test": len(ep.test),
            # |corr| on TRAIN only. Using the test fold here would be selecting the experiment
            # with the labels the experiment is supposed to be blind to.
            "abs_corr": abs(float(np.corrcoef(lp[ok], yt[ok])[0, 1])),
        }
    )
rows.sort(key=lambda r: -r["abs_corr"])
for r in rows:
    print(f"  {r['endpoint']:22s} n={r['n']:5d}  test={r['n_test']:5d}  |corr(cLogP,y)|={r['abs_corr']:.3f}")

# %%
fig, ax = plt.subplots(figsize=figure_size(width="text", aspect=0.42))
ys = np.arange(len(rows))[::-1]
vals = [r["abs_corr"] for r in rows]
# Lollipop, not bars: the quantity is a position on a continuous axis, and bar area would imply a
# part-of-whole reading that |corr| does not have.
ax.hlines(ys, 0, vals, color=NEUTRAL, lw=1.2, zorder=1)
ax.scatter(vals, ys, s=64, color=CATEGORICAL_COLORS[0], zorder=3)
for y, r in zip(ys, rows):
    ax.text(r["abs_corr"] + 0.015, y, f"{r['abs_corr']:.2f}", va="center", fontsize=8)
    ax.text(0.01, y + 0.30, f"n={r['n']:,} (test {r['n_test']:,})", va="bottom", fontsize=7,
            color=NEUTRAL)
ax.set_yticks(ys)
ax.set_yticklabels([r["endpoint"] for r in rows])
ax.set_xlim(0, max(vals) * 1.18)
ax.set_xlabel(r"$|\mathrm{corr}(\mathrm{cLogP},\ y)|$ on the training fold")
ax.set_title("The axis the paper's headline is plotted against", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# **What this buys, and what it costs.** The axis spans a factor of ~8, which is what makes a trend
# visible at all. The cost is visible in the same figure: reaching the low end meant accepting two
# endpoints with `n < 1200`, whose test folds hold ~90–110 molecules against AqSolDB's ~1000. Their
# intervals are correspondingly wide, and the paper reports them as wide rather than averaging them
# in silently.
#
# > **Decision recorded honestly:** no large dataset in the workspace has weak cLogP dominance. The
# > choice was "small endpoints at the ends of the axis" or "no axis". We took the axis and report
# > the resulting imprecision.
#
# ### 3a. Train fold or whole dataset? — a discrepancy this notebook caught
#
# The numbers printed above are **train-fold** correlations, and they do *not* match the constants
# the paper plots (`CLOGP_DOMINANCE`). Writing this notebook is what surfaced that. The question is
# worth working through, because the answer is not the obvious one.

# %%
from auxalign.figures import CLOGP_DOMINANCE, compute_clogp_dominance  # noqa: E402

whole = compute_clogp_dominance()
print(f"{'endpoint':22s} {'paper':>7s} {'whole':>7s} " + "".join(f"{s:>9s}" for s in ALL_SPLITS))
for name in PAPER_ENDPOINTS:
    line = f"{name:22s} {CLOGP_DOMINANCE[name]:7.3f} {whole[name]:7.3f}"
    for sp in ALL_SPLITS:
        ep = load_endpoint(name, split=sp, seed=0)
        lp = clogp_of(ep.smiles)
        tr = ep.train
        ok = np.isfinite(lp[tr])
        line += f" {abs(np.corrcoef(lp[tr][ok], ep.y[tr][ok])[0, 1]):8.3f}"
    print(line)

# %% [markdown]
# Two things fall out.
#
# **The paper's constants are the whole-dataset correlation**, matching that column exactly. The
# prose said "on the training fold". One of the two had to change.
#
# **The train-fold value is not a property of the endpoint at all — it is a property of the split.**
# Look at the Caco-2 row: `0.419` under the `mw` split and **`0.012`** under the `logp` split. That
# is not noise. The `logp` split holds out the most lipophilic molecules, so the training fold that
# remains has almost no cLogP variation left to correlate with the label. A property split *removes
# the very relationship the axis is trying to measure*.
#
# So there is no single "training-fold value" to put on a five-point figure, and the whole-dataset
# number is the correct choice. It does read test labels — but only to **order and label** the
# endpoints, never to fit, select or gate anything, so it cannot enter a result.
#
# > **What changed because of this section.** The paper's wording was corrected in two places;
# > `CLOGP_DOMINANCE` gained a docstring stating the choice and its justification; and
# > `compute_clogp_dominance()` plus `tests/test_dominance_axis.py` now derive and pin the constants,
# > so the axis can never drift away from the data again. The pinned values are re-derived whenever
# > the molecule set changes — which is why curation in §2 had to land before this section could be
# > trusted.
#
# This is the failure mode the series is for: a hardcoded constant that nothing recomputes, described
# in prose by someone who assumed what it was.

# %% [markdown]
# ## 4. What "shift" means here — five splits, measured rather than asserted
#
# A split is an experimental axis, not a preprocessing detail. `random` is the in-distribution
# control; `scaffold` and `umap` hold out whole structural groups; `mw` and `logp` sort by a property
# and hold out the extreme end.
#
# Rather than assert that these differ in severity, we measure it: for every test molecule, the mean
# Tanimoto similarity to its 5 nearest **training** molecules. That is the quantity a model actually
# faces at test time.

# %%
sims = {}
for split in ALL_SPLITS:
    ep = load_endpoint("aqsoldb", split=split, seed=0)
    sims[split] = sim_to_train(
        [ep.smiles[i] for i in ep.test], [ep.smiles[i] for i in ep.train], k=5
    )
    print(f"  {split:9s} n_test={len(ep.test):5d}  median sim to train = {np.median(sims[split]):.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=figure_size(width="text", aspect=0.40))
for i, split in enumerate(ALL_SPLITS):
    col = NEUTRAL if split == "random" else CATEGORICAL_COLORS[i - 1]
    lw = 2.2 if split == "random" else 1.6
    axes[0].hist(sims[split], bins=50, range=(0, 0.8), density=True, histtype="step",
                 color=col, lw=lw, label=split)
    xs = np.sort(sims[split])
    axes[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs), color=col, lw=lw, label=split)

# One shared x label under both panels: it names the same variable twice, and at this width two
# copies of it collide in the middle (measured: a 126px overlap).
fig.supxlabel("mean Tanimoto to 5 nearest training molecules", fontsize=9, y=0.02)
axes[0].set_ylabel("density")
axes[0].set_title("PDF", loc="left", fontsize=9)
axes[1].set_ylabel("cumulative fraction")
axes[1].set_title("CDF — how much of the test set is this far out?", loc="left", fontsize=9)
axes[1].legend(frameon=False, fontsize=7, loc="lower right")
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
fig.suptitle("AqSolDB: the five splits produce genuinely different amounts of shift", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# The CDF is the more honest read of the two. It shows `random` lying to the right of everything —
# its test molecules are the most similar to training — and the four shifted splits stacked to its
# left. But it also shows the shifted splits **crossing each other**: they are not cleanly ordered
# from mild to severe, so "umap is the strongest shift" is not a claim this figure supports for every
# quantile. That is why all four shifted splits are reported, never a single representative one.

# %% [markdown]
# ## 5. Decision — whole groups go to whichever fold is furthest short of its quota
#
# This is the section where a plausible-looking implementation destroys an experiment.
#
# A grouped split must keep a scaffold (or a UMAP cluster) entirely inside one fold. The obvious
# implementation is **sequential**: fill train to its quota, then val, then put the remainder in test.
# The implementation used instead assigns each group to whichever fold currently has the **largest
# deficit**.
#
# Both are correct in the sense that no group is split. Here is what they actually produce.

# %%
def sequential_assign(groups, n, frac=DEFAULT_FRAC, seed=0):
    """The natural implementation: fill train, then val, then dump the rest into test.

    This is what the code did before, and what focalign still does. Every fold overshoots its quota
    by up to one group, and the LAST fold absorbs all the overshoot.
    """
    import hashlib

    ordered = sorted(
        groups, key=lambda g: (len(g), hashlib.md5(f"{seed}|{g[0]}".encode()).digest()), reverse=True
    )
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    folds = [[], [], []]
    for g in ordered:
        if len(folds[0]) < n_tr:
            folds[0] += g
        elif len(folds[1]) < n_va:
            folds[1] += g
        else:
            folds[2] += g
    return tuple(np.asarray(f, dtype=int) for f in folds)


# Rebuild AqSolDB's UMAP cluster groups exactly as the splitter sees them.
ep_umap = load_endpoint("aqsoldb", split="umap", seed=0)
n_mol = len(ep_umap.y)
labels = np.full(n_mol, -1, dtype=int)
for fold_idx, fold in enumerate([ep_umap.train, ep_umap.val, ep_umap.test]):
    labels[fold] = fold_idx
# The cluster identity itself is not stored on the Endpoint, so reconstruct the groups from the
# cached UMAP labels the splitter used.
from auxalign.data.featurize import CACHE_DIR  # noqa: E402
import hashlib, os  # noqa: E402

content = hashlib.md5("\x01".join(ep_umap.smiles).encode()).hexdigest()[:8]
key = hashlib.md5(f"umap|{content}|s0|c10|nn100|md0.1".encode()).hexdigest()[:12]
path = os.path.join(CACHE_DIR, f"umap_{key}.npz")
cluster_labels = np.load(path)["labels"]
groups = [list(np.flatnonzero(cluster_labels == c)) for c in np.unique(cluster_labels)]
print(f"{len(groups)} UMAP clusters, sizes: {sorted((len(g) for g in groups), reverse=True)}")

quotas = (int(0.8 * n_mol), int(0.1 * n_mol), n_mol - int(0.8 * n_mol) - int(0.1 * n_mol))
seq = sequential_assign(groups, n_mol)
deficit = _grouped_assign(groups, n_mol, DEFAULT_FRAC, 0)
print(f"\n{'':12s} {'train':>8s} {'val':>8s} {'test':>8s}")
print(f"{'quota':12s} {quotas[0]:8d} {quotas[1]:8d} {quotas[2]:8d}")
print(f"{'sequential':12s} {len(seq[0]):8d} {len(seq[1]):8d} {len(seq[2]):8d}   <-- the bug")
print(f"{'deficit-fill':12s} {len(deficit[0]):8d} {len(deficit[1]):8d} {len(deficit[2]):8d}   <-- what runs")

# %%
fig, ax = plt.subplots(figsize=figure_size(width="text", aspect=0.38))
labels_x = ["train", "val", "test"]
x = np.arange(3)
w = 0.26
bars = [
    ("quota", quotas, NEUTRAL),
    ("sequential fill", [len(f) for f in seq], CATEGORICAL_COLORS[1]),
    ("largest-deficit fill", [len(f) for f in deficit], CATEGORICAL_COLORS[2]),
]
for i, (lab, vals, col) in enumerate(bars):
    b = ax.bar(x + (i - 1) * w, vals, w * 0.92, label=lab, color=col)
    ax.bar_label(b, fmt="%d", fontsize=7, padding=2)
ax.set_xticks(x)
ax.set_xticklabels(labels_x)
ax.set_ylabel("molecules")
ax.set_title("AqSolDB, UMAP split: the same 'correct' constraint, two implementations", loc="left")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", alpha=0.25)
fig.tight_layout()
plt.show()

# %% [markdown]
# **This is the failure the codebase exists to prevent.** With ten clusters of ~1000 molecules,
# sequential filling overshoots train and val by up to one whole cluster each, and every molecule of
# that overshoot comes out of test. The test fold collapses.
#
# Why it stayed invisible for so long: with a *scaffold* split there are thousands of singleton
# groups, so each fold overshoots by at most one molecule and the bug is unobservable. It only bites
# where the groups are large — which is exactly the strong-shift split the paper needs most.
#
# **Effect on results.** Fixing this changed AqSolDB's scaffold fold *membership* while leaving its
# sizes unchanged at the time — identical sizes, different molecules. Every one of the 145
# already-computed cells on that split had to be discarded and re-run. Fold sizes matching is *not*
# evidence that a split is unchanged. (The sizes quoted then predate curation; today's are printed
# in §3.)
#
# > **The rule this leaves behind:** read `n_test` off the endpoint before trusting any split. A
# > grouped split does not give you the fold sizes you asked for, and cannot — the quotas are only
# > satisfiable if the group sizes happen to divide them.

# %% [markdown]
# ## 6. Decision — every scaler is fit on the train fold only
#
# The order is: **split first, then fit scalers on train.** Reversing it is the single easiest way to
# manufacture the effect this project measures.
#
# The reason is specific to shifted splits. On the `mw` split the test fold *is* the heavy tail. A
# scaler fit on all the data centres that tail; a scaler fit on train alone leaves it where it
# belongs — shifted. Since the whole study is about what a model does when its inputs move, scaling
# the movement away would leave nothing to measure.

# %%
ep_mw = load_endpoint("aqsoldb", split="mw", seed=0)
# Original logS units, taken off the endpoint itself. NOT re-read from the source file and sliced:
# curation drops and merges rows, so the file's row order no longer corresponds to the endpoint's
# fold indices at all. `inverse_y` inverts the train-fold z-scoring, so this is aligned by
# construction rather than by assumption.
y_raw = ep_mw.inverse_y(ep_mw.y)

# Train-only standardization is what the pipeline does; global is the counterfactual.
mu_tr, sd_tr = y_raw[ep_mw.train].mean(), y_raw[ep_mw.train].std()
mu_all, sd_all = y_raw.mean(), y_raw.std()
test_train_only = (y_raw[ep_mw.test] - mu_tr) / sd_tr
test_global = (y_raw[ep_mw.test] - mu_all) / sd_all

fig, ax = plt.subplots(figsize=figure_size(width="text", aspect=0.38))
bins = np.linspace(-4, 4, 60)
ax.hist((y_raw[ep_mw.train] - mu_tr) / sd_tr, bins=bins, density=True, color=NEUTRAL, alpha=0.35,
        label="train fold (reference)")
ax.hist(test_train_only, bins=bins, density=True, histtype="step", lw=2.0,
        color=CATEGORICAL_COLORS[2], label=f"test, train-only scaler (mean {test_train_only.mean():+.2f})")
ax.hist(test_global, bins=bins, density=True, histtype="step", lw=2.0, ls="--",
        color=CATEGORICAL_COLORS[1], label=f"test, global scaler (mean {test_global.mean():+.2f})")
ax.axvline(0, color="k", lw=0.8, alpha=0.4)
ax.set_xlabel("standardized solubility")
ax.set_ylabel("density")
ax.set_title("AqSolDB, MW split: a global scaler moves the shift toward zero", loc="left")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
plt.show()
print(f"test-fold mean, train-only scaler: {test_train_only.mean():+.3f}")
print(f"test-fold mean, global scaler:     {test_global.mean():+.3f}")
print(f"the global scaler absorbs {100*(1-abs(test_global.mean())/abs(test_train_only.mean())):.0f}% "
      "of the measured target shift")

# %% [markdown]
# The gap is the leak. The same argument applies to the **input** scaler for dense featurizers, and
# to the aux-task targets — all of them are fit on train alone for the same reason.
#
# A second, subtler consequence: because `y` is z-scored on the train fold, every MAE in this project
# is in **standardized units**. That is why the paper reports ΔMAE as a percentage of each cell's own
# unadapted baseline — a percentage is invariant to the scaling, a raw number is not.

# %% [markdown]
# ## 7. Decision — the clearance target is `log10`-transformed
#
# Four of the five endpoints are already log quantities (logS, logD, log P_app, log(1/LD50)). The
# fifth, microsomal clearance, ships from TDC as a raw rate. Transforming it looks like tuning, so
# it needs a stated reason that is not "it worked better".
#
# The stated reason is that **the ceiling control fails without it**. Here is the mechanism, computed
# directly.

# %%
# The curated endpoint, back in its own units. The loader applies log10 before the endpoint is
# built, so `inverse_y` returns log10 clearance and 10** recovers the rate TDC ships. Taken from the
# endpoint rather than the source file so the distribution shown is the one actually trained on.
ep_clr = load_endpoint("clearance_microsome", split="random", seed=0)
log10 = ep_clr.inverse_y(ep_clr.y).astype(np.float64)
raw = 10.0**log10


def skew(v):
    v = np.asarray(v, dtype=np.float64)
    return float(((v - v.mean()) ** 3).mean() / v.std() ** 3)


print(f"raw   : n={len(raw)} range {raw.min():.1f}-{raw.max():.1f}  std={raw.std():.1f}  skew={skew(raw):+.2f}")
print(f"log10 : range {log10.min():.2f}-{log10.max():.2f}  std={log10.std():.2f}  skew={skew(log10):+.2f}")

fig, axes = plt.subplots(1, 3, figsize=figure_size(width="text", aspect=0.30))
axes[0].hist(raw, bins=45, color=CATEGORICAL_COLORS[1])
axes[0].set_title(f"raw target (skew {skew(raw):+.2f})", loc="left", fontsize=9)
axes[0].set_xlabel(r"CL$_{int}$ ($\mu$L/min/mg)")
axes[1].hist(log10, bins=45, color=CATEGORICAL_COLORS[2])
axes[1].set_title(f"log10 target (skew {skew(log10):+.2f})", loc="left", fontsize=9)
axes[1].set_xlabel(r"$\log_{10}$ CL$_{int}$")

# The mechanism: how concentrated is the squared error an MSE fit is trying to minimize?
for v, col, lab in [(raw, CATEGORICAL_COLORS[1], "raw"), (log10, CATEGORICAL_COLORS[2], "log10")]:
    d = np.sort((v - v.mean()) ** 2)[::-1]
    axes[2].plot(100 * np.arange(1, len(d) + 1) / len(d), 100 * np.cumsum(d) / d.sum(),
                 color=col, lw=2.0, label=lab)
axes[2].axvline(5, color="k", lw=0.8, ls=":", alpha=0.6)
axes[2].set_xlabel("% of molecules, worst first")
axes[2].set_ylabel("% of total squared error")
axes[2].set_title("what an MSE fit is actually chasing", loc="left", fontsize=9)
axes[2].legend(frameon=False, fontsize=8)
axes[2].set_xlim(0, 40)
for a in axes:
    a.spines[["top", "right"]].set_visible(False)
    a.grid(alpha=0.25)
fig.tight_layout()
plt.show()

f_raw = 100 * np.cumsum(np.sort((raw - raw.mean()) ** 2)[::-1])[int(0.05 * len(raw))] / ((raw - raw.mean()) ** 2).sum()
f_log = 100 * np.cumsum(np.sort((log10 - log10.mean()) ** 2)[::-1])[int(0.05 * len(log10))] / ((log10 - log10.mean()) ** 2).sum()
print(f"\ntop 5% of molecules carry {f_raw:.0f}% of the squared error on the raw scale, "
      f"{f_log:.0f}% on log10")

# %% [markdown]
# The right-hand panel is the argument. On the raw scale a handful of molecules carry most of the
# squared error, so an MSE fit spends its capacity there and the `oracle_residual` control — which
# adapts on the model's true error and is supposed to bound the available headroom — has nothing
# coherent to descend.
#
# **Measured effect (from the sweep, not recomputed here):** on the raw scale `oracle_residual`
# returns **+0.03%** against −9% to −12.6% on every other endpoint. A cell whose *ceiling control*
# fails is uninterpretable by this repo's own rules, so the endpoint could not have been used
# untransformed. After `log10` its oracle sits at **+8.5%**, in line with the other four.
#
# > **Why this is a decision and not tuning:** the transform was chosen by a control failing, not by
# > a headline improving, and it makes the endpoint *commensurate* with the other four rather than
# > moving it toward any particular answer. The alternative — dropping the endpoint — would have cost
# > the low end of the axis in §3.

# %% [markdown]
# ## 8. What this stage hands downstream
#
# | Decision | Counterfactual | Measured consequence |
# |---|---|---|
# | curate every structure first | source files as they ship | **9-11% of the random-split test fold already in train** |
# | `\|corr(cLogP, y)\|` as the axis | "difficulty" | an 8× axis; the price is two endpoints with test folds of ~80–110 |
# | largest-deficit group assignment | sequential fill | test fold **4 molecules** instead of ~1000 |
# | train-fold-only scalers | global scaler | most of the target shift absorbed |
# | `log10` clearance | raw scale | ceiling control returns +0.03% and the endpoint is unusable |
#
# Two habits this stage should leave you with, both of which cost real re-runs to learn:
#
# 1. **Read `n_test` before trusting a split.** Grouped splits cannot hit their quotas exactly.
# 2. **Fold sizes matching is not fold membership matching.** When the assignment rule changed,
#    AqSolDB's scaffold split kept its fold sizes and changed which molecules were in each —
#    silently invalidating 145 completed cells.
#
# **Next:** `03_training_and_heads.py` — the trunk is trained on the main loss only, and then two
# separate calibration decisions are made about the heads. One of them moves a control from 0.12 to
# 1.00.
