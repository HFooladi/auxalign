# Is the auxiliary--label relation invariant across groupings of the data?

Written after the fact, not as a pre-registration: this analysis re-describes folds that already
exist and trains no model. It adds panels (d)-(e) to `fig:si:clogp_folds` (Figure S2) and the table
`tab:si:invariance`.

## 1. The question, and why the paper already needs it

`paper_journal/sections/04-discussion.tex` explains the paper's own negative result -- that TTT
gave no OOD advantage over ID -- by asserting an invariance:

> In our case, cLogP and the other physicochemical descriptors are equally informative for the
> random, scaffold, and UMAP splits: they provide almost equal information and have almost equal
> correlation with the label, regardless of the splitting method.

It cites Figure S2, which plots `r(cLogP, label)` in every fold of every split but carries no
statistic. This file supplies one, for all eight Tier-A descriptors. The framing is the standard
one for out-of-distribution work: a relationship is *invariant* if it is the same across
environments, and the environments here are the ways one can partition the data
(Peters et al. 2016; Arjovsky et al. 2019; Krueger et al. 2021).

## 2. The null is the whole problem, and the obvious null is wrong

Read off Figure S2, the test-fold correlation plainly moves under the scaffold and UMAP splits
while the train-fold correlation does not. AqSolDB, five seeds:

```
            train                                   test
random    -0.717 -0.715 -0.723 -0.718 -0.727    -0.750 -0.766 -0.704 -0.736 -0.692
scaffold  -0.760 -0.753 -0.754 -0.756 -0.759    -0.531 -0.598 -0.608 -0.606 -0.538
umap      -0.772 -0.734 -0.716 -0.726 -0.698    -0.621 -0.366 -0.252 -0.721 -0.494
```

The first null tried was the textbook one: Fisher z with SE `1/sqrt(n-3)`. Against it the scaffold
drift on AqSolDB reads **11.5x** its noise floor and every descriptor looks non-invariant under
UMAP (2.2x to 3.4x). **Those numbers are wrong.** Two assumptions fail, both anti-conservatively:

1. **The folds partition one fixed dataset.** Train and test `r` are complementary halves of a
   finite set, not two independent draws from a superpopulation, so the variance of their
   difference is not the sum of their variances.
2. **Whole groups move together.** A scaffold split never splits a Murcko group and a UMAP split
   never splits a cluster, so the independent unit is the group. Measured over the 405 fold
   partitions, a scaffold-clustered bootstrap of `r` gives a standard error **1.16x** the naive
   one at the median (IQR 1.04--1.55, max 6.89x, larger than naive in 85% of them).

**The null used instead is re-randomization.** Rebuild the split from the *same group structure* at
the *same fold sizes*, assigning groups in random order rather than
`splits._grouped_assign`'s largest-first order. Largest-first is the single ingredient that turns a
partition into a shift -- train takes the dense core of chemical space, test the rare outlying
groups -- so randomizing only the order isolates it while holding the finite-population dependence,
the group sizes, the fold sizes and the label distribution exactly fixed, because it is the same
molecules in the same groups.

`tests/test_invariance.py::test_assign_groups_reproduces_grouped_assign` pins that the null's
assignment loop reproduces `_grouped_assign`'s output exactly when handed its largest-first order,
so the two differ in the ordering and in nothing else.

For the `random` split the groups are singletons, so the matched null **is** that split's own
construction. That makes the random column the analysis's floor: any systematic excess there would
mean the null is misbuilt. `build_artifacts._invariance_rows` raises rather than returning a number
if it fails.

## 3. What it returns

Mean |z(r_test) - z(r_train)| over the nine endpoints, cLogP, against the matched null:

| split | observed | matched null | mean ratio | 95% CI (resampling endpoints) |
|---|---|---|---|---|
| random | 0.049 | 0.057 | 0.92 | [0.70, 1.17] |
| scaffold | 0.124 | 0.093 | **1.31** | **[1.05, 1.61]** |
| umap | 0.163 | 0.171 | 0.98 | [0.78, 1.17] |

Three readings, in order of how much they change what the paper says.

**(a) The UMAP effect is entirely mechanical.** It produces by far the largest raw movement
(0.163, more than three times the random split's) and *none of it* survives its own null. Holding
out whole ~1000-molecule clusters moves a correlation that much whatever order the clusters are
dealt in. The most visually dramatic thing in Figure S2 is not evidence of anything.

**(b) The scaffold split does degrade the relation, by about a third.** 1.31x, CI excluding 1. Per
endpoint and after BH over the 27 endpoint x split cells, **exactly one cell exceeds its null**:
AqSolDB under the scaffold split, 2.08x, q = 0.003. Kinetic solubility is next at 1.94x, q = 0.068.

**(c) It is cLogP's relation that degrades, not descriptors in general.** Under the scaffold split
cLogP is 1.31x while the median of the other seven is **0.79x**, and five of the seven have
intervals lying below 1 (`tab:si:invariance`). This is what one would expect of the
best-correlated descriptor: it has the most to lose when the held-out chemotypes change.

So the Discussion's claim stands, in a form that is now measured rather than eyeballed -- with one
named exception, and the exception is the endpoint carrying the paper's largest TTT gain.

## 4. What this does not establish

- **Not a claim about the model.** Every quantity is a function of (SMILES, label, fold
  membership). No trunk is trained and no TTT number is touched.
- **Not a link to the realized gain.** AqSolDB being both the one non-invariant cell and the
  largest-gain endpoint is an observation over nine points, not a tested relationship.
- **Only the three pinned grouping schemes.** `splits.SPLITTERS` also offers `mw` and `logp`
  property splits, which would anchor the adversarial end of the axis -- a `logp` split destroys
  `r(cLogP, y)` by construction (`docs/17` 5). They are deliberately not used: the analysis stays
  inside the 135 folds every result in the paper was scored on.
- **The nulls are 1000 draws and the observed arm is five seeds.** The permutation p compares the
  observed mean of five against the null distribution of a mean of five, which is what keeps the
  random column honest; it is still a five-sample arm, and the per-cell intervals are wide.

## 5. Where it lives

| | |
|---|---|
| estimators | `src/auxalign/stats/invariance.py`; clustered correlation bootstrap in `stats/clustered.py` |
| precompute | `scripts/invariance_axis.py` -> `results/invariance_folds.json` (~15 min, 135 folds x 8 descriptors x 3 partitions) |
| figure | `build_artifacts.build_fig_si_clogp_folds`, panels (d)-(e) |
| table | `build_artifacts.build_tab_si_invariance` -> `tab:si:invariance` |
| macros | `build_artifacts._invariance_numbers` -> `\invRatio*`, `\invRatioCI*`, `\invDescRatio*`, `\invWorst*` |
| tests | `tests/test_invariance.py` |

Row 1 of the figure now reads its correlations from the cache rather than recomputing them from
135 endpoint loads. The cache rounds to six decimals, so row 1's markers move by at most 5e-7 in
`r` -- about 4e-4 of a pixel. Its panel geometry is unchanged to 1e-16 in (the old margins
converted to inches and re-fractionalized against the taller canvas), and `_invariance_cache`
pin-checks every fold against `paper_folds.json` on read, which is a stronger guard than the live
loop it replaces because it now covers all five panels rather than three.
