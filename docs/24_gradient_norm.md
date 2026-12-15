# Does the auxiliary gradient at test time explain when TTT works?

Prompted by a collaborator's comment, 2026-11-30:

> I would also look to see if your self-supervised task is challenging enough for the model. You
> can diagnose this by looking at the gradient norms from the self-supervised task to see if there
> is any actual updating going on.

The hypothesis to test: TTT needs a live auxiliary gradient at test time; the graph encoder's null
may be gradient starvation; and **both** the aux-label correlation and the updatable gradient
govern success.

Everything here is recomputed from recorded files by `scripts/exploratory/gradient_norm_analysis.py`
(`results/gradient_norm_report.txt`). No model is trained, no measurement is added, no GPU is
used. **No paper artifact is touched** — the user asked for results first.

## 0. Most of this question was already answered here

Stated first so nothing below reads as new when it is not.

| already established | where |
|---|---|
| Gradient magnitude adds nothing over the cosine, within cell: inner product vs cosine **+0.006 [−0.004, +0.017]** on deployable tasks, winning 114/240 | `docs/07` §1 |
| Magnitude terms carry \|ρ\| ≤ 0.23 on every deployable task; the oracle's apparent advantage is label information | `docs/07` §2 |
| The scalar descriptors reduce their aux loss 72–78% in 10 steps; the SSL and high-dimensional targets move 2–17%, and the honest reading of the SSL nulls is *"no effect under this step budget"* | `docs/11` §2 |
| Reducing the aux loss harder does **not** help more — on cLogP ρ = **−0.189** (p = 0.007) | `docs/11` §3 |
| *"TTT works **harder** on the GNN and achieves less"* — the inner loop descends further on the D-MPNN (70.5% vs 46.3% on lipophilicity) | `docs/15` §8.3 |
| D-MPNN probe (3,0) has the **largest** residual and a **24×** larger gradient, and moves the prediction **50× less**: *"a residual is not sufficient"* | `docs/20` §9.3 |
| The D-MPNN's gradient is not orthogonal — 2.0× its own floor at `norm`, 4.7× at `mean`, MLP 5.3×. What `norm` destroys is the **consistent sign** (70.0% of folds positive vs 88.9%) | `docs/20` §10 |

`scripts/exploratory/gradient_norm_analysis.py` §1 re-derives three of these exactly as a slice check and
refuses to print anything else if they disagree.

## 1. The reframing: there is a clip, and it decides what the question means

`ttt/adapt.py::TTTConfig.grad_clip` is **1.0**, applied every step. The update is

```
theta <- theta - lr * min(1, 1/||g||) * g
```

So **above** ‖g‖ = 1 the magnitude is *erased*: every supra-clip cell takes a step of exactly
`lr` in the gradient direction, and ‖g‖ cannot matter. **Below** 1 the step shrinks in proportion.
"Is there enough gradient to update with?" is therefore not a question about ‖g‖ at all — it is a
question about ‖g‖ **against 1.0**, and the useful quantity is the step multiplier `min(‖g‖, 1)`.

Nothing in the repo had asked it that way. `docs/20` notes the caveat once, five sections away
from the table it undercuts.

## 2. What `mean_norm_aux` actually is, and why 54 is not a large number

The first reaction to the table below should be the right one: `mean_norm_aux` ≈ 54 for cLogP
looks implausible. It is real, it is not a bug, and it decomposes exactly.

For a scalar-MSE auxiliary, `‖∇L_aux‖ = 2·|r_aux|·‖∇ẑ‖`. At the probe cells of
`phase3_ttt_v2` (cLogP, mlp): `aux_loss` 0.886 so `|r_aux|` ≈ 0.94, and the implied `‖∇ẑ‖` ≈ 29 —
about **5×** the main head's `‖∇ŷ‖` ≈ 5.8. Both factors are large, and the second is the bigger
one. It is a property of **how the aux head was fitted**, not of cLogP: under `probe` the head is
a closed-form ridge fit on a frozen trunk (`head_alpha` = 10 at the paper's probe cells), and
`∇_θ ẑ = Jᵀw_aux`, so the norm scales with `‖w_aux‖`.

Under **`joint`** — the regime the paper actually reports — the same quantity is **6.0, not 54**,
with `‖∇ẑ‖` ≈ 4.5 = **0.6×** `‖∇ŷ‖`. That is the sane regime. The 54 is the probe arm's
ridge-fit head, and it should never be read as "cLogP produces a huge gradient".

### 2a. Target dimensionality makes the cross-task comparison invalid

`AuxTask.loss` is `((z_hat - z) ** 2).mean()` — a mean over **output dimensions** as well as over
the batch. A *d*-dimensional target therefore has its gradient divided by *d*. The evidence is
exact: `ecfp1024` → `ecfp2048` is a 2× change in *d* and the norm halves, 0.42 → 0.21 (mlp) and
0.27 → 0.14 (dmpnn).

So `mean_norm_aux` is comparable only **within** a target dimension. Splitting the ladder:

| block | task | d | mlp ‖g‖ / mult | dmpnn ‖g‖ / mult |
|---|---|---|---|---|
| **d = 1** (comparable) | `clogp`, `mw`, `hba`, `rotb`, `tpsa`, `hbd` | 1 | 17–54 / **1.00** | 51–108 / **1.00** |
| | `oracle_residual` | 1 | 1.41 / 1.00 | 0.01 / **0.01** |
| | `null_random` | 1 | 0.02 / **0.02** | 0.01 / **0.01** |
| multi-dim (not comparable) | `delaney4`, `rdkit2d_pca8`, `atom_count` | 4, 8, 10 | 15–35 / 1.00 | 8.8–56 / 1.00 |
| | `contrastive` | — | 7.13 / 1.00 | 0.24 / **0.24** |
| | `ecfp1024`, `ecfp2048`, `denoise_feat` | 1024, 2048, — | 0.16–0.42 / **0.16–0.42** | 0.14–0.27 |

**Among the tasks whose norms can legitimately be set side by side, not one deployable descriptor
is gradient-starved** — every one is 17–108, far above the clip. The only sub-clip d=1 entries are
the two controls.

### 2b. The short steps are nonetheless real, and that is the useful finding

The optimizer sees the actual gradient, so a multiplier of 0.14 is seven times less movement per
step at the shared `lr`, whatever the cause. The cause here is the loss averaging over *d* output
dimensions — **not** the task being too easy or too hard. The consequence is that the SSL and
high-dimensional objectives were never given a comparable step budget: at a shared `lr` of 1e-3
they are effectively running at 1.6e-4.

That is a sharper and more actionable form of `docs/11` §2's conclusion ("no effect under this
step budget"). It also means the collaborator's instinct points at something real in the SSL arm,
while the diagnosis — "the task is not challenging enough" — is not what the data shows: those
objectives are not being solved and then starved; their loss is simply divided by d.

## 3. But sub-clip is not sufficient to kill the gain, and the counterexample is decisive

`oracle_residual` on the D-MPNN has a step multiplier of **0.01** — 100× smaller than any
descriptor task — and gains **+9.80%** with **93.6%** of molecules helped (MLP: multiplier 1.00,
+15.05%, 94.1%). Its cosine is +0.90 against cLogP's +0.03.

A hundred-fold shorter step, and the largest gain in the ladder. Direction dominates magnitude.

## 4. Magnitude does add something — but only once expressed as the step multiplier

Across-cell Spearman with the gain, and the partial with `mean_cosine` partialled out
(probe, instance, K=10, lr 1e-3, shifted, divergent cells dropped, `null_random` excluded):

| predictor | mlp ρ | dmpnn ρ | mlp partial | dmpnn partial |
|---|---|---|---|---|
| `mean_cosine` (the incumbent) | **+0.865** | **+0.718** | — | — |
| `mean_norm_aux` (raw) | −0.110 | −0.000 | +0.173 | +0.216 |
| **`min(‖g‖, clip)`** (step multiplier) | +0.123 | +0.255 | **+0.416** | **+0.442** |
| aux-loss reduction % | −0.049 | +0.104 | +0.234 | +0.294 |
| `mean_abs_pred_shift` | +0.567 | +0.581 | +0.459 | +0.539 |

**The raw norm predicts nothing** (ρ ≈ 0, consistent with `docs/07`). **The clipped step
multiplier predicts +0.42/+0.44 once alignment is known.** So the two-factor hypothesis holds, in
the form the optimizer actually uses — and not in the form the raw gradient norm expresses.

Read the partial honestly: `min(‖g‖, 1)` is ≈ 1 for nine of fifteen tasks and < 1 for six, so it
is close to a binary "is this task sub-clip", and the signal is largely "sub-clip tasks gain less,
even at matched alignment". The comparability caveat of `docs/07` §3 applies to the raw-norm row
and not to the multiplier row: the multiplier is bounded in [0, 1] and measured against an
absolute threshold in the same units as the clip, which is what makes it comparable at all.

## 5. The D-MPNN: a correction to `docs/20` §7.4, and the hypothesis partly reinstated

`docs/20` §7.4's headline mechanism is

> fitting cLogP 7× better shrank the adaptation gradient 3.8× and the benefit to nothing

comparing ‖g‖ 9.2391 (`mean`) against 2.4550 (`norm`). **Both are above the clip**, so both arms
step exactly `lr` and the 3.8× cannot set the step size. The same holds for §9.3's three probe
arms (59.65, 11.20, 2.46 — all supra-clip, prediction shifts spanning 50×). As stated, the
mechanism does not follow; the prediction shift must be read against `mean_norm_yhat` (5.71 /
6.12 / 7.50 across those three arms) and the direction, not against ‖g_aux‖.

**The measured version, per endpoint and split** (joint, cLogP, (2,2), K=10, lr 1e-3, whole
fold, 5 seeds, divergent dropped — `scripts/exploratory/gradient_norm_analysis.py` §7). No estimate in it:

| | MLP ‖g‖ | MLP %<clip | MLP L | D-MPNN ‖g‖ | D-MPNN %<clip | D-MPNN L |
|---|---|---|---|---|---|---|
| aqsoldb / random | 2.47 | 0% | 0.2097 | **0.49** | **100%** | 0.0070 |
| aqsoldb / scaffold | 4.83 | 0% | 0.4385 | **0.82** | **80%** | 0.0155 |
| aqsoldb / umap | 4.31 | 0% | 0.3243 | **1.01** | **40%** | 0.0177 |
| ld50_zhu / random | 2.96 | 0% | 0.2038 | **0.71** | **100%** | 0.0100 |
| lipophilicity / random | 3.52 | 0% | 0.2069 | 1.33 | 20% | 0.0139 |
| ld50_zhu / umap | 6.79 | 0% | 0.4657 | 1.85 | 20% | 0.0461 |
| *the other 21 cells* | 5.3–10.6 | 0% | 0.27–0.75 | 1.6–5.1 | **0%** | 0.016–0.104 |
| **all 135 cells** | — | **0 / 135** | 0.18–0.75 | — | **18 / 135 (13%)** | 0.007–0.104 |

Two facts, both measured and both unambiguous:

- **The D-MPNN has nearly solved cLogP everywhere.** Its step-0 aux loss is 0.007–0.104 against
  the MLP's 0.18–0.75 — 5–30× lower on *every* endpoint and split, against a trivial floor of
  ~1.0. Its gradient is correspondingly 2–5× smaller everywhere. **That is gradient starvation,
  and it is exactly what the collaborator's diagnostic looks for.**
- **It only changes the optimizer's step on 13% of cells.** `0 of 135` MLP cells start below the
  clip; `18 of 135` D-MPNN cells do, concentrated on AqSolDB (100 / 80 / 40% by split) and
  `ld50_zhu`/random (100%). On the other 87% both encoders take a full `lr` step, because the
  clip erases the magnitude difference.

So starvation is real for the D-MPNN, and it is **local**. It cannot explain a null that is
uniform across all nine endpoints: MDR1, HLM, RLM, kinetic solubility, Caco-2 and clearance are
0% sub-clip on both encoders and null anyway.

The earlier estimate in this section put end-of-adaptation crossing at 60% of shifted-split
cells. Measured at step 0 it is 13% overall. The two are not in conflict — adaptation lowers the
residual further — but only the step-0 figure is a measurement, and it is the one to quote.

**The confound stands either way.** The D-MPNN's cosine is 6.8× lower than the MLP's
(+0.0078 vs +0.0527) at the same time, so on the cells where it *is* starved, the two candidate
causes co-vary and recorded data cannot separate them.

## 6. The step-budget confound, tested — the SSL null survives it

§2a showed the multi-dimensional objectives take 2–7× shorter steps than the scalar descriptors
at a shared `lr`, because `AuxTask.loss` averages over *d* output dimensions. That is a confound
in every SSL-vs-descriptor comparison in this repo, and `docs/11` §2 named it in advance:

> an objective whose loss falls 11% has not been given the chance to help or harm. The honest
> claim is "no effect under this step budget".

It needs no new run. Total movement per molecule is about `K · lr · min(‖g‖, clip)`, and the
recorded grid spans `lr ∈ {1e-4, 1e-3, 1e-2}` × `K ∈ {1, 3, 10, 30}` — two orders of magnitude of
budget, enough to put a 0.16-multiplier task on the same footing as a 1.00-multiplier one
(mlp, instance, shifted splits, divergent dropped):

| aux | lr | K | mult | budget | gain | n |
|---|---|---|---|---|---|---|
| `clogp` | 1e-3 | 10 | 1.00 | 0.0100 | **+0.823%** | 100 |
| `clogp` | 1e-2 | 10 | 1.00 | 0.1000 | +0.861% | 100 |
| `contrastive` | 1e-3 | 10 | **1.00** | 0.0100 | +0.144% | 60 |
| `contrastive` | 1e-2 | 30 | 1.00 | 0.3000 | **−6.276%** | 60 |
| `denoise_feat` | 1e-2 | 10 | 0.16 | 0.0158 | **−1.300%** | 60 |
| `denoise_feat` | 1e-2 | 30 | 0.16 | 0.0475 | **−9.188%** | 60 |
| `ecfp2048` | 1e-2 | 10 | 0.21 | 0.0208 | +0.514% | 20 |
| `ecfp1024` | 1e-2 | 30 | 0.42 | 0.1253 | −0.512% | 20 |

**The null survives.** At matched budget (~0.010–0.021) cLogP returns +0.82% while
`denoise_feat` returns −1.30% and `ecfp2048` +0.51%. And `contrastive` on the MLP has a
multiplier of **1.00** — it was never under-stepped at all — and still returns +0.144%. Given
*more* budget the SSL objectives do not improve, they harm: `denoise_feat` −9.19% and
`contrastive` −6.28% at the top of the grid. That is `docs/11` §3's *"minimizing an unaligned
objective is not merely useless, it is mildly counterproductive"*, seen from the step side rather
than the loss side.

So `docs/11` §2's hedge can be **retired**: the effect is absent under a matched budget too, and
the confound, while real, changes none of the SSL conclusions.

Two caveats. A larger `lr` with a smaller gradient is not identical to a larger gradient at a
smaller `lr` — the inner loop is SGD with momentum 0.9 over K steps and is not linear in either
factor, so this is the best available match, not an exact one. And the `ecfp*` rows rest on 20
cells against cLogP's 100.

## 7. What would settle it, and what it costs

`ttt/adapt.py::_run_steps` already computes the true per-step gradient norm — it is the return
value of `clip_grad_norm_` — appends it to `grad_norms`, and `_score` then discards it. Nothing in
`results/` has ever carried it.

Plumbing four fields through (`ttt_grad_first`, `_last`, `_min`, `_clip_step`) is ~5 lines and
costs **nothing at run time**, since the number is already computed. It would turn §5's estimate
into a measurement for every future sweep. Answering §5 *now* additionally needs a targeted
re-run — no trunk checkpoints exist — at roughly 4–8 GPU-h for two endpoints × two readouts ×
three seeds. Offered to the user 2026-11-30 and deferred.

## 8. The short answer

1. **Is there a gradient and is anything updating?** Yes, abundantly, for every descriptor task
   and on both encoders. The D-MPNN descends its auxiliary *further* than the MLP (`docs/15` §8.3)
   and fits it 31× better than trivial.
2. **Is the magnitude what matters?** Not as a raw norm — ρ ≈ 0, and `docs/07` already showed it
   adds nothing to the cosine. As the clipped step multiplier it adds +0.42 at matched alignment,
   but §2a limits how much that is worth: the multiplier is ≈1 for nine of fifteen tasks, and the
   six that differ are the ones whose loss is averaged over many output dimensions, so the
   predictor is partly reading target dimensionality.
3. **Does it explain the SSL nulls?** No. Those objectives do take 2–7× shorter steps, which is
   real — the cause is that `AuxTask.loss` averages over their *d* output dimensions, not that
   the model finds them easy. But at a **matched step budget** the null survives (§6), and
   `contrastive` was never under-stepped in the first place. Among the d=1 tasks, where the norms
   are comparable at all, no deployable auxiliary is starved.
4. **Does it explain the D-MPNN null?** Not in the form `docs/20` §7.4 states, which compares two
   supra-clip gradients. Partly, in corrected form: the D-MPNN has nearly solved cLogP everywhere
   (step-0 aux loss 5–30× below the MLP's), which is real starvation — but it drops the cell
   below the clip, and so actually shortens the step, on only **18 of 135** cells against the
   MLP's **0 of 135**. A uniform nine-endpoint null cannot rest on a 13% effect, and where it
   does bite the alignment differs 6.8× at the same time.
5. **Is alignment still the binding constraint?** Yes. `oracle_residual` takes a step 100× shorter
   than any descriptor task and returns the largest gain in the ladder.
