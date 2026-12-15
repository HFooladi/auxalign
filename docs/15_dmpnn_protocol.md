# D-MPNN: its own recipe, and the protocol for transporting it, frozen before the transport runs

**§1–3 record a completed selection stage. §4–6 are the pre-registration** for the transport run,
and `scripts/exploratory/run_dmpnn_transport.sh` refuses to launch until this file is committed — the same
device as `docs/09`, `docs/13` and `docs/14`.

## 1. Why a separate recipe at all

Every result in `docs/13` and `docs/14` uses architecture **(2,2)** with **λ = 1.0**, selected on
AqSolDB with an **MLP** (`docs/12`). Applying that to a graph encoder and then concluding anything
about encoders would confound **encoder** with **recipe**, and the confound is not hypothetical:
`dev/shards/` (8,070 rows, joint + TTT, K = 10) shows each encoder preferring a different split
point, with the graph encoders never run at (2,2) at all.

It also cannot transport even in principle. A D-MPNN `depth` is a weight-tied message-passing
iteration — 205,800 trunk parameters at depth 1, 2 and 3 alike — so shortening it changes the
receptive field rather than the capacity, which is why `SunSpec` refuses to cross-product the two
grids. The production anchor for a graph encoder is (3,0), not (2,0), and hidden is 300, not 512.

## 2. What the selection stage ran

`experiments/configs/exploratory/dmpnn/dmpnn_aqsoldb_recipe.yaml`, committed before it ran: AqSolDB only, 5
architectures × λ ∈ {0.3, 1, 3, 10} × {clogp, null_random} × 3 seeds × shifted splits
(scaffold, umap) × instance × K ∈ {10, 30} at lr 1e-3, trunk-only, joint, `curation=v1`.
**480 cells over 240 trained models, 0 skips, 1 divergent cell** (a `null_random` cell).

**The health gate is cleaner than either MLP run.** All 20 cLogP settings pass every check at
**100%** — main loss falls on train and validation, aux loss falls on both, and the aux validation
loss beats its floor — against 84–100% on `main_val_falls` for `paper_main`. `null_random` fails
`aux_generalizes` at 0%, as it must. D-MPNN also trains far longer before early stopping (kept
epoch 18–44 of 32–52, against the MLP's ~10–14 of 23–36).

## 3. What it found: two robust axes and one that is noise

| axis | result | robust? |
|---|---|---|
| **branch** | branchless (3,0) **+1.36%**, (2,0) +0.16% vs branched (3,1) **−1.93%**, (2,1) −1.75%, (3,2) −1.69%, n = 48 each | **yes** — every branched shape is negative |
| **K** | K=10 **+2.31%** vs K=30 **−0.79%**, and the floor is −0.41% vs **−8.37%** | **yes** — K=30 is a destructive regime on a GNN |
| **λ** | 0.3 +2.14%, 1 +1.75%, 3 +2.32%, 10 +3.02% (n = 12, CIs overlapping throughout) | **no** |

Two things follow that matter more than the numbers.

**The MLP's recipe is close to the worst available choice for D-MPNN.** (2,2) is branched, and every
branched shape here is negative; K = 30 is the MLP's frozen step budget and it is where the GNN
over-adapts. So the earlier reading — "the dose-response does not reproduce on graph encoders" —
was measuring the wrong recipe, not the wrong encoder.

**K = 30 breaks the noise control, not just the signal.** At K = 30 the `null_random` floor reaches
−8.4% pooled and −27% to −40% on branched shapes. A step budget that costs 40% of MAE when adapting
on noise is outside the regime where any of this is interpretable, and that is a finding about the
method's safe operating range, not a tuning detail.

## 4. The frozen D-MPNN recipe

**architecture (2, 0) · λ = 1.0 · K = 10 at lr 1e-3 · instance · trunk-only · joint · hidden 300.**

Measured at that point on AqSolDB: **+2.95% [+0.49, +6.04]**, floor −0.61%.

**λ = 1.0 and not λ = 10, deliberately, against this run's own maximum.** λ = 10 measures +3.53% at
(2,0)/K=10 — about 0.6 points better — and taking it would repeat exactly the mistake `docs/13` §2
documents avoiding: *"λ=10 made LD50's post-TTT MAE 3.55% worse … so the AqSolDB optimum is not safe
to transport."* The λ axis here is within noise, so the plateau costs nothing to stay inside, and
keeping the MLP's value means the two encoders' recipes differ in exactly the two things that are
robustly different — the branch and the step budget. A reader comparing encoders should not have to
wonder whether λ did it.

At (2,0)/K=10, depth 2 is preferred to depth 3 (+2.93% vs +1.69% averaged over λ); the pooled
column in §3 favours (3,0) only because it is contaminated by K = 30.

## 5. The transport run, and what I expect

`experiments/configs/exploratory/dmpnn/dmpnn_transport.yaml`: three endpoints spanning the axis — `aqsoldb` (|r| =
0.72), `lipophilicity` (0.42) and `mdr1_er_fang` (0.04) — × 3 splits × 5 seeds ×
{clogp, null_random} at the §4 recipe, unchanged. **90 cells over 90 trained models**, ~1 GPU-h.

`aqsoldb` is the development endpoint for this recipe and its seeds 0–2 on scaffold/umap overlap
the selection stage; it is labelled as such wherever it appears, exactly as the MLP paper labels it.
`lipophilicity` and `mdr1_er_fang` were never touched by the selection.

Predictions, from AqSolDB's ratio of **+2.95 / +12.13 = 0.243** against the MLP's shifted-split
gains:

| endpoint | \|r\| | MLP, shifted | predicted D-MPNN |
|---|---|---|---|
| `aqsoldb` | 0.72 | +12.13% | **+2.95%** (not a prediction — the selection measured it) |
| `lipophilicity` | 0.42 | +9.94% | **+2.42%** |
| `mdr1_er_fang` | 0.04 | +0.15% | **+0.04%**, i.e. nothing |

1. **`lipophilicity` gains, with a trunk-clustered CI excluding zero.** This is the real test: a
   held-out endpoint, a recipe frozen on a different one.
2. **`mdr1_er_fang` shows no gain**, CI overlapping zero and not separated from its floor. Same
   falsifier as `docs/14` §5, and the same lesson applies to the threshold — the registered form is
   "CI overlaps zero", and if the effect is tiny but technically separated, `docs/14` §9.4 and §10.1
   are the precedent for how to report it.
3. **The ordering `aqsoldb` > `lipophilicity` > `mdr1_er_fang` holds.**
4. **The floor stays small at K = 10** — within ±1.5% on all three. If it does not, the recipe is
   not in the safe regime §3 identified and the transport result is uninterpretable.

**What falsifies the paper's generality claim:** a null on `lipophilicity`. That would mean the
effect does not survive transport on a graph encoder even at the graph encoder's own recipe, and the
paper's scope narrows to fingerprint models — stated as a measured negative rather than as a hedge.

## 6. What this will not establish

- One graph encoder. GINE is in `dev/shards/` and is not re-run here; the `dev` data has its best
  split point at (2,0) too, so the branchless finding is at least not D-MPNN-specific.
- Three endpoints, not nine. The dose-response on D-MPNN is a three-point description.
- The selection stage used 2 splits × 3 seeds = 6 folds per cell, which is thin — which is why §3
  separates the two axes that survive that thinness from the one that does not, and why §4 declines
  this run's own λ maximum.
- GNN runs are CUDA-nondeterministic (`index_select`/`index_add_`), so nothing here is bitwise
  reproducible; verification is by record-schema identity and resume idempotency.

---

# 7. What the transport run returned (completed 2026-10-05)

`results/dmpnn_transport.jsonl`: **90 cells over 90 trained models, 0 skips, 0 divergent.** The
health gate is a clean pass — cLogP passes every check in **100%** of the 45 models and
`null_random` fails `aux_generalizes` in 100%, as it must.

Headline on the shifted splits, at the §4 recipe:

| endpoint | \|r\| | MAE | +TTT | gain | 95% CI | p | floor | predicted | MLP, same splits |
|---|---|---|---|---|---|---|---|---|---|
| `aqsoldb` (dev) | 0.72 | 1.1027 | 1.0834 | +2.10% | [+0.38, +4.07] | 0.053 | −0.49% | +2.95% | +12.13% |
| `lipophilicity` | 0.42 | 0.5512 | 0.5448 | **+1.04%** | **[−2.77, +3.88]** | 0.60 | −0.28% | +2.42% | +9.94% |
| `mdr1_er_fang` | 0.04 | 0.4024 | 0.3954 | **+1.73%** | **[+0.40, +3.03]** | 0.037 | −0.50% | +0.04% | +0.15% |

Spearman(|r|, gain) over the three: **+0.50** on D-MPNN against **+1.00** for the MLP on the same
three endpoints. At n=3 that is a description, not a test — but note *which* cell breaks it: the
**least** cLogP-related endpoint has the only interval that comfortably excludes zero, and the
mid-axis endpoint is the null.

## 7.1 The tail diagnostic dissolves all three

A mean is not a benefit. `CLAUDE.md`: *"A coin-flip direction with a heavier harm tail is a worse
result than a clean null and looks identical in the mean."*

| | endpoint | gain | helped | harm/benefit |
|---|---|---|---|---|
| **D-MPNN** | `aqsoldb` | +2.10% | 54.6% | **1.05** |
| | `lipophilicity` | +1.04% | 51.0% | **0.96** |
| | `mdr1_er_fang` | +1.73% | 51.5% | **0.94** |
| **MLP** | `aqsoldb` | +12.13% | **60.6%** | **0.73** |
| | `lipophilicity` | +9.94% | **60.9%** | **0.63** |
| | `mdr1_er_fang` | +0.15% | 48.3% | 0.90 |

**On D-MPNN all three endpoints are coin flips with symmetric tails** — 51–55% of molecules helped
and a harm tail within 6% of the benefit tail. `aqsoldb`'s interval excludes zero and its harm tail
is nonetheless the *heavier* of the two (1.05). The MLP's two real effects look nothing like this:
61% helped and a benefit tail 1.4–1.6× the harm tail. The MLP's own null, `mdr1_er_fang`, sits at
48.3% / 0.90 — which is exactly where all three D-MPNN endpoints sit.

**The recipe was in the safe regime, so this is not an artifact.** §5's prediction 4 asked for a
floor within ±1.5%; the floors are −0.28% to −0.50%, nowhere near the −8% to −40% that K = 30
produced in §3. The adaptation was well-behaved and produced no benefit.

## 7.2 Scoring §5

| # | prediction | outcome |
|---|---|---|
| 1 | `lipophilicity` gains, CI excluding zero | ❌ **falsified** — +1.04% [−2.77, +3.88], p = 0.60. **This was the named falsifier.** |
| 2 | `mdr1_er_fang` shows no gain | ❌ falsified on the mean (+1.73%, p = 0.037) — ✅ confirmed on the molecule-level evidence (51.5% helped, harm/benefit 0.94), the precedent being §9.4/§10.1 of `docs/14` |
| 3 | ordering `aqsoldb` > `lipophilicity` > `mdr1_er_fang` | ❌ **falsified** — observed `aqsoldb` > `mdr1_er_fang` > `lipophilicity` |
| 4 | the floor stays within ±1.5% at K = 10 | ✅ confirmed (−0.28% to −0.50%), which is what makes 1–3 interpretable rather than a regime failure |

Three of four failed, and the one that held is the one establishing the measurement was sound.

## 7.3 What this does to the paper

**The dose-response does not transport to a message-passing graph encoder, even at that encoder's
own tuned recipe.** The paper's central claim narrows accordingly, and it should be stated as a
measured negative rather than a hedged limitation:

> On fingerprint-based MLPs the benefit tracks |corr(cLogP, y)| and is not explained by endpoint
> learnability. On a D-MPNN tuned independently — its own split point, step budget and aux weight,
> selected on the same development endpoint — test-time training on cLogP produces no molecule-level
> benefit on any endpoint tested, and what mean effect there is does not track |corr(cLogP, y)|.

That is a stronger position than "we tried one encoder". The obvious reviewer objection — *you
transported an MLP recipe to a GNN and called it a failure* — is answered by §2–4: the GNN got its
own selection stage, the recipe it chose is genuinely different (branchless, K = 10, against the
MLP's branched K = 30), and the MLP's recipe is close to the worst available choice for it.

**What it does not establish.** One graph encoder; GINE is in `dev/shards/` and was not re-run.
Three endpoints, 10 shifted folds each. The selection stage had 6 folds per cell, which is thin, and
its λ axis was within noise — §4 declined its own maximum for that reason. A kinder reading is
available and should be stated: *some* positive mean effect exists on D-MPNN, 2 of 3 intervals
exclude zero, and a larger run might separate a small real benefit from these tails. What is not
available is the dose-response.

---

# 8. POST-HOC: is the D-MPNN null just a headroom effect? (exploratory, not pre-registered)

Asked after §7 was in hand: maybe the graph encoder simply learns better, so there is no error left
for TTT to recover. **Everything in this section is post-hoc** — generated after seeing the result it
explains — and none of it is registered. It is recorded because it changes what the paper should
say, and flagged because post-hoc mechanism stories are how the sibling projects fooled themselves.

## 8.1 The premise is true: D-MPNN is the better model

Shifted splits, each encoder at its own recipe:

| endpoint | MLP no TTT | MLP + TTT | D-MPNN no TTT | D-MPNN + TTT | GNN base vs MLP **post**-TTT |
|---|---|---|---|---|---|
| `aqsoldb` | 1.2416 | 1.0991 | 1.1027 | 1.0834 | −0.3% |
| `lipophilicity` | 0.7333 | 0.6579 | **0.5512** | 0.5448 | **+16.2%** |
| `mdr1_er_fang` | 0.4297 | 0.4290 | 0.4024 | 0.3954 | +6.2% |

On `lipophilicity` the **un-adapted** D-MPNN beats the **adapted** MLP by 16%. So "less error to
recover" is literally true, and the paper must not imply the GNN is a worse model.

## 8.2 And it has already absorbed cLogP

Test-fold cLogP loss as a fraction of its trivial floor — how much auxiliary residual is left to
generate a gradient:

| endpoint | MLP | D-MPNN |
|---|---|---|
| `aqsoldb` | 0.350 | **0.274** |
| `lipophilicity` | 0.390 | **0.181** |
| `mdr1_er_fang` | 0.329 | **0.182** |

The graph encoder predicts cLogP roughly twice as well on the shifted fold. A trunk that already
encodes lipophilicity has little to learn from a lipophilicity gradient.

## 8.3 But headroom is **not** the controlling quantity

Across the nine MLP endpoints at the frozen recipe:

| | Spearman with gain |
|---|---|
| \|corr(cLogP, y)\| | **+0.90** |
| per-sample gradient cosine | **+0.85** |
| aux residual left (`aux_loss_test` / `aux_floor`) | **−0.35** |

Residual-left barely predicts the MLP's own cross-endpoint pattern. **Gradient alignment nearly
matches the paper's axis** — and across these endpoints |r| and the cosine are collinear at +0.88, so
nine points cannot separate them.

**The decisive observation is that TTT works *harder* on the GNN and achieves less.** At matched
K = 10, aux-loss reduction during adaptation:

| endpoint | MLP | D-MPNN | MLP gain | D-MPNN gain |
|---|---|---|---|---|
| `aqsoldb` | 33.7% | **41.3%** | +6.83% | +2.10% |
| `lipophilicity` | 46.3% | **70.5%** | +4.18% | +1.04% |
| `mdr1_er_fang` | 54.5% | **73.0%** | +0.02% | +1.73% |

So this is **not** an optimization failure — the inner loop descends the auxiliary objective further
on the GNN and transfers less of it. That is the same direction `docs/11` §3 already measured within
cLogP on the MLP (ρ(aux-loss reduction, MAE reduction) = −0.189, p = 0.007): minimizing the
auxiliary loss harder goes with improving *less*.

## 8.4 The caveat that limits all of this

CLAUDE.md, common pitfall 3: *"Comparing cosines across trunk widths without correcting … always
report `n_trunk_params` and the `random_projection_cosine(dim=256)` alongside the raw number."* The
MLP trunk has **1,837,056** parameters and the D-MPNN **205,800** — 8.9× apart — and
`random_projection_cosine` **is not a recorded field**, so the cross-encoder cosine comparison in
§8.3 cannot be corrected from what is on disk.

What rescues the direction, qualitatively: higher dimension pushes random gradients toward
orthogonality, so the 8.9×-larger MLP trunk should be biased toward a *lower* cosine. It measures a
*higher* one. The confound therefore attenuates the observed gap rather than creating it.

That is an argument about sign, not size. **The §7 conclusion does not depend on any of this** — it
rests on MAE and the tail asymmetry — and the mechanism story here needs a pre-registered run that
records `random_projection_cosine` before the paper leans on it.

---

# 9. Randomness: no dropout, but the graph encoder is not reproducible

Asked whether dropout or other randomness drives the §7 result. Two separate answers.

## 9.1 Dropout is not a factor, and the encoders differ in it

`models/trunks.py`, `DEFAULT_CAPACITY`: **`dmpnn` and `gine` default to `dropout: 0.0`**; only the
MLP has a nonzero default (**0.25**). And `TTTConfig.disable_dropout` defaults `True` with all three
arms wrapping the inner loop in `dropout_disabled`, so dropout is off during adaptation regardless.
There is therefore **no dropout anywhere in the D-MPNN path** — not in training, not in TTT.

Worth stating in the paper as an **uncontrolled difference** rather than a non-issue: the MLP trains
with dropout 0.25 and the graph encoder with none. That is a regularization difference on top of the
architectural one, and it is a candidate contributor to §8.1 (the GNN fitting better) and to §8.2
(the GNN having already absorbed cLogP) that this design does not separate.

## 9.2 The graph encoder does not reproduce, and the noise is the size of the effect

The selection and transport runs **share 12 cells** — identical endpoint, split, seed, architecture,
λ, aux task, arm, K, lr — measured in two independent runs. A natural experiment, unplanned:

| | D-MPNN | MLP (control) |
|---|---|---|
| duplicated cells available | 12 | **2,520** |
| **bitwise identical** | **0** | **2,520 / 2,520** |
| `base_mae`, mean \|diff\| | **2.46%** | 0.000000% |
| `base_mae`, max \|diff\| | **9.62%** | 0.000000% |
| gain, mean \|diff\| | **0.76 pts** | 0.000000 pts |
| gain, max \|diff\| | **2.26 pts** | 0.000000 pts |

The MLP control is exact to the last bit over 2,520 cells. The graph encoder reproduces **nothing**,
and individual cells move enough to flip sign: `umap`/seed 1/cLogP reads **+0.90%** in one run and
**−0.48%** in the other, at identical settings.

This is `CLAUDE.md`'s documented `index_select`/`index_add_` nondeterminism, but larger than
float-nonassociativity alone suggests, because it compounds: a different accumulation order gives
different gradients, different weights, and over ~46 kept epochs two trajectories diverge. Not a
bug — chaos amplification through a long training run.

**What it does not change.** The §7 intervals resample *trunks*, and each trunk is one draw
including its own nondeterminism, so the between-trunk variance already contains this. The CIs are
honest as reported and need no widening.

**What it does change.**

- **No single D-MPNN cell may be quoted.** Only pooled means over trunks mean anything.
- **The recipe selection is less precise than §3's tables imply.** Per-cell means there rest on 6
  folds against ~0.8 points of pure run-to-run noise. This independently vindicates §4's refusal of
  the λ maximum: the entire λ range was 1.3 points, i.e. noise. The branch and K axes span ~3
  points, so they survive — but as "robust", not "precise".
- **It explains the selection/transport gap.** On the *matched* 6 cells, AqSolDB reads +2.95% in the
  selection run and +2.53% in the transport run: 0.43 points of difference from nothing but
  re-running.
- **It reinforces §7.1.** The D-MPNN effects under study (+1.0% to +2.1%) are the same size as the
  measurement's own run-to-run noise, which is exactly what the tail diagnostic says independently —
  51–55% of molecules helped, harm/benefit 0.94–1.05.

**If the paper quotes any D-MPNN number quantitatively it needs more seeds**, or deterministic
scatter kernels, or both. For the claim §7.3 actually makes — that the dose-response does not
transport — the present evidence is adequate, because a null measured with a noisy instrument is
still a null and noise of this size would, if anything, manufacture apparent effects rather than
hide them.

## 9.3 Where the nondeterminism comes from, traced

Not inferred — isolated to one operation and demonstrated.

**The op.** `models/trunks.py` aggregates messages with `index_add_`: line 77 and 83 (D-MPNN
message passing, once per depth iteration), line 131 (GINE), and **line 143, the atom → molecule
readout**, which every graph forward pass executes regardless of depth. On CUDA, `index_add_` is
implemented with **atomic adds**: many threads accumulate into the same row, the order in which
their atomics commit depends on warp scheduling, and floating-point addition is **not
associative**, so the sum differs in its last bits between runs. `index_select` (lines 73, 78, 130)
is deterministic forward, but its *backward* is a scatter-add, so the backward pass contributes too.

Measured directly, repeating the exact op on **identical inputs** (12k bonds → 4k atoms, hidden
300, torch 2.13.0+cu130):

```
index_add_ repeated 6x on identical inputs: bitwise equal to run 1 -> [False × 5]
  max abs difference across repeats: 9.537e-07
```

**The amplification, in three stages.** The curves files make it visible, because the selection and
transport runs trained 12 trunks twice at identical settings:

1. **Epoch 0 already differs** in all 12 trunks — train loss by 9.4e-10 to 2.1e-4. Initialization is
   CPU-RNG seeded and identical, so divergence begins in the very first GPU forward/backward.
2. **The optimizer amplifies it.** One trunk: 2.0e-5 at epoch 0 → 2.1e-4 at epoch 1 → 6.3e-4 at
   epoch 4. A chaotic trajectory, as any gradient-descent path is.
3. **Early stopping turns drift into a discrete jump.** Patience 12 on validation MAE picks the kept
   epoch, and in **4 of 12 trunks the two runs kept different epochs** — 51 vs 36, 49 vs 38, 32 vs
   36 — restoring entirely different snapshots.

And the subtlety that explains the rest: in the other 8 trunks the two runs kept the **same epoch
number** and still differ by 0.5–1.4 points of gain. Keeping epoch 54 does not mean keeping the same
weights — the trajectories separated at epoch 0, so "epoch 54" names a different model in each run.

**It is fixable.** `torch.use_deterministic_algorithms(True)` makes the op bitwise reproducible on
this build (verified: 3/3 repeats identical), at an op-level cost of **4.3×** on that scatter
(15.2 µs → 65.6 µs for the shape above). A depth-3 D-MPNN runs ~4 of these per forward pass plus the
readout, so that is an op-level figure and not an end-to-end estimate — but it means a reproducible
graph-encoder arm is available for the price of a slower one, which is the right trade if the paper
ever quotes a GNN number per cell rather than pooled.

This is also why `CLAUDE.md` says to verify GNN changes by record-schema identity and resume
idempotency rather than by golden values: with atomics on, there are no golden values to diff.
