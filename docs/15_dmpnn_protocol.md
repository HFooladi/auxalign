# D-MPNN: its own recipe, and the protocol for transporting it, frozen before the transport runs

**§1–3 record a completed selection stage. §4–6 are the pre-registration** for the transport run,
and `scripts/run_dmpnn_transport.sh` refuses to launch until this file is committed — the same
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

`experiments/configs/dmpnn_aqsoldb_recipe.yaml`, committed before it ran: AqSolDB only, 5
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

`experiments/configs/dmpnn_transport.yaml`: three endpoints spanning the axis — `aqsoldb` (|r| =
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
