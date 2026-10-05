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
