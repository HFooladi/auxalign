# Protocol for the cross-endpoint TTT run, frozen before it is launched

**This file is the pre-registration.** It fixes the recipe, the grid and the expected outcome before
`experiments/configs/paper_main.yaml` runs, so "we did not tune on the test fold" is checkable from
the commit timestamp rather than asserted afterwards. Same device as `docs/09_ttt_selection.md`,
which was committed before the Phase-3 run it predicted; `scripts/run_paper_main.sh` refuses to
launch until this file is committed.

## 1. The question

Does test-time training on a **fixed, computable** auxiliary task (cLogP) lower prediction error,
and does the benefit track how strongly the endpoint relates to that auxiliary task? Five endpoints
ordered by |corr(cLogP, y)| over the curated dataset (`figures.CLOGP_DOMINANCE`):

| endpoint | n (v1) | \|r(cLogP, y)\| |
|---|---|---|
| aqsoldb | 8808 | 0.720 |
| lipophilicity | 4100 | 0.416 |
| caco2_wang | 820 | 0.333 |
| ld50_zhu | 7338 | 0.221 |
| clearance_microsome | 1088 | 0.092 |

ESOL is **excluded**: 1,075 of its 1,113 curated molecules (96.6%) are also in AqSolDB, with labels
correlating 0.993, so it is not an independent point on this axis.

## 2. The frozen recipe

Chosen from AqSolDB evidence already on disk (`docs/12_max_ttt_gain_aqsoldb.md`) and applied
**unchanged** to all five endpoints. Nothing below is re-chosen per endpoint.

| knob | frozen value | basis |
|---|---|---|
| training regime | `joint` | probe best +5.71% vs joint +14.87% on AqSolDB |
| architecture (trunk, branch) | **(2, 2)** | Sun et al.'s split-in-the-middle, capacity-conserved; +13.71% on AqSolDB, inside the interval of the best |
| aux weight λ | **1.0** | neutral; λ=10 made LD50's post-TTT MAE **3.55% worse** in `results/sun_weights_report.txt`, so the AqSolDB optimum is not safe to transport |
| arm | `instance` | beats online by 2.2 and batch by 4.1 points on jointly trained trunks |
| steps K / lr | **30 / 1e-3** | best on AqSolDB; K=10 / 1e-2 is a near-tie and is reported as sensitivity |
| adapted parameters | trunk only | trunk+aux head never reliably helps (−0.24% over 4,536 matched pairs) |
| aux task / floor | `clogp` / `null_random` | the floor runs through the identical pipeline and bounds the selection bias |

**The circularity, stated plainly.** The recipe was frozen on AqSolDB, which is also the endpoint
with the largest known effect and sits at the top of the correlation axis. Every cross-endpoint
result is therefore reported **with and without AqSolDB**, and AqSolDB is labelled the development
endpoint wherever it appears.

## 3. The grid

`experiments/configs/paper_main.yaml`: 5 endpoints × 3 splits (random, scaffold, umap) × 5 seeds
(0–4) × 7 architectures × {probe, joint} × λ ∈ {0.3, 1, 3, 10} × {clogp, null_random} × instance ×
K ∈ {10, 30} × lr ∈ {1e-3, 1e-2} × trunk-only. **21,000 cells over 4,725 trained models**, MLP on
Morgan fingerprints, `curation=v1`.

Everything beyond the frozen point is **sensitivity, not selection**: the architecture, λ and K×lr
sweeps exist to show the spread around the frozen choice and to ask what a validation-only rule
would have picked, never to pick it.

`mw` and `logp` splits are excluded from the headline: the random-target floor reaches +12% on them
(`docs/12` §5), so they are reported separately with that caveat.

## 4. What I expect, stated so it can be wrong

1. **At the frozen recipe, cLogP TTT lowers MAE with a trunk-clustered CI excluding zero on
   `aqsoldb` and `lipophilicity`**, and not on `clearance_microsome`.
2. **The floor stays within ±1%** of zero on every endpoint at the frozen recipe. If `null_random`
   moves more than that, the headline is not attributable to cLogP.
3. **The trend is not clean at Caco-2.** `docs/10` measured cLogP at +0.07% there under probe while
   `tpsa` reached −4.21%, so Caco-2 sits mid-axis (0.333) with a known-null auxiliary. I expect the
   dose-response to be monotone *except* at Caco-2. If Caco-2 does show a gain, the "correlation
   predicts benefit" story is stronger than expected; if the trend is monotone only because Caco-2
   lands low, that is the expected shape and not a confirmation.
4. **λ = 10 damages LD50** relative to λ = 1, reproducing `sun_weights`.
5. **The architecture spread is within about 2 points** of the frozen (2,2) on every endpoint —
   i.e. where you break the encoder is second order next to whether you train jointly at all.
6. **A validation-only rule picks the best architecture on at most 2 of 5 endpoints**, reproducing
   the 0–1/5 hit rate in `results/sun_split_mlp_report.txt`, but costs under ~1.5% MAE when it
   misses.

## 5. What this run does not establish

- Not the transplant condition. The headline needs the aux task present during training; the probe
  arm is carried as the "standard practice" baseline, not as the claim.
- One auxiliary task, one encoder (MLP/Morgan). A graph encoder is untested under joint training.
- Five endpoints is a thin axis for a trend; the correlation is a description of the endpoints, and
  it reads whole-dataset labels (`figures.py` §"Whole dataset, deliberately"), so it orders the
  x-axis and must never gate or select anything.
- The cLogP-as-input-feature baseline runs separately (`paper_clogp_feature.yaml`) because
  `featurizer` is a provenance field and cannot share a results file.

## 6. Gate before any TTT number is read

`scripts/training_health.py` on the merged records: main and aux losses must fall on **train and
validation**, and the aux validation loss must beat its trivial-predictor floor. `null_random` is
expected to fail the floor check in 100% of settings and cLogP to pass it in 100% — that contrast is
the evidence that a descending training curve proves nothing. Any endpoint whose models fail the
gate is reported as failing it, not quietly dropped.
