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

---

# 7. What the run returned (completed 2026-09-22)

`results/paper_main.jsonl`: **21,000 cells over 4,725 trained models, 0 skips, 0 errors**, 75 folds
of exactly 280 cells each. 219 cells diverged under the pre-declared rule and are excluded; 214 of
those are `null_random` at lr=1e-2 (200 at K=30), i.e. the aggressive corner blows up the noise
target, not cLogP. The cLogP-as-feature baseline is `results/paper_clogp_feature.jsonl`.

**The run reproduces `docs/12` exactly** where they overlap — 140 settings on AqSolDB at seeds 0–2,
Pearson 1.000, mean absolute difference 0.00 points. The MLP path is deterministic, so this is
bitwise agreement, not a correlation.

## 7.1 The models are trained, and the nulls are not training failures

| endpoint | beats trivial predictor by | cLogP beats val floor | random target beats val floor | median val aux / floor (cLogP) |
|---|---|---|---|---|
| aqsoldb | 36.4% | 100% | 3% | 0.26 |
| lipophilicity | 28.9% | 100% | 1% | 0.28 |
| caco2_wang | 35.0% | 100% | 9% | 0.32 |
| ld50_zhu | 22.7% | 100% | 11% | 0.29 |
| clearance_microsome | 14.5% | 100% | 5% | 0.50 |

Every endpoint's model beats a train-mean predictor by 14–36%, **including the two that show no TTT
gain** — so ld50 and clearance are real nulls, not badly trained models. cLogP clears its validation
floor in 100% of models on every endpoint while the random target essentially never does, and both
descend on train: the contrast §6 predicted.

Two honest caveats. `clearance_microsome` is the weakest model (14.5% over trivial, median kept
epoch 3, 20% of its models stop at epoch 0) and also the least cLogP-related, so its null is
over-determined. And on ld50 and clearance the main **validation** loss fails to fall past epoch 0
in 24% and 24% of models respectively — early stopping keeps epoch 0 — against ≤2% on the other
three.

## 7.2 Headline, at the frozen recipe

| endpoint | \|r\| | MAE no TTT | MAE + TTT | gain | 95% CI | floor |
|---|---|---|---|---|---|---|
| aqsoldb | 0.72 | 1.1125 | 0.9716 | **+13.47%** | [+10.70, +16.00] | −4.62% |
| lipophilicity | 0.42 | 0.6749 | 0.6069 | **+9.79%** | [+8.21, +11.42] | −1.78% |
| caco2_wang | 0.33 | 0.4014 | 0.3954 | **+1.59%** | [+0.00, +3.24] | −2.03% |
| ld50_zhu | 0.22 | 0.5442 | 0.5449 | −0.22% | [−0.84, +0.36] | −3.08% |
| clearance_microsome | 0.09 | 0.4311 | 0.4300 | +0.46% | [−1.51, +2.36] | −1.45% |

Gain tracks the correlation: **Spearman +0.90** over five endpoints, **+0.80 with the development
endpoint removed**. At n=5 that is descriptive, not a test.

## 7.3 Against the baselines

Improvement over the standard single-task model, **paired by split and seed** — the mean of the 15
per-fold improvements, since the folds differ in difficulty by more than the effect being measured:

| endpoint | cLogP as an input feature | joint training + TTT | (joint+TTT, pooled) |
|---|---|---|---|
| aqsoldb | +2.13% | **+12.41%** | +11.75% |
| lipophilicity | +2.76% | **+9.60%** | +9.78% |
| caco2_wang | +0.15% | +2.61% | +2.48% |
| ld50_zhu | −3.49% | −0.79% | −0.83% |
| clearance_microsome | −0.29% | −0.19% | −0.32% |

**Corrected 2026-09-23.** The `joint training + TTT` column previously held the *pooled* figures —
now the last column — while the feature column beside it was already paired, so the table compared
its two arms with two different estimators. `section_baselines` in `scripts/paper_results.py` now
computes both on the same intersection of folds and prints them side by side, so every number here
is re-derivable from the script rather than from a one-off calculation. The correction is at most
0.66 points and changes no sign, no ranking and nothing in §7.4.

> **Superseded 2026-10-16 (§9.2, `docs/14` §13.1).** The feature column below z-scored the Morgan
> bits as well as adding cLogP. On the one-change baseline the feature matches joint + TTT, and the
> "4×" is withdrawn. The paragraph is kept as the record of what was claimed.

Where cLogP helps at all, adapting on it beats feeding it in by roughly 4×. That is the answer to
"why not just add the descriptor?" — and the two are mutually exclusive by construction, since with
cLogP as an input it can no longer be the auxiliary task.

## 7.4 Scoring §4's predictions

| # | prediction | outcome |
|---|---|---|
| 1 | CI excludes zero on aqsoldb and lipophilicity, not on clearance | ✅ confirmed |
| 2 | the floor stays within ±1% | ❌ **falsified** — the floor is −1.45% to −4.62%: adapting on a random target actively *hurts* |
| 3 | the trend is not clean at Caco-2 | ⚠️ Caco-2 gained **+1.59%**, marginally (CI lower bound at zero), and the trend came out monotone in the correlation |
| 4 | λ=10 damages LD50 relative to λ=1 | ⚠️ directionally right but tiny: −0.6% vs −0.2%, inside the noise |
| 5 | architecture spread within ~2 points | ⚠️ 0.9–5.7 points; within 2 on four endpoints **once the crippled one-block trunk (1,0) is excluded**, which is most of the spread |
| 6 | a validation-only rule picks the best architecture on ≤2/5 | ✅ **1/5**, mean cost 1.13 points — and the frozen (2,2) cost less (0.59) than the rule it replaced |

**Prediction 2 is the important miss.** The floor was expected to sit at zero; instead TTT on an
information-free target costs 1.5–4.6% of MAE. This does not inflate the cLogP result — the contrast
is larger than predicted, not smaller — but it changes the claim: the procedure is *not* neutral on
a useless auxiliary task, so "TTT can only help" is false and must not be written.

Prediction 5's caveat matters for the paper's framing: where you split is second order **among
reasonable splits**, but a one-block shared trunk costs 3–6 points, so the claim is "insensitive
within a sane range", not "insensitive".

---

# 8. Convention correction, 2026-10-05: the headline excludes the in-distribution split

**What was wrong.** §7.2 averaged all three splits, including `random`. That contradicts this
repo's own convention: `figures.SHIFTED = ("scaffold", "umap", "mw", "logp")` and
`figures.headline_cells` has filtered the in-distribution fold out of every headline since
**2026-08-10** — before `docs/10`, before this file, before `docs/14`. The paper is about
chemical-space shift, so `random` is the control, not a third of the effect.
`scripts/paper_results.py` simply applied no split filter, and §7.2 inherited that.

**Adopted on the date, not on the outcome.** This matters because the correction *improves* the
headline, which is exactly when a convention change deserves suspicion. The defence is that the
convention predates every pre-registration in this project and is implemented in code that nothing
in this file touched; and that **both versions are now computed and reported everywhere** —
`\gain<Stem>`/`\ci<Stem>` are the shifted headline and `\gainall<Stem>`/`\ciall<Stem>` the
all-splits figures, from one computation in `paper_journal/slides/build_data.py`.

| endpoint | \|r\| | §7.2, all three splits | shifted only (headline) | floor |
|---|---|---|---|---|
| aqsoldb | 0.72 | +13.47% [+10.70, +16.00] | **+12.13% [+8.25, +15.51]** | −5.31% |
| lipophilicity | 0.42 | +9.79% [+8.21, +11.42] | **+9.94% [+7.64, +12.41]** | −0.92% |
| caco2_wang | 0.33 | +1.59% [+0.00, +3.24] | **+1.00% [−0.87, +2.99]** | −2.76% |
| ld50_zhu | 0.22 | −0.22% [−0.84, +0.36] | **+0.11% [−0.42, +0.65]** | −2.18% |
| clearance_microsome | 0.09 | +0.46% [−1.51, +2.36] | **−0.15% [−3.21, +2.60]** | −1.54% |

**It cuts both ways, which is the point.** What it costs: **Caco-2 loses its significance**
(+0.00 → −0.87 lower bound), and it is the mid-axis point that made the trend monotone, so
prediction 3's "⚠️ Caco-2 gained marginally" becomes "Caco-2 is not distinguishable from zero".
`ld50_zhu` and `clearance_microsome` flip sign, both with intervals spanning zero either way, so
nothing there changes in substance. What it gains: Spearman(|r|, gain) over these five rises
**+0.90 → +1.00**, and each endpoint now rests on 10 folds rather than 15.

**§4's predictions are not rescored here.** They were scored in §7.4 against the numbers as
computed at the time, and that record stands as written. Where the convention changes an outcome,
the change is stated in the section that reports it rather than by editing the scoring table —
`docs/14` §10 does the same for its own prediction 1.

---

# 9. Amendment, 2026-10-15: score the whole test fold — committed before the re-run

**What changes.** `paper_main.yaml` capped every cell at `instance_cap: 256` test molecules: any
larger fold was scored on a fixed subsample (`rng(12345)`, sorted). That covered every fold of
aqsoldb (882 and 559–924), lipophilicity (387–473) and ld50_zhu (590–770), 45 of 75. Every
per-molecule quantity on those rows was read off the subsample: `base_mae`, `ttt_mae`, the gain,
the floor, the bins, the anchor and the feature baseline. The cap was a cost control written into
the grid at docs/12 time and never stated here, and a reviewer can rightly ask why the full test
set was not reported. **The paper reports the full fold.**

**What does not change.** Everything else: the grid, the frozen point, the seeds, the splits, the
headline convention of §8. `experiments/configs/paper_main_full.yaml` and
`paper_clogp_feature_full.yaml` differ from their sources in `name` and `instance_cap: null`
only, and the driver asserts every row scored `n_eval == n_test_fold`.

**Why it is the same models.** The cap is applied after training (`sun.eval_rows`), so the trained
models are identical, but only on the hardware that trained them. The MLP path is bitwise
deterministic on one host and *not* across GPU models: re-training a recorded cell on an RTX 4090
stopped at epoch 17 against the recorded 24. The re-run therefore goes on the host that produced
`paper_main.jsonl`, behind `scripts/paper_preflight.py`. The preflight re-trains reference cells,
refuses unless they reproduce the recorded rows bitwise, and checks all 135 folds against their
pins (`docs/16` §5). `scripts/paper_full_checks.py` then gates the merged run row by row.

**What I expect, stated before the run:**

1. **Bitwise:**
   - `test_mae`, `val_mae`, `best_epoch` and the training curves agree exactly with
     `paper_main.jsonl` on all 21,000 cells.
   - Every TTT number on caco2_wang and clearance_microsome (never subsampled) agrees exactly.
2. **Within subsample noise:**
   - The frozen-point gains on aqsoldb, lipophilicity and ld50_zhu move by less than their own
     clustered CI half-width.
   - No sign changes on aqsoldb or lipophilicity.
   - ld50's +0.11% [−0.42, +0.65] may cross zero either way; the interval should narrow, since
     each ld50 fold now contributes 2.3–3.0× the molecules.
3. **Unchanged by construction:** the Spearman ordering over the five endpoints, unless (2) fails.

The capped results are not discarded. Section 4b of `scripts/paper_results.py` prints capped
against full per endpoint, and that comparison goes in the SI.

## 9.1 What the re-run returned (completed 2026-10-16)

On the run host (a773-pc-s006), behind a passing preflight at 77829ed. 21,000 cells and the
feature baseline's 150, no errors. `scripts/paper_full_checks.py` passed before any number below
was read: every row scored `n_eval == n_test_fold`, every test fold matches its pin, training is
bitwise equal row by row, and the training curves are identical. `scripts/paper_results.py
--main results/paper_main_full.jsonl ... --capped results/paper_main.jsonl ...` produced the
tables below.

**Headline, frozen recipe, shifted splits, whole test fold:**

| endpoint | \|r\| | capped (256) | **whole fold** | 95% CI | full − capped [95% CI] | floor |
|---|---|---|---|---|---|---|
| aqsoldb | 0.72 | +12.13% | **+11.41%** | [+7.84, +14.30] | −0.73 [−1.70, +0.23] | −5.26% |
| lipophilicity | 0.42 | +9.94% | **+10.27%** | [+8.41, +12.22] | +0.33 [−0.59, +1.11] | −1.04% |
| caco2_wang | 0.33 | +1.00% | +1.00% | [−0.87, +2.99] | 0 (bitwise) | −2.76% |
| ld50_zhu | 0.22 | +0.11% | +0.41% | [−0.01, +0.96] | +0.29 [−0.06, +0.64] | −2.01% |
| clearance_microsome | 0.09 | −0.15% | −0.15% | [−3.21, +2.60] | 0 (bitwise) | −1.54% |

Verdicts after BH over the nine endpoints are unchanged: aqsoldb and lipophilicity are benefits at
q = 0.004; caco2, ld50 and clearance are nulls excluding benefits above 2.99%, 0.96% and 3.21%.

**Scoring the predictions stated above:**

1. **Bitwise: ✅.** All 21,000 rows have the same `test_mae`, `val_mae`, `best_epoch` and
   `n_epochs`, and the curves file is identical. On caco2 and clearance, every TTT field matches
   too (8,400 rows, never subsampled).
2. **Within subsample noise: ✅.** The largest move is aqsoldb's −0.73 points, against a CI
   half-width of about 3.2. Neither aqsoldb nor lipophilicity changes sign. ld50 stays a null
   (+0.11 → +0.41, upper bound 0.65 → 0.96). Its interval narrowed only from 1.07 to 0.97 points,
   much less than the 2.3–3.0× extra molecules would suggest: the interval is clustered by trunk
   (10 per endpoint), so differences between trunks set its width, not the molecule count.
3. **Ordering unchanged: ✅.** Spearman(|r|, gain) over the five is +1.00, as in the capped run.

**The baselines on the whole fold**, paired by split and seed as in §7.3 (shifted splits, which
§7.3 predates):

| endpoint | cLogP as an input feature | joint training + TTT | (joint+TTT, pooled) |
|---|---|---|---|
| aqsoldb | +2.08% | **+9.80%** | +9.35% |
| lipophilicity | +2.54% | **+9.80%** | +10.03% |
| caco2_wang | +0.42% | +2.80% | +2.68% |
| ld50_zhu | −2.40% | +0.76% | +0.78% |
| clearance_microsome | +0.38% | −1.58% | −1.52% |

On these numbers §7.3's reading holds: where the feature helps at all, adapting on cLogP beats it
by about 4×. **But the feature column is confounded, found 2026-10-16 (`docs/14` §12.1).**
`morgan_clogp` z-scores all 2,048 Morgan bits as well as appending cLogP, so the column measures
two changes at once. On mdr1, where cLogP carries nothing about the label, it improves the model
on all 15 folds. Do not quote it as "cLogP as an input feature" until the control in §12.1 has
run.

## 9.2 The feature baseline, done as one change (2026-10-16): the 4× is withdrawn

On raw Morgan bits plus a standardized cLogP column (`morgan_clogp_rawbits`, `docs/14` §13), cLogP
as an input feature improves the standard model by **+8.87%** (aqsoldb), **+10.65%**
(lipophilicity), −1.32% (caco2), +1.26% (ld50) and **+1.86%** (clearance). Joint + TTT gives
+9.80%, +9.80%, +2.80%, +0.76% and −1.58%.

On no endpoint where either route helps does the paired TTT − feature interval exclude zero. On
clearance the feature is ahead, and there the interval does exclude zero. §7.3's "adapting beats
feeding it in by roughly 4×" came from the bit rescaling, which cost the earlier feature column 6–8
points on aqsoldb and lipophilicity. The full nine-endpoint table and the scoring are in
`docs/14` §13.1.

## 10. Amendment (2026-11-15): the main head is no longer refit after training

Written and committed BEFORE the re-run it describes. Files re-run under this amendment:
`paper_main_full`, `sun_aqsoldb_recipe_full`, `sun_aqsoldb_freshseeds_full`.

**What changes.** Until now every sweep, after restoring the best epoch, replaced the output layer
of the main head with its ridge-regression solution on the frozen trunk (`train.fit_main_head`,
penalty selected on validation). No driver ever switched it off, so every number in this document
above this section was measured through a refit head. The re-run sets `refit_main_head: false`:
the main head is exactly what training produced. Rows record it as `main_head_fit` (`"sgd"` new,
`"ridge"` old) and `harness/provenance.py` refuses to mix the two in one file.

**Why.** The refit exists for the alignment rig (`docs/01` §2: `h` reads the main head's weights,
so a head short of its optimum lowers every alignment number). It is not a step of test-time
training as Sun et al. describe it, and a method section that has to explain it invites a question
the result does not depend on.

**What it is expected to do, measured before launch.** 36 twin models at the frozen recipe
(aqsoldb, lipophilicity, caco2_wang x scaffold, umap x seeds 0-2 x clogp, null_random), each
trained twice on this host with only the switch changed. `best_epoch`, `n_epochs` and
`aux_loss_val` are identical in 36/36, so the twins are one trained trunk. Mean over six models,
ridge / sgd:

| endpoint | aux | base MAE | TTT gain |
|---|---|---|---|
| aqsoldb | clogp | 1.3023 / 1.3130 (+0.82%) | +10.41% / +9.51% |
| aqsoldb | null_random | 1.2946 / 1.3219 (+2.11%) | -4.89% / -5.51% |
| lipophilicity | clogp | 0.7368 / 0.7357 (-0.15%) | +10.58% / +11.06% |
| lipophilicity | null_random | 0.7458 / 0.7446 (-0.16%) | -1.07% / -1.43% |
| caco2_wang | clogp | 0.4397 / 0.4430 (+0.74%) | +1.45% / +1.54% |
| caco2_wang | null_random | 0.4422 / 0.4389 (-0.74%) | +0.47% / +0.45% |

**Prediction.** No verdict in this document changes sign; pooled gains move by less than one
point; single cells may flip (one aqsoldb/umap seed went +1.36% -> -1.02%). Alignment quantities
(`mean_cosine`, `mean_gate`) are head-dependent and are expected to move more than the gains.

**What is NOT redone.** The recipe was frozen under the refit head and stays frozen: re-selecting
it now would be selection on the re-run. The training-health gate and every `*_curves` quantity
are unaffected by construction (curves are written before the refit; the aux head never sees it).
The probe regime's second stage -- fitting the AUX head on the frozen trunk -- is the definition of
that regime and is unchanged.

**Where the old numbers are.** `results/ridge_head/`, untouched, as the ridge arm of the
head-fit comparison. `scripts/paper_preflight.py` now proves this host reproduces those rows
bitwise with the refit on before any `sgd` row is written.

## 10.1 What the re-run returned (completed 2026-11-16)

`scripts/paper_head_fit_checks.py` passes on all six files, row by row against
`results/ridge_head/`: the same cell keys, `main_head_fit == "sgd"` throughout, the whole fold
scored, the same test folds, `best_epoch` / `n_epochs` / `aux_loss_val` / `aux_loss_train` bitwise
equal and the training curves bitwise identical. So the two runs are the same trained trunks read
through two main heads, and nothing else. (The gate needed one fix after launch: the fresh seeds
5-9 have no committed fold pin, so there the fold is held to the archived row instead.)

**Headline, frozen recipe, shifted splits, whole test fold, ridge -> sgd:**

| endpoint | gain | 95% CI (sgd) | floor |
|---|---|---|---|
| aqsoldb | +11.41% -> +10.88% | [+7.07, +13.94] | -5.26% -> -5.16% |
| lipophilicity | +10.27% -> +10.99% | [+9.37, +12.64] | -1.04% -> -1.28% |
| caco2_wang | +1.00% -> +0.81% | [-1.60, +3.24] | -2.76% -> -4.19% |
| ld50_zhu | +0.41% -> -0.04% | [-0.56, +0.59] | -2.01% -> -3.34% |
| clearance_microsome | -0.15% -> +0.59% | [-2.28, +3.15] | -1.54% -> -1.37% |

Fresh seeds 5-9 on aqsoldb: +12.70% [+8.55, +16.13] -> +12.66% [+8.40, +16.21], floor -1.88% ->
-2.48%. Arms at the frozen recipe: instance +11.41% -> +10.88%, online +6.10% -> +5.36%, batch
+1.46% -> +0.80%.

**Scoring the prediction of §10.**

- *No verdict changes sign* -- holds for every claim with an interval excluding zero: the same
  endpoints clear it before and after. Two point estimates whose intervals span zero did cross it
  (ld50_zhu +0.41% -> -0.04%, clearance_microsome -0.15% -> +0.59%); both were nulls and are nulls.
- *Pooled gains move by less than one point* -- holds for the five endpoints of this document
  (largest: clearance_microsome, 0.74). It does **not** hold for hlm_fang (`docs/14` §14.1).
- *Single cells may flip* -- 7 of the 90 frozen-recipe cells of the nine endpoints changed sign,
  all near zero; cell-level gains correlate at 0.966 between the two runs.
- *Alignment quantities are expected to move more than the gains* -- **wrong.** Over the same 90
  cells `mean_cosine` is +0.052 -> +0.053 (cell-level correlation 0.97) and its rank correlation
  with the gain is +0.89 in both runs; `frac_helped` 0.548 -> 0.546. The refit moves the
  unadapted MAE (median 1.11%, max 9.57% per cell) far more than it moves the alignment.

**What did change, and it is a ranking, not an effect.** Lipophilicity (+10.99%) now sits above
aqsoldb (+10.88%), which breaks the perfect ordering against |r|: Spearman(|r|, gain) over these
five falls from +1.00 to +0.80, and over all nine from +0.93 to +0.85 (CI [+0.74, +1.00] ->
[+0.45, +1.00]); without aqsoldb +0.86. The validation-only architecture rule of §7.4 row 6 now
picks the best split point on **0 of 9** endpoints (was 2 of 9), at a mean cost of 0.83 points,
against 0.45 for the frozen (2,2).

**The tables above this section are the ridge run** and are kept as the record of what was read
when each decision was taken. The paper's numbers are the sgd run: `make -C paper_journal
artifacts` refuses a ridge file.
