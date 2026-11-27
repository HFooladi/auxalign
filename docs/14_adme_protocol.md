# Protocol for the Biogen ADME run, frozen before it is launched

**This file is the pre-registration**, the same device as `docs/09` and `docs/13`:
`scripts/run_paper_adme.sh` refuses to launch until it is committed and clean, so "we did not tune
on the test fold" is checkable from the commit timestamp rather than asserted afterwards. Nothing in
the recipe is re-chosen; this is a **transport test** of the recipe frozen in `docs/13` §2.

## 1. The question this run exists to answer

`docs/13` reports that TTT gain tracks `|corr(cLogP, y)|` across five endpoints, Spearman +0.90.
Measured against those same five, the gain tracks **how learnable the endpoint is** almost as
strongly:

| relationship with TTT gain, over the five endpoints of `docs/13` | Spearman |
|---|---|
| \|corr(cLogP, y)\| — the claimed axis | +0.90 |
| margin over a train-mean predictor — learnability | **+0.80** |
| dataset size | +0.30 |

**How learnability is measured, added 2026-09-23 before any TTT number was read.** The +0.80 above
was originally computed from the "beats a trivial predictor by" column of `docs/13` §7.1, which was
worked out off-script and cannot be re-derived — the same failure that put the two columns of
`docs/13` §7.3 on different estimators. It is now `learnability()` in `scripts/paper_results.py`:
`1 − base_mae / (y_std · mean|y_test|)` on the unadapted anchor model, per fold. Since `y` is stored
standardized by the train fold, `y_std · mean|y_test|` is exactly the train-mean predictor's error,
so no retraining is involved. Against `docs/13` §7.1 it gives 35.0 / 29.1 / 33.2 / 22.7 / 14.9%
versus the pinned 36.4 / 28.9 / 35.0 / 22.7 / 14.5% — within 1.8 points, **identical ranking**, and
therefore the same +0.80. Every statistic in §8 is rank-based, so the definition change cannot move
the registered result; it is recorded here so the number has a source.

`|r|` and learnability are themselves collinear at +0.90 there, so **the two explanations are not
separable with those endpoints**. `docs/13` §7.1 already concedes the point for
`clearance_microsome` ("the weakest model … and also the least cLogP-related, so its null is
over-determined"); the concession generalizes to the whole trend. No re-analysis of
`results/paper_main.jsonl` can fix it — it needs endpoints where the two come apart.

The Biogen ADME set (Fang et al. 2023) provides them. Its endpoints are measured on **one molecule
set** by one company under one protocol, so dataset size, chemical space, assay provenance, curation
and split construction are held fixed while the endpoint varies — and on this set the axis and
learnability are **not** collinear:

| endpoint | n curated | \|r(cLogP, y)\| | val-fold learnability |
|---|---|---|---|
| `hlm_fang` — human liver microsomal clearance | 3,087 | 0.476 | 23.9% |
| `rlm_fang` — rat liver microsomal clearance | 3,054 | 0.424 | 26.9% |
| `solubility_fang` — kinetic solubility, pH 6.8 | 2,173 | 0.346 | 16.3% |
| `mdr1_er_fang` — MDR1-MDCK efflux ratio | 2,642 | **0.036** | **31.5%** |

Spearman(|r|, learnability) = **−0.40** over these four, against **+0.90** over the five in
`docs/13`. Learnability is a RidgeCV/ECFP4 fit on the train fold scored on the **validation** fold;
the test fold is untouched by everything in this document.

Source: `ADME_public_set_3521.csv`, CC-BY-4.0, vendored at
`bitdrift/data/Biogen/ADME_public_set_3521.csv`, sha256
`2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b`.

**The two plasma-protein-binding columns in the same file are excluded**, decided before the run:
194 and 168 measurements give a ~17-molecule test fold, far below the resolution floor that already
ruled out `clearance_hepatocyte` and `vdss_lombardo` at n≈1,100 (`loaders.py`). They carry
|r| = 0.68 and 0.61, so excluding them costs this axis its high end — that is a real loss, taken
deliberately rather than hidden.

## 2. Preprocessing is the existing pipeline, unchanged

All four go through `endpoint_from_arrays` like every other endpoint: curate → featurize → split →
scale → z-score → annotate_shift, `curation=v1`, morgan. Verified rather than assumed, because this
is the one place a new dataset can silently stop being comparable:

| check | the four ADME endpoints |
|---|---|
| duplicate SMILES merged | 0 |
| duplicate groups dropped for disagreeing > 1 log unit | 0 |
| structural rejections | 0 |
| counterion stripped (`was_multicomponent`) | 3 each |
| test-fold size (scaffold split, seed 0) | 310 / 306 / 218 / 265 |

Every column is already log10 in the source file, so the global one-log-unit duplicate threshold
means here what it means everywhere else. Unmeasured compounds (each assay covers 2,173–3,087 of
the 3,521 rows) are dropped **in the loader, before curation** — that is missing data rather than a
curation judgement, and it puts these endpoints on the same footing as the five, which arrive with
complete label columns.

## 3. The frozen recipe — unchanged from `docs/13` §2

joint training · architecture **(2, 2)** · aux weight **λ = 1.0** · `instance` arm · **K = 30** at
lr **1e-3** · trunk-only adaptation · aux `clogp`, floor `null_random`. **Nothing is re-chosen per
endpoint.** The recipe was frozen on AqSolDB, applied unchanged to the five, and is applied
unchanged again here.

## 4. The grid

`experiments/configs/paper_adme.yaml`: 4 endpoints × 3 splits (random, scaffold, umap) × 5 seeds ×
7 architectures × {probe, joint} × λ ∈ {0.3, 1, 3, 10} × {clogp, null_random} × instance ×
K ∈ {10, 30} × lr ∈ {1e-3, 1e-2} × trunk-only. **16,800 cells over 3,780 trained models**, MLP on
Morgan fingerprints, `curation=v1` — the `paper_main` grid with only the endpoint list changed.
Everything beyond the frozen point is sensitivity, never selection.

Results go to `results/paper_adme.jsonl`, a separate file: same key fields, different endpoints,
merged at the figure layer and never in the checkpoint.

## 5. What I expect, stated so it can be wrong

Predicted gain at the frozen recipe, from the OLS fit to the five completed endpoints
(gain = 23.835·|r| − 3.477, residual sd 2.98):

| endpoint | \|r\| | predicted gain | 95% prediction interval |
|---|---|---|---|
| `hlm_fang` | 0.476 | **+7.9%** | [−2.8, +18.5] |
| `rlm_fang` | 0.424 | **+6.6%** | [−3.8, +17.1] |
| `solubility_fang` | 0.346 | **+4.8%** | [−5.6, +15.2] |
| `mdr1_er_fang` | 0.036 | **−2.6%** | [−14.8, +9.6] |

**Those intervals are useless as a test and are printed to say so.** A fit to five points gives a
±10–12 point interval for a new observation, which almost nothing could falsify. The falsifiable
content is therefore not the point predictions but:

1. **`mdr1_er_fang` shows no gain** — its CI overlaps zero and is not separated from its
   `null_random` floor. **This is the falsifier.** It is the most learnable endpoint in the set and
   the least cLogP-related, so a clear positive gain there refutes the correlation claim, and a null
   there cannot be blamed on a weak model the way `clearance_microsome`'s can.
2. **The ordering holds**: `hlm_fang` ≥ `rlm_fang` ≥ `solubility_fang` > `mdr1_er_fang`.
3. **`hlm_fang` and `rlm_fang` show a gain with a trunk-clustered CI excluding zero**, being the
   two highest-|r| points available here.
4. **The four-endpoint Spearman(|r|, gain) is positive**, and at n=4 that is descriptive, not a test.
5. **`solubility_fang` gains despite being the least learnable of the four.** Pairing it against
   `mdr1_er_fang` — lower |r|, far more learnable — is the cleanest single contrast in the design,
   and if it comes out the other way round the confound was the real driver all along.
6. **The floor is negative, 1–5%.** `docs/13` predicted ±1% and was falsified; adapting on an
   information-free target costs 1.45–4.62% there. Predicting the *corrected* value here is the
   honest version of that prediction, not a second chance at the original.

## 6. What this run does not establish

- It is one auxiliary task and one encoder (MLP/Morgan), as in `docs/13`.
- Four endpoints is still thin, and they are four assays from one company — a narrower chemical
  space than the five, which is the price of holding the molecule set fixed.
- The high end of the axis is not covered here (max |r| = 0.48), so AqSolDB remains the only point
  above 0.5 and the development endpoint is still doing work in the merged picture.
- Learnability is measured by a ridge proxy on the validation fold, not by the trained models. The
  post-run number from `scripts/training_health.py` is the one that goes in the paper; the proxy is
  what was available before the run and is pinned here so it cannot be re-chosen afterwards.

## 7. The gate, before any TTT number is read

`scripts/training_health.py` on the merged records: main and aux losses must fall on **train and
validation**, and the aux validation loss must beat its trivial-predictor floor. `null_random` is
expected to fail the floor check and `clogp` to pass it. Any endpoint whose models fail the gate is
reported as failing it, not quietly dropped.

## 8. How these endpoints will be reported — decided now, not after the results

Whether the paper presents one merged nine-endpoint axis or keeps these as a separate experiment is
a **presentation** choice, and it is deliberately deferred until the results exist. To keep that
deferral from becoming a selection, all three statistics are reported **whichever framing is
chosen**:

1. Spearman(|r|, gain) over these four alone.
2. Spearman(|r|, gain) over all nine.
3. The **partial** Spearman of gain against |r| controlling for learnability, over all nine — the
   statistic this run exists to make computable.

Both the five and the four are reported with their own tables in either case, and the text states
that the five were fixed before the four.

---

# 9. What the run returned (completed 2026-09-24)

`results/paper_adme.jsonl`: **16,800 cells over 3,780 trained models, 0 skips, 0 errors**, 60 folds
of exactly 280 cells each. 140 cells diverged under the pre-declared rule and are excluded; **137 of
them are `null_random` and 139 are at lr=1e-2**, the same aggressive corner that produced 214 of
`docs/13`'s 219 — the noise target blows up, not cLogP.

## 9.1 The models are trained, and the null is not a training failure

| endpoint | beats a train-mean predictor by | cLogP beats val floor | random target beats val floor | median val aux / floor (cLogP) |
|---|---|---|---|---|
| `hlm_fang` | 19.6% | 100% | 3% | 0.29 |
| `rlm_fang` | 23.6% | 100% | 2% | 0.32 |
| `solubility_fang` | 23.4% | 100% | 3% | 0.33 |
| `mdr1_er_fang` | **26.9%** | 100% | 2% | 0.33 |

The contrast §7 asked for is clean: cLogP clears its validation floor in **100%** of models on every
endpoint and the random target in 2–3%, while both descend on train. On the same gate this run is
**healthier than `docs/13`'s**: 27 of 35 non-`null_random` settings carry at least one flag, against
35 of 35 for `paper_main`.

The decisive line is the last row. `mdr1_er_fang` is the **best-fit endpoint of the four**, so its
null cannot be attributed to a weak model — which is exactly what `clearance_microsome`'s null could
be attributed to, and the reason this run exists.

## 9.2 Headline, at the frozen recipe

| endpoint | \|r\| | learnability | MAE no TTT | MAE + TTT | gain | 95% CI | floor |
|---|---|---|---|---|---|---|---|
| `rlm_fang` | 0.424 | 23.6% | 0.4795 | 0.4504 | **+6.11%** | [+4.93, +7.31] | −3.90% |
| `hlm_fang` | 0.476 | 19.6% | 0.4130 | 0.3909 | **+5.39%** | [+4.72, +6.07] | −0.66% |
| `solubility_fang` | 0.346 | 23.4% | 0.3931 | 0.3834 | **+2.56%** | [+1.27, +3.86] | −0.53% |
| `mdr1_er_fang` | 0.036 | 26.9% | 0.4251 | 0.4237 | +0.31% | [+0.01, +0.60] | −0.98% |

The tail asymmetry, which `docs/13` reports and which is the difference between a benefit and a
coin flip:

| endpoint | helped (cLogP) | harm/benefit (cLogP) | helped (floor) | harm/benefit (floor) |
|---|---|---|---|---|
| `hlm_fang` | 59.4% | 0.68 | 48.7% | 1.06 |
| `rlm_fang` | 58.7% | 0.72 | 46.5% | 1.17 |
| `solubility_fang` | 53.7% | 0.70 | 49.2% | 1.03 |
| `mdr1_er_fang` | **49.4%** | **0.91** | 49.3% | 1.12 |

Three endpoints show a genuinely asymmetric benefit — more molecules helped than harmed, and the
benefit tail ~1.4× the harm tail. `mdr1_er_fang` does not: at 49.4% helped and a ratio of 0.91 it is
**shape-indistinguishable from its own noise control**, whatever its mean says.

## 9.3 The confound test — the reason this run exists

| | five endpoints (`docs/13`) | four ADME endpoints | all nine |
|---|---|---|---|
| Spearman(\|r\|, gain) | +0.90 | **+0.80** | **+0.88** |
| Spearman(learnability, gain) | +0.80 | **−0.40** | +0.48 |
| Spearman(\|r\|, learnability) | +0.90 | −0.80 | **+0.30** |
| **partial** Spearman(\|r\|, gain \| learnability) | not computable | — | **+0.88** |

**Adding the four endpoints collapsed the collinearity from +0.90 to +0.30, and once it collapses
the |r| relationship is undiminished — +0.88 raw, +0.88 partial — while learnability's own
correlation with gain falls from +0.80 to +0.48.** On the four endpoints where the two predictors
are anti-correlated, gain follows |r| at +0.80 and learnability at −0.40.

That is the outcome this run was designed to be able to contradict, and it did not contradict it.
The alternative explanation is the one that weakened.

## 9.4 Scoring §5's predictions

| # | prediction | outcome |
|---|---|---|
| 1 | `mdr1_er_fang` shows no gain: CI overlaps zero, not separated from its floor | ❌ **falsified as written** — the CI is [+0.01, +0.60] and excludes zero, and +0.31% is separated from the −0.98% floor |
| 2 | ordering `hlm` ≥ `rlm` ≥ `solubility` > `mdr1` | ⚠️ one adjacent swap: `rlm` (+6.11) above `hlm` (+5.39), two endpoints 0.05 apart in \|r\| with overlapping CIs |
| 3 | `hlm_fang` and `rlm_fang` gain with CIs excluding zero | ✅ confirmed |
| 4 | the four-endpoint Spearman is positive | ✅ **+0.80** |
| 5 | `solubility_fang` gains despite being the least learnable; the `solubility` vs `mdr1` contrast is the cleanest in the design | ⚠️ the contrast held (+2.56% at \|r\|=0.346 against +0.31% at \|r\|=0.036, `mdr1` the more learnable), but **the premise was wrong**: under the primary measure `hlm_fang` is the least learnable (19.6%), not `solubility_fang` (23.4%) |
| 6 | the floor is negative, 1–5% | ⚠️ negative on all four (−0.53 to −3.90%) but below 1% on two |

**Prediction 1 is the one to be careful about.** Its registered form is falsified: the interval
excludes zero. Its *substantive* form — "a clear positive gain there refutes the correlation claim"
— is not met, and §9.2's tail table is why: 49.4% of molecules helped, harm/benefit 0.91,
indistinguishable in shape from the noise control. A +0.31% mean with a coin-flip direction is what
a null looks like under this repo's own rules (`CLAUDE.md`, common pitfall 1 and the tail rule). The
correlation claim therefore survives, **but the threshold registered in §5 was too coarse for an
effect this small and is recorded as failed rather than reinterpreted.**

Prediction 5 carries a second lesson: the pre-run RidgeCV/ECFP4 proxy and the record-derived margin
agree that `mdr1_er_fang` is the most learnable endpoint — the claim the design rests on — but
disagree on the middle of the ranking, which moves Spearman(learnability, gain) over the four from
−0.20 (proxy) to −0.40 (primary). §6 pre-registered the post-run measure as primary, which is what
makes this a recorded discrepancy rather than a choice made after seeing both.

## 9.5 What changed in the claim, and what did not

**Unchanged:** the benefit tracks how cLogP-related the endpoint is. It now survives a test the five
endpoints of `docs/13` could not pose.

**Changed — the fitted line cannot calibrate a new endpoint, though not for the reason it first
appeared.** Three of four gains land below the five-endpoint prediction (−2.48, −2.21, −0.52;
`mdr1` is +2.93 the other way), and `rlm_fang` at \|r\| = 0.424 gains **+6.11%** where
`lipophilicity` at \|r\| = 0.416 gained **+9.78%**. An earlier draft of this section read that as a
dataset-level failure to transport. **It is not**, and the residuals say so:

| | residual from the five-endpoint fit |
|---|---|
| the five | −0.21, +3.35, −2.87, −2.01, +1.74 — RMS **2.98** |
| the four | −2.48, −0.52, −2.21, +2.93 — RMS **2.23** |
| mean offset, four minus five | **−0.57 points** |

The four sit **closer** to the line than the endpoints it was fitted on, and the `rlm`-vs-
`lipophilicity` gap is lipophilicity being the largest positive outlier of the five (+3.35), not the
Biogen set sitting low. So the magnitude transports as well as anything does here.

What stands is the weaker and already-registered point from §5: a line fitted to five endpoints
carries a ±10–12 point prediction interval, so it can **rank** endpoints but cannot **calibrate** a
gain for a new one. The paper must use |r| for ordering only — for the fit's imprecision, not for a
dataset effect that the data do not support.

**Still open.** The high end of the axis remains a single dataset: AqSolDB at 0.72 is the only point
above 0.5, because the two Biogen endpoints that would have covered 0.61–0.68 were excluded at
n ≈ 170–190. Whatever the trend does above 0.5 rests on the development endpoint alone.

---

# 10. Convention correction, 2026-10-05, and what it does to prediction 1

`docs/13` §8 records the correction: the headline excludes the in-distribution `random` split,
per `figures.SHIFTED`, the convention in this repo since **2026-08-10** — before this file existed.
§9 above averaged all three splits. Both are now computed from one implementation and both are
reported; §9's tables stand as the record of what was scored when.

| endpoint | \|r\| | learnability | §9.2, all three splits | shifted only (headline) | floor |
|---|---|---|---|---|---|
| `hlm_fang` | 0.476 | 19.6% | +5.39% [+4.72, +6.07] | **+5.69% [+4.83, +6.52]** | −0.55% |
| `rlm_fang` | 0.424 | 23.6% | +6.11% [+4.93, +7.31] | **+5.49% [+4.12, +6.89]** | −4.56% |
| `solubility_fang` | 0.346 | 23.4% | +2.56% [+1.27, +3.86] | **+2.64% [+0.95, +4.33]** | −0.37% |
| `mdr1_er_fang` | 0.036 | 26.9% | +0.31% [+0.01, +0.60] | **+0.15% [−0.19, +0.46]** | −1.10% |

**The confound test strengthens on every line:**

| | five | four | all nine |
|---|---|---|---|
| Spearman(\|r\|, gain) | +0.90 → **+1.00** | +0.80 → **+1.00** | +0.88 → **+0.90** |
| Spearman(learnability, gain) | +0.80 → +0.90 | −0.40 → **−0.80** | +0.48 → +0.55 |
| Spearman(\|r\|, learnability) | +0.90 (unchanged) | −0.80 (unchanged) | +0.30 (unchanged) |
| **partial** Spearman(\|r\|, gain \| learnability) | — | — | +0.88 → **+0.92** |
| 95% CI on the nine-endpoint Spearman | — | — | [+0.52, +1.00] → **[+0.73, +1.00]** |

Note the first row of the second column: on the five endpoints the confound is *worse* than §9.3
reported (+0.80 → +0.90), which makes the four Biogen endpoints more load-bearing, not less.

## 10.1 Prediction 1, scored under both conventions

§5 predicted that `mdr1_er_fang` would show **no gain** — CI overlapping zero, not separated from
its floor. §9.4 recorded that as **falsified**, because the all-splits interval was [+0.01, +0.60].
Under the headline convention it is **[−0.19, +0.46]: the prediction is confirmed.**

**This is reported, not resolved in our favour.** A convention change that un-falsifies one's own
prediction is the single most suspect move available here, so:

- The convention was adopted on its **date** (2026-08-10, predating this file) and because it
  applies uniformly to all nine endpoints — not because of what it does to this cell. It also costs
  Caco-2 its significance in `docs/13` §8, which no one would choose.
- §9.4's "❌ falsified as written" **stays as written.** That is what the pre-registration was
  scored against at the time, and deleting it would destroy the only part of this record that is
  hard to fake.
- Both intervals are in the macros (`\ciMdr`, `\ciallMdr`), so the paper cannot quote one without
  the other being derivable.
- The substantive reading never depended on the interval. §9.2's tail table already said
  `mdr1_er_fang` behaves like a null: **49.4% of molecules helped, harm/benefit 0.91,
  shape-indistinguishable from its own noise control.** Both conventions agree with that; only the
  mean's marginal interval moved.

The paper should therefore say that the registered threshold was too coarse for an effect this
small, that the prediction fails under one convention and holds under the other, and that the
molecule-level evidence is what settles it. That is three sentences and it is the honest version.

---

# 11. Amendment, 2026-10-15: score the whole test fold — committed before the re-run

The same amendment as `docs/13` §9, for the same reason. `paper_adme.yaml` scored at most 256 test
molecules per cell, which subsampled 40 of 60 folds:

- all 15 rlm_fang folds
- 14 hlm_fang folds (237–371 molecules)
- 11 mdr1_er_fang folds

solubility_fang (159–218) was never touched. `paper_adme_full.yaml` changes `name` and
`instance_cap: null` only. The run uses the same host, preflight and row-by-row gate as docs/13 §9.

**Expected, before the run:**

- Training is bitwise unchanged on all 16,800 cells.
- solubility_fang is bitwise unchanged everywhere, and mdr1_er_fang umap seeds 1–4 likewise.
- The four frozen-point gains move by less than their clustered CI half-widths: these folds exceed
  the cap by at most 45%, so the subsample already held 69–100% of each fold.
- The confound statistics of §9.3 keep their signs.
- Prediction 1's two readings (§10.1) are re-scored on the full fold and reported as they come out.

# 12. Addition, 2026-10-16: the cLogP-as-a-feature baseline on these four endpoints

**Why, and when.** `docs/13` §7.3 answers "why not just give the model cLogP as an input?" on the
five docs/13 endpoints only; `paper_clogp_feature.yaml` never listed the Biogen ones, so section 4
of `scripts/paper_results.py` printed nothing for them. The paper reports all nine endpoints, so the
baseline should cover all nine. **This is added after the full-fold headline of §11 was read** —
the frozen-recipe gains on these four endpoints are known; the feature baseline's are not. That is
what the predictions below are about.

**What runs.** `experiments/configs/paper_clogp_feature_adme_full.yaml`:
`paper_clogp_feature_full.yaml` with the endpoint list swapped and nothing else — Morgan + cLogP
input (`morgan_clogp`), architecture (2,0), probe regime, 5 seeds × 3 splits, whole test fold. 60
trained models. Its `base_mae` is paired by (split, seed) with the (2,0) probe anchor of
`paper_adme_full.jsonl`, exactly as `docs/13` §7.3 pairs the five-endpoint file. It runs on the
same host behind the same preflight. With no capped source to compare against,
`scripts/paper_full_checks.py` gives it the fold checks only (whole fold scored, test fold matches
its pin, 60 live rows).

**Expected, before the run.** On the five docs/13 endpoints, full fold, the feature moved the
standard model by +2.08% (aqsoldb), +2.54% (lipophilicity), +0.42% (caco2), −2.40% (ld50) and
+0.38% (clearance), against +9.80 / +9.80 / +2.80 / +0.76 / −1.58% for joint training + TTT.

1. `hlm_fang` and `rlm_fang` (|r| 0.48, 0.42, near lipophilicity's 0.42): the feature helps,
   between 0 and +3%.
2. `solubility_fang`: between −1 and +2%.
3. `mdr1_er_fang` (|r| 0.04): within ±1.5%, the feature carrying almost nothing about the label.
4. **The comparison the baseline exists for:** on `hlm_fang`, `rlm_fang` and `solubility_fang`,
   joint training + TTT beats the standard model by more than the feature does (paired, same
   folds). A feature column that matches or beats the recipe on any of the three falsifies "adapting
   on cLogP beats feeding it in" for that endpoint, and it is reported as such.

## 11.1 What the re-run returned (completed 2026-10-16)

Same host, preflight and row-by-row gate as `docs/13` §9.1; `paper_full_checks.py` passed on all
16,800 rows before anything was read.

| endpoint | \|r\| | capped (256) | **whole fold** | 95% CI | full − capped [95% CI] | floor |
|---|---|---|---|---|---|---|
| `hlm_fang` | 0.476 | +5.69% | **+5.77%** | [+4.90, +6.65] | +0.08 [−0.18, +0.38] | −0.51% |
| `rlm_fang` | 0.424 | +5.49% | **+5.61%** | [+4.15, +7.05] | +0.12 [−0.18, +0.45] | −4.89% |
| `solubility_fang` | 0.346 | +2.64% | **+2.64%** | [+0.95, +4.33] | 0 (bitwise) | −0.37% |
| `mdr1_er_fang` | 0.036 | +0.15% | **+0.16%** | [−0.16, +0.44] | +0.01 [−0.04, +0.05] | −1.21% |

**Scoring the expectations above:**

- **Training bitwise: ✅** on all 16,800 rows, and the curves are identical.
- **Never-capped folds bitwise: ✅.** All 15 solubility_fang folds, mdr1_er_fang umap seeds 1–4, and
  hlm_fang umap seed 4 (237 molecules) match in every field: 5,600 rows.
- **Gains within their CI half-widths: ✅.** The largest move is +0.12 points, on rlm_fang.
- **Confound statistics keep their signs: ✅** (below).
- **Prediction 1 re-scored:** unchanged on both readings. On the shifted splits, mdr1's interval
  is [−0.16, +0.44], **confirmed**. On all three splits it is [+0.01, +0.56] (capped: [+0.01,
  +0.60]), **falsified as written**, exactly as §10.1 records.

One change came from the noise control, not the cLogP gain: `rlm_fang`'s floor moved −0.33 points
[−0.68, −0.04], and `mdr1_er_fang`'s moved −0.10 [−0.20, −0.00]. Both are small next to every
effect in the table, and neither touches a verdict.

**The confound test**, in §10's definitions: headline gain on the shifted splits, and
learnability over all three splits as the anchor's margin over a train-mean predictor. The capped
column recomputes §10's numbers exactly, which shows the definitions match.

| | capped (§10) | whole fold |
|---|---|---|
| Spearman(\|r\|, gain): five / four / nine | +1.00 / +1.00 / +0.90 | **+1.00 / +1.00 / +0.93** |
| Spearman(learnability, gain): five / four / nine | +0.90 / −0.80 / +0.55 | +0.90 / **−1.00** / +0.48 |
| Spearman(\|r\|, learnability): five / four / nine | +0.90 / −0.80 / +0.30 | +0.90 / −1.00 / +0.27 |
| **partial** Spearman(\|r\|, gain \| learnability), nine | +0.92 | **+0.95** |

Every line holds its sign, and the separation this run exists for got slightly sharper:
- On the four endpoints, |r| and learnability are now perfectly anti-ordered.
- Gain follows |r| at +1.00 and learnability at −1.00.

The gains moved in only one place: ld50 (+0.41%) now ranks above mdr1 (+0.16%), the order of
their |r|. Learnability moved by at most 1.2 points (ld50 23.0 → 21.8%, aqsoldb 35.8 → 34.9%).

`scripts/paper_results.py` section 8 had computed learnability on the shifted splits only, so it
printed a different confound statistic from the paper's `\learn*` macros (e.g. aqsoldb 25.4% vs
34.9%). It now reads all three splits like `build_data.py`, and the two agree.

## 12.1 What the feature baseline returned (completed 2026-10-16) — and why it is not yet a baseline

Gated (60 live rows, all whole-fold, all pinned folds). Paired by (split, seed), shifted splits:

| endpoint | cLogP as an input feature | joint training + TTT | (pooled) |
|---|---|---|---|
| `hlm_fang` | +0.41% | **+6.02%** | +5.97% |
| `rlm_fang` | +0.66% | **+7.29%** | +7.29% |
| `solubility_fang` | **−5.82%** | +3.84% | +3.64% |
| `mdr1_er_fang` | **+5.17%** | +1.43% | +1.57% |

**Scoring §12's predictions:**
1. hlm, rlm in [0, +3]%: ✅
2. solubility_fang in [−1, +2]%: ❌, −5.82%
3. mdr1 within ±1.5%: ❌, +5.17%, positive on all 15 folds
4. joint + TTT beats the feature on hlm, rlm, solubility_fang: ✅

**The two misses point at a confound in the baseline itself, found here and not yet tested.**
`morgan_clogp` does not just append a column. For any featurizer other than plain `morgan`,
`endpoint_from_arrays` z-scores **every** input column on the train fold (`data/loaders.py:95-100`),
the 2,048 Morgan bits included. A rare bit becomes a value up to +10 after clipping. So the
"feature" model differs from the standard model in two ways at once: the bits are rescaled, and
cLogP is added.

The per-fold pattern fits rescaling better than cLogP:
- mdr1 improves on every fold, although cLogP carries almost nothing about its label (|r| 0.036);
- solubility_fang worsens on 13 of 15 folds;
- ld50 worsens on all five random folds.

The same confound sits under `docs/13` §7.3 and §9.1's feature column, for all five endpoints.
**Until a control separates the two changes, the feature column should not be quoted as "cLogP as
an input feature".** The control that would: raw Morgan bits plus a standardized cLogP column only,
and for decomposition, standardized bits with no cLogP.

# 13. Addition, 2026-10-16: the feature baseline as one change — committed before it runs

§12.1 found that `morgan_clogp` z-scores the Morgan bits as well as appending cLogP. The baseline the
paper means is **raw bits plus a standardized cLogP column**, the standard model's input with one
column added. `morgan_clogp_rawbits` (`featurize.UNSCALED_LEADING`) is exactly that:
`tests/test_featurizers.py` pins its bits to plain `morgan`, and its cLogP column to `morgan_clogp`'s.
`experiments/configs/paper_clogp_rawbits_full.yaml` runs it on **all nine** endpoints, whole fold,
otherwise identical to `paper_clogp_feature_full.yaml`. That is 135 trained models.

This replaces the `paper_clogp_feature*_full` column as the paper's baseline. The z-scored run stays
on disk: the difference between the two runs estimates what rescaling the bits does on its own.

**Expected, before the run** (paired by split and seed against the (2,0) probe anchor, shifted
splits):

1. **`mdr1_er_fang` within ±1.5%.** The z-scored run's +5.17% was the rescaling, not cLogP, which
   carries almost nothing about this label (|r| 0.036). **This is the test of §12.1's diagnosis.**
2. `solubility_fang` within [−1.5, +2]%, no longer the −5.82% of the z-scored run.
3. `hlm_fang`, `rlm_fang` within [−1, +3]%.
4. `aqsoldb` and `lipophilicity` positive: cLogP is closely related to both labels.
5. **Joint training + TTT beats the feature** on each of the five endpoints where TTT is a benefit
   (aqsoldb, lipophilicity, hlm, rlm, solubility_fang). A feature that matches or beats the recipe
   on any of them is reported as such for that endpoint.

## 13.1 What it returned (completed 2026-10-16) — the feature matches the recipe

Ran on the run host at 81c3c3a, behind a passing preflight. The gate passed: 135 live rows, all
whole-fold, all on pinned folds. Paired by (split, seed) against the (2,0) probe anchor, shifted
splits, 10 folds per endpoint. Intervals are a bootstrap over folds.

| endpoint | cLogP feature (raw bits) | joint training + TTT | TTT − feature, points | TTT ahead | z-scored − raw |
|---|---|---|---|---|---|
| aqsoldb | +8.87% [+4.8, +12.6] | +9.80% [+5.1, +13.8] | +0.93 [−0.16, +2.15] | 7/10 | −6.78 |
| lipophilicity | **+10.65%** [+9.0, +12.3] | +9.80% [+7.0, +12.2] | −0.85 [−3.63, +1.49] | 6/10 | −8.10 |
| hlm_fang | **+6.66%** [+5.1, +8.2] | +6.02% [+4.6, +7.5] | −0.64 [−2.19, +0.68] | 5/10 | −6.24 |
| rlm_fang | +7.23% [+5.8, +8.7] | +7.29% [+5.1, +9.2] | +0.06 [−1.54, +1.71] | 5/10 | −6.57 |
| solubility_fang | **+4.97%** [+2.9, +7.0] | +3.84% [+1.5, +6.5] | −1.13 [−4.67, +2.46] | 4/10 | −10.79 |
| caco2_wang | −1.32% [−6.2, +3.0] | +2.80% [+1.1, +4.4] | +4.13 [−0.61, +10.14] | 6/10 | +1.74 |
| ld50_zhu | +1.26% [−0.2, +3.1] | +0.76% [−0.4, +2.3] | −0.50 [−2.18, +0.83] | 5/10 | −3.66 |
| clearance_microsome | **+1.86%** [+0.1, +3.7] | −1.58% [−4.9, +1.9] | **−3.44 [−6.66, −0.28]** | 4/10 | −1.48 |
| mdr1_er_fang | +0.44% [−1.8, +2.5] | +1.43% [−1.8, +4.6] | +0.99 [−0.69, +2.84] | 6/10 | +4.73 |

**Scoring §13's predictions:**

1. **mdr1 within ±1.5%: ✅ +0.44%.** §12.1's diagnosis is right: the z-scored run's +5.17% came
   from rescaling the bits, not from cLogP.
2. **solubility_fang within [−1.5, +2]%: ❌ +4.97%.** The feature is much stronger than predicted.
3. **hlm, rlm within [−1, +3]%: ❌ +6.66%, +7.23%.** Same.
4. **aqsoldb, lipophilicity positive: ✅ +8.87%, +10.65%.**
5. **Joint + TTT beats the feature on all five benefit endpoints: ❌.** It is ahead on aqsoldb by
   +0.93 [−0.16, +2.15] and level on rlm. It is behind on lipophilicity, hlm and solubility_fang.
   On none of the five does the interval exclude zero. On clearance the feature wins with an
   interval that excludes zero.

**What this changes.** `docs/13` §7.3 said "where cLogP helps at all, adapting on it beats feeding
it in by roughly 4×". **That is withdrawn.** The 4× came from comparing against a feature model
whose Morgan bits had been rescaled, and the rescaling alone cost it 6–11 points on the five
benefit endpoints. On the correct baseline the two routes to cLogP information are
**statistically indistinguishable** on every endpoint where either helps, and the feature is
ahead on three of five. The prediction that failed was mine. The predictions were written before
the run, and this section reports them as they came out.

What still stands, and what the paper can say:
- **TTT's gain itself is unaffected** (§11.1): it is real, survives correction for multiple
  comparisons, and follows |r| at Spearman +0.93.
- **The two routes are alternatives, not a stack.** With cLogP as an input it cannot also be the
  auxiliary task (`forbidden_featurizers`). So what this run settles is that TTT on cLogP does about
  as well as feeding cLogP in. It does not show that TTT adds nothing on top.
- **The dose-response is now a property of cLogP information, not of TTT specifically.** The
  feature's gain is also large exactly where |r| is large. Whether that framing is the paper's claim
  is a decision about the paper, not about this run.

The z-scored run stays on disk. Its "z-scored − raw" column is the cost of rescaling sparse bits:
6–11 points where cLogP helps, positive on mdr1 and caco2. It belongs in the SI as a warning about
the baseline, not as the baseline.

### 13.2 Robustness note: TTT − feature, split by split (post hoc, 2026-10-16)

Asked after §13.1 was read, so this is exploratory: is the tie the same on every split, or does
one split separate the two routes? It is the same paired difference as §13.1, TTT gain minus
feature gain, in points of the standard model's MAE. It is computed per split, 5 seeds per cell,
with a one-sample t-test per cell and a fold bootstrap for the pooled rows.

| split | 5 endpoints where TTT helps | all 9 endpoints |
|---|---|---|
| random | −0.02 [−1.13, +1.06], p = 0.97, TTT ahead 13/25 | +0.24 [−0.65, +1.10], p = 0.60, 26/45 |
| scaffold | −0.75 [−2.23, +0.57], p = 0.33, 13/25 | +0.32 [−1.09, +1.88], p = 0.69, 29/45 |
| umap | +0.10 [−1.32, +1.52], p = 0.89, 14/25 | −0.42 [−1.72, +1.07], p = 0.56, 19/45 |

**No split separates them.** The tie holds in-distribution (random) and under both shifts, and which
route wins a given fold is close to a coin flip on every split.

Per (endpoint, split), 3 of the 27 cells have p < 0.05, against about 1.4 expected by chance. They
point both ways:
- lipophilicity/umap: +1.98, TTT ahead 5/5;
- ld50/scaffold: +1.28, TTT ahead 5/5;
- clearance/umap: −5.81, TTT ahead 0/5.

None survives BH over the 27 (smallest q ≈ 0.27). Within one endpoint the sign can flip by split:
lipophilicity is −3.67 on scaffold and +1.98 on umap. That reads as fold noise, not a split effect.
The nearest thing to a pattern is aqsoldb/scaffold, where TTT is ahead on 5/5 seeds (+1.55,
p = 0.09). It is not significant, and it is not claimed.

## 14. Amendment (2026-11-15): the main head is no longer refit after training

Written and committed BEFORE the re-run it describes. Files re-run under this amendment:
`paper_adme_full`, `paper_clogp_rawbits_full`.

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

## 14.1 What the re-run returned (completed 2026-11-16)

Gate and method as `docs/13` §10.1: `scripts/paper_head_fit_checks.py` passes on
`paper_adme_full` (16,800 rows) and `paper_clogp_rawbits_full`, so these are the same trunks read
through the head training produced.

**Headline, frozen recipe, shifted splits, whole test fold, ridge -> sgd:**

| endpoint | gain | 95% CI (sgd) | floor |
|---|---|---|---|
| hlm_fang | +5.77% -> +6.95% | [+5.84, +8.01] | -0.51% -> -0.81% |
| rlm_fang | +5.61% -> +6.03% | [+4.53, +7.43] | -4.89% -> -7.04% |
| solubility_fang | +2.64% -> +2.51% | [+1.47, +3.74] | -0.37% -> -0.65% |
| mdr1_er_fang | +0.16% -> +0.24% | [-0.06, +0.52] | -1.21% -> -1.19% |

**Scoring the prediction of §14.** No verdict changes: three benefits and one null, as before.
"Pooled gains move by less than one point" **fails for hlm_fang** (+1.18 points); the other three
move by at most 0.42. The rlm_fang floor moved by 2.15 points, the largest floor change of the
nine.

**The confound test (§9.3) keeps its answer, with less margin.** Spearman(|r|, gain) is still
+1.00 on these four and Spearman(learnability, gain) still -1.00. Over all nine:
Spearman(|r|, gain) +0.93 -> +0.85, Spearman(learnability, gain) +0.48 -> +0.38, and the partial
controlling for learnability +0.95 -> +0.84. The fall comes from the five endpoints of `docs/13`
(lipophilicity now above aqsoldb), not from these four.

**Against the single-task model** (`tab:baselines`, now joint only / joint + TTT): joint + TTT is
+7.28% hlm, +6.66% rlm, +4.75% solubility, +2.75% mdr1; joint training alone +0.37%, +0.67%,
+2.30%, +2.52%. The cLogP-as-feature baseline of §13 was re-run too (`\feat*` macros: hlm +7.15%,
rlm +5.54%, solubility +2.59%, mdr1 +1.93%) and is out of the main text by the user's decision of
2026-11-15.

The sections above this one are the ridge run and are kept as the record.
