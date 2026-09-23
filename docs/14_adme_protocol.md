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
standardised by the train fold, `y_std · mean|y_test|` is exactly the train-mean predictor's error,
so no retraining is involved. Against `docs/13` §7.1 it gives 35.0 / 29.1 / 33.2 / 22.7 / 14.9%
versus the pinned 36.4 / 28.9 / 35.0 / 22.7 / 14.5% — within 1.8 points, **identical ranking**, and
therefore the same +0.80. Every statistic in §8 is rank-based, so the definition change cannot move
the registered result; it is recorded here so the number has a source.

`|r|` and learnability are themselves collinear at +0.90 there, so **the two explanations are not
separable with those endpoints**. `docs/13` §7.1 already concedes the point for
`clearance_microsome` ("the weakest model … and also the least cLogP-related, so its null is
over-determined"); the concession generalises to the whole trend. No re-analysis of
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
