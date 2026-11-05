# The paper's data, locked (2026-10-15)

This is the data card the paper's data section and SI are written from. It fixes **which datasets
the paper reports, how each was processed, and which folds every number was measured on**, and
says how each of those claims is checked rather than asserted. Nothing here is new analysis: it
collects what `docs/08`, `docs/13` and `docs/14` decided, adds what was missing, and pins it.

**Scope: the MLP/Morgan results** (`paper_main*`, `paper_adme*`, and the cLogP-as-feature baseline `paper_clogp_rawbits_full`: raw Morgan bits plus one standardized cLogP column, `docs/14` §13). Graph
encoders are out of scope until the MLP results are consolidated.

## 1. The nine endpoints

Five from TDC/AstraZeneca/AqSolDB (`docs/13`) and four from the Biogen public ADME set
(`docs/14`), all at `curation=v1`, Morgan radius 2 / 2048 bits, chirality-blind.

| endpoint | source | label (units, transform) | raw → curated | \|r(cLogP, y)\| |
|---|---|---|---|---|
| `aqsoldb` | TDC `Solubility_AqSolDB` | logS (log mol/L) | 9982 → 8808 | 0.720 |
| `hlm_fang` | Biogen ADME (Fang 2023) | HLM CLint, log10 mL/min/kg | 3087 → 3087 | 0.476 |
| `rlm_fang` | Biogen ADME | RLM CLint, log10 mL/min/kg | 3054 → 3054 | 0.424 |
| `lipophilicity` | TDC `Lipophilicity_AstraZeneca` | logD7.4 | 4200 → 4100 | 0.416 |
| `solubility_fang` | Biogen ADME | kinetic solubility pH 6.8, log10 µg/mL | 2173 → 2173 | 0.346 |
| `caco2_wang` | TDC `Caco2_Wang` | log Papp (cm/s) | 910 → 820 | 0.333 |
| `ld50_zhu` | TDC `LD50_Zhu` | log(1/(mol/kg)) | 7385 → 7338 | 0.221 |
| `clearance_microsome` | TDC `Clearance_Microsome_AZ` | CLint, **log10 applied in the loader** (the 1e-3 clip never binds; min 3.0) | 1102 → 1088 | 0.092 |
| `mdr1_er_fang` | Biogen ADME | MDR1-MDCK efflux ratio, log10 | 2642 → 2642 | 0.036 |

"Raw" for the Biogen endpoints counts rows with a measurement for that column (of 3521). The
|r| column orders the x-axis of the dose-response and is computed on whole-dataset labels
(`figures.CLOGP_DOMINANCE`), so it describes endpoints and must never select or gate anything.

**Raw files** are vendored, byte-for-byte, in `data/raw/` and git-tracked since 2026-10-20. Before
that the loaders read the sibling repos, where the Biogen CSV was never committed. They are pinned
by SHA-256 in `src/auxalign/data/manifest.py`. `auxalign fetch-data` checks them, and fetches the
ones that have a direct URL. Moving them changed no byte: after the move, all 135 pinned folds
reload identically (`tests/test_paper_folds.py -m slow`, 2026-10-20). The TDC files were exported with PyTDC 1.1.15
(`focalign/uv.lock`, written 2026-06-05..08). A different PyTDC version can export different column
names and so a different hash, which the pin catches. Biogen: `ADME_public_set_3521.csv`,
CC-BY-4.0, with a direct URL.

**Licences were confirmed 2026-10-20** against TDC's ADME and Tox pages:
- AqSolDB is CC BY 4.0.
- Caco2_Wang, LD50_Zhu and the two AstraZeneca sets read "Not Specified. CC BY 4.0": no original
  licence is stated, and TDC distributes them under CC BY 4.0.
- The AstraZeneca sets originate in ChEMBL (CC BY-SA 3.0).
- Biogen is CC BY 4.0.

The deposit therefore carries the raw files and is CC BY-SA 4.0. The per-file table is in
`data/raw/README.md`.

## 2. Excluded, and why (decided before any run that would have shown their result)

| dataset | why excluded |
|---|---|
| ESOL (Delaney) | 1,075 of its 1,113 curated molecules (96.6%) are also in AqSolDB, with labels correlating 0.993. It is not an independent point on the axis (`docs/13` §1). |
| Biogen PPB, human and rat | 194 and 168 measurements give a test fold of about 17 molecules, far below resolution. `clearance_hepatocyte` and `vdss_lombardo` were already ruled out at n≈1,100. The cost is real: with \|r\| 0.68 and 0.61 they would have been the high end of the axis (`docs/14` §1). |
| `mw`, `logp` splits | The random-target floor reaches +12% on them (`docs/12` §5). SI only, with that caveat. |

## 3. Processing, in order

`endpoint_from_arrays` (`data/loaders.py`), identical for all nine:

1. **Curate** (`data/curate.py`, `docs/08`). Steps:
   - Parse the SMILES and drop non-finite labels.
   - Require an organic parent fragment.
   - Every discarded fragment must be an acceptable counterion (Li, Na, K, Mg, Ca).
   - Apply `ChargeParent`, then strip stereo, then require at least 2 heavy atoms.
   - Group by canonical SMILES. A group whose labels span ≤ 1 log unit becomes its mean; a group
     spanning more is dropped whole.
2. **Featurize.** Morgan bits; the cache is keyed on content and the RDKit version.
3. **Split** 80/10/10. Three kinds:
   - `random`: a seeded permutation.
   - `scaffold`: Bemis–Murcko groups, largest first, each group to the fold furthest below its
     quota. The seed only breaks ties, so fold sizes are identical across seeds while membership
     differs.
   - `umap`: UMAP (2-D, Jaccard, 100 neighbours, min_dist 0.1, `random_state=seed`), then Ward
     clustering into 10 clusters, held out whole. **Always embeds the Morgan bits**, whatever the
     model's featurizer, so the cLogP-as-feature baseline sees the same folds as the recipe it is
     paired with.
4. **Scale** on the train fold only. The target is z-scored; dense inputs are standardized, while
   Morgan bits are left as they are.

| curation count | aqsoldb | lipo | caco2 | ld50 | clearance | hlm | rlm | sol | mdr1 |
|---|---|---|---|---|---|---|---|---|---|
| structural rejections | 529* | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| duplicate groups merged | 429 | 82 | 61 | 37 | 13 | 0 | 0 | 0 | 0 |
| rows dropped for label conflict (>1 log unit) | 277 | 2 | 5 | 9 | 0 | 0 | 0 | 0 | 0 |
| counterion stripped | 515 | 1 | 9 | 0 | 0 | 3 | 3 | 3 | 3 |

\*AqSolDB rejections are: `no_organic_parent` 367, `metal_or_exotic_counterion` 158, `too_small` 2,
`unparseable` 2. The 277 conflict drops are counted separately. Each count is
`Endpoint.curation_stats` at RDKit 2026.03.4.

## 4. Folds

Train / val / test sizes. Random and scaffold folds have the same size at every seed.

| endpoint | random, scaffold | umap test, seeds 0–4 | umap val, seeds 0–4 |
|---|---|---|---|
| aqsoldb | 7046 / 880 / 882 | 786, 924, 600, 723, 559 | 1015, 984, 1023, 1067, 1043 |
| lipophilicity | 3280 / 410 / 410 | 473, 452, 459, 387, 437 | 417, 344, 361, 449, 390 |
| caco2_wang | 656 / 82 / 82 | 79, 72, 107, 97, 71 | 79, 69, 64, 68, 75 |
| ld50_zhu | 5870 / 733 / 735 | 590, 759, 770, 633, 639 | 837, 702, 683, 899, 947 |
| clearance_microsome | 870 / 108 / 110 | 97, 83, 96, 95, 90 | 146, 137, 147, 135, 139 |
| hlm_fang | 2469 / 308 / 310 | 271, 371, 278, 283, 237 | 234, 305, 401, 339, 410 |
| rlm_fang | 2443 / 305 / 306 | 282, 280, 280, 273, 277 | 383, 325, 239, 243, 236 |
| solubility_fang | 1738 / 217 / 218 | 174, 159, 191, 194, 177 | 167, 275, 179, 275, 266 |
| mdr1_er_fang | 2113 / 264 / 265 | 266, 192, 212, 171, 214 | 286, 290, 377, 312, 322 |

UMAP folds hold out whole clusters, so their sizes vary by seed. A few rest on few scaffolds
(aqsoldb umap seed 3: 723 molecules from 34 scaffolds; ld50 umap seed 0: 590 from 19), which
widens their clustered intervals. That is the split working, not a defect.

**Largest test fold: 924** (aqsoldb, umap, seed 1). That is why the 256-molecule cap had to go
(§6).


### 4a. How far the test fold sits from the training fold

Measured by `auxalign split-stats` over all 135 pinned folds (~43 s); rows in
`results/split_stats.jsonl`, each carrying the fold shas it was measured on. Two families:
mean top-5 Tanimoto to train at Morgan r=2 (the model's input space) and the Rohrer-Baumann /
SIMPD spatial statistics at r=3 on a 101-point grid, no bootstrap. Mean ± SD over the 5 seeds.

| endpoint | split | mean top-5 | frac NN ≥ 0.4 | ΣF′ | ΣG | ΣG−ΣF′ |
|---|---|---|---|---|---|---|
| `aqsoldb` | random | 0.511 ± 0.002 | 0.89 ± 0.00 | 53.6 ± 0.3 | 38.0 ± 0.4 | -15.6 ± 0.5 |
| `aqsoldb` | scaffold | 0.384 ± 0.002 | 0.59 ± 0.01 | 38.9 ± 0.4 | 41.9 ± 1.0 | +3.0 ± 0.7 |
| `aqsoldb` | umap | 0.311 ± 0.022 | 0.28 ± 0.10 | 29.6 ± 2.8 | 55.6 ± 1.0 | +26.0 ± 2.2 |
| `lipophilicity` | random | 0.523 ± 0.011 | 0.81 ± 0.02 | 56.8 ± 1.2 | 38.7 ± 1.4 | -18.0 ± 1.0 |
| `lipophilicity` | scaffold | 0.448 ± 0.004 | 0.65 ± 0.01 | 47.2 ± 0.7 | 32.8 ± 0.9 | -14.4 ± 0.6 |
| `lipophilicity` | umap | 0.270 ± 0.005 | 0.08 ± 0.02 | 24.6 ± 0.6 | 68.2 ± 1.6 | +43.5 ± 1.8 |
| `caco2_wang` | random | 0.467 ± 0.014 | 0.76 ± 0.03 | 55.6 ± 1.3 | 31.6 ± 2.6 | -23.9 ± 2.5 |
| `caco2_wang` | scaffold | 0.349 ± 0.011 | 0.48 ± 0.03 | 38.7 ± 0.8 | 26.1 ± 2.4 | -12.6 ± 1.7 |
| `caco2_wang` | umap | 0.209 ± 0.007 | 0.02 ± 0.01 | 18.6 ± 0.7 | 62.7 ± 3.0 | +44.1 ± 3.4 |
| `ld50_zhu` | random | 0.476 ± 0.005 | 0.85 ± 0.01 | 51.0 ± 0.5 | 35.3 ± 0.8 | -15.7 ± 0.8 |
| `ld50_zhu` | scaffold | 0.360 ± 0.002 | 0.52 ± 0.01 | 36.6 ± 0.2 | 39.4 ± 0.9 | +2.8 ± 0.7 |
| `ld50_zhu` | umap | 0.302 ± 0.043 | 0.31 ± 0.15 | 29.8 ± 4.6 | 50.7 ± 4.4 | +20.9 ± 2.4 |
| `clearance_microsome` | random | 0.478 ± 0.026 | 0.68 ± 0.05 | 52.0 ± 2.6 | 35.6 ± 2.3 | -16.4 ± 1.1 |
| `clearance_microsome` | scaffold | 0.379 ± 0.015 | 0.49 ± 0.04 | 40.7 ± 1.6 | 27.5 ± 1.5 | -13.2 ± 1.6 |
| `clearance_microsome` | umap | 0.248 ± 0.026 | 0.08 ± 0.08 | 22.8 ± 2.7 | 57.3 ± 10.2 | +34.5 ± 12.8 |
| `hlm_fang` | random | 0.356 ± 0.004 | 0.58 ± 0.02 | 39.2 ± 0.7 | 25.5 ± 0.6 | -13.7 ± 0.6 |
| `hlm_fang` | scaffold | 0.346 ± 0.003 | 0.52 ± 0.03 | 36.7 ± 0.5 | 25.4 ± 0.8 | -11.3 ± 0.4 |
| `hlm_fang` | umap | 0.292 ± 0.009 | 0.19 ± 0.04 | 28.4 ± 1.0 | 35.4 ± 2.9 | +7.0 ± 3.2 |
| `rlm_fang` | random | 0.352 ± 0.003 | 0.55 ± 0.01 | 38.3 ± 0.6 | 25.0 ± 0.4 | -13.3 ± 0.2 |
| `rlm_fang` | scaffold | 0.345 ± 0.003 | 0.52 ± 0.01 | 36.6 ± 0.3 | 25.7 ± 0.6 | -10.9 ± 0.9 |
| `rlm_fang` | umap | 0.307 ± 0.011 | 0.26 ± 0.04 | 29.8 ± 1.2 | 35.3 ± 3.1 | +5.5 ± 2.1 |
| `solubility_fang` | random | 0.347 ± 0.008 | 0.51 ± 0.05 | 37.5 ± 1.4 | 25.2 ± 0.8 | -12.3 ± 1.3 |
| `solubility_fang` | scaffold | 0.339 ± 0.005 | 0.49 ± 0.03 | 35.2 ± 0.7 | 24.5 ± 0.9 | -10.7 ± 0.9 |
| `solubility_fang` | umap | 0.298 ± 0.018 | 0.22 ± 0.09 | 28.8 ± 1.9 | 38.2 ± 3.1 | +9.3 ± 2.3 |
| `mdr1_er_fang` | random | 0.344 ± 0.004 | 0.52 ± 0.03 | 38.0 ± 1.1 | 24.7 ± 0.5 | -13.4 ± 1.1 |
| `mdr1_er_fang` | scaffold | 0.338 ± 0.002 | 0.49 ± 0.01 | 36.1 ± 0.5 | 24.8 ± 0.6 | -11.3 ± 1.0 |
| `mdr1_er_fang` | umap | 0.307 ± 0.002 | 0.24 ± 0.01 | 29.8 ± 0.5 | 36.8 ± 2.1 | +7.0 ± 2.5 |

**Four findings, each a count rather than an impression.**

1. **ΣG is not monotone in split severity.** A scaffold split *lowers* ΣG below the random split's
   on 24 of 45 endpoint-seed cells, and on 5 of 9 endpoints on the seed mean (`lipophilicity`,
   `caco2_wang`, `clearance_microsome`, `hlm_fang`, `solubility_fang`). Removing whole scaffold
   families leaves a mutually dissimilar test set; a UMAP split holds out whole neighbourhoods and
   leaves an internally clumped one. This is why ΣG is reported rather than folded into ΣG−ΣF′.
2. **ΣF′ duplicates the axis the repo already had**: Spearman(ΣF′, mean top-5) = +0.972 over the
   135 folds, against −0.246 for ΣG. ΣF′ is carried as the published, comparable quantity, not as
   new information — and it is the column dropped from `tab:si:splits` for width.
3. **The three-way ordering is not universal.** random > scaffold > umap on mean top-5 holds on all
   9 endpoint means but fails on 2 of 45 cells: `mdr1_er_fang` s4, `solubility_fang` s3. What does
   hold on 45/45 is that UMAP is both the least similar and the most shifted.
   `tests/test_split_stats.py` pins the exception set itself rather than a count, so a *different*
   fold violating it fails the test.
4. **No fold is time-split-like by SIMPD's joint criterion.** ΣG−ΣF′ lands in SIMPD's [10, 30]
   window on 16/135 folds (all UMAP), ΣG clears its ≥70 floor on 1/135,
   and 0/135 meet both. Our test folds are far more internally diverse than the
   lead-optimisation series those targets were fitted to, so the criterion does not transfer.

**And one that constrains the prose:** the UMAP split is much weaker on the four Biogen endpoints
(ΣG−ΣF′ +7.0, +5.5, +9.3, +7.0) than on the five TDC ones (+26.0, +43.5, +44.1, +20.9, +34.5),
because all four share one 3,521-compound set. Calling UMAP uniformly "strong OOD" is not
supportable; it is strongly OOD on TDC and mildly so on Biogen.

## 5. How each claim above is checked

| claim | check |
|---|---|
| raw files are the ones measured | `auxalign fetch-data` (SHA-256 per file) |
| the 135 folds are the ones the paper measured on | `src/auxalign/data/paper_folds.json` pins size and a SHA-256 of the sorted SMILES of every train/val/test fold. It was written from the deposit built 2026-10-05, not from a fresh load. `tests/test_paper_folds.py -m slow` reloads all 135 and compares (3.5 min; 135/135 on 2026-10-15). |
| no structure in two folds, no duplicates in a fold | same test, all 135 folds. The older `test_curation.py` check covered one split at one seed. |
| a result row was scored on a pinned fold | every row written since 2026-10-15 carries `test_fold_sha`, `n_test_fold` and `n_eval`, and `scripts/paper_full_checks.py` matches them to the pin |
| UMAP labels were not silently recomputed | the cache now stores the toolchain (umap-learn, pynndescent, numba, scikit-learn, numpy) and a hash of the embedded matrix, and refuses a mismatch instead of recomputing (`splits._load_umap_labels`) |
| the deposit matches | `scripts/prepare_deposit.py --folds` checks every exported fold against its pin and errors on any mismatch. It used to skip existing files unread. |
| the deposited datasets are the ones measured | `prepare_deposit.py --datasets` writes `raw/` (each file sha-checked against the manifest first) and `datasets/<endpoint>.csv` (SMILES, label in its own units, Murcko scaffold, 15 fold columns), all from the same pin-checked loads; it errors if the curated set or labels differ across the 15 loads. The reader-facing data card is `DATASETS.md`. |

**Reproducibility boundary, stated plainly.** Random and scaffold folds are exact functions of the
raw files and the seed. UMAP folds depend on the embedding library's numerics, so readers get the
deposited assignments rather than a recipe. The trained models are bitwise reproducible on one
host but **not across GPU models**. An RTX 4090 re-training a recorded cell stopped at epoch 17
against the recorded 24 (test MAE 0.358 vs 0.362). The paper should say that its numbers
reproduce statistically on other hardware and bitwise only on the reference host.

## 6. Evaluation is on the whole test fold

Every result from these runs used to be scored on at most 256 test molecules, a fixed subsample
(`rng(12345)`) of any larger fold. That covered 45 of 75 `paper_main` folds (every aqsoldb,
lipophilicity and ld50 fold) and 40 of 60 ADME folds. The paper reports the whole fold instead;
`docs/13` §9 and `docs/14` §11 amend the protocols, and the capped runs stay as an SI agreement
check.

## 7. Open

- **Curation sensitivity (raw vs v1).** Deferred by decision (2026-10-15). Only a 4-row smoke file
  exists (`results/curation_sensitivity_smoke.jsonl`). If a reviewer asks, the cheapest answer is
  the frozen point on the five main endpoints at both curation levels.
- ~~**TDC licences.**~~ Confirmed 2026-10-20 (§1). The deposit carries the raw files.
- **DOI.** `deposit/zenodo.json` still has `[AUTHOR PENDING]`. Minting is yours, not a script's.
