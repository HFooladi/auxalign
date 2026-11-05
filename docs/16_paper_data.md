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
`results/split_stats.jsonl`, each carrying the fold shas it was measured on, so a row that
describes a fold the splitter no longer produces is refused rather than reused. The reported
quantity is the mean Tanimoto to the five nearest training molecules on the **model's own input
fingerprints** (Morgan r=2, 2048 bits) — `mean_topk_tanimoto`, the same function behind every
result row's `test_mean_sim`. Mean ± SD over the 5 seeds. This is `tab:si:splits`.

| endpoint | split | test top-5 | val top-5 | frac NN ≥ 0.4 | drop vs random |
|---|---|---|---|---|---|
| `aqsoldb` | random | 0.511 ± 0.002 | 0.513 | 0.89 ± 0.00 | — |
| `aqsoldb` | scaffold | 0.384 ± 0.002 | 0.391 | 0.59 ± 0.01 | +0.128 |
| `aqsoldb` | umap | 0.311 ± 0.022 | 0.327 | 0.28 ± 0.10 | +0.201 |
| `lipophilicity` | random | 0.523 ± 0.011 | 0.527 | 0.81 ± 0.02 | — |
| `lipophilicity` | scaffold | 0.448 ± 0.004 | 0.448 | 0.65 ± 0.01 | +0.075 |
| `lipophilicity` | umap | 0.270 ± 0.005 | 0.282 | 0.08 ± 0.02 | +0.253 |
| `caco2_wang` | random | 0.467 ± 0.014 | 0.456 | 0.76 ± 0.03 | — |
| `caco2_wang` | scaffold | 0.349 ± 0.011 | 0.340 | 0.48 ± 0.03 | +0.118 |
| `caco2_wang` | umap | 0.209 ± 0.007 | 0.221 | 0.02 ± 0.01 | +0.258 |
| `ld50_zhu` | random | 0.476 ± 0.005 | 0.480 | 0.85 ± 0.01 | — |
| `ld50_zhu` | scaffold | 0.360 ± 0.002 | 0.354 | 0.52 ± 0.01 | +0.116 |
| `ld50_zhu` | umap | 0.302 ± 0.043 | 0.315 | 0.31 ± 0.15 | +0.174 |
| `clearance_microsome` | random | 0.478 ± 0.026 | 0.467 | 0.68 ± 0.05 | — |
| `clearance_microsome` | scaffold | 0.379 ± 0.015 | 0.369 | 0.49 ± 0.04 | +0.099 |
| `clearance_microsome` | umap | 0.248 ± 0.026 | 0.244 | 0.08 ± 0.08 | +0.231 |
| `hlm_fang` | random | 0.356 ± 0.004 | 0.354 | 0.58 ± 0.02 | — |
| `hlm_fang` | scaffold | 0.346 ± 0.003 | 0.346 | 0.52 ± 0.03 | +0.010 |
| `hlm_fang` | umap | 0.292 ± 0.009 | 0.311 | 0.19 ± 0.04 | +0.064 |
| `rlm_fang` | random | 0.352 ± 0.003 | 0.354 | 0.55 ± 0.01 | — |
| `rlm_fang` | scaffold | 0.345 ± 0.003 | 0.346 | 0.52 ± 0.01 | +0.007 |
| `rlm_fang` | umap | 0.307 ± 0.011 | 0.303 | 0.26 ± 0.04 | +0.045 |
| `solubility_fang` | random | 0.347 ± 0.008 | 0.349 | 0.51 ± 0.05 | — |
| `solubility_fang` | scaffold | 0.339 ± 0.005 | 0.334 | 0.49 ± 0.03 | +0.008 |
| `solubility_fang` | umap | 0.298 ± 0.018 | 0.293 | 0.22 ± 0.09 | +0.048 |
| `mdr1_er_fang` | random | 0.344 ± 0.004 | 0.343 | 0.52 ± 0.03 | — |
| `mdr1_er_fang` | scaffold | 0.338 ± 0.002 | 0.334 | 0.49 ± 0.01 | +0.005 |
| `mdr1_er_fang` | umap | 0.307 ± 0.002 | 0.294 | 0.24 ± 0.01 | +0.037 |

**Three findings, each counted rather than asserted.**

1. **UMAP is the least similar split on 45/45 endpoint-seed cells.** The full three-way ordering
   random > scaffold > umap holds on all 9 endpoint means but on only 43 of 45 folds;
   the exceptions are `mdr1_er_fang` s4, `solubility_fang` s3.
   `tests/test_split_stats.py` pins that exception set itself rather than a count, so a
   *different* fold starting to violate it fails the test.
2. **The UMAP split is 4-5x weaker on the Biogen endpoints.** The drop it buys over the random
   control is +0.174 to +0.258 on the five TDC endpoints against
   +0.037 to +0.064 on the four Biogen ones. The *absolute* level
   overlaps (umap 0.21-0.31 vs 0.29-0.31), so the difference only shows against the control:
   the Biogen vendor library is already sparse under a random split (top-5 0.344-0.356, against
   0.467-0.523 for TDC), leaving UMAP little room to make it sparser. **Do not describe UMAP as
   uniformly "strong OOD" in the paper.**
3. **Validation is not an easier distribution than test.** The two folds' mean top-5 agree to
   within 0.019 on every endpoint and split (worst case the UMAP split), so
   selecting on validation does not select on an easier regime than the one reported.

#### Measured, and deliberately not in the paper: the SIMPD spatial statistics

`split_stats` also records ΣF′, ΣG and ΣS′ — Rohrer & Baumann (JCIM 2008) as adapted by Landrum
et al. (SIMPD, *J. Cheminform.* 2023, 15, 119) — at Morgan r=3 on a 101-point distance grid, with
no bootstrap (the calibration is in `data/spatial.py`). They were built, tested and then kept out
of the manuscript on purpose. The reasons, in order:

- **ΣF′ is the same measurement as the column above**: Spearman +0.972 over the 135 folds.
- **ΣG is independent (−0.246) but cannot affect any result we report.** It measures how clumped
  the test fold is *internally*, and the headline arm is per-molecule instance TTT that resets
  parameters between molecules, so the composition of the test set is causally irrelevant to it.
  It would matter to the batch-TTT arm, which is an appendix.
- **ΣG is also not monotone in split severity**, which makes it a third thing to explain rather
  than a summary: a scaffold split *lowers* ΣG below the random split's on 24 of 45 cells and 5
  of 9 endpoints (`lipophilicity`, `caco2_wang`, `clearance_microsome`, `hlm_fang`,
  `solubility_fang`), because removing whole scaffold families leaves a mutually dissimilar test
  set while UMAP holds out whole neighbourhoods and leaves a clumped one.
- **SIMPD's time-split criterion does not transfer to these data and reporting it invites the
  wrong inference.** Its targets ask for ΣG−ΣF′ in [10, 30] *and* ΣG ≥ 70, fitted to >130
  lead-optimisation bioactivity projects. Of our 135 folds, 16 fall in the window
  (all UMAP), 1 clears the ΣG floor and 0 meet both. Quoting that in the
  paper hands a reviewer "your splits are not realistic" while the honest answer is simply that
  no source here carries dates (checked: the TDC exports are `ID/X/Y` only, and the Biogen file's
  `CollectionName` is the vendor catalogue — emolecules for 3,452 of 3,521 — not a project).

The numbers stay available (`auxalign split-stats` records them; the fields are on every row), so
if a reviewer asks how our splits compare to a simulated time split the answer is one query away.
Adding a SIMPD *split* was considered and rejected: its first objective needs binary actives,
its ΣG ≥ 70 target is unreachable here (1/135 folds, max 70.4), and a fourth split would mean
re-running every headline number for realism we cannot claim on a vendor library.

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
