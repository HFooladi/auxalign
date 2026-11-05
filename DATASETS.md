# Datasets: data card

This card describes the nine regression endpoints behind every number in the paper. It is shipped
in the repository and in the data deposit. The internal record it condenses is
`docs/16_paper_data.md`.

## Endpoints

| endpoint | property (assay) | label, units | source | raw → curated |
|---|---|---|---|---|
| `aqsoldb` | aqueous solubility | log S, log10(mol/L) | TDC `Solubility_AqSolDB` (Sorkun et al. 2019) | 9,982 → 8,808 |
| `lipophilicity` | octanol/water distribution | log D at pH 7.4 | TDC `Lipophilicity_AstraZeneca` (AstraZeneca ChEMBL deposition) | 4,200 → 4,100 |
| `caco2_wang` | Caco-2 permeability | log10 Papp (cm/s) | TDC `Caco2_Wang` (Wang et al. 2016) | 910 → 820 |
| `ld50_zhu` | rat acute oral toxicity | −log10 LD50 (mol/kg)† | TDC `LD50_Zhu` (Zhu et al. 2009) | 7,385 → 7,338 |
| `clearance_microsome` | human liver microsomal CLint | log10(µL/min/mg)\* | TDC `Clearance_Microsome_AZ` (AstraZeneca ChEMBL deposition) | 1,102 → 1,088 |
| `hlm_fang` | human liver microsomal CLint | log10(mL/min/kg) | Biogen ADME (Fang et al. 2023) | 3,087 → 3,087 |
| `rlm_fang` | rat liver microsomal CLint | log10(mL/min/kg) | Biogen ADME (Fang et al. 2023) | 3,054 → 3,054 |
| `solubility_fang` | kinetic solubility, pH 6.8 | log10(µg/mL) | Biogen ADME (Fang et al. 2023) | 2,173 → 2,173 |
| `mdr1_er_fang` | MDR1-MDCK efflux ratio | log10(B→A / A→B) | Biogen ADME (Fang et al. 2023) | 2,642 → 2,642 |

\* The only endpoint we transform. TDC distributes it as a raw rate in µL/min/mg (range 3.0–150.0,
SD 44.8, skew +1.61). Every other label here is already a log quantity, so the loader applies log10
to make the nine commensurate; the curated labels are 1.16 ± 0.58 in log10 units. Untransformed,
this endpoint fails the ceiling control this project reads every result against, so the raw scale
was not a usable option (`docs/16_paper_data.md`). Every other label is used exactly as distributed.

Two details about this endpoint that no transform changes. The raw labels are **censored at the
assay bounds**: 287 of the 1,102 values are exactly 3.0 and 84 are exactly 150.0. And the loader
clips at 10⁻³ before taking the log, but that guard never binds — the smallest distributed value is
3.0 — so it changes no molecule.

† A pLD50: the label is the negative log of the lethal dose, so a **higher** value means a
**more** toxic compound. Equivalently log10(1/(mol/kg)), which is how TDC states the unit. The sign
convention was checked against published oral-rat LD50 values for compounds in the file — ethanol
0.815 (lit. 0.81), glucose 0.844 (0.84), acetone 1.001 (1.00), urea 0.851 (0.85), caffeine 3.005
(3.00), nicotine 3.511 (3.51) — which agree with −log10(mol/kg) and have the opposite sign from
log10(mol/kg). The label is used exactly as distributed.

For the Biogen endpoints, "raw" counts the compounds with a measurement for that assay, out of
3,521 in the file.

**Excluded, and why.** These decisions were made before any run that could have shown their
results.
- ESOL: 96.6% of its molecules are also in AqSolDB.
- Biogen plasma protein binding, human and rat: 194 and 168 compounds give a test fold of about 17
  molecules.

## Files

- `data/raw/` holds the raw inputs, byte-for-byte as obtained. Each file's SHA-256 is pinned in
  `src/auxalign/data/manifest.py`, and `auxalign fetch-data` verifies them. Sources and licences
  are in `data/raw/README.md`. The deposit carries the same files under `raw/`.
- `datasets/<endpoint>.csv` (deposit only) is the curated table. It has one row per molecule:
  - `smiles`: curated, canonical, stereo stripped.
  - `y`: the label in the units above, after curation and before any standardization.
  - `murcko_scaffold`.
  - 15 fold columns, `random_s0` … `umap_s4`, each holding `train`, `val` or `test`.
- `folds/<endpoint>_<split>_seed<k>.json` (deposit only) holds the same assignments as SMILES
  lists. It also carries the training-fold target mean and SD used for standardization, and the
  SHA-256 of each fold's sorted SMILES. The SHA-256 is the `test_fold_sha` every result record
  carries.

## Processing

All nine endpoints go through one function, `endpoint_from_arrays` in `src/auxalign/data/loaders.py`.

1. **Curation** (`src/auxalign/data/curate.py`; the code selects it with `curation="v1"`, which is
   the only setting used anywhere in the paper):
   - Parse each SMILES and drop non-finite labels.
   - Require an organic parent fragment. Every discarded fragment must be an acceptable counterion
     (Li, Na, K, Mg, Ca).
   - RDKit `ChargeParent`, then strip stereochemistry, then require at least 2 heavy atoms.
   - Group by canonical SMILES. A group whose labels span at most 1 log unit is replaced by its
     mean; a group spanning more is dropped.
   - The fragment audit runs **before** the standardizer, because `ChargeParent` silently maps
     metal salts to unrelated molecules.
2. **Splits, 80/10/10, at seeds 0–4:**
   - `random`: a seeded permutation.
   - `scaffold`: Bemis–Murcko groups, largest first, each assigned to the fold furthest below its
     quota. Fold sizes are identical across seeds.
   - `umap`: a 2-D UMAP of 2048-bit radius-2 Morgan fingerprints (Jaccard, 100 neighbours,
     min_dist 0.1), then Ward clustering into 10 clusters. Clusters are held out whole, so fold
     sizes vary by seed.
3. **Scaling:** the target is z-scored on the training fold only.

## Reproducibility boundary

- Curation and the random and scaffold folds are exact functions of the checksummed raw files and
  the seed.
- UMAP folds depend on the numerics of the embedding library, so we deposit the realised
  assignments rather than ask readers to recompute them.
- All 135 folds (9 endpoints × 3 splits × 5 seeds) are pinned by size and content hash in
  `src/auxalign/data/paper_folds.json`. They are checked by `pytest tests/test_paper_folds.py -m slow`.

## Licences and citation

- AqSolDB, Caco2_Wang, LD50_Zhu and the Biogen set are CC BY 4.0. TDC records no original licence
  for the last three TDC sets and distributes them under CC BY 4.0.
- The two AstraZeneca sets originate in ChEMBL (CC BY-SA 3.0), so files derived from them are
  shared alike. This is why the deposit is CC BY-SA 4.0.
- If you use these data, cite TDC (Huang et al. 2021) and each original source:
  - Sorkun, Khetan & Er, *Sci. Data* 6, 143 (2019).
  - AstraZeneca, ChEMBL deposition, doi:10.6019/CHEMBL3301361 (2016).
  - Wang et al., *J. Chem. Inf. Model.* 56, 763 (2016).
  - Zhu et al., *Chem. Res. Toxicol.* 22, 1913 (2009).
  - Fang et al., *J. Chem. Inf. Model.* 63, 3263 (2023).
