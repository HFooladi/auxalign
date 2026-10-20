# Raw datasets (vendored, checksummed)

These are the exact bytes every auxalign result was measured on. They are tracked in git so a clone
is self-contained. Each file's SHA-256 is pinned in `src/auxalign/data/manifest.py` and checked by
`auxalign fetch-data`. **Never edit these files.** Curation, transforms and splits happen in code
(`src/auxalign/data/`), so they can be audited.

Until 2026-10-20 the loaders read these files from the sibling repos `../focalign/data` (TDC) and
`../bitdrift/data` (Biogen, ESOL). They were copied here byte-for-byte, and every hash is the one
recorded on 2026-10-05.

| file | used by | source | original reference | licence | sha256 |
|---|---|---|---|---|---|
| `solubility_aqsoldb.tab` | `aqsoldb` | TDC ADME `Solubility_AqSolDB` | Sorkun, Khetan & Er, *Sci. Data* 6, 143 (2019) | CC BY 4.0 | `0b593f7b…41c9a4` |
| `lipophilicity_astrazeneca.tab` | `lipophilicity` | TDC ADME `Lipophilicity_AstraZeneca` | AstraZeneca ChEMBL deposition, doi:10.6019/CHEMBL3301361 (2016) | CC BY 4.0 (TDC); ChEMBL CC BY-SA 3.0 | `14add1ed…f1d4c` |
| `caco2_wang.tab` | `caco2_wang` | TDC ADME `Caco2_Wang` | Wang et al., *J. Chem. Inf. Model.* 56, 763 (2016) | CC BY 4.0 (TDC; original unspecified) | `447d9f1a…5d6ab` |
| `clearance_microsome_az.tab` | `clearance_microsome` | TDC ADME `Clearance_Microsome_AZ` | AstraZeneca ChEMBL deposition, doi:10.6019/CHEMBL3301361; Di et al., *Eur. J. Med. Chem.* 57, 441 (2012) | CC BY 4.0 (TDC); ChEMBL CC BY-SA 3.0 | `4c9047dc…db9d` |
| `ld50_zhu.tab` | `ld50_zhu` | TDC Tox `LD50_Zhu` | Zhu et al., *Chem. Res. Toxicol.* 22, 1913 (2009) | CC BY 4.0 (TDC; original unspecified) | `fdae7cfe…5ff16` |
| `ADME_public_set_3521.csv` | `hlm_fang`, `rlm_fang`, `solubility_fang`, `mdr1_er_fang` | [Computational-ADME](https://github.com/molecularinformatics/Computational-ADME), retrieved 2026-09-23; Polaris `biogen/adme-fang-v1` | Fang et al., *J. Chem. Inf. Model.* 63, 3263 (2023) | CC BY 4.0 | `2cfabc26…6c95a3b` |
| `delaney-processed.csv` | `esol_*` (Phase-0 rig control, not a paper endpoint) | MoleculeNet via DeepChem | Delaney, *J. Chem. Inf. Comput. Sci.* 44, 1000 (2004) | as MoleculeNet | `8c06a76f…f189` |

The full hashes are in `manifest.py`.

**Licence wording.** The TDC files were exported with PyTDC 1.1.15. TDC's dataset pages
(<https://tdcommons.ai/single_pred_tasks/adme>, `/tox`, checked 2026-10-20) give "CC BY 4.0" for
AqSolDB. For Caco2_Wang, Lipophilicity_AstraZeneca, Clearance_Microsome_AZ and LD50_Zhu they give
"Not Specified. CC BY 4.0", meaning the original source states no licence and TDC distributes the
data under CC BY 4.0. The two AstraZeneca sets originate in ChEMBL, which is CC BY-SA 3.0. Files
derived from them (the curated `lipophilicity` and `clearance_microsome` tables in the deposit) are
therefore shared alike.

**Citing.** If you use any of these, cite TDC (Huang et al., NeurIPS Datasets & Benchmarks 2021)
and the original reference above.
