# Experiment configurations

An experiment is a YAML file. Each one is run by an `auxalign` subcommand and appends one JSON line
per measured cell to `results/<name>.jsonl`; an interrupted run resumes, and a completed one re-runs
in zero work. The header comment of every file states the question it asks and what its answer was
allowed to change.

## Configurations the paper is built from

All use `auxalign sun`. The launchers in `scripts/` shard a config across GPUs in a detached tmux
session and merge the shards; [`REPRODUCING.md`](../../REPRODUCING.md) gives the order, the
post-processing step after each, and which figure or table reads the result.

| config | launcher | what it measures |
|---|---|---|
| [`paper_main_full`](paper_main_full.yaml) | `run_paper_full.sh paper_main_full` | headline run, five TDC endpoints, whole test fold |
| [`paper_adme_full`](paper_adme_full.yaml) | `run_paper_full.sh paper_adme_full` | headline run, four Biogen endpoints, whole test fold |
| [`paper_clogp_rawbits_full`](paper_clogp_rawbits_full.yaml) | `run_paper_full.sh paper_clogp_rawbits_full` | baseline: cLogP as an input feature, nine endpoints |
| [`paper_descriptors`](paper_descriptors.yaml) | `run_paper_descriptors.sh` | nine endpoints x eight auxiliary descriptors at the selected recipe |
| [`paper_steps`](paper_steps.yaml) | `run_paper_steps.sh` | gain against the number of adaptation steps, nine endpoints |
| [`sun_aqsoldb_recipe_full`](sun_aqsoldb_recipe_full.yaml) | `run_recipe_full.sh` | recipe sensitivity on AqSolDB, whole test fold |
| [`sun_aqsoldb_freshseeds_full`](sun_aqsoldb_freshseeds_full.yaml) | `run_freshseeds_full.sh` | selected recipe at held-out seeds 5-9 |
| [`sun_aqsoldb_val_grid`](sun_aqsoldb_val_grid.yaml) | `run_val_selection.sh` | AqSolDB grid with adaptation scored on the validation fold |
| [`sun_aqsoldb_val_recipe`](sun_aqsoldb_val_recipe.yaml) | `run_val_selection.sh` | AqSolDB recipe axes scored on the validation fold |
| [`sun_aqsoldb_max`](sun_aqsoldb_max.yaml) | `run_sun_aqsoldb_max.sh` | recipe screen (capped test fold); the selection record of `docs/12`, read by no paper artifact |

`sun_smoke.yaml` is the offline end-to-end check on synthetic data:
`uv run auxalign sun experiments/configs/sun_smoke.yaml` (seconds, CPU).

## Deposited with the paper, read by no figure or table

These produced files that are in the data deposit as the record of how the recipe was chosen and
as agreement checks. They scored a capped test fold or refit the main head after training, so
`make artifacts` refuses to build from them (`stats/record_gates.py`).

| config | launcher | what it measures |
|---|---|---|
| [`sun_aqsoldb_confirm`](sun_aqsoldb_confirm.yaml) | `run_sun_aqsoldb_confirm.sh` | confirmation of the screen at fresh seeds (capped) |
| [`sun_split_mlp`](sun_split_mlp.yaml) | `auxalign sun` | split-point study across five endpoints (capped) |
| [`paper_main`](paper_main.yaml) | `run_paper_main.sh` | the headline run scored on at most 256 test molecules per fold |
| [`paper_adme`](paper_adme.yaml) | `run_paper_adme.sh` | the Biogen run scored on at most 256 test molecules per fold |
| [`paper_clogp_feature_full`](paper_clogp_feature_full.yaml) | `run_paper_full.sh paper_clogp_feature_full` | feature baseline with the fingerprint bits z-scored, five endpoints |
| [`paper_clogp_feature_adme_full`](paper_clogp_feature_adme_full.yaml) | `run_paper_full.sh paper_clogp_feature_adme_full` | the same, four Biogen endpoints |

## Exploratory configurations

Everything under `exploratory/` is the research that led to the paper's design: the alignment
measurements of phases 1 and 2, the first test-time-training sweeps, the multi-task control, the
graph encoders and the meta-learning arm. None of it feeds a number in the paper. The results
are written up in [`docs/`](../../docs/README.md), which says for each study what was found.

### Phase 1: alignment ladder

Run with `auxalign run`.

| config | question |
|---|---|
| [`curation_sensitivity`](exploratory/phase1/curation_sensitivity.yaml) | Curation sensitivity — are the ladder's conclusions invariant to structure curation? |
| [`phase1_aqsoldb_ladder`](exploratory/phase1/phase1_aqsoldb_ladder.yaml) | Phase 1 — the ladder screen |

### Phase 2: what makes an auxiliary task align

Run with `auxalign phase2`.

| config | question |
|---|---|
| [`phase2_caco2_ladder`](exploratory/phase2/phase2_caco2_ladder.yaml) | Phase 2d — out-of-sample validation on Caco-2 permeability |
| [`phase2_clearance_ladder`](exploratory/phase2/phase2_clearance_ladder.yaml) | Phase 2d — out-of-sample validation on microsomal clearance |
| [`phase2_design_law`](exploratory/phase2/phase2_design_law.yaml) | Phase 2 — the design law. Can an aux task be ranked BEFORE it is run? |
| [`phase2_ld50_ladder`](exploratory/phase2/phase2_ld50_ladder.yaml) | Phase 2 — the design law. Can an aux task be ranked BEFORE it is run? |
| [`phase2_lipo_ladder`](exploratory/phase2/phase2_lipo_ladder.yaml) | Phase 2c — out-of-sample validation on a second endpoint |
| [`phase2_v2_caco2_ladder`](exploratory/phase2/phase2_v2_caco2_ladder.yaml) | Phase 2 re-run at the corrected trunk (see CLAUDE.md, "A model's trunk must not depend on which |
| [`phase2_v2_clearance_ladder`](exploratory/phase2/phase2_v2_clearance_ladder.yaml) | Phase 2 re-run at the corrected trunk (see CLAUDE.md, "A model's trunk must not depend on which |
| [`phase2_v2_design_law`](exploratory/phase2/phase2_v2_design_law.yaml) | Phase 2 re-run at the corrected trunk (see CLAUDE.md, "A model's trunk must not depend on which |
| [`phase2_v2_ld50_ladder`](exploratory/phase2/phase2_v2_ld50_ladder.yaml) | Phase 2 re-run at the corrected trunk (see CLAUDE.md, "A model's trunk must not depend on which |
| [`phase2_v2_lipo_ladder`](exploratory/phase2/phase2_v2_lipo_ladder.yaml) | Phase 2 re-run at the corrected trunk (see CLAUDE.md, "A model's trunk must not depend on which |
| [`phase2_v2_val_arm`](exploratory/phase2/phase2_v2_val_arm.yaml) | Phase 2 re-run at the corrected trunk (see CLAUDE.md, "A model's trunk must not depend on which |
| [`phase2_val_arm`](exploratory/phase2/phase2_val_arm.yaml) | The validation-fold alignment arm — the blind half of the aux-task selection |

### Phase 3: first realized test-time training

Run with `auxalign phase3`.

| config | question |
|---|---|
| [`phase3_aqsoldb_ttt`](exploratory/phase3/phase3_aqsoldb_ttt.yaml) | Phase 3 — realized ΔMAE. The measurement Phases 0-1 were a proxy for |
| [`phase3_dist_aqsoldb`](exploratory/phase3/phase3_dist_aqsoldb.yaml) | Phase 3 --- the HEADLINE cell only, re-run to record per-molecule outcome against per-molecule |
| [`phase3_dist_caco2`](exploratory/phase3/phase3_dist_caco2.yaml) | Phase 3 --- the HEADLINE cell only, re-run to record per-molecule outcome against per-molecule |
| [`phase3_dist_clearance`](exploratory/phase3/phase3_dist_clearance.yaml) | Phase 3 --- the HEADLINE cell only, re-run to record per-molecule outcome against per-molecule |
| [`phase3_dist_ld50`](exploratory/phase3/phase3_dist_ld50.yaml) | Phase 3 --- the HEADLINE cell only, re-run to record per-molecule outcome against per-molecule |
| [`phase3_dist_lipo`](exploratory/phase3/phase3_dist_lipo.yaml) | Phase 3 --- the HEADLINE cell only, re-run to record per-molecule outcome against per-molecule |
| [`phase3_inner_attrib`](exploratory/phase3/phase3_inner_attrib.yaml) | Attribution for the inner-product result: WHICH discarded factor carries the advantage? |
| [`phase3_inner_product`](exploratory/phase3/phase3_inner_product.yaml) | Gradient INNER PRODUCT vs cosine as the TTT proxy |
| [`phase3_ld50_ttt`](exploratory/phase3/phase3_ld50_ttt.yaml) | Tier 3, item 7 — realized ΔMAE on a third endpoint where cLogP is NOT dominant |
| [`phase3_lrk_all`](exploratory/phase3/phase3_lrk_all.yaml) | Paper stage 4 — the lr/K grid on every endpoint |
| [`phase3_lrk_sweep`](exploratory/phase3/phase3_lrk_sweep.yaml) | Tier 3, item 6 — is the null robust to step size? |
| [`phase3_online_compare`](exploratory/phase3/phase3_online_compare.yaml) | Does letting instance-TTT carry its adaptation across the test stream, instead of resetting after |
| [`phase3_oracle_label`](exploratory/phase3/phase3_oracle_label.yaml) | Is `oracle_residual` actually the ceiling? — the arm that tests it |
| [`phase3_seeds5`](exploratory/phase3/phase3_seeds5.yaml) | Paper stage 3 — 5 seeds on the headline configuration |
| [`phase3_stage1_endpoints`](exploratory/phase3/phase3_stage1_endpoints.yaml) | Paper stage 1 — extend the cLogP-dominance axis from three points to five |
| [`phase3_tail_aqsoldb`](exploratory/phase3/phase3_tail_aqsoldb.yaml) | Phase 3 — the SELECTION CONTROL for aqsoldb: validation ranks 4-8 |
| [`phase3_tail_caco2`](exploratory/phase3/phase3_tail_caco2.yaml) | Phase 3 — the SELECTION CONTROL for caco2_wang: validation ranks 4-8 |
| [`phase3_tail_clearance`](exploratory/phase3/phase3_tail_clearance.yaml) | Phase 3 — the SELECTION CONTROL for clearance_microsome: validation ranks 4-8 |
| [`phase3_tail_ld50`](exploratory/phase3/phase3_tail_ld50.yaml) | Phase 3 — the SELECTION CONTROL for ld50_zhu: validation ranks 4-8 |
| [`phase3_tail_lipo`](exploratory/phase3/phase3_tail_lipo.yaml) | Phase 3 — the SELECTION CONTROL for lipophilicity: validation ranks 4-8 |
| [`phase3_tier2_ttt`](exploratory/phase3/phase3_tier2_ttt.yaml) | Phase 3, Tier 2 — realized ΔMAE on a second endpoint, and on the direction-matched split |
| [`phase3_v1_aqsoldb`](exploratory/phase3/phase3_v1_aqsoldb.yaml) | Phase 3 — realized TTT on aqsoldb, aux tasks selected on the VALIDATION fold |
| [`phase3_v1_caco2`](exploratory/phase3/phase3_v1_caco2.yaml) | Phase 3 — realized TTT on caco2_wang, aux tasks selected on the VALIDATION fold |
| [`phase3_v1_clearance`](exploratory/phase3/phase3_v1_clearance.yaml) | Phase 3 — realized TTT on clearance_microsome, aux tasks selected on the VALIDATION fold |
| [`phase3_v1_ld50`](exploratory/phase3/phase3_v1_ld50.yaml) | Phase 3 — realized TTT on ld50_zhu, aux tasks selected on the VALIDATION fold |
| [`phase3_v1_lipo`](exploratory/phase3/phase3_v1_lipo.yaml) | Phase 3 — realized TTT on lipophilicity, aux tasks selected on the VALIDATION fold |
| [`phase3_v2_aqsoldb`](exploratory/phase3/phase3_v2_aqsoldb.yaml) | Phase 3 at the corrected trunk — realized TTT on aqsoldb |
| [`phase3_v2_caco2`](exploratory/phase3/phase3_v2_caco2.yaml) | Phase 3 at the corrected trunk — realized TTT on caco2_wang |
| [`phase3_v2_clearance`](exploratory/phase3/phase3_v2_clearance.yaml) | Phase 3 at the corrected trunk — realized TTT on clearance_microsome |
| [`phase3_v2_ld50`](exploratory/phase3/phase3_v2_ld50.yaml) | Phase 3 at the corrected trunk — realized TTT on ld50_zhu |
| [`phase3_v2_lipo`](exploratory/phase3/phase3_v2_lipo.yaml) | Phase 3 at the corrected trunk — realized TTT on lipophilicity |

### Multi-task training control

Run with `auxalign joint`.

| config | question |
|---|---|
| [`joint_baseline`](exploratory/joint/joint_baseline.yaml) | The multi-task control — the objection every TTT result faces |
| [`joint_null_control`](exploratory/joint/joint_null_control.yaml) | The control the multi-task baseline was missing |
| [`joint_v2`](exploratory/joint/joint_v2.yaml) | The multi-task control at the corrected trunk |

### Joint-training setting, early stages

Run with `auxalign sun`.

| config | question |
|---|---|
| [`paper_clogp_feature`](exploratory/sun/paper_clogp_feature.yaml) | The baseline that answers "why not just give the model cLogP as an input?" |
| [`sun_aqsoldb_health`](exploratory/sun/sun_aqsoldb_health.yaml) | Stage A, pass 1 — the training-health gate, before any wide TTT search |
| [`sun_weights_aqsoldb_ld50`](exploratory/sun/sun_weights_aqsoldb_ld50.yaml) | Stage 1 — the aux weight, and whether joint training actually learns both tasks |
| [`sun_weights_full`](exploratory/sun/sun_weights_full.yaml) | Stage 1b — the same grid with early stopping DISABLED (patience == epochs) |

### Graph encoder (D-MPNN)

Run with `auxalign sun`.

| config | question |
|---|---|
| [`dmpnn_aqsoldb_recipe`](exploratory/dmpnn/dmpnn_aqsoldb_recipe.yaml) | D-MPNN's OWN recipe: which split point and which aux weight, selected on the development endpoint |
| [`dmpnn_arch_select`](exploratory/dmpnn/dmpnn_arch_select.yaml) | Select the D-MPNN's split point by the PAPER's hyperparameter-selection protocol |
| [`dmpnn_dose_response`](exploratory/dmpnn/dmpnn_dose_response.yaml) | Complete the nine-endpoint dose-response axis for the graph encoder, at the frozen recipe |
| [`dmpnn_norm_nine`](exploratory/dmpnn/dmpnn_norm_nine.yaml) | The nine endpoints at the re-selected readout: pool = norm |
| [`dmpnn_norm_probe`](exploratory/dmpnn/dmpnn_norm_probe.yaml) | The probe arm at norm: the production baseline the paper's G_prod is measured against |
| [`dmpnn_pool_norm`](exploratory/dmpnn/dmpnn_pool_norm.yaml) | Size-respecting graph readout on AqSolDB: pool = norm, against the mean-pooled baseline |
| [`dmpnn_pool_sum`](exploratory/dmpnn/dmpnn_pool_sum.yaml) | Size-respecting graph readout on AqSolDB: pool = sum, against the mean-pooled baseline |
| [`dmpnn_pool_val_norm`](exploratory/dmpnn/dmpnn_pool_val_norm.yaml) | Readout selection by the PAPER's protocol: AqSolDB validation folds, seeds 0-2, pool = norm |
| [`dmpnn_pool_val_sum`](exploratory/dmpnn/dmpnn_pool_val_sum.yaml) | Readout selection by the PAPER's protocol: AqSolDB validation folds, seeds 0-2, pool = sum |
| [`dmpnn_transport`](exploratory/dmpnn/dmpnn_transport.yaml) | Transport D-MPNN's own recipe to endpoints the selection stage never saw |
| [`dmpnn_transport_arch`](exploratory/dmpnn/dmpnn_transport_arch.yaml) | Transport the D-MPNN's re-selected split point (docs/19 section 4) to endpoints the selection |
| [`dmpnn_transport_arch_confirm`](exploratory/dmpnn/dmpnn_transport_arch_confirm.yaml) | Re-measure the frozen D-MPNN recipe at FRESH SEEDS -- the docs/12 screen-then-confirm pattern |
| [`dmpnn_transport_full`](exploratory/dmpnn/dmpnn_transport_full.yaml) | SUPERSEDED BEFORE IT EVER RAN -- do not launch this. Kept only as the record of what docs/15's |

### Meta-learning regime

Run with `auxalign sun`.

| config | question |
|---|---|
| [`meta_endpoints`](exploratory/meta/meta_endpoints.yaml) | Three new endpoints: pricing a nine-endpoint transport run at 1/9 the cost |
| [`meta_endpoints_lam1`](exploratory/meta/meta_endpoints_lam1.yaml) | Nine endpoints at META'S OWN lambda -- the arm a manuscript sentence would quote |
| [`meta_fresh_seeds`](exploratory/meta/meta_fresh_seeds.yaml) | Does +1.767 replicate on seeds it was never measured on? |
| [`meta_k1_lam1`](exploratory/meta/meta_k1_lam1.yaml) | THE INNER-LOOP BUDGET AT THE HEADLINE WEIGHT: K = 1 at lambda = 1 |
| [`meta_k4_lam1`](exploratory/meta/meta_k4_lam1.yaml) | THE INNER-LOOP BUDGET AT THE HEADLINE WEIGHT: K = 4 at lambda = 1 |
| [`meta_lam_curve`](exploratory/meta/meta_lam_curve.yaml) | The lambda curve under `meta`, with its matched `joint` baseline at every point |
| [`meta_lam_curve_hlm`](exploratory/meta/meta_lam_curve_hlm.yaml) | DOES `meta` PEAK AT lambda = 1 ON A SECOND ENDPOINT? hlm_fang, lambda in {0.1, 0.3, 10} |
| [`meta_lam_edge`](exploratory/meta/meta_lam_edge.yaml) | WHERE DOES meta's lambda PLATEAU END? lambda in {0.01, 0.03} on AqSolDB |
| [`meta_select_base`](exploratory/meta/meta_select_base.yaml) | The reference arms for the meta-training selection stage (docs/21): `probe` and `joint` at the |
| [`meta_select_joint01`](exploratory/meta/meta_select_joint01.yaml) | THE MATCHED BASELINE the meta selection stage was missing: `joint` at lambda = 0.1 |
| [`meta_select_k1`](exploratory/meta/meta_select_k1.yaml) | Meta-training at inner-loop budget K=1, on AqSolDB's VALIDATION folds (docs/21) |
| [`meta_select_k10`](exploratory/meta/meta_select_k10.yaml) | Meta-training at inner-loop budget K=10, on AqSolDB's VALIDATION folds (docs/21) |
| [`meta_select_k10_lam1`](exploratory/meta/meta_select_k10_lam1.yaml) | THE FULLY MATCHED COMPARISON, at the paper's own auxiliary weight: `meta` at lambda = 1 |
| [`meta_select_k10_refit`](exploratory/meta/meta_select_k10_refit.yaml) | THE HEAD-DRIFT ABLATION `docs/21` §7 asks for, at the selected inner-loop budget K = 10 |
| [`meta_select_k10_warm`](exploratory/meta/meta_select_k10_warm.yaml) | THE TWO-STAGE WARM START -- the one recipe item the literature review (docs/22) found us missing |
| [`meta_select_k4`](exploratory/meta/meta_select_k4.yaml) | Meta-training at inner-loop budget K=4, on AqSolDB's VALIDATION folds (docs/21) |
| [`meta_transport`](exploratory/meta/meta_transport.yaml) | THE TRANSPORT RUN: `meta` at the paper's own protocol. The first quotable arm in the series |
