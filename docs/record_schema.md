# Record schema

Every sweep writes append-only JSONL: one line per measured cell. A run with `--out results/X.jsonl`
writes up to three files, each with its own shape.

| file | one line is | written by |
|---|---|---|
| `X.jsonl` | one test-time-training cell: a trained model, an auxiliary task, an adaptation setting | `auxalign sun` |
| `X_curves.jsonl` | one training epoch of one model | `auxalign sun` |
| `X_bins.jsonl` | one train-test distance bin of one cell | `auxalign sun` |

The authoritative definitions are `SUN_KEY_FIELDS`, `SUN_CURVE_KEY_FIELDS` and
`SUN_BIN_KEY_FIELDS` in `src/auxalign/sun.py`. This page describes what the fields mean.

## The cell key

A cell is identified by these fields. Two lines with the same key are the same measurement; a
resumed sweep skips a key it has already written.

| field | meaning |
|---|---|
| `endpoint` | dataset name, e.g. `aqsoldb` (`DATASETS.md`) |
| `curation` | structure-curation arm, `raw` or `v1` (`docs/08_curation.md`); the paper uses `v1` |
| `split` | `random`, `scaffold` or `umap` |
| `encoder` | `mlp` (Morgan fingerprint), `dmpnn` or `gine` |
| `hidden` | hidden width |
| `depth` | number of blocks shared by the main and auxiliary heads |
| `branch_depth` | number of blocks in each head's own branch; `0` means a linear head |
| `aux` | auxiliary task, e.g. `clogp`; `null_random` is the information-free control |
| `regime` | `probe`: the model is trained on the main task alone and the auxiliary head is fit afterwards. `joint`: trained on main loss + `aux_weight` × auxiliary loss |
| `aux_weight` | the auxiliary loss weight λ during training; `0.0` under `probe` |
| `seed` | split and initialization seed |
| `arm` | `instance` (adapt on each test molecule separately, reset between), `batch` or `online` |
| `steps`, `lr`, `optimizer` | the test-time inner loop: gradient steps on the auxiliary loss, step size, optimizer |
| `ttt_adapt` | what the inner loop updates: `trunk` or `trunk+aux_head`. The main head never moves |

## Provenance (recorded, guarded, not part of the key)

These change the numbers without changing the key, so `harness/provenance.py` refuses to resume a
file whose rows disagree on them, and `stats/record_gates.py` refuses to pool such files.

| field | meaning |
|---|---|
| `featurizer`, `epochs`, `patience` | input features and training budget |
| `instance_cap` | maximum test molecules scored per cell; `null` means the whole test fold. The paper reports `null` only |
| `main_head_fit` | `sgd` (head as trained) or `ridge` (output layer refit in closed form after training). The paper reports `sgd` |
| `device_kind` | `cuda` or `cpu` |
| `n_trunk_params`, `n_branch_params` | parameter counts of the shared trunk and of one branch |
| `test_fold_sha`, `n_test_fold`, `n_eval` | digest and size of the test fold, and how many molecules were scored |

## The measurement

| field | meaning |
|---|---|
| `base_mae` | test MAE of the trained model before any adaptation, in the endpoint's own units |
| `ttt_mae` | test MAE after adaptation |
| `delta_mae` | `ttt_mae − base_mae`; **negative is an improvement**. The paper's gain is `−100 · delta_mae / base_mae` |
| `frac_helped` | fraction of test molecules whose absolute error fell |
| `benefit_tail`, `harm_tail` | mean size of the error reduction among the molecules that improved, and of the error increase among those that got worse (both positive) |
| `ci_lo`, `ci_hi`, `p_cluster` | scaffold-clustered bootstrap interval and sign-flip p-value for `delta_mae` within this cell |
| `icc`, `ess`, `n_scaffolds` | intra-scaffold correlation, effective sample size, number of scaffold clusters |
| `mean_abs_pred_shift` | mean absolute change of the prediction; non-zero does not mean adaptation helped |
| `aux_loss_first`, `aux_loss_last` | auxiliary loss on the test molecules before and after the inner loop |

## The trained model

| field | meaning |
|---|---|
| `val_mae`, `test_mae` | validation and test MAE of the model as trained |
| `best_epoch`, `n_epochs` | early-stopping epoch and epochs run |
| `aux_loss_train`, `aux_loss_val`, `aux_loss_test` | auxiliary loss per fold |
| `aux_floor`, `aux_floor_val` | auxiliary loss of the trivial constant predictor |
| `aux_informative`, `aux_informative_val` | whether the auxiliary loss is below 0.9 × its floor. A task sitting at its floor was not learned |
| `head_alpha`, `fit`, `head_sgd_*` | how the auxiliary head was fit under `probe` |

## Alignment diagnostics

Per-molecule gradient quantities averaged over the cell (`src/auxalign/measure/`). `mean_cosine` is
the mean cosine between the main-loss and auxiliary-loss gradients; `mean_gate` is its label-free
counterpart `sign(r_aux) · h`; `mean_inner`, `mean_norm_yhat`, `mean_norm_aux` are the inner product
and the two gradient norms. The `spearman_*_delta` and `pearson_*_delta` fields correlate each
per-molecule quantity with that molecule's error change. The `gate_*` fields score a rule that
adapts only the molecules whose `gate` exceeds a threshold. `target_shift`, `test_mean_sim` and
`val_mean_sim` describe the fold: shift of the auxiliary target between train and test, and mean
Tanimoto similarity to the training set.

## Skips

A cell that cannot run (for example an auxiliary task incompatible with the encoder) still writes
a line, with `skip_reason` set and the measurement fields empty. A hole is always visible.

## Curves and bins

`X_curves.jsonl` is keyed by the model fields plus `epoch`, and carries `train_loss_main`,
`train_loss_aux`, `val_loss_main`, `val_loss_aux` in the same (standardized) units, `val_mae`,
`val_rmse`, `val_r2` in the endpoint's units, `is_best`, and `aux_floor_val`. Under `probe` the
auxiliary columns are `null`: the auxiliary head never enters the trunk optimizer.

`X_bins.jsonl` is keyed by the cell key plus `dist_bin`, and carries `n_bin`, `mean_dist` (mean
distance to the training set within the bin), `mean_delta`, `median_delta`, `frac_helped_bin` and
`spearman_dist_delta`.
