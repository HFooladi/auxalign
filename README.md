# auxalign

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-purple)](https://github.com/astral-sh/uv)

Searching for an auxiliary objective whose gradient is genuinely aligned with a molecular
property-prediction task under chemical-space shift — so that test-time training on it actually
lowers the main loss.

**Research question.** Test-time training adapts a model on an unlabeled test input by descending an
auxiliary loss. That only works if the auxiliary gradient points somewhere the main loss also
decreases. Across three sibling projects it did not. **Is there an auxiliary task, computable without
labels at test time, whose gradient aligns with the main task's under distribution shift — and can
that alignment be detected without labels?**

## Where this sits

Three prior results in the sibling repos define the gap:

| Repo | Finding | Consequence |
|---|---|---|
| [MolTTT](../MolTTT) | For MSE, `cos(∇L_main, ∇L_ssl) ≡ sign(ŷ−y)·g` exactly, with `g` label-free. Over 422 LOAO ChEMBL folds the mean cosine is centred on zero; the label-dependent term carries 84.8% of cross-fold variance and is **independent** of the label-free term (Fisher OR 1.02, p = 1.00). | No label-free gate can exist for blind SSL on that panel. |
| [BindTTT](../BindTTT) | Five aux tasks on PDBbind: denoising −0.021, noise-intensity −0.025, atom-masking +0.002, docking-score-cls +0.056, **docking-score regression +0.075 / +0.139**. | Every *genuine* SSL task ≈ 0. The one aligned task was **computable supervision**. |
| [focalign](../focalign) | Cross-task trunk cosine is ≈0 on held-out data for every encoder, is created during optimization, and is diluted by trunk width (MLP h32 → h2048: 0.233 → 0.014). | Any measurement must control for parameter count and be taken where it operates. |

The pattern those three make is the bet this repo tests.

## The mechanism under test

MolTTT's identity refines when the aux task is a **scalar MSE regression on a computable target**,
because then `∇L_aux = 2·r_aux·∇ẑ`:

```
cos(∇L_main, ∇L_aux)  ≡  sign(r_main) · sign(r_aux) · h,     h := cos(∇ŷ, ∇ẑ)
```

`h` is pure Jacobian geometry — label-free. `sign(r_aux)` is **observable at test time**, because the
aux target is computable from the molecule. That is the asymmetry against generic SSL, which has no
observable aux residual and collapses back to MolTTT's opaque `g`.

| Hypothesis | Statement | Falsified by |
|---|---|---|
| **H1** | Alignment tracks how the aux gradient's *direction* relates to the label, not how much information the target carries. | A flat ladder: computable-descriptor tasks no more aligned than masking/denoising. |
| **H2** | Generic reconstruction SSL sits at ≈0 alignment for every encoder and modality. | Any masking/denoising/contrastive task with a CI excluding 0. |
| **H3** | `\|rho_sign\|` (where `rho_sign := mean(sign(r_main)·sign(r_aux))`) grows **with shift** and is ≈0 **in-distribution**, because shift induces a coherent trunk bias; and `rho_sign` agrees in sign with `h`. **Refined by Phase 2 §9**: it grows with shift *along the aux target's own axis*, and only weakly with shift magnitude. | `rho_sign` independent of shift magnitude ⇒ not a covariate-shift mechanism, will not transplant. |
| **H4** | The aux-task ranking is preserved across encoders (FP-MLP vs 2D GNN). | Rank correlation < 0.5 ⇒ the finding is architectural, not chemical. |
| **H5** | The label-free gate `sign(r_aux)·h` predicts the sign of realized ΔMAE. | Gate AUC ≤ 0.65 (MolTTT's best label-free gate reached 0.526 — worse than never adapting). |

H3 is stated on `|rho_sign|` because the **sign** of these terms records the direction of the target
relationship, not the quality of the alignment: solubility falls with lipophilicity, so a
well-aligned cLogP task has `h < 0` *and* `rho_sign < 0`, and their product is the positive cosine.

## Status

| Phase | Milestone | State |
|---|---|---|
| 0 | Rig validation on ESOL | ✅ **PASS** — [`docs/01_phase0_results.md`](docs/01_phase0_results.md) |
| 1 | Ladder screen on AqSolDB (576 cells) | ✅ **PASS** — [`docs/02_phase1_results.md`](docs/02_phase1_results.md) |
| 2 | The design law: what makes an aux task align, and can it be scored a priori? | ⚠️ **SPLIT** — mechanism yes, rule no — [`docs/04_phase2_results.md`](docs/04_phase2_results.md) |
| 3 | Realized ΔMAE from actual TTT steps (2 endpoints, 2160 cells) | ⚠️ **SPLIT** — TTT helps but weakens 3.6× on a second endpoint; gate does not predict — [`docs/03_phase3_results.md`](docs/03_phase3_results.md) |
| 4 | The label-free gate | ❌ **answered by Phase 3**: gate AUC 0.461, below chance |
| 5 | Controls + transplant spec back to MolTTT/BindTTT | partially answered by Tier 3 — [`docs/05_tier3_results.md`](docs/05_tier3_results.md) |
| T3 | Third endpoint (cLogP not dominant) + step-size axis | ✅ principle confirmed, **`clogp` recommendation refuted**, SSL nulls shown destructive at larger steps |

Each phase has a falsifiable go/no-go gate. Phase 0 measured `oracle_label` at **cosine +1.0000**,
`null_random` at **0.0074**, `clogp` at **+0.626** (96.5% of molecules positively aligned, clustered
CI excluding zero), with both decompositions reconstructing to **exactly 0**.

Four things it turned up that change how later phases read:

1. **An uncalibrated aux head reports ≈0 alignment for every task** — even `oracle_label`, whose
   target *is* the main label (|h| = 0.12 random, 1.00 with both heads fit). MolTTT's `recipe=probing`
   froze the SSL head, so its 422-fold null was measured in exactly that regime. `aux_head_regime`
   is now a recorded axis.
2. **Alignment is strongly monotone in the aux head's regularization** — cosine +0.12 at ridge 1e-8
   and +0.94 at 1e4, same trunk, same task. The ridge is now selected on validation and recorded, and
   no gate thresholds an absolute cosine magnitude.
3. **The dataset's own ESOL-predicted column is not the oracle** (R² = 0.944 on our descriptors, with
   the rotatable-bond coefficient the wrong sign). The gate uses `esol_delaney_exact` instead.
4. **Two claims were retracted once the controls caught the bugs behind them** — see §4 and §6 of the
   results doc. The `null_random` floor control is what surfaced a head-fit blow-up that made an
   information-free target read +0.90.

Running a floor control in every sweep is not ceremony. It caught both.

## The aux-task ladder

The operative scope rule is **label-free at test time**, not "reconstructs its input". Tasks are
ordered by what information their target carries about the main label:

| Tier | Tasks | `r_aux` observable? |
|---|---|---|
| **A** computable | `clogp` `tpsa` `mw` `hbd` `hba` `rotb` `fcsp3` `aromprop` `delaney4` `rdkit2d_pca8` | yes, and target correlates with `y` |
| **B** structure | `ecfp1024` `ecfp2048` `autoencode` `atom_count` | yes, but target is structure-only |
| **C** SSL | `mask_atom` `denoise_feat` `bit_mlm` `contrastive` | only w.r.t. injected noise |
| **D** output | `variance_min` `aug_consistency` `feat_stat_match` | no target at all |
| **ctrl** | `null_random` (floor) `oracle_label` (ceiling) `oracle_residual` (cheating bound) | — |

The three controls bracket the instrument.

## Layout

```
src/auxalign/
  data/       featurize · endpoint · splits · similarity · loaders
  models/     graph · trunks (MLP, D-MPNN, GINE) · AuxAlignModel
  auxtasks/   base (the ladder contract) · registry · tier_a..tier_d · controls · floors
  measure/    grads · alignment · aggregate · decompose · deployable · geometry · views · trajectory
  ttt/        session · adapt · realized
  stats/      clustered (scaffold bootstrap / sign-flip / ICC / BH) · corr
  harness/    resumable append-only JSONL sweeps
  train · evaluate · sources · runner · cli · viz
```

Ported from the siblings rather than imported — the workspace convention is copy-port, no cross-repo
dependencies. Every ported file names its source in a header comment.

## Setup (uv-first)

```bash
uv sync                      # creates .venv (uv-managed Python 3.12), editable install
uv run pytest tests/ -q      # unit + integration
uv run auxalign smoke        # offline synthetic end-to-end, no data needed
uv run auxalign list-tasks   # the ladder, with each task's declarations
make phase0                  # the rig gate (pins to GPU 2)
make ladder                  # the Phase-1 sweep — resumable, safe to interrupt
uv run auxalign summarize results/phase1_aqsoldb_ladder.jsonl
uv run auxalign gate1        results/phase1_aqsoldb_ladder.jsonl
```

Sweeps are append-only JSONL with a `key_fields` dedup tuple: an interrupted run resumes where it
stopped, and a completed one re-runs in zero work.

A bare `pip` on this host targets Python 3.9 — always go through `uv run` / `uv sync`.
