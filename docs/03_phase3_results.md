# Phase 3 — realized TTT on AqSolDB

**Status: Gate 3 SPLIT — check 1 PASS, check 2 FAIL** (2026-08-02,
`results/phase3_ttt.jsonl`, 864 cells: 6 aux × 2 encoders × 4 splits × 3 seeds × 2 arms × 3 step
counts, SGD lr 1e-3, 256 molecules per cell)

**TTT on `clogp` genuinely lowers test error. The label-free gate genuinely does not predict when.**

Those are separable findings and both matter. The first says the Phase-1 alignment cashed out. The
second says it cashes out as a *blanket* policy, not a selective one — and reproduces MolTTT's core
obstruction with a different aux-task family and a 40× larger effect.

## What the adaptation does (K=10, mean over the 3 shifted splits, baseline MAE 1.300)

| aux | arm | ΔMAE | helped | benefit tail | harm tail | pred shift |
|---|---|---|---|---|---|---|
| `oracle_residual` (not deployable) | instance | **−0.1147** | 0.95 | 0.119 | 0.031 | 1.2e−1 |
| **`clogp`** | **instance** | **−0.0229** | **0.59** | **0.079** | **0.057** | 7.3e−2 |
| `oracle_residual` | batch | −0.0200 | 0.60 | 0.042 | 0.037 | 4.1e−2 |
| `atom_count` | instance | −0.0083 | 0.54 | 0.052 | 0.042 | 4.9e−2 |
| `clogp` | batch | −0.0040 | 0.54 | 0.027 | 0.023 | 2.5e−2 |
| `atom_count` | batch | −0.0003 | 0.47 | 0.016 | 0.015 | 1.6e−2 |
| `null_random` | batch | +0.0000 | 0.36 | 0.000 | 0.000 | 3.1e−4 |
| `denoise_feat` | batch | +0.0005 | 0.43 | 0.003 | 0.004 | 3.4e−3 |
| `feat_stat_match` | batch | +0.0006 | 0.42 | 0.008 | 0.008 | 7.5e−3 |
| `feat_stat_match` | instance | +0.0007 | 0.44 | 0.039 | 0.034 | 3.7e−2 |
| `null_random` | instance | +0.0009 | 0.49 | 0.021 | 0.025 | 2.3e−2 |
| `denoise_feat` | instance | +0.0015 | 0.46 | 0.012 | 0.012 | 1.2e−2 |

`clogp`'s clustered CI excludes zero on **all three** shifted splits. Its tail asymmetry is in the
right direction — 59% of molecules improve, and the benefit tail (0.079) is heavier than the harm
tail (0.057). MolTTT's panel had the opposite shape (49.5% improved, harm tail 1.3× heavier), which
is what made its mean-positive ΔMAE worse than a clean null.

## Three things that scale the way the theory says

**With shift.** `clogp` instance, ΔMAE by split (baseline MAE in the last column):

| split | K=1 | K=3 | K=10 | base MAE |
|---|---|---|---|---|
| random (ID control) | −0.0001 | −0.0008 | −0.0046 | 0.765 |
| scaffold | −0.0003 | −0.0016 | −0.0068 | 1.122 |
| mw | −0.0007 | −0.0039 | −0.0191 | 1.214 |
| **umap** (most shifted) | **−0.0014** | **−0.0077** | **−0.0427** | 1.564 |

This is a far stronger test of H3 than Phase 1's four-point Spearman on `rho_sign`: the *outcome*
grows monotonically with shift magnitude, ~9× from the in-distribution control to the strongest
shift. Note umap now outranks mw, which is the ordering shift-magnitude predicts — the inversion
seen in the Phase-1 alignment did not survive to the outcome.

**With steps.** Monotone from K=1 to K=10 in every split, with no sign of over-adaptation at K=10.
The step budget was not tuned, so K > 10 may still be improving.

**Instance ≫ batch.** `clogp` gets −0.0229 per-molecule against −0.0040 in batch (5.7×), and the
same ordering holds for `oracle_residual` (−0.115 vs −0.020, 5.7×). **MolTTT's headline null was
measured on BatchTTT.** That is a concrete, actionable difference and the single most transferable
finding here.

## H2 holds at the outcome level

`denoise_feat` (BindTTT's own objective), `feat_stat_match` and the `null_random` floor all land
between +0.0005 and +0.0015 — indistinguishable from each other and from doing nothing, despite
moving predictions by up to 3.7e−2. They adapt; the adaptation just goes nowhere useful. Phase 1's
alignment null predicted exactly this.

The Tier-D **harm** prediction was not confirmed: Phase 1 measured `feat_stat_match` at −0.071
alignment and I expected reliable harm; realized ΔMAE is +0.0007, i.e. nothing. A negative alignment
of that size is apparently too small to produce measurable damage at this step budget.

## H5 fails, and the failure is precise

For `clogp` on shifted splits:

| quantity | value | needs labels? |
|---|---|---|
| `Spearman(cos_full, ΔMAE)` | **−0.607** | **yes** |
| `Spearman(gate, ΔMAE)` | **−0.017** | no |
| gate ROC AUC for "helped" | 0.461 | no |
| gate beats always- and never-adapt | 6% of cells | no |

The full cosine predicts the outcome strongly (ρ = −0.61: more aligned ⇒ more improvement, exactly
the expected sign). Its **label-free half predicts nothing** — ρ = −0.017, AUC *below* chance.

Since `cos = sign(r_main) · sign(r_aux) · h` and `gate = sign(r_aux) · h`, all of the predictive
power sits in `sign(r_main)`: the sign of the model's own error, which requires the label. This is
MolTTT's obstruction — it found `sign(s̄)` statistically independent of `sign(ḡ)` (Fisher OR 1.02,
p = 1.00) — reproduced here with a different aux-task family, a different endpoint, and an effect
40× larger. The obstruction is not specific to blind SSL; it survives making `r_aux` observable.

**So the answer to "can the alignment be detected without labels?" is no, and the answer to "does
the aux task help anyway?" is yes.** Those are compatible because always-adapt is itself net
positive here (−0.0229, CI excluding zero), which is *not* what MolTTT found — its always-adapt lost
to never-adapt, so it needed a gate and had none.

## The transplant recommendation

For MolTTT / BindTTT, on this evidence:

- **Aux task**: predict Crippen cLogP (or the endpoint's dominant physicochemical descriptor).
  Computable for any unlabeled test molecule.
- **Head**: linear, ridge selected on validation, fit on the frozen trunk after main-task training.
  An uncalibrated head reports ≈0 alignment for *every* task (Phase 0 §2).
- **Arm**: **instance**, not batch. 5.7× the effect.
- **Steps**: K = 10, SGD lr 1e-3, main head frozen.
- **Policy**: **always adapt. Do not gate.** The gate is below chance (AUC 0.461) and gating beats
  the trivial policies in 6% of cells. Adding it would cost effort and lose benefit.
- **Expected size**: ~1.8% MAE reduction at this shift level, scaling with shift (~2.7% on the
  strongest split), against an oracle ceiling of ~8.8%. `clogp` captures ~20% of what is available.

## Caveats

- **One endpoint.** Solubility, where cLogP is the dominant descriptor. The recommendation to use
  "the endpoint's dominant physicochemical descriptor" is an extrapolation from n=1 endpoint and is
  untested. Lipophilicity is on disk and is the obvious second.
- **`lr` and `K` were not tuned.** A single SGD lr of 1e-3 was used everywhere. The monotone K trend
  means the reported effect is a lower bound on what tuning would give — and equally that the
  Tier-C/D nulls are at *one* step-size setting.
- **256 molecules per cell**, sampled with the fixed measurement RNG. Recorded, not silent.
- **3 seeds**, not the 5 the plan reserves for headline numbers.
- **`atom_count`** helps at instance/K=10 (−0.0083, CI excluding zero on 3 splits) but has no `h`,
  so no gate and no mechanism decomposition. It is a second, weaker survivor.

## Two bugs found while running this

1. **`oracle_residual` adapted nothing** (prediction shift 1e−8). Its head is shaped against a zero
   placeholder target and was then least-squares fit *against that placeholder*, giving `W = 0`
   exactly — and a zero head has `∇ẑ = W·J = 0`. The *cheating upper bound* was reporting that no
   benefit was available, which is precisely backwards. Fixed with `finalize_aux_tasks`, which
   refits only the heads whose targets `prepare()` changed.
2. **Gate 3 counted the oracle as a deployable gate.** On the first evaluation, all three
   "gate-tracking" configurations were `oracle_residual`, which needs the label at test time —
   the gate would have reported a deployable predictor where none exists. Check 2 now requires
   `test_time_available`. A related fix made the "reliably harmful" list per-configuration rather
   than per-task, since `clogp` helps at instance/K=10 and hurts elsewhere and was appearing in
   both lists at once.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=2 uv run auxalign phase3 experiments/configs/exploratory/phase3/phase3_aqsoldb_ttt.yaml
uv run auxalign gate3 results/phase3_ttt.jsonl
```


---

# Phase 3, Tier 2 — a second endpoint and the direction-matched split

**Status: the benefit transfers and weakens 3.6×; the §9 direction finding does not reach the
outcome** (2026-08-09, `results/phase3_ttt.jsonl` grown to 2160 cells / 0 errors: 2 endpoints ×
5 splits × 2 encoders × 6 aux × 3 seeds × 2 arms × 3 step counts)

Every result above came from AqSolDB alone. Phase 2 showed *alignment* transfers to lipophilicity,
but MolTTT measured Spearman(alignment, ΔMAE) ≈ −0.4, so that never settled whether the **benefit**
transfers. It does — and much of what was concluded from one endpoint does not survive intact.

All intervals below are pooled across cells clustering by trunk, with the exclusion bound the
Tier-1 consolidation requires (`stats/pooled.py`).

## 1. The benefit transfers, and weakens by 3.6×

Instance arm, K = 10, shifted splits:

| endpoint | aux | ΔMAE [CI] | % of baseline | baseline MAE |
|---|---|---|---|---|
| AqSolDB | `clogp` | **−0.0208** [−0.0304, −0.0140] | **−1.46%** | 1.428 |
| lipophilicity | `clogp` | **−0.0033** [−0.0056, −0.0012] | **−0.40%** | 0.824 |
| AqSolDB | `oracle_residual` | −0.1304 [−0.1887, −0.0759] | −9.13% | |
| lipophilicity | `oracle_residual` | −0.0975 [−0.1376, −0.0586] | **−11.83%** | |
| AqSolDB | `null_random` | +0.0009 [+0.0002, +0.0016] | +0.06% | |
| lipophilicity | `null_random` | +0.0014 [+0.0001, +0.0028] | +0.17% | |

Both `clogp` CIs exclude zero, so the finding replicates. But in units that compare across endpoints
it is **3.6× smaller** on lipophilicity (0.40% vs 1.46% of baseline).

## 2. The reason is not a smaller ceiling — it is `clogp` capturing less of it

The cheating upper bound is *larger* on lipophilicity in relative terms (11.83% vs 9.13%). So the
headroom is there and `clogp` is failing to reach it:

| endpoint | `clogp` ΔMAE as a fraction of `oracle_residual` |
|---|---|
| AqSolDB | **15.9%** |
| lipophilicity | **3.4%** |

**This qualifies the Phase-3 transplant recommendation.** "Predict the endpoint's dominant
physicochemical descriptor" was flagged there as an extrapolation from n = 1 endpoint; on the second
endpoint the same recipe captures a **4.7× smaller share** of what is available, even though `clogp`
is still the most label-correlated descriptor (+0.344) and still the top-aligned deployable task
(Phase 2 §7). Being the dominant descriptor is evidently not sufficient to capture the headroom.

## 3. §9's direction finding does **not** reach the outcome

Phase 2 §9 established that `|rho_sign|` tracks shift *along the aux target's own axis* far better
than shift magnitude (+0.34 / +0.53 vs +0.14 / +0.23). At the outcome level that ordering breaks:

`clogp`, instance, K = 10, ΔMAE as % of that split's baseline MAE:

| split | AqSolDB | lipophilicity |
|---|---|---|
| `random` (ID) | −0.60% | −0.07% |
| `scaffold` | −0.61% | −0.40% |
| **`umap`** (most shifted) | **−2.73%** | **+0.18% — harm** |
| `mw` | −1.57% | **−0.96%** |
| **`logp`** (direction-matched) | −0.81% | −0.35% |

On AqSolDB the *most shifted* split by similarity gives the largest benefit — i.e. magnitude, not
direction. On lipophilicity `umap` is the only split where TTT **hurts**, and `mw` wins. The
direction-matched `logp` split is mid-table on both.

Most directly: on lipophilicity `logp` carries the highest `|rho_sign|` in the study (0.560, §9) and
delivers −0.35%, while `mw` at `|rho_sign|` = 0.409 delivers −0.96%. **The alignment ordering across
splits does not predict the benefit ordering.** This is MolTTT's ρ(alignment, ΔMAE) ≈ −0.4 caveat
biting exactly where it was warned about, and it means §9 is a statement about the mechanism, not a
deployment heuristic. Anyone tempted to use `target_shift` to choose *when* to adapt should read
this table first.

## 4. H5 still fails — but not uniformly, which is new

| | AqSolDB | lipophilicity |
|---|---|---|
| gate ROC AUC | 0.442 | **0.591** |
| ρ(gate, ΔMAE) | +0.042 | −0.218 |
| ρ(cos, ΔMAE) | −0.861 | −0.844 |
| gate beats always- and never-adapt | **0%** of cells | **21%** of cells |

The label-free gate is below chance on AqSolDB and *above* it on lipophilicity, though still short
of the 0.65 bar H5 sets. It beats both trivial policies in 21% of lipophilicity cells against 0% on
AqSolDB. So H5 is **not** rejected uniformly across endpoints, and the blanket "always adapt, do not
gate" recommendation is an AqSolDB result rather than a general one. The full cosine remains a very
strong predictor on both (−0.86 / −0.84) and remains unavailable without labels.

## 5. What replicates cleanly

- **Instance ≫ batch on both endpoints**: 7.4× on AqSolDB (−0.0208 vs −0.0028), 3.7× on
  lipophilicity (−0.0033 vs −0.0009). This remains the single most transferable finding.
- **The SSL null holds at the outcome level.** `denoise_feat` pooled +0.0005 [−0.0002, +0.0013] —
  CI includes zero, 10/48 cells surviving BH. BindTTT's own objective does nothing when actually run.
- **`null_random` is a small but real harm** (+0.0011 [+0.0004, +0.0019]): adapting on an
  information-free target is not free.
- **`atom_count`** −0.0066 [−0.0092, −0.0045], 21/48 BH — a second, weaker survivor, as before.

## 6. A caveat the Tier-1 machinery makes visible

The per-cell resolution on ΔMAE is a median clustered CI half-width of **0.0040**. Lipophilicity's
`clogp` effect is −0.0033 — **below the per-cell floor**. It is real only as a pooled quantity over
24 cells, and no single lipophilicity cell should be quoted as evidence for it.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 uv run auxalign phase3 experiments/configs/exploratory/phase3/phase3_tier2_ttt.yaml
uv run auxalign pooled results/phase3_ttt.jsonl --by aux --metric delta_mae --shifted
```
