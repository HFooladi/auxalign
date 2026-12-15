# Tier 3 — a third endpoint, and the step-size axis

**Status: the design *principle* is confirmed; the specific transplant recommendation is refuted;
and the SSL nulls are shown to be one-setting nulls that become destructive** (2026-08-09;
`results/phase3_ttt.jsonl` 4536 cells, `results/phase2_design.jsonl` 5400 rows, 0 errors)

Two gaps closed. Item 7: every conclusion so far came from the two datasets in the workspace where
cLogP is *most* dominant. Item 6: every null came from exactly one step size.

## 1. The endpoint confound, quantified

Ranking every regression dataset available by how dominant cLogP is:

| dataset | n | \|corr(clogp, y)\| |
|---|---|---|
| `clearance_hepatocyte_az` | 1213 | 0.06 |
| `vdss_lombardo` | 1130 | 0.07 |
| **`ld50_zhu`** ← added | **7385** | **0.22** |
| lipophilicity *(Phase 2/3)* | 4200 | 0.42 |
| AqSolDB *(Phase 0–3)* | 9980 | **0.61** |

The project had been run on the top two. `ld50_zhu` (acute oral toxicity) is the only candidate that
is both weakly cLogP-driven and large enough to keep fold sizes and clustered statistics comparable.

## 2. The headline: capture collapses 17× while the headroom stays flat

`clogp`, instance arm, K = 10, shifted splits, pooled with trunk-clustered CIs:

| endpoint | \|corr\| | `clogp` ΔMAE [CI] | % of baseline | **oracle % of baseline** | **capture** |
|---|---|---|---|---|---|
| AqSolDB | 0.61 | −0.0208 [−0.0304, −0.0140] | −1.46% | −9.14% | **16.0%** |
| lipophilicity | 0.42 | −0.0033 [−0.0056, −0.0012] | −0.40% | −11.83% | **3.4%** |
| **`ld50_zhu`** | **0.22** | **−0.0006 [−0.0011, −0.0001]** | **−0.09%** | **−9.71%** | **0.9%** |

**The oracle headroom is essentially constant across all three endpoints (9.1–11.8%), while
`clogp`'s capture of it collapses 16.0% → 3.4% → 0.9%, monotonically with cLogP dominance.** A 17×
collapse against a flat ceiling.

This **refutes the Phase-3 transplant recommendation as stated**. "Predict the endpoint's dominant
physicochemical descriptor" was flagged there as an extrapolation from n = 1; on an endpoint where
cLogP is merely *present* rather than dominant, TTT on it recovers essentially nothing (−0.09% of
baseline) even though ~10% was available. The benefit was never a property of TTT or of `clogp`; it
was a property of how strongly the aux target correlates with that particular label.

## 3. But the *principle* survives, on the endpoint that tests it

On `ld50_zhu` cLogP is not the dominant descriptor — molecular weight is:

| descriptor | corr_train(t, y) on `ld50_zhu` |
|---|---|
| **`mw`** | **+0.351** |
| `hba` | +0.266 |
| `clogp` | +0.248 |
| `tpsa` | +0.113 |

And the ladder follows it. `mw` is the **top-aligned deployable task** on `ld50_zhu` (+0.0137, above
`clogp`'s +0.0091), and at the outcome level `atom_count` delivers **−0.0033** against `clogp`'s
−0.0006 — 5× better, on the endpoint where size beats lipophilicity.

So the rule to transplant is not "use cLogP" but:

> **Pick the computable descriptor most correlated with the label on the training fold.** It is
> `clogp` for solubility and logD; it is `mw`/`atom_count` for acute toxicity; and the ceiling it can
> reach scales with that correlation.

That is the first time the design principle has been tested on an endpoint where it predicts a
*different* task, and it holds.

## 4. Ranking divergence across three endpoints (2d-iii extended)

| pair | Spearman |
|---|---|
| AqSolDB vs lipophilicity | +0.364 |
| AqSolDB vs `ld50_zhu` | +0.518 |
| lipophilicity vs `ld50_zhu` | +0.673 |

All three below the 0.8 bar, so 2d-iii holds pairwise across every pair. The ladder ordering is a
property of the endpoint, not of the descriptor set.

## 5. Item 6 — the nulls are one-setting nulls, and they are not benign

Pooled ΔMAE, instance arm, `umap`+`mw` splits, both physchem endpoints. `*` = CI excludes zero.

| aux | lr | K=1 | K=3 | K=10 | K=30 |
|---|---|---|---|---|---|
| **`clogp`** | 1e-4 | −0.0001\* | −0.0004\* | −0.0031\* | −0.0117\* |
| | 1e-3 | −0.0007\* | −0.0034\* | −0.0172\* | −0.0199\* |
| | 1e-2 | −0.0066\* | **−0.0221\*** | −0.0134 | −0.0007 |
| `denoise_feat` | 1e-3 | +0.0000 | +0.0002\* | +0.0009 | +0.0045 |
| | 1e-2 | −0.0001 | +0.0007 | **+0.0106\*** | **+0.0662\*** |
| `feat_stat_match` | 1e-3 | −0.0001 | −0.0003 | −0.0021 | −0.0025 |
| | 1e-2 | −0.0010 | −0.0045 | +0.0185 | **+0.2890\*** |
| `null_random` | 1e-3 | +0.0000 | +0.0001 | +0.0015\* | +0.0248\* |
| | 1e-2 | −0.0001 | +0.0015 | **+0.0872\*** | **+1.3998\*** |

Two findings, both of which change the standing recommendations.

**(a) Phase 3's setting was not optimal.** `clogp` reaches **−0.0221** at (lr 1e-2, K 3), against
−0.0172 at Phase 3's (1e-3, K 10) — ~30% better. The effect tracks the product lr × K until
over-adaptation, and Phase 3's report that ΔMAE was "still improving at K=10" is confirmed and now
bounded: it saturates by K≈30 at lr 1e-3 and reverses at lr 1e-2.

**(b) "Generic SSL is harmless" is false — it is *never helpful and eventually destructive*.** At
Phase 3's single setting, `denoise_feat`, `feat_stat_match` and `null_random` all read as clean
nulls. Turn the step size up and they do severe damage: `null_random` degrades MAE by **+1.40** at
(1e-2, K 30), `feat_stat_match` by **+0.289**, `denoise_feat` by **+0.066** — all with CIs excluding
zero. `clogp` also over-adapts eventually (+0.0007 at 1e-2/K30), but it has a wide regime where it
helps and the nulls have **none**.

This strengthens H2 rather than weakening it: there is no step size at which generic reconstruction
SSL helps, and aggressive adaptation on it destroys the model. For MolTTT and BindTTT — which
reported SSL nulls at their own single settings — that is the more useful statement.

## 6. A control that misbehaves on the third endpoint — read §3's ladder with care

`null_random` should sit at zero alignment. On `ld50_zhu` it does not: pooled **−0.0254** on shifted
splits, consistently across both encoders (MLP −0.0371 over 12 cells, D-MPNN −0.0137 over 12), so it
is not one bad trunk. That is ~1.4× the per-cell resolution and **larger in magnitude than `clogp`'s
+0.0091 on the same endpoint**.

Consequence, stated plainly: **the `ld50_zhu` alignment ladder in §3 must be read against a floor of
about −0.03, not against zero**, and the small positive entries there are not established. The
`mw` > `clogp` ordering survives because `mw` at +0.0137 is above `clogp` at +0.0091 in a
within-endpoint comparison, which the floor offset does not affect — but neither is separated from
the floor the way §2's outcome numbers are.

The **outcome-level** floor is sound: `null_random` realized ΔMAE on `ld50_zhu` is
+0.0002 [−0.0003, +0.0006], i.e. at zero. So §2's capture-fraction result — the headline — is not
affected. The problem is confined to the alignment measurement on this endpoint, and diagnosing it
(the trunk's conditioning on `ld50_zhu`, per `CLAUDE.md` §6's near-rank-1 warning) is the obvious
follow-up.

## 7. The `ld50_zhu` alignment floor — resolved, not excluded

§6 flagged that `null_random` reads −0.0254 alignment on `ld50_zhu` instead of ~0, and said the
endpoint's alignment ladder could not be used until that was diagnosed. It now is, and the endpoint
is usable.

**Not a near-rank-1 trunk.** `CLAUDE.md` §6's warning is that a degenerate Jacobian forces |h| → 1
for every task. Median |h| across tasks is 0.039–0.133 on all three endpoints, so the trunks are
well conditioned and that is not the cause.

**It is the head ridge — the nuisance Phase 0 §5 identified.** An uninformative target's best
validation fit is maximal shrinkage, and Phase 0 §5 established that |h| → 1 as α → ∞ because the
ridge solution tends to `Zᵀt` and the main head to `Zᵀy`. The selected ridges are four to six orders
of magnitude apart:

| endpoint | `null_random` median α | `clogp` median α |
|---|---|---|
| AqSolDB | 5.5e+01 | 1.0e−02 |
| lipophilicity | 1.0e+01 | 1.0e−04 |
| `ld50_zhu` | 1.0e+02 | 5.5e−04 |

So `null_random` acquires an inflated |h| (0.30–0.47 against a 0.04–0.13 median) which amplifies any
small residual-sign bias into a visible cosine. The α-matched arm — already in the sweep, every head
pinned to α = 1.0 — confirms it:

| endpoint | \|h\| val → fixed | cos val → fixed |
|---|---|---|
| AqSolDB | 0.297 → 0.138 | −0.0106 → −0.0028 |
| lipophilicity | 0.376 → 0.097 | +0.0020 → +0.0016 |
| **`ld50_zhu`** | **0.474 → 0.086** | **−0.0254 → −0.0025** |

**Resolution: report `ld50_zhu`'s ladder from the α-matched arm**, where the floor sits at −0.0025.
No exclusion is needed and none is made. This is `CLAUDE.md`'s own reading rule applied — never
threshold an absolute cosine, compare against the floor measured in the same run — and the α-matched
arm exists precisely so the floor can be put back where it belongs.

### 7.1 The α-matched ladder, and what it says about the design rule

| task | cos | corr(t, y) |
|---|---|---|
| `atom_count` | **+0.0898** | — |
| **`mw`** | **+0.0870** | **+0.351** |
| `delaney4` | +0.0731 | — |
| `clogp` | +0.0601 | +0.248 |
| `hba` | +0.0373 | +0.266 |
| `tpsa` | +0.0048 | +0.113 |
| `null_random` | −0.0025 | — |

The two size descriptors top the ladder and `clogp` is fourth, on the endpoint where `mw` is the
most label-correlated descriptor. And `atom_count` — the top of this alignment ladder — is exactly
the task that won at the **outcome** level on `ld50_zhu` (−0.0033 against `clogp`'s −0.0006, §2).
Alignment picked the outcome winner on the one endpoint where that prediction was non-trivial.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 uv run auxalign phase3 experiments/configs/exploratory/phase3/phase3_ld50_ttt.yaml
CUDA_VISIBLE_DEVICES=0 uv run auxalign phase2 experiments/configs/exploratory/phase2/phase2_ld50_ladder.yaml
CUDA_VISIBLE_DEVICES=0 uv run auxalign phase3 experiments/configs/exploratory/phase3/phase3_lrk_sweep.yaml
uv run auxalign pooled results/phase3_ttt.jsonl --by aux --metric delta_mae --shifted
```


---

## 8. Correction: what five seeds did to the trend

An earlier reading of the merged sweep (commit `535e83d`) claimed that going from three seeds to
five **broke** the monotone capture trend. That is backwards, and the record is corrected here.

| seeds | capture across `|corr|` 0.61 → 0.09 | monotone non-increasing? |
|---|---|---|
| 3 | 16.0 / 3.4 / 3.0 / 0.9 / **1.8** | **no** — it rises at the last step |
| 5 | 13.6 / 5.9 / 1.7 / 1.6 / **−3.0** | **yes** |

More seeds **strengthened** the ordering. The three-seed table was the non-monotone one.

What does remain true, and is the reason not to lean on the ordering: **two of the five intervals
span zero** (Caco-2 at [−1.19, +1.24], clearance at [−1.01, +0.24]). So the defensible claim is the
two extremes plus a floor — capture is ~14% where cLogP dominates and indistinguishable from zero
once |corr| ≤ 0.35 — not a five-point law. A tidy monotone sequence whose middle points are
individually unresolvable is exactly the kind of thing that reads as stronger evidence than it is.
