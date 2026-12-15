# Realized TTT on five endpoints, with the aux task selected on validation

**Status: the mechanism cashes out, the selection protocol works, and the label-free gate still does
not.** (2026-08-17, `results/phase3_ttt.jsonl`, 32,400 `curation=v1` cells, **0 errors, 0 skips**.)

Grid: 5 endpoints × 5 splits × 2 encoders × 5 seeds × {5,6} aux × 2 arms × K ∈ {1,3,10,30} ×
lr ∈ {1e-4,1e-3,1e-2}. Aux tasks per endpoint were chosen on the **validation** fold and committed
in `docs/09_ttt_selection.md` (`61f264b`) before this run started.

Headline configuration throughout: **`instance`, K = 10, lr = 1e-3, shifted splits only**, pooled
with trunk-clustered CIs over 40 trunks. That configuration is `figures.headline_cells`' default and
predates this run. The divergence rule (`stats.pooled.divergent`) is applied and **removes 5 cells
of 1080**; §7 shows what it changes.

## 1. The headline

% of baseline MAE; negative is improvement. `*` marks a task the validation fold selected.

| endpoint | baseline | ceiling (oracle) | selected top-1 | `clogp` | floor (`null_random`) | capture |
|---|---|---|---|---|---|---|
| aqsoldb | 1.169 | −11.84% | `clogp`* **−2.42%** | −2.42% | +0.10% | **20.5%** |
| lipophilicity | 0.799 | −9.77% | `clogp`* **−0.90%** | −0.90% | +0.13% | **9.2%** |
| **caco2_wang** | 0.573 | −19.28% | `tpsa`* **−4.21%** | **+0.07%** | −0.23% | **21.8%** |
| ld50_zhu | 0.611 | −10.27% | `atom_count`* −0.56% | −0.19% | +0.12% | 5.4% |
| clearance_microsome | 0.483 | −7.12% | `clogp`* −0.06% | −0.06% | +0.07% | 0.8% |

Full ladders at the headline configuration:

| endpoint | tasks, best first |
|---|---|
| aqsoldb | `clogp`* −2.42% [−3.37,−1.61] · `delaney4`* −1.63% [−2.17,−1.14] · `rdkit2d_pca8`* −0.97% [−1.51,−0.42] |
| lipophilicity | `clogp`* −0.90% [−1.22,−0.61] · `delaney4`* −0.66% [−0.97,−0.42] · `rdkit2d_pca8`* −0.58% [−0.84,−0.32] |
| caco2_wang | `tpsa`* −4.21% [−6.61,−2.15] · `hbd`* −3.51% [−6.01,−1.52] · `hba`* −1.58% [−3.07,−0.42] · `clogp` +0.07% [−1.13,+1.43] |
| ld50_zhu | `rdkit2d_pca8`* −0.59% [−0.87,−0.30] · `atom_count`* −0.56% [−0.74,−0.38] · `ecfp2048`* −0.21% [−0.31,−0.11] · `clogp` −0.19% [−0.27,−0.11] |
| clearance_microsome | `delaney4`* −0.11% [−0.19,−0.05] · `clogp`* −0.06% [−0.12,+0.01] · `rdkit2d_pca8`* **+0.61%** [−0.54,+2.55] |

**Caco-2 is the result this project was looking for.** Three tasks chosen without ever probing the
test fold reduce error by 4.2%, 3.5% and 1.6%, while `clogp` — the default that three sibling
projects assumed — does *nothing* (+0.07%, CI spanning zero). It is also the largest deployable
effect measured anywhere in this repo.

## 2. The "capture collapses with cLogP dominance" law was an artifact of always using cLogP

`docs/05` §2 measured capture falling 16.0% → 3.4% → 0.9% across AqSolDB, lipophilicity and LD50,
monotone in |corr(cLogP, y)|, and concluded the benefit "was never a property of TTT or of `clogp`;
it was a property of how strongly the aux target correlates with that particular label."

The second half of that stands. The monotone collapse does not:

| endpoint | \|corr(clogp, y)\| | capture with `clogp` | capture with the **selected** task |
|---|---|---|---|
| aqsoldb | 0.72 | 20.5% | 20.5% |
| lipophilicity | 0.42 | 9.2% | 9.2% |
| **caco2_wang** | **0.33** | **−0.4%** | **21.8%** |
| ld50_zhu | 0.22 | 1.8% | 5.4% |
| clearance_microsome | 0.09 | 0.8% | 0.8% |

Caco-2 sits third of five on cLogP dominance and captures the **most**. The collapse was real only
because every prior measurement was forced through cLogP; once each endpoint gets the task its own
training labels point at, ordering by cLogP dominance stops predicting capture. `fig_ceiling` now
plots both series, and the gap between them at Caco-2 *is* the paper's argument.

The oracle ceiling is **not** flat either, contrary to `docs/05`'s "essentially constant
(9.1–11.8%)": it runs 7.1% to 19.3%, with Caco-2 nearly double clearance.

## 3. Scoring the pre-registered predictions (`docs/09` §4, committed in `61f264b`)

| prediction | outcome |
|---|---|
| Caco-2's `tpsa`/`hbd` beat `clogp` | ✅ **confirmed** — −4.21% and −3.51% against +0.07%. The most falsifiable call in the pre-registration |
| `null_random` produces no reliable improvement anywhere | ✅ +0.07% to +0.13% on four endpoints; −0.23% on Caco-2 with a CI spanning zero |
| ld50 and clearance produce no CI excluding zero at any (arm, K, lr) | ❌ **falsified on ld50** — `rdkit2d_pca8` −0.59% and `atom_count` −0.56%, both excluding zero and clearing their floor. Substantially right on clearance (−0.11%, at the edge of a very tight floor) |
| capture ordered by cLogP dominance | ❌ **falsified** — see §2. Predicted aqsoldb highest (right) and ld50/clearance lowest (right for clearance), but Caco-2 tops the table from rank 3 |
| the Caco-2 oracle anomaly reproduces | ❌ **does not reproduce** — and the reason is §7. Under raw pooling Caco-2's oracle reads +12.3% (harmful), reproducing the raw-arm anomaly; under the pre-existing divergence rule it reads **−19.28%**, the largest ceiling of the five. The anomaly is 5 divergent cells, not a property of the endpoint |
| \|Spearman(alignment, ΔMAE)\| in 0.2–0.6 | ⚠️ **unfalsifiable as designed** — see §6 |

Two of six predictions were wrong and one was unanswerable. The wrong ones are the informative
ones: ld50 has a real effect its alignment could not see, and the capture law does not survive
per-endpoint selection.

## 4. The label-free gate still does not work — and `auxalign gate3` says otherwise

`gate3 --curation v1` reports **PASS** on check 2, with 10 deployable gate-tracking configurations.
**That is the multiplicity artifact `CLAUDE.md` warns about**, not a result: the check counts cells
where |ρ(gate, ΔMAE)| ≥ 0.3 out of thousands. Pooled over 200 trunks across 12,419 deployable cells:

| statistic | value | reference |
|---|---|---|
| ρ(gate, ΔMAE) | **−0.019** [−0.063, +0.025] | MolTTT's mechanism term: −0.403 |
| gate AUC (τ fit and evaluated on disjoint scaffolds) | **0.519** [0.500, 0.538] | chance 0.5; Phase-3 raw arm 0.461 |
| gate beats both always-adapt and never-adapt | **6.8%** of 21,120 cells | — |

**H5 stays falsified.** The gate cannot tell you *which molecules* to adapt. What this run
establishes is a different and weaker claim that happens to be the useful one: you cannot gate the
molecule, but you *can* choose the task — see §5.

Multiplicity generally: at the headline configuration the median clustered CI half-width is 0.0040
(p90 0.0263) and 258 of 680 deployable cells (38%) clear p < 0.05 naively, falling to **190 (28%)**
under BH. The correction matters less here than in Phase 2 because the effects are larger relative
to the noise floor, but the raw count is still inflated by a third.

## 5. The selection protocol is the transportable result

The aux task was chosen per endpoint on the validation fold, and `docs/09` §1 measured
Spearman(val ranking, test ranking) at +0.70 to +0.93 across all five endpoints. This run cashes
that out, and the honest version of the claim is about the **set**, not the winner:

| | val-selected top-1 is the best deployable task | selected top-3 *contains* it |
|---|---|---|
| aqsoldb, lipophilicity, caco2_wang | ✅ | ✅ |
| ld50_zhu | ✗ — `atom_count` −0.56% vs `rdkit2d_pca8` −0.59% | ✅ (rank 2) |
| clearance_microsome | ✗ — `clogp` −0.06% vs `delaney4` −0.11% | ✅ (rank 2) |
| **total** | **3 / 5** | **5 / 5** |

Both misses are on the two endpoints whose ladders do not clear their own floor, and both are
inversions of pairs separated by less than the noise. The transportable statement is therefore
**"the top few by validation alignment contain the best task"**, not "the top one is the best".

So the deliverable to transplant back to MolTTT/BindTTT is not "use cLogP" and not "gate on
`sign(r_aux)·h`". It is: **rank computable aux tasks by validation-fold gradient alignment, take the
top two or three, and adapt on them for ~10 instance steps at lr 1e-3.** That procedure never reads
a test label.

## 6. Why the alignment→outcome correlation is not reported

Within-endpoint |Spearman(val alignment rank, ΔMAE rank)| comes out at 1.00, 1.00, 1.00, 0.80 and
0.50 — median 1.00, far above the predicted 0.2–0.6. **It should not be believed**, because the
selection restricted each endpoint to its top 3 plus `clogp`, so the correlation is over **3–4
tasks**. At n = 3 a rank correlation of ±1 arises by chance one time in three.

This is a design consequence, not a finding: measuring the proxy honestly requires TTT across the
whole ladder, not the pre-filtered top. The six-task `curation=raw` arm is better suited to it, and
the question is left open here rather than answered badly.

## 7. The divergence rule, and what it moves

`divergent(r)` is `delta_mae > base_mae` — the adapted model more than twice as wrong as the
unadapted one, a solver failure rather than a measurement. It removes **5 of 1080** headline cells,
and it changes exactly one headline number materially:

| endpoint | oracle, divergent dropped | oracle, all cells |
|---|---|---|
| caco2_wang | **−19.28%** | **+12.33%** |
| ld50_zhu | −10.27% | −5.11% |
| the other three | unchanged to 2 d.p. | unchanged |

One diverged cell dominates a 40-cell mean because divergence is unbounded above while the effects
are a few percent. The rule was decided in advance, is applied uniformly, and both columns are shown
— which is the only way a filter that changes a headline is legitimate.

## 8. Over-adaptation: every task has a cliff, and the floor has only a cliff

`instance` arm, mean ΔMAE as % of baseline. Negative is improvement.

| endpoint / aux | lr | K=1 | K=3 | K=10 | K=30 |
|---|---|---|---|---|---|
| caco2 / `tpsa` | 1e-4 | −0.06 | −0.32 | −1.70 | −3.44 |
| | 1e-3 | −0.56 | −2.11 | **−4.21** | −1.17 |
| | 1e-2 | −1.53 | −2.65 | **+3.63** | −0.27 |
| aqsoldb / `clogp` | 1e-3 | −0.09 | −0.47 | −2.42 | −2.96 |
| | 1e-2 | −0.83 | −2.88 | −2.20 | −2.81 |
| caco2 / `null_random` | 1e-3 | −0.04 | −0.19 | −0.23 | **+16.39** |
| | 1e-2 | −0.30 | +0.21 | **+45.58** | **+213.34** |

Two things. **`null_random` is not merely a null — it is destructive at scale**, reaching +213% of
baseline. `docs/05` found this for the SSL tasks at large steps; it generalizes to any
information-free target, and it means "the floor did nothing" is only true inside a step budget.
And **real tasks have cliffs too**: `tpsa` is the best result in the paper at lr 1e-3/K=10 and
actively harmful at lr 1e-2/K=10. `aqsoldb`/`clogp` is the robust one, helping across every
(lr, K) tested. Reporting a single (lr, K) without the surface would misstate all three cases.

## 9. Instance beats batch everywhere

At K=10, lr=1e-3, selected task:

| endpoint | instance | batch |
|---|---|---|
| aqsoldb | −2.42% | −0.75% |
| caco2_wang | −4.21% | −1.84% |
| lipophilicity | −0.90% | −0.28% |
| ld50_zhu | −0.59% | −0.31% |
| clearance_microsome | −0.11% | +0.06% |

Instance is 2–3× better on every endpoint. This is the opposite of MolTTT's setting, where BatchTTT
was the arm that could learn a coherent per-assay offset; here the per-molecule cosine (level a)
governs and the aggregate (level b) is the weaker signal.

## 10. Tails: the direction is real, not a coin flip

A coin-flip direction with a heavier harm tail is worse than a clean null and reads identically in
the mean. MolTTT found exactly that (49.5% helped, harm tail 1.3× heavier). Here:

| endpoint | task | frac helped | benefit tail | harm tail | harm/benefit |
|---|---|---|---|---|---|
| aqsoldb | `clogp` | 0.616 | 0.0970 | 0.0774 | **0.80** |
| caco2_wang | `tpsa` | 0.607 | 0.0742 | 0.0606 | **0.82** |
| lipophilicity | `clogp` | 0.612 | 0.0261 | 0.0217 | **0.83** |
| ld50_zhu | `rdkit2d_pca8` | 0.536 | 0.0287 | 0.0244 | 0.85 |
| clearance | `delaney4` | 0.522 | 0.0084 | 0.0075 | 0.89 |
| *(floor)* | `null_random` | 0.476–0.524 | — | — | **1.00–1.11** |

Every real task helps a majority of molecules with a *lighter* harm tail than benefit tail. The
floor sits at ~0.5 helped with a symmetric-to-slightly-heavy harm tail, which is what a null should
look like. This is the cleanest separation from MolTTT's result in the whole project.

## 11. Shift does not predict benefit as cleanly as §9 of `docs/04` suggested

With `target_shift_abs` now recorded on the TTT rows directly:

| | ρ(shift, ΔMAE %) |
|---|---|
| pooled over 320 deployable cells | −0.097 |
| within aqsoldb | **−0.670** |
| within ld50_zhu | −0.331 |
| within caco2_wang | −0.185 |
| within lipophilicity | −0.042 |
| within clearance_microsome | **+0.185** |

Pooled it is near zero, and within-endpoint it ranges from strongly negative to weakly positive.
Consistent with `docs/04` §9's refinement — shift *direction along the target's own axis* matters
more than shift magnitude — and not strong enough to support a claim that more shift means more
benefit. `test_mean_sim` does no better (ρ = −0.052 over 680 cells).

## 12. Exclusion bounds where the answer is a null

Required by `CLAUDE.md`: a negative result must name the effect it excludes.

| endpoint | task | bound on \|ΔMAE\| | as % of baseline |
|---|---|---|---|
| clearance_microsome | `clogp` | 0.0006 | **0.12%** |
| clearance_microsome | `delaney4` | 0.0009 | 0.19% |
| clearance_microsome | `rdkit2d_pca8` | 0.0123 | 2.55% |
| ld50_zhu | `clogp` | 0.0017 | 0.27% |
| ld50_zhu | `atom_count` | 0.0045 | 0.74% |
| ld50_zhu | `rdkit2d_pca8` | 0.0053 | 0.87% |

On clearance, TTT benefit from any selected task is excluded above **0.2% of baseline MAE** — real
by CI, useless in practice. On ld50 the effects are genuine but bounded under 0.9%. Neither endpoint
supports a deployment claim; both support the statement that the *size* of the available benefit
tracks whether the endpoint has an aligned computable descriptor at all.

## Reproduce

```bash
nvidia-smi
uv run auxalign select-aux results/phase2_design.jsonl --curation v1 --probe-which val --top 3 \
  --json results/aux_selection_v1.json
# only after docs/09_ttt_selection.md is committed — the runner refuses otherwise:
./scripts/exploratory/run_ttt_sharded.sh
uv run auxalign gate3 results/phase3_ttt.jsonl --curation v1     # see §4 before believing check 2
uv run python -c "from auxalign.figures import build_all; print(build_all())"
```
