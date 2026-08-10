# The multi-task control — and why it does not settle the question

**Status: the comparison is UNRESOLVED at this sample size, and that is the finding**
(2026-08-10, `results/joint_baseline.jsonl`, 240 cells: 5 endpoints × 4 shifted splits × 2 encoders
× 2 aux × 3 seeds, 0 errors)

Every TTT result faces one objection: if descending a cLogP loss at test time lowers error, why not
put that loss in the *training* objective and pay nothing at inference? The project could not answer
it — all 10,512 records were `regime=probe` — so this is the first measurement of it.

## 1. The comparison is paired, and that had to be enforced

`probe_mae` here must equal `base_mae` in `results/phase3_ttt.jsonl`, or the two files describe
different molecule sets and nothing computed across them means anything. The first run failed that
check on **0 of 240** cells, for a reason worth recording:

> `build_model` creates the aux heads **before** `AuxAlignModel.__init__` creates `main_head`, and
> creating a head consumes RNG. So the main head's initialization depends on *which aux tasks are in
> the list*; the trunk is trained jointly with that head; and a "main-task-only" model is therefore
> **not reproducible across different task lists**. Verified directly: same seed, trunk bit-identical,
> main head differing by up to 0.37 — and probe MAE differing between `clogp` and `atom_count` runs
> that were both pure main-task training.

Fixed by separating the head set from the objective: every model carries the same six heads, and
what distinguishes probe from joint is which tasks reach `train_model` (none, or exactly one). The
check now reports **126 matched, 0 MLP mismatches**, with 114 graph-encoder mismatches counted
separately because `index_select`/`index_add_` are CUDA-nondeterministic and cannot match by seed.

## 2. Point estimates favour multi-task; intervals refuse to confirm it

Instance arm, K = 10, shifted splits, both as % of their own unadapted baseline, trunk-clustered
CIs, `*` = excludes zero:

| endpoint | aux | multi-task | TTT |
|---|---|---|---|
| AqSolDB | `clogp` | −0.23% [−2.17, +1.63] | **−1.46% [−2.14, −0.98]\*** |
| AqSolDB | `atom_count` | **−3.76% [−7.74, −0.28]\*** | −0.73% [−1.01, −0.48]\* |
| lipophilicity | `clogp` | −1.25% [−2.96, +0.25] | −0.40% [−0.70, −0.15]\* |
| lipophilicity | `atom_count` | −0.92% [−3.29, +1.09] | −0.34% [−0.52, −0.16]\* |
| Caco-2 | `clogp` | **−4.83% [−9.06, −0.99]\*** | −0.37% [−0.83, +0.00] |
| Caco-2 | `atom_count` | −3.25% [−6.74, +0.10] | −0.71% [−1.12, −0.28]\* |
| LD50 | `clogp` | +0.79% [−1.56, +3.59] | −0.09% [−0.16, −0.02]\* |
| LD50 | `atom_count` | −0.54% [−2.54, +1.31] | −0.51% [−0.81, −0.27]\* |
| clearance | `clogp` | −0.40% [−4.99, +4.48] | −0.16% [−0.48, +0.05] |
| clearance | `atom_count` | +1.84% [−1.75, +7.52] | −0.11% [−0.49, +0.15] |

**Multi-task wins 7 of 10 on the point estimate and only 2 of 10 CIs exclude zero. TTT wins 3 of 10
on the point estimate and 8 of 10 CIs exclude zero.** The multi-task intervals are 4–10× wider.

## 3. The width gap is structural, not bad luck

TTT's ΔMAE is a **within-model paired difference**: the same trained model, scored before and after
adaptation on the same molecules. Almost everything that varies between training runs cancels.

Multi-task's ΔMAE is a **between-model difference**: two independently trained trunks, so it carries
the full variance of a training run — initialization, batch order, early stopping. At three seeds
that variance is several percent of baseline MAE, which is larger than every effect in this study
except the oracle's.

So the honest statement is **not** "multi-task training beats TTT". It is:

> At n = 3 seeds, multi-task training's effect on these endpoints **cannot be resolved**. Its point
> estimates are frequently larger than TTT's and we cannot rule out that it is the better choice;
> we also cannot rule out that it does nothing. TTT's effects are smaller but reliably nonzero.

Resolving it needs roughly an order of magnitude more training runs, because between-run variance
falls as 1/√n. That is a different experiment, not a bigger version of this one.

## 4. What this does and does not do to the paper's claim

**Does not touch the headline.** The central result — the oracle ceiling is flat across endpoints
while computable-aux capture collapses — is measured entirely within the TTT arm, where the pairing
holds and the intervals are tight. Nothing here moves it.

**Does forbid a recommendation.** The paper cannot say "use TTT rather than multi-task training",
and should not imply it. What it can say is narrower and still useful: TTT's benefit is small,
reliably measurable, and bounded by a quantity computable in advance — and that the obvious cheaper
alternative is *unresolved at practical sample sizes*, which is itself a reason to be sceptical of
any TTT paper that reports a multi-task baseline from three seeds without an interval.

**Adds a methodological note worth a paragraph.** Comparing TTT to *no adaptation* is cheap because
it is paired. Comparing TTT to *any retraining baseline* is expensive because it is not. A field that
reports the first and asserts the second is over-claiming, and the arithmetic above says by how much.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 uv run auxalign joint experiments/configs/joint_baseline.yaml \
    --check-against results/phase3_ttt.jsonl
```
