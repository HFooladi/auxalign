# The multi-task control — and why it does not settle the question

**Status: the comparison is UNRESOLVED at this sample size, and that is the finding. The null arm
does resolve one sub-question: the effect is not regularization.**
(2026-08-11, `results/joint_baseline.jsonl`, 360 cells: 5 endpoints × 4 shifted splits × 2 encoders
× 3 aux × 3 seeds, 0 errors)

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

**Fixed 2026-08-18.** `build_model` now builds the main head immediately after the trunk
and before any auxiliary head, so nothing downstream depends on the head set. Two things
this section reported are consequences of the unfixed version and do not survive it: the
`head_tasks` workaround was pinned to the Phase-3 *spec default* rather than the
per-endpoint lists the v1 sweep ran, so `probe_mae` equalled `base_mae` in **0 of 480**
v1 cells (mean gap 0.019, max 0.167) — the paired baseline this section claims was never
achieved. Both are repaired by the re-run, not by the workaround. See `CLAUDE.md`.


Fixed by separating the head set from the objective: every model carries the same six heads, and
what distinguishes probe from joint is which tasks reach `train_model` (none, or exactly one). The
check now reports **126 matched, 0 MLP mismatches**, with 114 graph-encoder mismatches counted
separately because `index_select`/`index_add_` are CUDA-nondeterministic and cannot match by seed.

## 2. Point estimates favour multi-task; intervals refuse to confirm it

Instance arm, K = 10, shifted splits, both as % of their own unadapted baseline, trunk-clustered
CIs, `*` = excludes zero. The TTT column is the 5-seed headline; the multi-task column is 3 seeds.

| endpoint | aux | multi-task | TTT |
|---|---|---|---|
| AqSolDB | `clogp` | −0.23% [−2.17, +1.63] | **−1.26% [−1.71, −0.88]\*** |
| AqSolDB | `atom_count` | **−3.76% [−7.74, −0.28]\*** | −0.69% [−0.96, −0.44]\* |
| AqSolDB | `null_random` | −0.56% [−1.79, +0.67] | +0.06% [+0.01, +0.10]\* |
| lipophilicity | `clogp` | −1.25% [−2.96, +0.25] | −0.65% [−0.99, −0.35]\* |
| lipophilicity | `atom_count` | −0.92% [−3.29, +1.09] | −0.34% [−0.48, −0.20]\* |
| lipophilicity | `null_random` | **+1.96% [+0.50, +3.58]\*** | +0.09% [−0.01, +0.21] |
| Caco-2 | `clogp` | **−4.83% [−9.06, −0.99]\*** | −0.21% [−1.24, +1.19] |
| Caco-2 | `atom_count` | −3.25% [−6.74, +0.10] | −1.20% [−2.00, −0.59]\* |
| Caco-2 | `null_random` | −2.66% [−6.66, +0.91] | +0.08% [+0.02, +0.15]\* |
| LD50 | `clogp` | +0.79% [−1.56, +3.59] | −0.15% [−0.25, −0.07]\* |
| LD50 | `atom_count` | −0.54% [−2.54, +1.31] | −0.22% [−0.70, +0.50] |
| LD50 | `null_random` | +1.35% [−0.53, +3.42] | −0.05% [−0.23, +0.07] |
| clearance | `clogp` | −0.40% [−4.99, +4.48] | +0.26% [−0.24, +1.01] |
| clearance | `atom_count` | +1.84% [−1.75, +7.52] | +0.12% [−0.24, +0.52] |
| clearance | `null_random` | +0.11% [−1.38, +1.59] | +0.21% [+0.04, +0.42]\* |

Counting only the descriptor rows: **multi-task wins 7 of 10 on the point estimate with 2 of 10 CIs
excluding zero; TTT wins 3 of 10 with 6 of 10 excluding zero.** The multi-task intervals are 3–28×
wider (median 6×). An earlier version of this file said 8 of 10 for TTT and 4–10× on the widths;
both were computed against the 3-seed TTT column and are corrected above.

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

## 3b. The null arm: it is the descriptor, not the second objective

Multi-task training's point estimates being negative is not by itself evidence that cLogP carries
chemical information into the trunk. Adding *any* second objective changes the optimization — it is a
regularizer, it perturbs the effective learning rate, it changes what early stopping sees. So the
`null_random` arm asks the counterfactual directly: train jointly on a target that is pure noise.

Pooled across all five endpoints, each cell normalized by its own probe baseline:

| training objective | joint − probe | paired vs `null_random` |
|---|---|---|
| `clogp` | −0.98% [−2.40, +0.48] | −1.15% [−2.62, +0.25] |
| `atom_count` | −0.89% [−2.30, +0.80] | −1.33% [−2.57, +0.07] |
| `null_random` | **+0.38% [−0.55, +1.29]** | — |

**An information-free training target does nothing** — its interval is the tightest of the three and
sits on zero. So the descriptor arms' negative point estimates are not the regularization any second
objective would supply. The paired contrast (same endpoint, split, encoder and seed; both joint
models start from the same initialization, so the difference is only which loss was added) puts the
descriptors ~1.2% below the null, in the right direction, with intervals that still touch zero.

Two things follow. The multi-task effect, whatever its size, is **attributable to the descriptor**
rather than to having a second head — which is the same conclusion the TTT arm reaches by a
completely different route. And on lipophilicity the null objective is significantly *harmful*
(+2.00% [+0.52, +3.57]; the §2 table reads +1.96% because it normalizes by the endpoint's mean
baseline rather than per cell), the training-time echo of the over-adaptation result in
`docs/05_tier3_results.md`: a meaningless auxiliary objective is not free at training time either.

**Caveat on normalization.** Pooling across endpoints whose absolute MAE differs ~2× requires
normalizing each cell by its own baseline first. Dividing a pooled absolute mean by a pooled baseline
instead moves `atom_count` from −0.89% [−2.30, +0.80] to −1.88% [−3.67, −0.23] and flips it to
"significant" — an artifact of weighting toward the highest-error endpoint, not a finding.
`scripts/paper/build_artifacts.py::_joint_numbers` does the per-cell normalization.

## 4. What this does and does not do to the paper's claim

**Does not touch the headline.** The central result — the oracle ceiling is flat across endpoints
while computable-aux capture collapses — is measured entirely within the TTT arm, where the pairing
holds and the intervals are tight. Nothing here moves it.

**Does forbid a recommendation.** The paper cannot say "use TTT rather than multi-task training",
and should not imply it. What it can say is narrower and still useful: TTT's benefit is small,
reliably measurable, and bounded by a quantity computable in advance — and that the obvious cheaper
alternative is *unresolved at practical sample sizes*, which is itself a reason to be sceptical of
any TTT paper that reports a multi-task baseline from three seeds without an interval.

**Does strengthen the central mechanism.** §3b shows the multi-task effect tracks the *descriptor*
and not the presence of a second objective. The TTT arm reaches the same conclusion via the
oracle-referenced capture law. Two independent routes to "the auxiliary target is the lever, not the
adaptation machinery" is worth more than either alone.

**Adds a methodological note worth a paragraph.** Comparing TTT to *no adaptation* is cheap because
it is paired. Comparing TTT to *any retraining baseline* is expensive because it is not. A field that
reports the first and asserts the second is over-claiming, and the arithmetic above says by how much.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=0 uv run auxalign joint experiments/configs/exploratory/joint/joint_baseline.yaml \
    --check-against results/phase3_ttt.jsonl
CUDA_VISIBLE_DEVICES=0 uv run auxalign joint experiments/configs/exploratory/joint/joint_null_control.yaml \
    --check-against results/phase3_ttt.jsonl        # the null arm; appends to the same file
uv run python scripts/paper/build_artifacts.py      # regenerates every number quoted above
```
