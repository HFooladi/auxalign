# Is test-time training actually minimizing the auxiliary loss?

Every TTT claim in this project is a claim about descending an auxiliary objective and then
predicting. Nothing so far checked the first half. `aux_loss_first` and `aux_loss_last` have been on
every Phase-3 record from the start; this reads them.

Source: `results/phase3_ttt_v2.jsonl`, shifted splits, `curation=v1`.

## 1. Mostly yes — and it depends almost entirely on the step budget

Instance arm, all tasks pooled. "Decreased" counts cells where the recorded loss fell at all.

| K | lr | mean reduction | median | cells that decreased |
|---|---|---|---|---|
| 3 | 1e-4 | 1.9% | 0.9% | 87.6% |
| 10 | 1e-4 | 16.7% | 9.9% | 91.4% |
| 30 | 1e-4 | 43.8% | 42.5% | 93.1% |
| 3 | 1e-3 | 14.0% | 8.1% | 90.4% |
| **10** | **1e-3** | **47.0%** | **56.0%** | **94.4%** |
| 30 | 1e-3 | 66.4% | 92.8% | 95.7% |
| 3 | 1e-2 | **−11.1%** | +29.7% | 85.2% |
| 10 | 1e-2 | 20.0% | 50.6% | 89.7% |
| 30 | 1e-2 | 38.4% | 73.6% | 88.5% |

At the headline setting the inner loop is doing its job in 94% of cells. The `lr=1e-2, K=3` row is
the signature of divergence rather than of a small effect: the **median** cell reduces the loss by
29.7% while the **mean** is −11.1%, so a minority of cells increase it without bound.

The batch arm minimizes far less at the same budget — mean 19.3% against 47.0%, decreasing in 88.4%
of cells against 94.4% — which is expected: one step on a whole fold moves each molecule less than
one step on that molecule alone.

## 2. The ladder splits in two, and the split is not the one the tiers describe

Headline cell (instance, K=10, lr=1e-3):

| aux task | aux-loss reduction | cells that decreased | MAE reduction |
|---|---|---|---|
| `rotb` | 77.7% | 100% | +0.34% |
| `hbd` | 76.8% | 100% | +4.10% |
| `mw` | 75.4% | 100% | +0.71% |
| `clogp` | 75.1% | 100% | +0.79% |
| `delaney4` | 74.7% | 100% | +0.99% |
| `hba` | 72.3% | 100% | +0.82% |
| `tpsa` | 72.1% | 100% | +4.93% |
| `atom_count` | 51.4% | 100% | +0.99% |
| `rdkit2d_pca8` | 50.5% | 100% | +0.45% |
| `contrastive` | 17.4% | 90% | −0.07% |
| `denoise_feat` | 11.1% | **64%** | −0.07% |
| `ecfp1024` | 5.5% | 100% | +0.29% |
| **`oracle_residual`** | **4.6%** | 87% | −6.99% |
| `ecfp2048` | 3.1% | 100% | +0.23% |
| `null_random` | 2.5% | 82% | −0.38% |

**Scalar-target tasks are genuinely optimized; nothing else is.** The seven scalar descriptors all
reduce their loss by 72–78% in 100% of cells. The high-dimensional targets (`ecfp1024`, `ecfp2048`),
the self-supervised objectives and the two label-derived controls move by 2–17%, and `denoise_feat`
fails to decrease at all in more than a third of cells.

**This changes how the SSL nulls should be read.** `docs/02` and the paper report that
self-supervised objectives sit at zero, and treat that as evidence about alignment. Part of it is
simply that ten SGD steps do not move those objectives: an objective whose loss falls 11% has not
been given the chance to help or harm. The honest claim is "no effect under this step budget", which
the paper already says of the oracle and does not yet say of Tier C.

> **RESOLVED 2026-11-30 -- the hedge above can be retired.** `docs/24` found the mechanism and then
> removed the confound. The mechanism: `AuxTask.loss` is `((z_hat - z) ** 2).mean()`, a mean over
> OUTPUT DIMENSIONS as well as the batch, so a d-dimensional target's gradient is divided by d
> (`ecfp1024` -> `ecfp2048` halves the norm for exactly a 2x change in d). Under
> `TTTConfig.grad_clip = 1.0` those tasks are sub-clip and take steps of `lr * ||g||`, 2-7x
> shorter than the scalar descriptors -- which is exactly the "step budget" this paragraph
> suspected. The removal: total movement is `K * lr * min(||g||, clip)` and the recorded lr x K
> grid already spans it, so matched-budget rows exist without a new run. At budget ~0.010-0.021
> `clogp` returns +0.82% while `denoise_feat` returns -1.30% and `ecfp2048` +0.51%; given more
> budget the SSL objectives HARM (`denoise_feat` -9.19%). And `contrastive` on the MLP has a step
> multiplier of 1.00 -- never under-stepped -- and still returns +0.144%. So the Tier-C nulls are
> not an artifact of the step budget, and 3's conclusion stands unqualified.
> `docs/24` 2a and 6; `scripts/exploratory/gradient_norm_analysis.py` 2 and 8.

## 3. Reducing it more does not generally help more — except for the oracle

Spearman within task, so task identity cannot drive it:

| aux task | ρ(aux-loss reduction, MAE reduction) | p |
|---|---|---|
| **`oracle_residual`** | **+0.731** | <1e-4 |
| `denoise_feat` | +0.252 | 0.006 |
| `mw` | +0.180 | 0.011 |
| `atom_count` | +0.169 | 0.017 |
| `clogp` | **−0.189** | 0.007 |
| everything else | −0.20 to +0.11 | n.s. |

For the one task carrying perfect information, how much the loss falls is very nearly a sufficient
statistic for how much the error falls — ρ = +0.731. Its problem, established in `docs/10`, is that
the loss almost never falls: 4.6%.

For the deployable descriptors the relationship is absent or **negative**: on `clogp`, cells that
minimize the auxiliary loss harder improve *less*. That is the mechanistic argument for why the
selection criterion in this project is gradient **alignment** rather than auxiliary-loss reduction.
Minimizing an unaligned objective is not merely useless, it is mildly counterproductive, and no
amount of optimizing it converts into main-task benefit.

## 4. A measurement gap in the record

`_inner_loop` appends the loss **before** each step, so K steps produce K values covering states
0…K−1 and the final state's loss is never recorded. Two consequences:

- Every reduction above is understated by one step.
- **K=1 is unmeasurable as recorded**: one entry, so `aux_loss_first == aux_loss_last` and the
  reduction reads exactly 0.0% in every cell. That is an artifact, not a finding, and the K=1 rows
  of §1 should not be read as "one step does nothing".

Appending the loss once more after the loop would close it. That changes the record schema, so it
is noted rather than done.

## Reproduce

```bash
uv run python -c "
import json,collections,numpy as np
d=collections.defaultdict(list)
for l in open('results/phase3_ttt_v2.jsonl'):
    r=json.loads(l)
    if r.get('skip_reason') or r['split'] not in ('scaffold','umap','mw','logp'): continue
    if r['arm']!='instance' or r['steps']!=10 or r['lr']!=1e-3: continue
    f,la=r['aux_loss_first'],r['aux_loss_last']
    if f and np.isfinite(f) and np.isfinite(la) and f>0: d[r['aux']].append(100*(1-la/f))
for a,v in sorted(d.items(), key=lambda kv:-np.mean(kv[1])):
    print(f'{a:17} {np.mean(v):6.1f}%  decreased {100*np.mean(np.array(v)>0):5.0f}%  n={len(v)}')
"
```
