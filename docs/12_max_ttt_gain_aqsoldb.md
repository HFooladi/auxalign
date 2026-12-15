# How much can test-time training recover on AqSolDB with cLogP?

**Status: about 12–15% of MAE, confirmed on trunks the search never saw — but only with joint
training, and not under the transplant condition.** (2026-09-17. One endpoint, one aux task, MLP
only, everything else swept; 36,144 cells over 1,318 trunks, 0 skips, 0 errors.)

Headline, Stage B, seeds 5–9, all five splits, 25 trunks:

> **(1,3) joint λ=10, instance TTT, K=30, lr=1e-3, trunk only — G_self +14.87% [+12.01, +17.60]**
> G_prod +14.95% [+11.14, +18.21] · G_best_no_ttt +8.98% [+5.53, +12.19] · frac_helped 0.65 ·
> harm/benefit 0.78 · positive on every split · `null_random` at the same setting negative on every
> split.

For scale, today's recipe (probe, (2,0), instance K=10 lr=1e-3) on the same seeds and splits reads
**+2.13% [+1.51, +2.83]**, consistent with `docs/10`'s 2.42% (shifted splits, MLP and D-MPNN
pooled).

Sources: `results/sun_aqsoldb_max.jsonl` (Stage A) and `results/sun_aqsoldb_confirm.jsonl`
(Stage B), each with `_bins` and `_curves` siblings. `curation=v1`, `featurizer=morgan`, hidden 512,
60 epochs, patience 12, instance cap 256.

## 0. The question, and how the answer is kept honest

"What is the maximum gain?" is the question most likely to be answered wrongly, because the maximum
over a large grid is the maximum of a noise distribution. Four things guard against that.

**Three gains, because "gain over the baseline" is three different questions.**

| name | compares post-TTT MAE against | answers |
|---|---|---|
| **G_self** | that cell's own un-adapted prediction | how much does TTT recover? (ranking metric for this doc) |
| G_prod | today's production model — probe, (2,0) — un-adapted, same (split, seed) | how much better is the whole recipe than what ships? |
| G_best_no_ttt | the lowest base MAE anywhere in the grid, same (split, seed) | does adapting beat simply picking a better model and not adapting? |

All positive = better, as % of the denominator. §7 shows why G_self alone can mislead.

**The floor runs through the identical argmax.** `null_random` carries no information. Whatever its
best cell reads is the selection bias, measured rather than assumed.

**Screen, then confirm on fresh seeds.** The winner was chosen in Stage A and re-measured in Stage B
on trunks that had no part in choosing it.

**Divergence is excluded by the pre-declared rule** (`stats.pooled.divergent`, `delta_mae >
base_mae`) and counted: 51 of 18,144 cells in Stage A, 59 of 18,000 in Stage B. 107 of the 110 are
`null_random`; all 110 are at lr=1e-2, 104 of them at K=30. Every CI below is a 95% bootstrap
clustered by trunk (`stats.pooled._trunk_key`, which under `joint` now separates the per-objective
trunks — `2a1f050`).

| | Stage A — screen | Stage B — confirm |
|---|---|---|
| config | `sun_aqsoldb_health.yaml` → `sun_aqsoldb_max.yaml` | `sun_aqsoldb_confirm.yaml` |
| seeds | 0, 1, 2 | **5, 6, 7, 8, 9** |
| splits | random, scaffold, umap | random, scaffold, umap, **mw, logp** |
| architectures | (4,0) (3,1) (2,2) (1,3) (3,0) (2,0) (1,0) | (1,3) (3,0) (3,1) (2,2) (2,0) |
| regime / λ | probe; joint λ ∈ {0.1, 0.3, 1, 3, 10} | probe; joint λ ∈ {3, 10} |
| arms | instance | instance, **online, batch** |
| K × lr | {1,3,10,30} × {1e-4, 1e-3, 1e-2} | {10,30} × {1e-3, 1e-2} |
| adapted parameters | trunk; trunk + aux head | trunk; trunk + aux head |
| aux | clogp, null_random | clogp, null_random |
| cells / trunks | 18,144 / 693 | 18,000 / 625 |

Stage B's grid is the smallest cross-product covering 18 of Stage A's top 20 by G_self, plus the
(2,0) anchor. The dropped values were dominated in Stage A (§6).

## 1. What was already known

- **`sun_weights`** (aqsoldb and ld50, (2,0), K=10): cLogP's TTT recovery rises monotonically with λ,
  from probe +1.32% to λ=10 +6.20% of the cell's own base. Joint training with a *random* target
  costs post-TTT MAE in proportion to λ (+1.95%* at 0.3, +5.38%* at 10, pooled over both endpoints).
  Raising patience from 12 to 60 changed essentially nothing. (`results/sun_weights_report.txt`)
- **`sun_split_mlp`** (five endpoints, λ=0.3, K=10): no architecture beat the (2,0) anchor with a CI
  excluding zero. Joint training alone moved post-TTT MAE by −1.44% [−2.28, −0.55]*; the split alone
  by −0.78% (n.s.). Sun et al.'s own test-blind split-selection rule picked the best split on 0/5
  endpoints under probe and 1/5 under joint. (`results/sun_split_mlp_report.txt`)

Both pinned K=10, lr=1e-3 and trunk-only adaptation. This study frees all three.

## 2. The trunks are trained — and the train curve alone could not have said so

Before this study the per-epoch curve carried the *train* aux loss only. That cannot separate
learning from memorization, and the aggregate over Stage B's 500 joint trunks shows it directly:

| joint trunks, kept epoch | `clogp` (n=250) | `null_random` (n=250) |
|---|---|---|
| train aux loss, relative to epoch 0 (median) | **0.21** | **0.21** |
| val aux loss, relative to its val floor (median) | **0.19** (range 0.08–0.48) | **1.28** (range 1.00–1.44) |

On the train fold the two are identical. On the validation fold cLogP sits at a fifth of its floor
in every trunk, and the random target never gets below its floor in any. `val_loss_main` and
`val_loss_aux` now exist per epoch for exactly this reason (`5dc300e`), and
`scripts/training_health.py` is the gate that reads them.

**Both stages pass.** `aux_generalizes` is 100% for `clogp` in every setting of both stages (42 in
Stage A, 15 in Stage B) and 0% for `null_random` in every setting. In Stage A, 35 of 42 cLogP
settings passed every check and the other 7 failed in exactly one trunk of nine. Early stopping did
not cut the aux head off mid-descent.

Stage B flags every cLogP setting on something, and every flag is benign on inspection:

- **27 of 250 joint trunks:** the aux val loss at the kept epoch is slightly *above* its epoch-0
  value (13 on scaffold). In all 27 it was already at 10–39% of its floor after the first epoch,
  and 12–42% at the kept epoch. The aux task is learned within the first epoch, and early stopping —
  which reads main val MAE only — then keeps a later epoch where it has drifted up a little. Note the gate's limitation: epoch 0 is recorded *after*
  one epoch of training, so there is no untrained reference point in the curve.
- **20 of 125 probe trunks:** the ridge search picked the smallest value in `RIDGE_GRID`, 1e-8 (11 on
  `logp`). This is the "no shrinkage wanted" wall, not the noise-target wall at the top, and all 20
  heads still generalize.
- **3 probe trunks** (scaffold, seed 5): val MSE flat to three decimals while val MAE fell 1.179 →
  1.133.

## 3. The headline, per split

Stage B, the winning setting, mean of five seeds:

| split | production (2,0), no TTT | this recipe, no TTT | **this recipe + TTT** | G_self [95% CI] | `null_random`, same setting | floor's best on this split |
|---|---|---|---|---|---|---|
| random | 0.857 | 0.849 | **0.750** | **+11.64%** [+9.22, +14.16] | −4.35% | +0.29% |
| scaffold | 1.139 | 1.143 | **1.009** | **+11.70%** [+9.08, +14.14] | −8.02% | +2.10% |
| umap | 1.382 | 1.385 | **1.273** | **+9.75%** [+1.25, +16.57] | −1.37% | +3.87% |
| mw | 1.485 | 1.434 | **1.092** | **+23.86%** [+22.44, +25.49] | −0.99% | +12.39% |
| logp | 1.102 | 1.143 | **0.942** | **+17.39%** [+13.71, +20.57] | −2.22% | +4.66% |

MAE in raw log-solubility units. Joint training at this setting barely moves the base model, so
G_self and G_prod agree (+14.87% vs +14.95%) and the choice of ranking metric does not change the
headline. The last column is not a same-setting comparison: it is the best any `null_random` setting
reached on that split, and it is the bound §5 and §8 are about.

At (1,3) TTT adapts only the input projection — `n_trunk_params` 1,049,088 — while the aux head is a
three-block branch of 788,481 parameters.

## 4. It replicates

120 settings were run in both stages. On the three splits they share, with no seed in common:

| | cLogP | `null_random` |
|---|---|---|
| Spearman(setting-level G_self, Stage A vs Stage B) | **+0.936** | +0.912 |
| Pearson | +0.982 | +0.801 |
| mean G_self over those 120 settings | +6.78% → +6.98% | −5.31% → −5.09% |

The floor's ranking reproduces too — which settings do damage is systematic — so replication alone
is not evidence of a cLogP-specific effect. The 12-point gap in the means is.

Stage A's top 8, re-measured at fresh seeds on the same three splits:

| setting (instance) | Stage A | Stage B [95% CI] | rank A → B |
|---|---|---|---|
| (3,0) joint λ=10 K=30 lr=1e-3 trunk | +13.27% | **+12.29%** [+9.03, +15.39] | 1 → 4 |
| (1,3) joint λ=10 K=30 lr=1e-3 trunk | +13.11% | +11.03% [+7.97, +13.65] | 2 → 25 |
| (3,0) joint λ=10 K=30 lr=1e-3 trunk+aux head | +12.81% | +11.99% [+9.18, +14.87] | 3 → 8 |
| (3,0) joint λ=10 K=10 lr=1e-2 trunk+aux head | +12.81% | +11.86% [+8.95, +14.65] | 4 → 11 |
| (3,1) joint λ=10 K=30 lr=1e-3 trunk | +12.80% | +12.68% [+9.74, +15.58] | 5 → 3 |
| (1,3) joint λ=10 K=10 lr=1e-2 trunk | +12.58% | +9.82% [+6.20, +12.92] | 6 → 50 |
| (2,2) joint λ=3 K=30 lr=1e-3 trunk | +12.57% | +12.02% [+8.93, +14.93] | 7 → 7 |
| (1,3) joint λ=10 K=10 lr=1e-2 trunk+aux head | +12.54% | +10.38% [+7.50, +12.74] | 8 → 37 |

**The winner's curse is about one point** (+13.27% → +12.29%), and every one of the eight stays
clearly positive. **The best setting, however, is not identifiable — only the best region.** The top
10 of the two stages share 5 settings, and Stage B's #1 on these three splits, (3,1) λ=10 K=10
lr=1e-2 trunk+aux head at +13.15%, was #14 in Stage A. The headline setting in §3 is #1 over *five*
splits because of its `mw` and `logp` results; on the three splits Stage A screened it ranks 25th.
Read the headline as "this region reaches ~12% on the original splits and more on the property
splits", not as "(1,3) is the architecture".

## 5. The floor bounds the selection bias

Best setting under each metric, each aux task ranked independently:

| | cLogP, Stage A | floor, Stage A | cLogP, Stage B | floor, Stage B |
|---|---|---|---|---|
| G_self | +13.27% [+9.34, +16.71] | +0.31% [−0.13, +0.83] | +14.87% [+12.01, +17.60] | +1.81% [−0.27, +3.84] |
| G_prod | +13.09% [+9.04, +16.66] | +0.81% [−0.36, +1.82] | +15.25% [+11.96, +18.27] | **+2.77% [+0.55, +5.05]** |
| G_best_no_ttt | +8.77% [+4.29, +12.76] | **−4.10% [−5.81, −2.36]** | +9.19% [+5.61, +12.46] | **−4.17% [−6.62, −2.02]** |

Under the strictest metric the floor is **significantly negative** in both stages: adapting on noise
never beats just picking a better architecture. cLogP beats it by about 9 points.

The floor's G_prod best in Stage B excludes zero, which Stage A's did not, and the cause is the new
splits. Its G_prod-best setting (probe (1,3), online, K=30, lr=1e-2) gains +8.2% on `mw` and +7.9%
on `logp` while sitting between −1.5% and +0.5% on the other three. On `mw` in particular some `null_random` settings reach +12.4% — so part of what is
*achievable* on `mw` is not cLogP-specific, even though the floor at the headline setting is −0.99%
there.

## 6. What moves the gain

Paired comparisons, same trunk and everything else matched, in G_self points. Stage B unless marked.

**Joint training is the lever.** Best probe setting +5.71% [+4.16, +7.41] (Stage A: +5.48% [+3.26,
+7.71]); best joint +14.87% [+12.01, +17.60]. Averaged over its instance cells, joint training moves
the base MAE by only −0.60% (λ=3) and +0.30% (λ=10) against production. So the gain is not TTT
repairing damage done by joint training: the jointly trained trunk starts where production does and
adapts far better.

**λ between 3 and 10 does not matter.** λ=10 − λ=3: +0.51 [−0.07, +1.07]. Stage A's smaller weights
(0.1–1) were all below this plateau.

**The step budget matters, and K and lr trade off.**

| | effect |
|---|---|
| Stage A, vs K=10 | K=1 −3.94 · K=3 −2.32 · K=30 **+1.54** |
| Stage A, vs lr=1e-3 | lr=1e-4 −2.61 · lr=1e-2 **+2.05** |
| Stage B, K=30 − K=10 at lr=1e-3 | **+2.83** [+2.60, +3.07], 89% of pairs |
| Stage B, K=30 − K=10 at lr=1e-2 | **−1.16** [−1.53, −0.80] |

At the headline setting: lr=1e-3 goes K=10 +7.28% → K=30 **+14.87%**; lr=1e-2 goes K=10 +12.51% →
K=30 +10.67%. The large-lr, many-step corner overshoots, and it is where noise TTT blows up (104 of
the 110 divergent cells).

**Instance beats the other arms — on jointly trained trunks only.**

| | all | probe | joint |
|---|---|---|---|
| online − instance | −2.18 [−2.53, −1.82] | −0.59 [−1.25, +0.01] | **−2.98** [−3.36, −2.57] |
| batch − instance | −4.08 [−4.64, −3.51] | +0.11 [−0.63, +0.81] | **−6.17** [−6.77, −5.58] |

Under probe the three arms tie here. That does **not** reproduce `docs/10` §9, which measured
instance beating batch 2–3× under probe — but at K=10, lr=1e-3 only, where this comparison pools
K ∈ {10, 30} and lr ∈ {1e-3, 1e-2}. Whether the probe gap closes with a larger step budget was not
isolated. Under joint the instance advantage is large and unambiguous.

**Adapting the aux head too never reliably helps.** Stage A, all seeds: −0.24 [−0.30, −0.18], better
in 11% of 4,536 pairs. Stage B: −1.47 [−1.91, −1.01] overall — **online −3.22, batch −1.67, instance
+0.49 [−0.12, +1.14]**. For instance TTT in the strong settings it is a tie; everywhere else it
costs. The plausible mechanism is that the head absorbs the aux gradient without moving the trunk,
and only the trunk changes the main prediction. The two options are not comparable in size across
architectures — 513 head parameters at (2,0), 787k at (1,3) — so this is a statement about the
recipe, not about a matched parameter budget.

**Architecture is second order once training is joint.**

| architecture | best G_self, joint | best G_prod, joint | best G_self, probe |
|---|---|---|---|
| (1,3) | +14.87% | +15.25% | +5.44% |
| (3,0) | +14.31% | +13.72% | +4.71% |
| (2,2) | +13.71% | +14.32% | **+5.67%** |
| (3,1) | +13.32% | +14.00% | +4.51% |
| (2,0) — production shape | **+13.21%** [+11.36, +14.91] | +11.80% | +2.90% |

(Instance arm.) Under joint the whole spread is 1.7 points of G_self, inside every interval.

Under probe the diagonal architectures (+4.5% to +5.7%) roughly double (2,0)'s +2.90%, but (2,0)
is also a shallower network, so that contrast mixes depth with the split. Along the diagonal itself
the comparison is cleaner than it looks: **(4,0) (3,1) (2,2) (1,3) are effectively the same main
network under probe.** The main path is the same stack of Linear–ReLU–Dropout blocks however it is
partitioned, and `train_model` reseeds before training, so their base MAEs agree to about 1e-3
(Stage B, random seed 5: 0.83546 / 0.83546 / 0.83546). Under probe, moving the split changes only
*which layers TTT adapts* and *where the aux head branches* — not the model being adapted.

## 7. G_self can crown a setting that ends up behind where it started

G_self divides by the cell's own base, so it rewards large recoveries — which a worse base model has
more room for. In Stage A the G_self winner and the G_prod winner differ, and per split:

| Stage A, joint λ=10 K=30 lr=1e-3 trunk | G_self (pooled) | G_prod random | G_prod scaffold | G_prod umap |
|---|---|---|---|---|
| (3,0) — G_self winner | +13.27% | +13.14% | +15.99% | **+2.14%** |
| (1,3) — G_prod and G_best winner | +13.11% | +16.70% | +15.91% | +6.65% |

On seed 0 alone the Stage-A G_self argmax at the time, (3,1), ended **1.74% behind the un-adapted
production model on umap** while its pooled row read +16.5%. Pooling hid it. `scripts/max_gain.py`
therefore prints per-split G_prod on the same line as the ranking and flags any negative split.

At Stage B's headline the three metrics agree, so this does not change the answer here. It will
matter on any endpoint where joint training hurts the base model.

## 8. Where it is fragile

**The most distant umap folds.** umap's seed changes which clusters are held out, and two of the five
held out the hardest ones:

| umap seed | production base MAE | test_mean_sim | headline G_self |
|---|---|---|---|
| 5 | 1.365 | 0.340 | +17.09% |
| 6 | **1.597** | **0.303** | **−5.20%** |
| 7 | 1.255 | 0.388 | +16.84% |
| 8 | **1.696** | **0.320** | **+5.03%** |
| 9 | 0.997 | 0.372 | +14.99% |

The benefit collapses exactly on the least similar, highest-error folds. High error alone does not
predict it — `mw` has the highest production MAE of the five splits and the largest gain — but under
the most extreme cluster shift the recipe is unreliable, which is why umap's interval is
[+1.25, +16.57].

**The property splits' floor is loose** (§5). The `mw` and `logp` gains are real at the headline
setting, but some noise-TTT settings also gain there, so those two numbers carry less information
about cLogP than the others.

## 9. Claims revised during the study

Recorded so they are not reintroduced.

- **"The split point is the biggest architecture effect"** (said after Stage A) was overstated. It
  rested on (1,0) → (1,3), +6.22% → +13.09% in G_prod — a comparison against a one-layer model.
  Against the production shape under joint training the split adds 1.7 points of G_self, within
  noise (§6).
- **"Adapting the aux head is mildly harmful"** holds for online and batch, and on Stage A's full grid
  including the weak step budgets. For instance TTT in the strong settings it is a tie.
- **"λ=10 damages the base model"** came from the floor's G_prod falling across λ in Stage A (which
  mixes base damage with noise-TTT damage) and from single-split cLogP reads. Averaged over splits,
  cLogP joint training at λ=10 moves base MAE by +0.3% (§6).
- The first interim reading pooled G_self across splits and reported a setting that was negative
  on umap as the winner (§7).

## 10. What this does not establish

- **It is not the transplant result.** `CLAUDE.md` puts headlines at `trained_with_aux=False`, since
  MolTTT and BindTTT adapt an already-trained model. The +14.87% requires training with cLogP from
  the start. The transplant answer is probe: **+5.71% [+4.16, +7.41]** at best, against +2.13% for
  today's recipe. Both are worth reporting; they are different claims.
- **The setting was chosen on test outcomes.** Stage B removes the selection bias for *this*
  setting, but a deployer choosing a setting on a new endpoint has no test labels. No
  validation-only rule was tested here, and `sun_split_mlp` found Sun et al.'s test-blind rule
  choosing the right split on 0–1 of 5 endpoints.
- **The maximum may lie just outside the grid.** At lr=1e-3 the gain doubles from K=10 to K=30 and is
  still rising at the grid's edge; K between 30 and 100 at lr=1e-3 was not run. +14.87% is a lower
  bound on what this recipe reaches.
- **One endpoint, one aux task, one encoder.** aqsoldb is cLogP's strongest endpoint (|corr| 0.72),
  and `docs/10` §2 shows capture falls with that correlation. Nothing here says the same numbers
  appear on lipophilicity, or at all for D-MPNN or GINE.
- **No ceiling in this grid.** `oracle_label` was left out to save compute, so there is no capture
  ratio. `results/phase3_ttt_oracles.jsonl` has it only at the production architecture, under
  probe.
- **Seeds.** Stage A screens at 3; Stage B confirms at 5, meeting `CLAUDE.md`'s headline bar. The
  umap interval shows 5 is still thin for the most shifted split.

## 11. The same selection on the validation fold (2026-11-17)

Everything above chose the recipe on test-fold gains. `SunSpec.eval_fold: val` scores the
adaptation on the validation fold of the same trained models, and `sun_aqsoldb_val_grid` +
`sun_aqsoldb_val_recipe` repeat every AqSolDB setting the paper measures on the test fold
(5,220 distinct cells, cLogP, whole fold, no main-head refit). All 5,220 are the same trained
models as their test-fold twins (`best_epoch`, `n_epochs`, `aux_loss_val`, `aux_loss_train`,
`val_mae` identical); no cell diverges on either fold.

Over the 348 settings, seeds 0-2, three splits:

- Spearman(validation gain, test gain) = **+0.96** (+0.92 to +0.98 across seed/split scopes).
- Regime, arm, K, learning rate and adapted set are chosen identically on both folds.
- The validation-best setting is joint, split point **(2,0)**, **lambda 10**, instance, K=30,
  lr 1e-3, trunk: +14.88% on validation against +13.63% for the paper recipe (rank 25 of 348).
- On the headline scope (shifted splits, seeds 0-4) it gives **+11.95%** on the AqSolDB test
  folds against +10.88%: paired difference +1.07 points, 95% CI [+0.23, +1.87].
- On all nine endpoints the verdict (gain CI excludes zero or not) is the same under both
  recipes on eight; HLM-AZ goes from +0.59% [-2.28, +3.15] to +2.79% [+0.26, +4.93].

So the paper keeps its recipe and reports this as a robustness check (Additional file 1,
`tab:si:valsel`, `tab:si:valsel_nine`). The validation fold also decides early stopping, so its
gains are not independent of the kept epoch; they run about two points above the test gains.

    RUN=.venv/bin/auxalign ./scripts/run_val_selection.sh          # ~3.5 h wall, four GPUs
    RUN=.venv/bin/auxalign ./scripts/run_val_selection.sh --merge

## Reproduce

```bash
# Stage A (read the health gate between the two passes)
uv run auxalign sun experiments/configs/exploratory/sun/sun_aqsoldb_health.yaml
uv run python scripts/training_health.py results/sun_aqsoldb_max
./scripts/run_sun_aqsoldb_max.sh && ./scripts/run_sun_aqsoldb_max.sh --merge

# Stage B
./scripts/run_sun_aqsoldb_confirm.sh           # tmux; --status to check, never `tmux ls`
./scripts/run_sun_aqsoldb_confirm.sh --merge
uv run python scripts/training_health.py results/sun_aqsoldb_confirm
uv run python scripts/max_gain.py results/sun_aqsoldb_confirm.jsonl --top 12
```

The replication statistic in §4:

```bash
uv run python -c "
import json, collections, numpy as np
from scipy.stats import spearmanr
from auxalign.stats.pooled import divergent
S=('depth','branch_depth','regime','aux_weight','arm','steps','lr','ttt_adapt')
def agg(p):
    d=collections.defaultdict(list)
    for l in open(p):
        r=json.loads(l)
        if r['aux']=='clogp' and r['split'] in ('random','scaffold','umap') and not divergent(r):
            d[tuple(r[k] for k in S)].append(-100*r['delta_mae']/r['base_mae'])
    return {k:np.mean(v) for k,v in d.items()}
a,b=agg('results/sun_aqsoldb_max.jsonl'),agg('results/sun_aqsoldb_confirm.jsonl')
c=sorted(set(a)&set(b)); print(len(c), spearmanr([a[k] for k in c],[b[k] for k in c])[0])
"
```

Result files are gitignored like everything under `results/`. Any `sun_*` result file written
before `ttt_adapt` became a key field (2026-09-04) needs
`auxalign backfill <path> --field ttt_adapt --value trunk` before it loads; the copies on this host
are already migrated.
