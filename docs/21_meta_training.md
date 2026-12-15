# A third training regime: `meta`

## 1. Why this exists

`probe` and `joint` both produce a model that is then adapted at test time, and neither one ever
*rehearses* the adaptation. Test-time training takes $K$ gradient steps on the auxiliary loss and
then predicts; nothing in training ever asked the encoder to be **adaptable**.

`docs/20` §10 is what makes this the next question rather than a general idea. Scored against the
paper's own Figure 10, the cLogP gradient's alignment with the main-task gradient is **present but
not consistently signed**: magnitude 2.0–5.3× the `null_random` floor measured on the same trunks,
while the *signed* fold-level mean collapses to +0.0078 at the graph encoder's selected readout
because only 70% of folds point the same way. Joint training has no mechanism that could fix a
sign; a meta objective does, because it optimizes the quantity that the sign is a proxy for.

Two further reasons, both already in the repository:

- `references.bib` cites `sun2023mttt` ("Learning to (Learn at Test Time)") and `shen2025drugtta`
  ("Multi-task **Meta-Auxiliary** Learning"), the latter annotated in our own comment as *"the
  closest published work to this paper's setting"*. We cite meta-TTT as related work and have never
  measured it.
- `../MolTTT` has a working implementation to copy-port, plus a 10-fold screen in which meta beat
  joint on the TTT delta (−0.097 against −0.048 mean ΔMAE, 7/10 folds helped against 5/10).

## 2. The evidence base: what the Sun papers actually do

Read from the PDFs. Every quotation below is verbatim.

**Sun et al. 2020 — the paper our Algorithm 1 follows — does NOT meta-train.** It is joint
training:

> "Training is done in the fashion of multi-task learning (Caruana, 1997); the model is trained on
> both tasks on the same data drawn from P. Losses for both tasks are added together, and gradients
> are taken for the collection of all parameters."

Its test-time loop is ten gradient steps, SGD, "the learning rate set to that of the last epoch
during training, which is 0.001", "weight decay and momentum to zero", updating the shared feature
extractor only. MAML appears once, in the one-shot related work, as a direction *not* taken:

> "Our update rule can be viewed as performing one-shot self-supervised learning and can
> potentially be improved by progress in one-shot learning."

**Sun et al. 2023 (MTTT) is that direction taken**, and its objective is the one implemented here:

> "Here we take the more principled approach of **directly optimizing the final prediction loss on
> the main task after $T$ steps of TTT**."

| | MTTT, verbatim | ours |
|---|---|---|
| outer loss | Eq. 5: $\mathcal{L}_1 = \mathcal{L}\big(h\circ f(\psi(X); W_0 - \eta\nabla\ell(W_0;X)), y\big)$ | the same shape |
| granularity | "the outer loop calculates $\mathcal{L}_T$ **individually for each labeled training instance** $X$" | per molecule |
| gradient order | "Calculating $\nabla\mathcal{L}$ requires **taking gradients through** $\nabla\ell(W_t;X)$" | second order |
| what is learned | $\theta=(\theta_g,\theta_h,\theta_\phi,\theta_\psi,W_0)$ — including the inner loop's start | trunk + both heads |
| inner optimizer | plain GD, $\eta=1$ fixed, $T=4$ best | plain GD, $\eta$ and $K$ from the spec |
| $T=0$ | "learning to learn **collapses to regular (non-meta) learning**" | a bitwise test (§5) |

**The one asymmetry, and it is not small.** MTTT obtains $n$ "units of learning" per instance by
tokenizing it (196 image patches); Sun 2020 obtains them by augmenting the single test image into a
batch. We obtain **exactly one** — the molecule, with one scalar cLogP target — so our inner loss
is a single-sample MSE. That is already what `instance_ttt` does, so the inner loop needs no
invention, but our inner gradient is strictly noisier than either paper's. It is registered as a
risk in §6 rather than available as a post-hoc explanation.

MTTT also *learns the self-supervised task* ($\theta_g,\theta_\phi$ parameterize it). We do not:
cLogP is fixed, because the $|r(\text{cLogP},y)|$ dose-response axis is the paper's whole design.
What our outer loop can shape is the auxiliary **head**, the analogue of $\theta_g$ — which is
exactly why second order is not optional here (§3).

### Correction, 2026-11-26: MTTT is the wrong anchor, and `docs/22` has the right ones

Every quotation above is accurate and stands. The *framing* — MTTT as the matured form of Sun 2020,
and therefore as this arm's reference point — does not, and the full literature review in
`docs/22` is what corrected it:

- **MTTT never compares against non-meta TTT.** There is no such baseline in any of its tables, so
  it is not evidence that meta-training beats joint training for test-time adaptation. MTTT-MLP
  (74.6) sits *below* plain self-attention (76.5) on its own ImageNet-from-patches benchmark.
- **It is a sequence-modelling paper.** The inner "dataset" is one image's $n=196$ patch tokens,
  and the contribution is TTT used as a layer in place of attention — in-context learning, not
  distribution-shift adaptation.
- **The sentence above about the learned task is the load-bearing one**, and §7 draws the
  consequence that was missing here: because MTTT's auxiliary task is free, an auxiliary head that
  drifts off its target costs MTTT nothing. With a fixed target it costs us directly.
- **The comparable papers are MT3 (AISTATS'22), Point-TTA (ICCV'23) and Drug-TTA (ICML'25)** — the
  last being `shen2025drugtta`, which `references.bib` already calls the closest published work to
  this paper's setting. All three keep a direct auxiliary gradient on the auxiliary parameters, and
  **MT3 carries $\gamma = 0.1$ on exactly our $\lambda$ term** for exactly the reason §7 measured.
  6 of the 7 papers in `docs/22` §1 do this; MTTT is the only exception, for the reason just given.

## 3. Ported from MolTTT, with five declared divergences

`src/auxalign/meta.py` carries the port header. `../MolTTT/molttt/core/meta_objective.py`
(`MetaLearningObjective`) supplied the structure: `torch.func.functional_call`, a plain dict of
adapted tensors, `create_graph=not first_order` as the single order switch, and its `(B,1)`-vs-`(B,)`
squeeze guard. Four of its recorded gotchas are real; three of its choices are not copied.

1. **Second order is the default** (MolTTT ships first order). Measured here before the module was
   written: under first order the auxiliary head's gradient is not small, it is **`None`** — in
   both the vmapped and the reference path. MolTTT patched around this with a pre-adaptation
   auxiliary term at $\lambda=0.1$; their own test pins the behaviour. For us the head is the
   *only* component the outer loop can shape, so starving it removes the point. First order stays
   available, and `MetaConfig`/`SunSpec` refuse it at $\lambda=0$.
2. **Dropout is off in the inner loop and left alone in the outer forward.** MolTTT pins only its
   Performer omegas and leaves dropout live throughout, while its own test-time loop disables it.
   The inner loop must be dropout-free: $K$ steps under $K$ different masks are mutually
   inconsistent, and the loop being rehearsed is dropout-free. The *outer* forward keeps the
   model's dropout, which is the half that matters for the comparison this regime exists to make —
   disabling it throughout would have trained `meta` without the MLP's 0.25 dropout while `joint`
   trains with it, so every difference would carry a regularization confound. It also makes $K=0$
   collapse to `joint` exactly. Implemented as two vmapped stages so the two can differ.
3. **Plain gradient descent in the inner loop**, $p \leftarrow p - \eta g$ — MTTT's choice and
   MolTTT's. This is a **declared mismatch** with our test-time loop, which uses SGD momentum 0.9
   and `clip_grad_norm_` at 1.0: momentum carries state and clipping is in-place, so neither is
   differentiable. MolTTT's screen is the evidence that the mismatch matters: the same checkpoints
   scored −0.097 mean ΔMAE evaluated with the inner loop they were trained for and **+0.039** — net
   harmful — with a different one. Hence `meta_steps` and `meta_lr` on every row, and the default
   that they *follow* the test-time values so the matched cell is what a plain run produces.
4. **Early stopping is unchanged** — main-task validation MAE on the un-adapted model, as in the
   other two regimes, so Table S2's criterion row stays true for all three. MolTTT's meta runs
   stopped at epoch 4–20 of 500 and carried the worst baseline MAE of its ten arms. **Measured
   here, it does not reproduce** (§5).
5. **Restricted to `scalar_mse` auxiliary tasks.** The inner loop needs the trunk called
   *functionally*, at parameters that are not the module's own, which bypasses `task.loss`. The
   restriction is also correct rather than merely convenient: Tier-C/D tasks draw fresh noise
   inside `loss()`, which would give the $K$ inner steps $K$ different targets — divergence 2's
   hazard in its sharpest form.

## 4. The design, in the paper's vocabulary

`sections/02-methods.tex` Table `tab:regimes` is "The two training regimes", with columns *Stage /
Parameters updated / Loss minimized*. `meta` is a third row and nothing more exotic:

| Regime | Stage | Parameters updated | Loss minimized |
|---|---|---|---|
| **Meta** | inner, $\times K$, per molecule, discarded | $\theta_{\mathrm{enc}}'$ | $\mathcal{L}_{\mathrm{aux}}\big(a_{\theta_{\mathrm{aux}}}(f_{\theta_{\mathrm{enc}}'}(x)), z(x)\big)$ |
| | outer | $\theta_{\mathrm{enc}}, \theta_{\mathrm{main}}, \theta_{\mathrm{aux}}$ | $\mathcal{L}_{\mathrm{main}}\big(h(f_{\theta_{\mathrm{enc}}'}(x)), y\big) + \lambda\,\mathcal{L}_{\mathrm{aux}}$ at $\theta_{\mathrm{enc}}$ |

The inner stage **is** Algorithm 1's loop, with the same $K$ and $\eta$ and the same "only the
encoder moves". $\lambda$ is the paper's existing auxiliary weight, carried on the auxiliary loss at
the *un-adapted* encoder; $\lambda=0$ is pure MTTT and is the default.

### Recording, and why `meta_steps` is not a key field

`meta_steps`, `meta_lr` and `meta_first_order` change the trunk at **identical key fields** —
exactly the situation `pool` was in. They get that treatment: written only on a meta row, absent
everywhere else, and policed by a dedicated resume guard beside `eval_fold`'s and `pool`'s. Making
them key fields would raise `KeyError` on all ~800,000 rows already written (`Checkpoint._key`
reads `r[f]`, deliberately) and force a backfill of 97 files. Sweeping $K$ therefore means one file
per $K$, as `dmpnn_pool_{sum,norm}` already does for the readout.

Adding the *value* `"meta"` to `regime` costs nothing, because `regime` already has a value on
every sun row (554,685 `joint`, 246,221 `probe`).

### The four `== "joint"` sites, three of which fail silently

`regime == "joint"` was the **positive** test in four places, so a new regime inherits *probe*
semantics there and nothing crashes:

| site | the wrong answer |
|---|---|
| `stats.pooled._trunk_key` | two meta rows differing only in `aux` land in one bootstrap cluster, shrinking every interval |
| `sun.groups_for` | one shared trunk where there should be one per objective — two rows become the same model |
| `sun._run_trunk` | the whole task list passed as the objective |
| `scripts/training_health.py` | the curve join misses, so **every** health check reads as undefined |

The fourth was found by running the gate rather than by reading: it printed
`WARNING: 4 (trunk, aux) pairs had no curve rows to read` and every column as `-`. All four now
test `regime in TRUNK_SEES_AUX`, a predicate in `harness/records.py` beside `AUX_HEAD_REGIMES`, so
a fourth regime never has to rediscover them.

## 5. What is verified

`tests/test_meta_regime.py`, 38 cases. The suite is **459 passing** (was 421). Three of the 38
were added while writing §7, when scoring the stage exposed a field that never reached disk. The one failure
under `-m ""`, `test_gate_0b_controls_bracket_and_clogp_aligns`, is **pre-existing**: verified by
stashing this work and running it on the unmodified tree, where it fails identically.

- **$K=0$ is exactly the existing objective** — loss *and* full outer gradient, in float64, at
  $\lambda\in\{0,1\}$ and on both paths. Compared as a single-batch gradient rather than two
  trainings, because the meta path evaluates the trunk per molecule by construction and a one-row
  GEMM is not bitwise a 64-row GEMM; that difference is float arithmetic, not semantics, and it
  amplifies over epochs. `test_zero_inner_steps_trains_to_the_same_place` covers the end to end
  (same stopping epoch, validation MAE to 1e-4).
- **The vmapped path equals the reference loop** to `rtol=1e-9` on loss, gradient and diagnostics,
  at $K\in\{1,4\}$ and both gradient orders.
- **Second order reaches the auxiliary head; first order gives it `None`** — both paths — and the
  configuration is refused.
- **The guards fire**: a resume across inner loops is refused, a graph encoder is refused with its
  reason, first order at $\lambda=0$ is refused, and an unset inner loop refuses a *swept*
  test-time $K$ rather than silently picking one.
- **The inner loop works.** On AqSolDB/scaffold at the paper's recipe, the per-molecule auxiliary
  loss falls 0.52 → 0.073 within 4 inner steps. This is measured in memory; §7 records that the
  per-epoch *training*-time version of the same trajectory was being dropped by the curve writer,
  and what that cost.

### Cost, measured

AqSolDB/scaffold, MLP (2,2), hidden 512, $n_{\mathrm{train}}=7046$, one 78 GB card:

| arm | ms/epoch | vs joint |
|---|---|---|
| joint | 602 | 1.0× |
| meta $K=1$ | 767 | 1.3× |
| meta $K=4$ | 2006 | 3.3× |
| meta $K=10$ | 4624 | 7.7× |

Peak GPU memory 1.78 GiB. The plan's gate was "stop if worse than ~15× joint"; it is not. The
vectorization is what buys this: `vmap(grad(...))` against the reference per-molecule loop measured
**12.1× faster** at this exact trunk shape (1,311,744 parameters, batch 64, $K=4$: 16 ms against
196 ms). The vmapped path pays a one-off ~8 s compile on its first call, which amortizes away.

### MolTTT's early-stopping failure does not reproduce

Registered as the main inherited risk (divergence 4). Measured on AqSolDB/scaffold/seed 0, 60
epochs, patience 12:

| arm | best epoch | validation trajectory |
|---|---|---|
| joint | **1 / 14** | 1.214 → 1.161 |
| meta $K=1$ | 20 / 33 | 1.307 → 1.185 |
| meta $K=4$ | 14 / 27 | 1.601 → 1.205 |
| meta $K=10$ | 20 / 33 | 1.448 → 1.216 |

Meta trains *longer* and stops in the interior; it is `joint` that stops at epoch 1 here. So the
un-adapted monitor is not obviously mis-selecting for the meta arm, and the stopping rule stays the
paper's. These are single cells and are quoted as a diagnostic only — no verdict rests on them
(`docs/15` §9.2).

## 6. The selection stage, pre-registered

The paper's protocol, unchanged: AqSolDB only, **validation folds**, seeds 0–2, all three splits,
then applied unchanged. `eval_fold: val`, so no test label enters the selection. The split point
stays the paper's (2,2); $\eta$, the architecture and the endpoint set are **not** re-opened, because
re-selecting an axis the paper froze would be selection on a re-run (`docs/13` §10).

Four configs, so that no cell is ever trained twice:

| config | regimes | axes | models |
|---|---|---|---|
| `meta_select_base` | probe, joint | $K\in\{1,4,10\}$ as TTT cells | 27 |
| `meta_select_k1` | meta | $\lambda\in\{0,0.1\}$, `meta_steps: 1` | 36 |
| `meta_select_k4` | meta | $\lambda\in\{0,0.1\}$, `meta_steps: 4` | 36 |
| `meta_select_k10` | meta | $\lambda\in\{0,0.1\}$, `meta_steps: 10` | 36 |

The reference arms train **once**, in `base`, and the three meta files are read against them. That
is deliberate: putting probe/joint inside each $K$ file would write three rows with identical key
fields *and* identical provenance, which is the duplication `record_gates.dedup_cells` catches and
which `docs/20` §8.1 had to record after I created it once already.

### Predictions, as intervals

Stated as intervals, not one-sided thresholds. `docs/19` §11.1 registered two predictions that were
unfalsifiable for exactly that reason — "Spearman $\le 0$" was satisfied by −0.176 while meaning
*no relationship at all* — and the lesson recorded there was that **a one-sided threshold on a
quantity whose null value is zero is not a test**.

1. **The adaptation gain rises.** $G_{\mathrm{self}}$ for meta at matched $K$ exceeds joint's by
   **+1 to +15 percentage points**. Below +1 the regime buys nothing it was built for; above +15
   would be larger than any effect this project has measured and should be treated as a bug until
   the floor and the $K=0$ collapse are re-checked.
2. **The un-adapted model gets worse, mildly.** Meta's un-adapted validation MAE sits within
   **[−2%, +8%]** of joint's. The objective does not optimize the un-adapted model, and MolTTT saw
   the worst baseline of its ten arms; outside +8% the regime is trading away too much to be useful
   whatever the gain.
3. **The mechanism, and the sharpest test available.** `docs/20` §10 found the alignment present
   but sign-inconsistent. `mean_cosine` is already on every row, so: meta raises the **fraction of
   folds with positive `mean_cosine`** by **+5 to +25 points** over joint, and raises the signed
   pooled `mean_cosine`, while leaving $|{\rm cos}|$ within ±50%. If the gain in (1) arrives
   *without* this, the mechanism is not the one claimed and §1's motivation is wrong.
4. **$K$ has an interior optimum.** The best $K$ is **4 or 10**, not 1 — MTTT reports $T=4$ as its
   optimum. $K=1$ winning would mean the inner loop is acting as a regularizer rather than a
   rehearsal.
5. **$\lambda$ barely matters.** $|\lambda=0.1$ minus $\lambda=0|$ is within **2 percentage
   points** of gain. Second order already trains the auxiliary head, so MolTTT's stabilizer should
   be redundant here. A large $\lambda$ effect would mean the head is *not* being trained properly
   through the inner gradient.
6. **The noise control holds.** The `null_random` floor stays within **±1.5%**, the condition
   `docs/15` §5 registered as what makes 1–5 interpretable at all. A meta-trained trunk adapting on
   pure noise has a second-order path to overfit it, so this is a real risk and not a formality.

### Registered risks

- **One unit of learning per molecule** (§2). Our inner gradient is a single-sample gradient where
  both papers average over 196 tokens or an augmented batch. If the arm is a null, this is the
  first thing to suspect, and it is on the record *before* the run rather than after.
- **The inner/test-time optimizer mismatch** (§3, divergence 3). Measured by reading the matched
  cell; the mismatched cells exist in `base` and are a separate question.
- **Epoch budget.** 60/12 is Table S2's row and is kept. The §5 measurement shows meta running to
  epoch 20–33 of 60, so the cap is not obviously binding — but if the selection shows cells at the
  cap, that is `docs/19` §1 finding 4 again and gets the same treatment: measured, recorded, fixed
  in the open.

## 7. Results

Run 2026-11-25, scored 2026-11-26. Four configs, **216 cells over 135 trained models** (27 in
`base` — 9 `probe` trunks shared across both auxiliary tasks plus 18 `joint`, one per objective —
and 36 in each $K$ file, one per (split, seed, objective, $\lambda$)), AqSolDB **validation**
folds, seeds 0–2 × {random, scaffold, umap}. Scored by `scripts/exploratory/meta_select.py`, which reproduces
§6's six predictions verbatim in `PREDICTIONS` so the scoring cannot drift toward the outcome.
Nothing above this line was written with knowledge of it.

**Every number in this section is the MLP at the paper's (2,2) split point, Morgan features,
hidden 512** — `SunSpec` refuses graph encoders for `meta` (§8), so there is no D-MPNN meta cell
anywhere in `results/`. The architecture is matched exactly across the four regimes
(`n_trunk_params` 1,311,744 and `n_branch_params` 525,825 in all 216 cells), so regime-to-regime
differences here are not capacity differences. **But the encoder that motivated the arm is the one
it could not run**: `docs/20` §10 found the sign inconsistency on the **D-MPNN at `norm`**, and on
the MLP there was no sign inconsistency to fix — which is prediction 3's whole problem below.

**The gate first** (`scripts/training_health.py`, required by CLAUDE.md before any TTT number off
new trunks is read). All four files pass for `clogp` at $\lambda=0.1$. Every failure is either
`null_random` — which is *meant* to fail `aux_generalizes` and `ridge_interior` — or
`aux_val_falls`, which the **`joint` reference arm also fails** at 89%, so it is a property of this
recipe and not of the new regime. **2 of the 108 meta trunks** reached the 60-epoch cap
(`clogp`, $\lambda=0$, at $K=4$/random/seed 2 and $K=10$/scaffold/seed 2), against 0 of 27 in
`base`; §6 registered that as a risk and at 1.9% it is marginal rather than binding.

### The headline: the regime works, and it is a null against `joint`

> **Superseded as a summary by §9.1, not as a scoring.** "Null against `joint`" is the correct
> answer to the comparison §6 registered (`meta` $\lambda=0.1$ against `joint` $\lambda=1.0$) and
> the wrong summary of what the inner loop does: at matched $\lambda$ it is +1.57 points with an
> interval excluding zero. Everything in this subsection is left exactly as it was scored.

$G_{\mathrm{self}}$ at matched $K$, pooled over 9 cells with a trunk-clustered bootstrap:

| arm | $K=1$ | $K=4$ | $K=10$ |
|---|---|---|---|
| `probe` | +0.11% | +0.95% | +3.42% |
| `meta`, $\lambda=0$ (pure MTTT) | +0.17% | +1.72% | +5.62% |
| `joint`, $\lambda=1$ (the paper's) | +0.26% | +2.16% | **+7.39%** |
| `meta`, $\lambda=0.1$ | +0.30% | +2.86% | **+8.15%** |

The best meta cell beats joint by **+0.76 points, CI [−0.28, +1.71]**, 6 of 9 folds — paired at
matched (split, seed), which is the tighter comparison because the two arms share the fold, the
molecules and the seed. The registered interval was **+1 to +15**, so prediction 1 **fails low**:
the interval was written so that "below +1 the regime buys nothing it was built for", and that is
where it landed.

> **This comparison moves two axes, and the figure is provisional until one more run lands.**
> `meta` at $\lambda = 0.1$ against `joint` at $\lambda = 1.0$ varies the inner loop *and* the
> auxiliary weight. MT3 — the closest comparable paper (`docs/22` §2) — holds the loss fixed and
> varies only the inner step: its JT baseline minimizes exactly $L_{CE} + \gamma L_{\rm BYOL}$ at
> $\gamma = 0.1$, the same number as our $\lambda = 0.1$. The matched arm for us is **joint at
> $\lambda = 0.1$**, which §6's grid never included. It is running as
> `experiments/configs/exploratory/meta/meta_select_joint01.yaml`; §9 reports it, and until then +0.76 is an upper
> bound on the inner loop's contribution, not a measurement of it.
>
> **Resolved, §9.1: it was an upper bound, and a loose one.** At matched $\lambda = 0.1$ the inner
> loop is worth **+1.571 points, CI [+0.616, +2.538], 8 of 9 folds** — an interval excluding zero,
> inside §6's registered $[+1, +15]$. §7's +0.76 is the sum of that and a **−0.811** cost for
> moving $\lambda$ from 1.0 to 0.1 at all, which §9.2 measures with no inner loop in the
> comparison. The two parts nearly cancel; the null below is their sum, not a small effect.

**The ordering above is the finding, not the lift.** Read down the $K=10$ column: rehearsing the
adaptation does beat never showing the trunk an auxiliary loss (`probe` +3.42 → `meta` $\lambda=0$
+5.62), so the inner loop is doing real work. But a *plain* joint auxiliary term beats the
rehearsal (+7.39 against +5.62), and meta's only win over joint comes from **adding that joint term
back** at $\lambda=0.1$. What moves the adaptation gain is whether the auxiliary loss reaches the
trunk *before* adaptation — not whether the adaptation was rehearsed. Pure MTTT, the objective the
2023 paper argues for on principle, is the *worse* of the two trunk-training regimes here at every
$K$ (−0.09, −0.44, −1.78 points against joint).

### The six predictions, scored

| # | registered | measured | verdict |
|---|---|---|---|
| 1 | gain over joint in [+1, +15] pts | best +0.76, CI [−0.28, +1.71] | **failed low** |
| 2 | un-adapted val MAE in [−2%, +8%] | +0.26% … +6.67% | **held** |
| 3 | folds with cos > 0 up +5…+25 pts | **+0** — already 100% in every arm | **unfalsifiable** |
| 4 | best $K$ is 4 or 10, not 1 | argmax $K=10$ | **held, weakly** |
| 5 | $\lambda$ effect within 2 pts | +2.54 pts at $K=10$ | **failed** |
| 6 | `null_random` floor within ±1.5% | max \|floor\| 0.21% | **held** |

Of the three failures, **one is about my prediction and two are about the regime** — and 5's
reading was pre-registered, which is the only reason it is informative rather than a surprise.

**3 was not a test.** The fraction of folds with positive `mean_cosine` is **100% in every `clogp`
arm**, `probe` and `joint` included, so there was no headroom for a +5-to-25-point rise. (The
control behaves correctly and is the contrast: `null_random`'s sign *is* inconsistent, 11% of
folds positive under `probe` and 44–78% under the other regimes. Sign consistency separates the
real task from noise here; it just does not separate the regimes.) §6 registered this as "the
sharpest test available" and it was unfalsifiable on arrival — which is `docs/19` §11.1's
lesson recurring one level up: an *interval* is no more a test than a one-sided threshold when the
quantity is already at its ceiling. The reason is in §8, written before the run: the
sign-inconsistency that motivated all of this was measured on the **D-MPNN at `norm`** (70% of
folds positive, signed mean +0.0078), and `SunSpec` refuses graph encoders for `meta`. I registered
a prediction about an encoder the arm cannot run, on a quantity saturated on the encoder it can.

Its second half did hold: the signed pooled `mean_cosine` rose (+0.1762 → +0.2137 at the best
cell) with \|cos\| up 21.3%, inside the ±50% band.

**But the floor ratio reverses part of that**, and CLAUDE.md is explicit that a bare cosine
magnitude may not be read: use separation from the `null_random` floor measured in the same run.
Against each arm's own floor —

| arm | \|cos\| | own `null_random` \|cos\| | ratio |
|---|---|---|---|
| `probe` | 0.0921 | 0.0018 | **52.0×** |
| `joint` $\lambda=1$ | 0.1762 | 0.0054 | 32.9× |
| `meta` $\lambda=0.1$ | 0.2034–0.2254 | 0.0060–0.0081 | 25.0–37.5× |
| `meta` $\lambda=0$ | 0.1481–0.1831 | 0.0162–0.0269 | **5.5–11.3×** |

— pure MTTT raises its own *noise* floor's \|cos\| by up to **15×** over probe's (0.0269 against
0.0018). So its apparent \|cos\| parity with joint is substantially floor inflation. §6 registered
exactly this risk — "a meta-trained trunk adapting on pure noise has a second-order path to overfit
it, so this is a real risk and not a formality" — and it materialized **in the cosine while
costing nothing in gain**: prediction 6 holds at \|floor\| ≤ 0.21% $G_{\mathrm{self}}$. The two
halves together are the useful statement: the second-order path does fit the noise target's
geometry, and that fit does not translate into adaptation.

**5 failed, and §6 wrote down what that would mean before it happened**: "A large $\lambda$ effect
would mean the head is *not* being trained properly through the inner gradient." $\lambda$ moves
the gain by +0.13 / +1.14 / **+2.54** points at $K=1/4/10$, monotone in $K$ and 8 of 9 folds at
$K=10$. §5 verified that second-order gradients do reach the auxiliary head — `p.grad` is not
`None`, unlike first order — but *reaching* it is not *training* it well from a single-sample inner
gradient. That is registered risk 1, named in §2 and §6 before the run: MTTT averages its inner
gradient over 196 tokens and Sun 2020 over an augmented batch, while we have exactly one unit of
learning per molecule. §3 described MolTTT as having "patched around this with a pre-adaptation
auxiliary term"; on this endpoint that patch is the **load-bearing part**, and the principled
objective underneath it is the half that does not work.

**And "patch" was the wrong word, which the literature review settled** (`docs/22` §2): MolTTT was
not working around a quirk of its own code, it was independently arriving at **MT3's published
design**. MT3 carries $\gamma = 0.1$ on this exact term, states the same reason for it, and
precedes MolTTT. So prediction 5's registered diagnosis is not a reading we happened to write down
in advance — it is the reason the field already had, and the surprise is that §6 expected the
effect to be *small*.

### Why $\lambda=0$ loses: the auxiliary head drifts off cLogP, and MTTT would not care

Added after the fact, prompted by the question *"what is pure MTTT actually doing? I thought the
inner loop is the aux loss and the outer loop the main task"* — which is exactly what $\lambda=0$
computes (`_finish`: `loss = main`, the main MSE at the **adapted** encoder, and nothing else), and
asking it exposed that the explanation above was incomplete.

At $\lambda=0$ the only gradient the auxiliary head ever receives is the second-order one: *was
your gradient direction useful*. **Nothing asks it to predict cLogP.** And it does not:

| arm | aux val loss | / `aux_floor_val` |
|---|---|---|
| `joint` $\lambda=1$ | 0.309 | **0.273** |
| `meta` $\lambda=0.1$ | 0.323–0.350 | 0.286–0.309 |
| `probe` (ridge-fit head, frozen trunk) | 0.449 | 0.398 |
| `meta` $\lambda=0$ | 0.713–0.752 | **0.631–0.666** |

Pure MTTT produces the **worst cLogP predictor of any arm here** — worse than `probe`, whose trunk
never saw an auxiliary loss at all. That is the objective working as written, not a defect.

Scope: these are MLP numbers like everything else in §7. The *mechanism* is a property of the
objective rather than of the encoder — nothing in `loss = main` asks the auxiliary head to fit
cLogP whatever $f$ is — so it should carry to any encoder, while the magnitudes above should not be
assumed to. The D-MPNN at `norm` already sat at the weakest alignment measured
(`docs/20` §10: $|\cos|$ 2.0× its floor, signed mean +0.0078), so if the drift is real there it
starts from further behind; that is a prediction, not a measurement, and the regime cannot
currently be run there to check it.

**And it is a divergence from MTTT, not a reproduction of it.** §2's table recorded that MTTT
*learns the self-supervised task* ($\theta_g, \theta_\phi$ parameterize it) while we do not,
because cLogP is fixed by the paper's design. The consequence was not drawn there and belongs here:
in MTTT a head drifting away from "predict the SSL target" **costs nothing**, since the target is a
free parameter and co-adapting task and head is the whole idea. With the target fixed, the same
drift is pure loss — the head wanders off cLogP while the test-time loop still descends
$(a(f(x)) - \mathrm{cLogP}(x))^2$ *through that drifted head*, which is CLAUDE.md's standing
result that **an uncalibrated auxiliary head reports ≈0 alignment for every task**.

So $\lambda$ is not a "stabilizer" in any vague sense, and calling MolTTT's term a patch
undersells it: it is an **anchor that buys back what MTTT gets for free by learning its task.**

**This is also the one configuration no published meta-TTT work uses, and that is not a
coincidence.** `docs/22` §1: 6 of 7 papers give the auxiliary-specific parameters a direct
auxiliary gradient, and the exception is MTTT, which *learns* its auxiliary task. MT3 states the
reason for its $\gamma = 0.1$ term in words that describe our measurement: "the BYOL-like loss
function weighted by $\gamma$ is minimized here since $L_{CE}$ is not differentiable with respect
to the parameter of the predictor $p$ and the projector $q$." So $\lambda = 0$ is best read as an
**ablation of recipe item 1**, not as MTTT faithfully applied.

**Resolved, §9.3: the drift is real and it is a symptom.** Refitting the auxiliary head by ridge
on the frozen $\lambda=0$ trunk removes most of the drift (0.678 → 0.429 of floor) and the gain
does **not** return — it falls 1.28 points, and stays 3.8 points behind $\lambda=0.1$ in 9 of 9
folds. So $\lambda$ anchors the **trunk**, not the head: a ridge fit on the $\lambda=0$ trunk
cannot even reach `probe`'s head quality (0.429 against 0.405), which says the inner loop leaves no
cLogP structure in the trunk for a head to read. The paragraphs above are accurate about what the
head does and wrong to read it as the cause.

**A sub-hypothesis I tested and withdrew.** I first proposed that the second-order signal is simply
too weak to train the head: at $\lambda = 0$ its gradient norm is 1.5e-04 / 7.1e-04 / 1.8e-03 at
$K = 1/4/10$ against 2.9e-01 for the direct auxiliary gradient, i.e. 3 orders of magnitude smaller
(and `None` under first order, as §5 pins). But a norm ratio is the wrong statistic, because the
outer optimizer is **Adam**, which divides by $\sqrt{v}$: a small *consistent* gradient still moves
parameters. The deciding measurement is cross-batch directional consistency, and it does **not**
support the weakness reading either way —

| | direct $L_{\rm aux}$ | second order, $\lambda=0$ | aux val loss |
|---|---|---|---|
| at init | +0.096 (16/28 pairs) | **+0.570 (28/28)** | 0.947 |
| after 5 meta epochs | +0.338 (19/28) | **+0.079 (17/28)** | 0.504 |
| after 20 meta epochs | −0.017 (12/28) | **+0.105 (18/28)** | 0.535 |

— mean pairwise cosine of the auxiliary-head gradient over 8 independent batches, AqSolDB/random/
seed 0, $K=4$. The second-order signal's coherence is an **init artifact**: +0.57 with every pair
agreeing at initialization, collapsing to ≈chance (17 of 28) once training starts. And the head's
cLogP fit improves and then *regresses* (0.947 → 0.504 → 0.535). So "coherent but pointed
elsewhere" is withdrawn; a signal that is both 2–3 orders of magnitude smaller *and* directionally
incoherent at trained parameters is the simpler reading, and it is closer to §6's registered
risk 1 (one unit of learning per molecule). One seed, one split, 28 pairs — exploratory, and
`docs/15` §9.2 applies.

Supporting evidence, and its limits. Across the 54 meta `clogp` cells, a better auxiliary fit goes
with a larger gain — Spearman(aux fit / floor, $G_{\mathrm{self}}$) = −0.57 / −0.62 / −0.68 within
$K=1/4/10$. Within $K$ the $\lambda$ axis is most of that spread, so with $\lambda$ **held fixed**
(9 cells each): −0.48 / −0.57 / −0.48 at $\lambda=0$, and −0.03 / +0.02 / −0.32 at $\lambda=0.1$,
median −0.40 and negative in 5 of 6. The relationship survives where there is spread to see it and
flattens where the anchor removes the spread, which is the shape the mechanism predicts — but at
$n=9$ per correlation this is **support, not proof**, and `docs/15` §9.2 applies.

**What it does not settle: head or trunk?** Both move at $\lambda=0$. The records cannot separate
"the head drifted off cLogP" from "the trunk stopped linearly encoding cLogP", and no state dict is
saved, so it is not recoverable from this run. The decisive experiment is one ablation —
$\lambda=0$ with the auxiliary head **ridge-refit on the frozen meta trunk** before the TTT stage
(the `probe` head-fitting path, which already exists). If the refit head restores the gain, the
drift is in the head and the anchor interpretation is right; if it does not, the trunk is what
$\lambda$ protects. That is one cheap config and is the first thing to run if meta is revisited,
ahead of any transport run.

**4 held weakly.** The argmax is $K=10$, which satisfies "4 or 10, not 1", but the lift is
**monotone** in $K$ (+0.04, +0.70, +0.76) and $K=10$ is the *edge* of the grid, so no interior
optimum was demonstrated and MTTT's $T=4$ does not reproduce as one. The prediction's real content
— that $K=1$ winning would mean the inner loop acts as a regularizer rather than a rehearsal — is
satisfied, but weakly.

**2 held, informatively.** At $\lambda=0$ the un-adapted validation MAE degrades +4.99% ($K=4$)
and +6.67% ($K=10$) — MolTTT's gotcha #4 (divergence 4) in mild form, inside the registered band
and **only at $\lambda=0$**; at $\lambda=0.1$ it is +0.26% to +1.19%. The objective does not
optimize the un-adapted model and it shows, which is also why the $\lambda=0$ arm needs its gain
read against its own degraded baseline rather than joint's.

### Cost: this run's wall clock is contended and is an upper bound only

All four configs ran concurrently on GPU 3 because 0/1/2 were saturated, so each arm's `secs`
includes the others. The tell is internal: $K=10$ at $\lambda=0.1$ prints a *lower* s/epoch (1.86)
than $K=4$ (2.88), which a longer inner loop cannot do. §5's isolated measurement (1.3× / 3.3× /
7.7× for $K=1/4/10$) is the one to budget from. The epoch counts are not contended and supersede
§5's single-cell diagnostic: over the full arms, `joint` keeps epoch 13.1 of 26.1 run and `meta`
17–24 of 30–37 — so meta trains longer and stops in the interior, as §5 found, but joint's "epoch
1 of 14" was a single unrepresentative cell, exactly as §5 flagged when quoting it.

### A defect found while scoring, and fixed

`sun.curve_record` **dropped `inner_aux_first` / `inner_aux_last` on the way to disk.** `train.py`
had always computed them; the curve writer projects a fixed field list and they were not in it. So
the diagnostic §5 introduced specifically so that "a reader cannot tell a meta run whose inner loop
did nothing from one whose inner loop worked and did not help" does not exist for this run.

How it survived all 456 tests that were passing at the time:
`test_the_curve_records_the_inner_loop_trajectory` asserted on `res.history` — the in-memory
object — while being *named* for the on-disk record. The two tests
are now distinct (`..._the_training_history_carries...` vs `..._the_written_curve_file_carries...`),
the fields are written conditionally on `regime == "meta"` like `meta_steps` so no legacy curve
shape moves and no backfill is owed, and `scripts/training_health.py` now falls back to the inner
trajectory for `aux_train_falls` when there is no pre-adaptation auxiliary term — before this it
printed `-` for the entire $\lambda=0$ half of the meta arm, i.e. the gate could not judge the
arm it was run on.

For **this** run the inner loop's working is therefore argued from four indirect measurements
rather than one direct one, and they agree:

- the ***eval*-time** inner loop descends, 9/9 trunks at $K\in\{4,10\}$ — pooled `aux_loss_first`
  → `aux_loss_last` 0.733 → 0.677 (−7.6%) at $K=4$ and 0.752 → 0.541 (**−28.1%**) at $K=10$,
  $\lambda=0$. At $K=1$ the two are *equal in 9/9*, which is a recording convention and not an
  inert loop: `ttt/adapt.py::_run_steps` appends the loss **before** each step, so one step yields
  one entry and `first` **is** `last`. The same convention makes every other row's descent an
  understatement by one step;
- `aux_val_falls` holds in 56–100% of trunks and `aux_generalizes` in 89–100% for `clogp`;
- the $\lambda=0$ arm beats `probe` by +2.2 points at $K=10$, which it could not do if the inner
  loop were inert;
- and $\lambda=0.1$ sits at a far lower absolute auxiliary loss throughout (0.350 → 0.208 at
  $K=10$ against 0.752 → 0.541), which is the pre-adaptation term doing visibly what prediction 5
  says it is doing.

### What this stage selects, and the recommendation

Under the paper's protocol the selected recipe is **$K=10$, $\lambda=0.1$, second order** — the
argmax on the development endpoint's validation folds.

**My recommendation is not to spend nine-endpoint GPU time on it, and the decision is the user's.**
(**Reversed in §10.4** — the arm that reversed it did not exist when this was written.)
Three ~1 GPU-h configs were launched instead on 2026-11-26, and §9 reports them: the matched
`joint` baseline at $\lambda = 0.1$ (without which the +0.76 above is an upper bound, not a
measurement), the head-refit ablation (head drift against trunk drift), and the **two-stage warm
start** that `docs/22` identified as the one recipe item this implementation was missing. A
transport run would answer none of those three questions at nine times the cost.
The lift over `joint` at the selected cell is +0.76 points with a confidence interval spanning
zero, measured on the development endpoint under a protocol that is *allowed* to search; the
honest expectation at transport is zero, and `docs/12`'s selection history is the precedent for how
much of a development-fold argmax survives. What the stage does buy is the answer to the question
§1 opened with — we cite `sun2023mttt` and `shen2025drugtta` as related work and never measured
them — and it is now a measurement rather than an omission: meta-training is implementable here,
costs 1.3–7.7× joint, works as specified, and does not beat the simpler regime on this endpoint.

## 8. What this will not establish

- **One encoder.** The graph encoders are refused by `SunSpec` rather than silently routed to the
  slow reference loop: `vmap` over message passing with a variable atom count per molecule is
  unsolved here, and the reference loop is too slow for a sweep. So there will be no meta number
  for the D-MPNN, and `docs/20` §10's sign-inconsistency finding — which is what motivated this —
  was measured *on* the D-MPNN. The MLP is the paper's main arm, which is why it goes first, but
  the mechanism claim in prediction 3 is being tested on a different encoder from the one that
  raised it.
- **One auxiliary task and one development endpoint**, by the paper's protocol.
- **Nothing about transport.** A nine-endpoint run is the decision *after* this stage, not part of
  it.
- **Paper wording.** Table `tab:regimes` becoming "three regimes" and the `si:methods:regimes`
  paragraph are the user's sentences to write.

## 9. The three settling arms: the matched baseline, the head refit, the warm start

Run and scored 2026-11-26, after §7 and after `docs/22`. Three configs, **90 cells over 54 trained
trunks** — `meta_select_joint01` (54 cells / 18 trunks; $K$ is a TTT axis on an already-trained
trunk and costs no training), `meta_select_k10_refit` (18/18), `meta_select_k10_warm` (18/18).
Same endpoint, splits, seeds, architecture and `aux_tasks: [clogp, null_random]` as §7, so the
`prefix(objective)` rule holds and these trunks may be read beside that file's. `eval_fold: val`
throughout: **nothing here is quotable as a paper number.**

One deviation from the plan, worth stating because it is a design decision and not an omission: the
warm-start arm is **$\lambda=0.1$ only**, 18 cells rather than the 36 the plan tabled. A warm start
at $\lambda=0$ is plain main-task training, which trains no auxiliary head at all, and both
`MetaConfig.__post_init__` and `SunSpec.__post_init__` refuse the combination as incoherent rather
than running it.

**The gate** (`scripts/training_health.py`, before any number below was read). All three pass for
`clogp` on every check that is measurable in their regime, apart from one fold each:
`joint01` and `k10_warm` fail `main_val_falls` at 89% — 1 of 9 folds whose main validation loss
ends above where it started, which the **base file's `joint`/`null_random` arm also does** at the
same 89%, so it is sporadic across the whole sweep rather than a property of either new arm.
`k10_refit` reproduces `meta_select_k10`'s $\lambda=0$ arm **exactly** on every training check
(`aux_val_falls` 56%, 24/37 epochs, `auxleft%` −31), which is the first of the two controls below.
`null_random` fails `aux_generalizes` everywhere, as it must.

**Two controls, both of which had to hold before §9.3 and §9.4 could be read at all:**

- **The refit arm is the same trunk.** `refit_aux_head` runs after training, so it must not touch
  the main path — and it does not: epochs run (36.7), kept epoch (23.7), `base_mae` (1.1396) and
  every training-curve check are identical to the as-trained $\lambda=0$ arm. So §9.3 is a
  head-only intervention, measured against its own trunk.
- **The warm-start arm is not the joint model it started from.** This is the silent failure the
  implementation had to close (§3 of the commit; early stopping restores the best state dict, so a
  warm start competing for `best` on equal terms could return a *joint* model under
  `regime = "meta"` with no symptom in any recorded field). Verified on all 18 trunks: the kept
  epoch is $\geq 15$ in **18/18**, **zero** curve rows below epoch 15 carry inner-loop diagnostics,
  and the number that do equals $n_{\mathrm{epochs}} - 15$ exactly.

### 9.1 The matched baseline: at matched loss the inner loop is not a null

$G_{\mathrm{self}}$ at $K=10$, pooled over 9 cells, trunk-clustered bootstrap. `aux/floor` is
$\mathrm{aux\_loss\_val} / \mathrm{aux\_floor\_val}$ **per cell, then pooled**:

| arm ($K=10$) | $G_{\mathrm{self}}$ | base MAE | aux/floor | $\lvert\cos\rvert$ over own floor |
|---|---|---|---|---|
| `probe` | +3.42% | 1.0818 | 0.405 | 52.0× |
| `meta` $\lambda=0$ | +5.62% | 1.1396 | 0.678 | 11.3× |
| `meta` $\lambda=0$, aux head refit | +4.34% | 1.1396 | 0.429 | 24.0× |
| **`joint` $\lambda=0.1$ — the matched baseline** | **+6.58%** | 1.0781 | 0.295 | 22.8× |
| `meta` $\lambda=0.1$, warm start 15 | +7.25% | 1.0819 | 0.282 | 22.8× |
| `joint` $\lambda=1$ — the paper's | +7.39% | 1.0684 | 0.272 | 32.9× |
| `meta` $\lambda=0.1$ — §7's selected cell | **+8.15%** | 1.0811 | 0.310 | 25.9× |

Paired at matched (split, seed), `meta`$(\lambda=0.1)$ − `joint`$(\lambda=0.1)$:

| $K$ | effect | CI | folds |
|---|---|---|---|
| 1 | +0.082 | [+0.030, +0.146] | 8/9 |
| 4 | +1.027 | [+0.389, +1.780] | 8/9 |
| 10 | **+1.571** | **[+0.616, +2.538]** | 8/9 |

**All three intervals exclude zero, and 8 of 9 folds move the same way at every $K$.** Against
§6's registered $[+1, +15]$, $K=10$'s +1.57 and $K=4$'s +1.03 both land inside it.

**The registered verdict still stands as "failed low", and that is deliberate.** Prediction 1 was
registered against the arm that existed when §6 was written; rescoring a pre-registered prediction
against an arm chosen *after* seeing the result is precisely what the verbatim `PREDICTIONS` block
in `scripts/exploratory/meta_select.py` exists to prevent, and `scripts/exploratory/meta_select.py` therefore scores §9 in
its own sections below the six rather than folding it in. What has changed is not the verdict but
the measurement the verdict was reaching for: **what the inner loop buys at matched loss is +1.57
points, not +0.76.**

### 9.2 §7's null was two effects of opposite sign, nearly cancelling

The decomposition, all three paired over the same 9 (split, seed) cells at $K=10$:

| component | effect | CI | folds |
|---|---|---|---|
| **total** — `meta`(0.1) − `joint`(1.0), §7's headline | +0.760 | [−0.282, +1.712] | 6/9 |
| the inner loop — `meta`(0.1) − `joint`(0.1) | **+1.571** | [+0.616, +2.538] | 8/9 |
| the $\lambda$ axis — `joint`(0.1) − `joint`(1.0) | **−0.811** | [−1.678, +0.212] | 1/9 |

Residual $3\times10^{-16}$. The two parts sum to the whole *exactly* by construction — a mean of
differences is linear and the three comparisons share their pair set — so that line is an
arithmetic check on the code, not a finding.

So §7's null was **not** a small effect. It was a +1.57 and a −0.81 of comparable size pointing in
opposite directions. Dropping $\lambda$ from 1.0 to 0.1 costs 0.81 points of adaptation gain **on
its own, with no inner loop anywhere in the comparison** (8 of 9 folds negative, though the
interval's upper end just reaches +0.21), and the inner loop returns 1.57. §7's selected cell pays
the first to get the second and nets +0.76 with an interval spanning zero.

**The axis §6's grid never opened is therefore $\lambda=1$ *under* `meta`.** $\lambda \in \{0,
0.1\}$ was chosen from MolTTT's default, before anything was known about how the $\lambda$ axis
behaves on its own; §9.1 now shows `joint` prefers 1.0 to 0.1 by +0.81, and if that preference
carries into `meta` then `meta`$(\lambda=1)$ against `joint`$(\lambda=1)$ is both the fully matched
comparison *at the paper's own auxiliary weight* and the first arm with a chance of beating the
paper's recipe outright. It is one config, 18 cells, ~1 GPU-h. **I have not run it** — it is
outside the approved scope — and it is the single cheapest open question this document has.

### 9.3 Head drift was a symptom: $\lambda$ protects the trunk, not the head

`meta_select_k10_refit`'s config registered both branches in advance:

> gain RETURNS → the drift was in the HEAD, and $\lambda$ is an anchor on the head (MT3's reading)
> gain does NOT → the trunk is what $\lambda$ protects, and the head was a symptom

**It is the second branch.** The refit does what it was built to do — `aux/floor` 0.678 → 0.429,
so most of the drift §7 measured is genuinely removed — and the gain **does not come back**:

| comparison | effect | CI | folds |
|---|---|---|---|
| refit − as trained, both $\lambda=0$ | −1.278 | [−2.822, +0.093] | 3/9 |
| refit$(\lambda=0)$ − `meta`$(\lambda=0.1)$ | **−3.815** | **[−4.948, −2.739]** | **0/9** |

Giving $\lambda=0$ a well-fitted auxiliary head leaves it 3.8 points behind $\lambda=0.1$, in 9 of
9 folds. Two further pieces of evidence that the trunk is the locus:

- **A ridge fit on the frozen $\lambda=0$ trunk cannot reach `probe`'s head quality.** It gets to
  0.429 of floor; `probe`'s ridge head, on a trunk that **never saw an auxiliary loss at all**,
  reaches 0.405. So after training with 10 inner steps of cLogP descent per example, the
  $\lambda=0$ trunk's features are *no more* cLogP-predictive than a trunk trained on the main task
  alone. The inner loop does not leave cLogP structure in the trunk; the pre-adaptation term does.
  This is §7's conclusion — "what moves the gain is whether the auxiliary loss reaches the trunk
  *before* adaptation" — promoted from an inference about an ordering to a direct measurement.
- **$\lambda=0$ loses in `base_mae`, which the refit cannot touch by construction.** 1.1396 against
  `joint`'s 1.0684 (+6.67%, prediction 2's worst cell) and $\lambda=0.1$'s 1.0811. The un-adapted
  model is 6.7% worse before TTT runs at all.

**And the refit inverts the alignment proxy, cleanly.** It *raised* floor separation from 11.3× to
24.0× while *lowering* realized gain by 1.28 points. The mechanism is CLAUDE.md's: an uncalibrated
head inflates the `null_random` floor, so refitting both heads dropped the floor's
$\lvert\cos\rvert$ from 0.0162 to 0.0048 (3.4×) against the `clogp` head's 0.1831 to 0.1146
(1.6×). The refit made the
**instrument** better and the **outcome** worse — a local instance of the standing warning that
alignment is a proxy (MolTTT: Spearman ≈ −0.4) and that level (c) must always be reported.

### 9.4 The warm start hurts here, and it is not a budget artifact

The one recipe item `docs/22` found this implementation missing, used by **3 of 3** recent applied
meta-auxiliary TTT papers (Point-TTA, Highlight-TTA, Drug-TTA), is **negative on this endpoint**:

| comparison | effect | CI | folds |
|---|---|---|---|
| warm − cold `meta`$(\lambda=0.1)$ — the recipe item | **−0.902** | **[−1.806, −0.046]** | 2/9 |
| warm − `joint`$(\lambda=0.1)$ — the matched baseline | +0.670 | [−0.046, +1.314] | 6/9 |
| warm − `joint`$(\lambda=1.0)$ — §7's reference | −0.142 | [−1.017, +0.662] | 5/9 |

The interval excludes zero, just. And it removes most of what §9.1 measured: the matched lift falls
from +1.57 to +0.67, whose interval now includes zero.

**It is not the epoch budget.** Neither arm reached the 60-epoch cap (0 of 9 in both), and patience
is reset at the switch so the warm arm's 12 epochs of patience run entirely in meta-time. What
differs is how long the meta phase keeps improving: the warm arm's kept epoch is 23.2, i.e. **8.2
meta epochs past the switch**, against the cold arm's **22.7**. Two of nine warm trunks never
improved on their first meta epoch at all (`scaffold`/seed 0 and `umap`/seed 2, kept epoch 15 with
28 run). The meta objective applied to a joint optimum stalls almost immediately.

**A reading, offered as a reading.** All three papers that warm-start do it onto a large pretrained
backbone with a short meta phase, and two of the three adapt a *small* surface — Drug-TTA's is
LayerNorm affines plus the auxiliary heads (`docs/22` recipe item 5, deferred). Here the meta phase
retrains the whole 1.31M-parameter trunk starting from a joint optimum, and the two objectives'
optima are evidently far enough apart that early stopping cuts the transit. Distinguishing "the
warm start is wrong for this architecture" from "the warm start needs a longer-patience meta phase"
is one more config; the lever is `patience` or the meta learning rate, **not** the cap, which was
never binding.

### 9.5 A measurement-convention note, so §7 and §9 do not look contradictory

§7's drift table reports `meta` $\lambda=0$ at **0.631–0.666** of floor and $\lambda=0.1$ at
0.286–0.309; §9.1's table reports 0.678 and 0.310 for the same cells. Both are right and neither is
a correction. §7 divided the **pooled loss by the pooled floor**; §9 pools the **per-cell ratio**.
They differ because `aux_floor_val` varies by nearly 50% across the three splits (0.971 random /
1.124 scaffold / 1.424 umap), so a ratio of means weights the high-floor split's loss against a
pooled floor that is not its own. The per-cell ratio is the correct statistic — CLAUDE.md's rule is
to compare within a run, against the floor measured in that run — and the gap is ≤0.02 and changes
no conclusion in either section.

### 9.6 What §9 changes, and what it does not

1. **The regime is not a null at matched loss.** +1.571 points, CI [+0.616, +2.538], 8 of 9 folds,
   $K=10$. §7's heading — "it is a null against `joint`" — remains the right answer to the question
   §6 registered and the wrong summary of what the inner loop does; §9.2 is the reconciliation.
2. ~~**The recommendation against a nine-endpoint transport run stands.**~~ **Superseded by
   §10.4, which ran the arm this item said was not run.** The reasoning here was that adopting
   `meta` as selected also means adopting $\lambda=0.1$, which §9.2 prices at −0.81, so transport
   would measure two effects that nearly cancel. §10.1 shows the two axes **separate**: at the
   paper's own $\lambda=1$ the lift is +1.767 with an interval excluding zero, so the cancellation
   premise is gone.
3. ~~**The cheapest open question is `meta` at $\lambda=1$**~~ — **run, §10.** It is the argmax,
   and it beats the paper's recipe. The cheapest open question is now the $\lambda=10$ bracket,
   because $\lambda=1$ is an argmax at the edge of every grid tried.
4. **Two of `docs/22`'s ten recipe items now have local measurements rather than citations.**
   Item 1 (keep a direct auxiliary gradient) is confirmed and its mechanism is now located in the
   **trunk**, not the head (§9.3), which is more specific than MT3's stated reason for $\gamma$.
   Item 2 (warm-start) is **rejected for this setting** with an effect size (§9.4) — the first
   recipe item here to be contradicted by measurement rather than deferred for cost.
5. **Nothing in §9 is a paper number.** Validation folds, development endpoint, a selection stage
   allowed to search.

## 10. The axis §6 never opened: `meta` at $\lambda = 1$

Run and scored 2026-11-26, after §9. One config, **18 cells over 18 trained trunks**
(`meta_select_k10_lam1`); the baseline needed no training, because `joint` at $\lambda=1$, $K=10$
already exists in `meta_select_base` with a matching `prefix(objective)`. `eval_fold: val`:
**not a paper number.**

§6 swept $\lambda \in \{0, 0.1\}$, taken from MolTTT's default, before anything was known about
how the $\lambda$ axis behaves on its own. §9.2 then priced that axis at **−0.811 points under
`joint`, with no inner loop anywhere in the comparison** — which made $\lambda=1$ under `meta` both
the fully matched comparison *at the paper's own auxiliary weight* and the first arm in this series
with a chance of beating the paper's recipe rather than tying it. The config registered both
outcomes before it ran.

**The gate:** `clogp` passes every measurable check except `aux_val_falls` at 89% — which is
**exactly what the base file's `joint` $\lambda=1$ arm does**, the same check at the same rate. So
it is a property of $\lambda=1$ with early stopping on main validation MAE, not of this arm.
`null_random` fails `aux_generalizes`, as it must.

### 10.1 The two effects separate, and the regime wins at the paper's weight

| arm ($K=10$) | $G_{\mathrm{self}}$ | CI | base MAE | aux/floor | $\lvert\cos\rvert$ / floor |
|---|---|---|---|---|---|
| `joint` $\lambda=0.1$ | +6.58% | [+5.13, +7.81] | 1.0781 | 0.295 | 22.8× |
| `joint` $\lambda=1$ — the paper's | +7.39% | [+5.80, +8.76] | 1.0684 | 0.272 | 32.9× |
| `meta` $\lambda=0.1$ — §7's selected cell | +8.15% | [+7.11, +9.13] | 1.0811 | 0.310 | 25.9× |
| **`meta` $\lambda=1$** | **+9.16%** | **[+6.90, +10.85]** | **1.0584** | **0.264** | **40.5×** |

Paired at matched (split, seed):

| comparison | effect | CI | folds |
|---|---|---|---|
| the inner loop at $\lambda=0.1$ — `meta`(0.1) − `joint`(0.1) | +1.571 | [+0.616, +2.538] | 8/9 |
| **the inner loop at $\lambda=1$ — `meta`(1.0) − `joint`(1.0)** | **+1.767** | **[+0.551, +2.959]** | 6/9 |
| the $\lambda$ axis under `joint` — (0.1) − (1.0) | −0.811 | [−1.678, +0.212] | 1/9 |
| the $\lambda$ axis under `meta` — (0.1) − (1.0) | −1.007 | [−2.027, +0.316] | 1/9 |

**The axes separate.** The $\lambda$ axis costs the same under `meta` as under `joint` (−1.01
against −0.81, 1 of 9 folds positive in both), and the inner loop is worth the same at either
$\lambda$ (+1.77 against +1.57). Neither interaction that §9.2 left open is present: $\lambda=0.1$
was **not** doing something for the inner loop specifically, which is the alternative §9.3's
anchor reading would have predicted.

So **`meta` at $\lambda=1$ beats the paper's recipe by +1.767 points of $G_{\mathrm{self}}$, CI
[+0.551, +2.959], at the paper's own auxiliary weight and matched inner-loop budget.** That
interval excludes zero. §7's +0.76 null was an artifact of a grid that happened to pair the inner
loop with a worse $\lambda$ than the paper uses.

**And it is better before TTT runs at all.** `base_mae` 1.0584 against `joint`'s 1.0684 is
**−0.93%** — the only arm in this series whose *un-adapted* model beats `joint`'s, where §6's
prediction 2 registered a $[-2\%, +8\%]$ interval and every other meta cell landed on the positive
(worse) side, up to +6.67% at $\lambda=0$. It also produces the **best cLogP head of any arm**
(0.264 of floor, against `joint` $\lambda=1$'s 0.272) and the **highest floor separation of any
trunk trained with an auxiliary loss** (40.5×, beaten only by `probe`'s 52.0× on a trunk that never
saw one). The $\lambda=0$ drift story runs entirely backwards here: with the strongest anchor, both
the head and the alignment geometry come out best.

**Two honest qualifications.**

- **6 of 9 folds, not 8 of 9.** The effect is larger in the mean than $\lambda=0.1$'s and *less
  consistent* across folds; the pooled interval still excludes zero, but a reader should be told
  which way the fold count moved. $G_{\mathrm{self}}$'s own CI is also the widest of the four arms
  ([+6.90, +10.85]).
- ~~**The $\lambda$ axis is now unbracketed, exactly as $K$ is.**~~ **Withdrawn the same day —
  the axis was already bracketed, by the paper's own runs, and I had not looked.**
  `paper_main_full` and `paper_adme_full` sweep `aux_weights: [0.3, 1.0, 3.0, 10.0]` under `joint`
  across **all nine endpoints, 3 splits × 5 seeds, test folds** — 7,560 `clogp`/$K{=}10$ cells.
  Pooled $G_{\mathrm{self}}$: **+2.18% / +2.97% / +3.33% / +3.44%** at $\lambda = 0.3/1/3/10$.
  The increments are +0.79, +0.36, +0.11, so the axis **saturates** by $\lambda \approx 3$ rather
  than climbing to an edge, and `base_mae` is flat across it (0.5437–0.5461), so $\lambda=10$ is
  not drowning the main task. On AqSolDB specifically the argmax is $\lambda=3$ (+9.00%) with
  $\lambda=10$ just below it (+8.90%) and $\lambda=1$ at +8.43%. So $\lambda=1$ is **not** at a
  sharp edge, and `docs/19` §11.1's grid-edge lesson does not apply here the way I said it did.
  What follows for `meta` is not "bracket the axis" but "**$\lambda=3$, not 1, is the cell worth
  testing**" — §10.1 established that the $\lambda$ axis behaves the same in both regimes over
  $\{0.1, 1\}$, and AqSolDB's `joint` optimum sits at 3.

### 10.2 Cost: the table's s/epoch column is unusable across these arms

`meta K=10 lam=1` prints **0.72× joint's** s/epoch, which a strictly longer inner loop cannot do.
The reason is already in `scripts/exploratory/meta_select.py`'s comment and is worth restating because this arm
makes it unmissable: the column is **wall clock on a contended card**, and this arm ran on GPUs 1
and 3 while §7's four arms shared one saturated GPU 3. The s/epoch column therefore compares
*contention*, not inner loops, and must not be quoted. §5's isolated measurement (1.3× / 3.3× /
7.7× at $K=1/4/10$) remains the budget number.

**Epoch counts are not contended and are usable.** `meta` $\lambda=1$ runs 29.4 epochs keeping
16.4, against $\lambda=0.1$'s 35.7/22.7 and `joint` $\lambda=1$'s 26.1/13.1 — so the strongest
anchor converges in roughly joint's budget plus three epochs, where $\lambda=0.1$ needed ten more.
0 of 9 trunks reached the 60-epoch cap, and `auxleft%` is −3 against $\lambda=0.1$'s −24: early
stopping is discarding almost none of the auxiliary descent here.

### 10.3 The shrinkage prior, priced from the paper's own runs

The transport question does not need a guess about how much of +1.767 survives nine endpoints,
because the same two files say how much of the *base* effect does. Under `joint`/`clogp`/$K=10$ on
**test** folds:

| $\lambda$ | AqSolDB | all nine | the other eight | AqSolDB / pool |
|---|---|---|---|---|
| 1 | +8.43% | +2.97% | +2.29% | **2.84×** |
| 3 | +9.00% | +3.33% | +2.62% | **2.70×** |

**The development endpoint is the best of the nine, by a factor of 2.7–2.8.** And the nine-endpoint
picture at $\lambda=3$ is not uniform: 6 of 9 endpoints have a CI excluding zero on the positive
side, `caco2_wang` straddles zero, and **two are significantly negative** (`mdr1_er_fang` −0.25%
[−0.47, −0.05], `ld50_zhu` −0.54% [−0.71, −0.38]).

So if the meta lift scales with the base gain — the natural null, since it is a recipe change rather
than a new mechanism — a +1.77-point lift on AqSolDB prices at **roughly +0.6 points pooled over
nine endpoints**, against a base of +3.3%. That is the number a transport run would be trying to
resolve, and it is small relative to what `fig:recipe`-scale pooling can separate.

**Cost, from the same files rather than an estimate.** One arm at nine endpoints × 3 splits × 5
seeds × 2 auxiliary tasks, $K=10$, is **270 trunks and 12.3 recorded GPU-h** under `joint`. A
`meta` arm's training is 7.7× `joint`'s per epoch (§5, isolated) over a similar epoch count, while
its TTT scoring is identical, so the whole arm plausibly lands at **2–6× that, ~25–75 GPU-h** — the
contended wall clock in §10.2 cannot narrow it. **The baseline is free either way**: `joint` at
$\lambda \in \{0.3, 1, 3, 10\}$ on all nine endpoints already exists, so a transport run would
need only the `meta` arm, and that option does not expire.

### 10.4 This changes the recommendation

§7 and §9.6 recommended **against** spending nine-endpoint transport GPU time, on the ground that
the lift was the sum of two separately-measured effects that nearly cancel. **That premise is
gone.** At the paper's own $\lambda$ the effects do not cancel; the lift is +1.767 points with an
interval excluding zero, the un-adapted model is better too, and the arm costs roughly `joint`'s
epoch budget.

**But §10.3 prices it, and my recommendation is still not to run the transport yet.** The lift is
real on this endpoint; the question is what it is worth on the other eight, and the answer is
~+0.6 points pooled for 25–75 GPU-h, on a base effect that is negative on two of the nine. Against
that, **one more 1 GPU-h config is worth more than the transport**: `meta` at $\lambda=3$.

Three reasons it is the right next step and not a refinement:

1. **It is probably the actual optimum.** AqSolDB's `joint` argmax is $\lambda=3$ (+9.00% against
   $\lambda=1$'s +8.43%), and §10.1 showed the $\lambda$ axis behaves the same under `meta` as
   under `joint`. If you ever transport, $\lambda=3$ is the cell you would want, so measuring it
   first costs 1 GPU-h and prevents transporting the wrong one at 25–75.
2. **It is a falsification test of §10.1, not a search.** §10.1's separation claim was established
   over $\lambda \in \{0.1, 1\}$. $\lambda=3$ sits *outside* that range, where the `joint` axis
   is already flattening. If the inner loop's +1.77 survives at $\lambda=3$ the separation holds
   where it was not fitted; if it collapses, the two axes interact after all and §10.1 is too
   strong. Both outcomes are informative and should be registered before it runs.
3. **It cannot be a search artifact in the way §7's argmax was.** $\lambda=3$ is picked by the
   *paper's own nine-endpoint test-fold run*, not by this endpoint's validation folds, so it is
   chosen on evidence independent of the cells it would be scored on.

The two things that would still temper a transport decision afterwards: this remains a
development-endpoint validation-fold measurement under a protocol *allowed* to search
(`docs/12`'s selection history is the precedent for how little of a development-fold argmax
survives), and the regime still cannot run on the D-MPNN at all (§8) — the encoder that
motivated it.

**What the series as a whole established, in order:** the regime is implementable and works (§7);
its apparent null was a confound (§9.1–9.2); $\lambda$ anchors the trunk and head drift is a
symptom (§9.3); the warm start every recent applied paper uses is negative here (§9.4); and the
$\lambda$ axis separates cleanly from the inner loop, so at the paper's weight meta-training
**beats** joint training on this endpoint by +1.77 points (§10.1). Five arms, ~5 GPU-h, and the
headline reversed twice — once because a grid was missing a baseline, once because it was missing
an axis.

## 11. Pre-registered: the three arms that decide whether this transports

Written and committed **2026-11-26, before the runs below started**, which is the only thing
separating "registered in advance" from "written up afterwards". Three configs, **240 cells over
240 trained trunks** (120 of them `meta`), all AqSolDB-or-ADME **validation** folds, all MLP (2,2)
at hidden 512, all `aux_tasks: [clogp, null_random]`, `instance_cap: null`,
`refit_main_head: false`, $K=10$ matched train-and-test. **Each file carries its own matched
`joint` arm**, because §9.1's lesson was that a missing baseline is how a confound hides: no
comparison below reaches across files or across folds.

| config | what it settles | cells / trunks |
|---|---|---|
| `meta_lam_curve` | $\{$`meta`, `joint`$\} \times \lambda \in \{3, 10\}$, seeds 0–2 — the $\lambda$ curve under `meta`, matched | 72 / 72 |
| `meta_fresh_seeds` | $\{$`meta`, `joint`$\} \times \lambda = 1$, **seeds 3–7** — does +1.767 replicate off its own seeds | 60 / 60 |
| `meta_endpoints` | `lipophilicity`, `hlm_fang`, `ld50_zhu` $\times \{$`meta`, `joint`$\} \times \lambda = 3$ | 108 / 108 |

### Predictions, as intervals

Intervals rather than one-sided thresholds (`docs/19` §11.1: "Spearman $\leq 0$" was satisfied by
$-0.176$ while meaning *no relationship at all*), and none of them sits at a ceiling the way §6's
prediction 3 did.

1. **The $\lambda$ curve under `meta` has the shape it has under `joint`.**
   `meta`(3) − `meta`(1) in $[-0.5, +2.0]$ points (joint's 1→3 step on AqSolDB is +0.57), and
   `meta`(10) − `meta`(3) in $[-1.5, +1.0]$ (joint's 3→10 is −0.10). Saturation, not a climb.
2. **The separation survives outside the range it was fitted in.** §10.1 established
   `meta`$(\lambda)$ − `joint`$(\lambda)$ at +1.571 ($\lambda=0.1$) and +1.767 ($\lambda=1$). It
   should stay in $[+0.5, +3.0]$ at **both** $\lambda=3$ and $\lambda=10$. Below +0.5 at $\lambda=3$
   means the inner loop and the auxiliary weight interact after all and §10.1 is too strong.
3. **+1.767 replicates at seeds it was not measured on.** At seeds 3–7,
   `meta`(1) − `joint`(1) in $[+0.5, +3.0]$. Below +0.5 means the effect is seed-specific and
   nine cells were too few.
4. **Fold consistency holds or improves.** The fraction of (split, seed) folds with a positive lift
   in $[60\%, 100\%]$ at seeds 3–7; seeds 0–2 gave 6/9 = 67%.
5. **The lift appears on endpoints other than the development one.** `meta`(3) − `joint`(3) is
   positive on **at least 2 of 3** new endpoints, and pooled over the three lands in
   $[+0.3, +2.5]$ points — the lower end being §10.3's prediction that a lift scaling with the base
   gain shrinks by AqSolDB's 2.7× outlier factor.
6. **`meta` does not rescue a misaligned endpoint.** `ld50_zhu`'s `joint` gain is **−0.54%**
   [−0.71, −0.38] on test folds — one of the two endpoints where TTT actively hurts. The lift there
   should be in $[-1.0, +1.0]$: indistinguishable. The mechanism: the inner loop descends the *same*
   auxiliary loss, so if cLogP's gradient is misaligned on that endpoint, rehearsing the adaptation
   cannot make it aligned. **This is the riskiest prediction of the six** — §10.1's +1.77 came with
   a better un-adapted model too, so a reader could reasonably expect the regime to help everywhere.

### What these three cannot establish

- **Still the MLP, still validation folds.** None of this is a paper number, and the D-MPNN
  remains unrunnable (§8).
- **Six of nine endpoints are untouched**, so prediction 5 is a three-endpoint probe designed to
  *price* a nine-endpoint run at 1/9 the cost, not to substitute for it.
- **$\lambda$ is matched, not optimized per endpoint.** `paper_main_full`'s per-endpoint `joint`
  argmaxes differ ($\lambda=10$ on lipophilicity and `hlm_fang`, $0.3$ on `ld50_zhu`), and the
  quantity here is a **within-endpoint, within-$\lambda$ paired difference**, so matching is what
  matters and $\lambda=3$ is used throughout.

## 12. §11 scored: the effect is real, replicates, and is about half what AqSolDB said

Run 2026-11-26, scored 2026-11-27. All 11 shards exited 0; 240/240 cells. Gates: `meta_lam_curve`
passes **4 of 4** `clogp` settings outright; the other two files fail only `main_val_falls` (88–96%)
and `aux_val_falls`, both of which their own matched `joint` arms fail at the same rates, so they
are properties of the recipe and not of the regime. `null_random` fails `aux_generalizes`
everywhere, as it must. Scored by `scripts/exploratory/meta_followups.py`, which reproduces §11's six
predictions verbatim.

| # | registered | measured | verdict |
|---|---|---|---|
| 1 | meta(3)−meta(1) in [−0.5,+2.0]; meta(10)−meta(3) in [−1.5,+1.0] | −0.206; −0.471 | **held** |
| 2 | meta−joint in [+0.5,+3.0] at **both** λ=3 and λ=10 | +1.330; **+0.420** | **failed** |
| 3 | seeds 3–7 lift in [+0.5,+3.0] | **+0.962** [+0.271,+1.717] | **held** |
| 4 | folds positive in [60%,100%] | 11/15 = 73% | **held** |
| 5 | ≥2 of 3 endpoints positive, pooled in [+0.3,+2.5] | 3/3; **+0.737** [+0.324,+1.166] | **held** |
| 6 | `ld50_zhu` lift in [−1.0,+1.0] | **+0.068** [−0.133,+0.310] | **held** |

### 12.1 Prediction 2 failed, and the failure is the most useful thing here

The inner loop's lift against its own matched `joint` baseline, now measured at four values of
$\lambda$ on the same endpoint, splits and seeds:

| $\lambda$ | 0.1 | 1 | 3 | 10 |
|---|---|---|---|---|
| `meta`−`joint` | +1.571 | **+1.767** | +1.330 | **+0.420** |
| CI | [+0.616,+2.538] | [+0.551,+2.959] | [+0.414,+2.216] | **[−0.121,+1.093]** |
| folds | 8/9 | 6/9 | 8/9 | 6/9 |

**The lift peaks near $\lambda=1$ and decays to nothing by $\lambda=10$**, where the interval
includes zero. So §10.1's separation claim — "the inner loop is worth the same at either
$\lambda$" — is **too strong**, and it was too strong in exactly the way prediction 2 was written
to catch: it was fitted over $\lambda \in \{0.1, 1\}$ and does not extend past it. The axes
interact; they merely happen to look independent across the two points §6's grid contained.

**Stated positively, this is a finding rather than a retraction: the two regimes have different
$\lambda$ optima.** `joint` wants $\lambda = 3$–$10$ (its own curve here: +7.62% at 3, +8.06% at
10, and §10.1's withdrawn-caveat table has the nine-endpoint version). `meta` wants
$\lambda \approx 1$: prediction 1 held because meta's curve is **flat-to-declining** past 1
(−0.206 from 1→3, −0.471 from 3→10) where joint's still rose. The reason is mechanical and matches
§9.3 — $\lambda$ anchors the trunk, and the inner loop *also* pulls the trunk toward the auxiliary
task, so past some point the two are redundant and the inner loop's marginal contribution goes to
zero. **If `meta` ever enters the paper it enters at $\lambda=1$, not at the $\lambda$ `joint`
prefers.**

### 12.2 Two independent shrinkages, both pointing the same way

§10.1's +1.767 was measured on 9 cells at one endpoint. Both ways of leaving those cells cut it
roughly in half:

- **Fresh seeds (3–7), same endpoint, same $\lambda$: +0.962** [+0.271, +1.717], 11 of 15 folds —
  **54% of the development-seed estimate**, with a CI that still excludes zero. Prediction 3 held,
  but at the low end of its interval, and the honest reading is that nine cells were too few and
  +1.767 was optimistic. Fold consistency did improve (73% against 67%), so the direction is solid
  even as the magnitude falls.
- **Three new endpoints, $\lambda=3$: pooled +0.737** [+0.324, +1.166], 19 of 27 folds, positive on
  **3 of 3**.

**§10.3's shrinkage model was nearly exact, which is worth recording because it was a prediction
and not a hedge.** It argued that a lift scaling with the base gain would price at "roughly +0.6
points pooled over nine endpoints" after dividing by AqSolDB's 2.7× outlier factor. Measured on
three endpoints it never saw: **+0.737**.

Per endpoint, the lift is smallest where the base gain is smallest:

| endpoint | `joint` $G_{\mathrm{self}}$ (val) | `meta` | lift | CI |
|---|---|---|---|---|
| `lipophilicity` | +4.33% | +5.75% | **+1.421** | [+0.415, +2.257] |
| `hlm_fang` | +4.68% | +5.40% | +0.722 | [+0.115, +1.298] |
| `ld50_zhu` | +0.31% | +0.37% | **+0.068** | [−0.133, +0.310] |

Three points do not establish a law and no proportionality is claimed. What they do show is the
qualitative shape prediction 6 registered: **`meta` multiplies an alignment that is already there;
it does not create one.**

> **Superseded as the headline by §14 (2026-11-27), and the shape above is now fitted.** The
> +0.737 here is three endpoints at $\lambda=3$, which §12.1 had already shown is past `meta`'s
> peak. §14 measures **nine** endpoints at $\lambda=1$: pooled **+1.054** [+0.778, +1.333], 64 of
> 81 folds, positive on 9 of 9. **Quote +1.054.** The +0.737 stands as the $\lambda=3$ arm of
> §13's prediction 2, where the $\lambda$ step is worth +0.584 on average and +1.473 on
> `hlm_fang`. §14.3 also replaces "no proportionality is claimed" with a fitted one over nine
> endpoints: **+0.253 points of lift per point of base gain**, intercept +0.443, Spearman
> $\rho = +0.917$.

### 12.3 Prediction 6 held, with one caveat about how I registered it

`ld50_zhu` gets **+0.068 points** [−0.133, +0.310] — indistinguishable from zero, as predicted. The
inner loop descends the *same* auxiliary loss, so where cLogP's gradient carries no useful signal,
rehearsing the adaptation during training cannot manufacture one. This was the riskiest of the six
and the one whose failure would have been the bigger result.

**The caveat is mine, not the measurement's.** §11 described `ld50_zhu` as an endpoint where "TTT
actively **hurts**", quoting −0.54% [−0.71, −0.38]. That is the **test**-fold number from
`paper_main_full`; this arm ran on **validation** folds, where `joint` measures **+0.31%** [−0.06,
+0.64] — not negative, merely indistinguishable from zero. Different folds, so the two do not
contradict each other, and the prediction still tested what it was meant to test (an endpoint with
no useful auxiliary alignment). But "hurts" was the wrong word for the fold the arm actually ran
on, and a reader checking the number would have found it.

> **Narrowed by §14.4 (2026-11-27).** The claim holds for `ld50_zhu` (+0.085 at 1.6× its floor) and
> for `mdr1_er_fang` (+0.135 at 1.5×), both re-measured at $\lambda=1$. It does **not** survive as
> stated on the two endpoints this section never covered: `solubility_fang` sits *at* its own
> `null_random` floor (0.9×, i.e. cLogP is not distinguishable from noise on that trunk) and still
> lifts **+0.637** [+0.037, +1.293], 7/9 folds, and `clearance_microsome` lifts **+1.205** 9/9 at
> 3.9× separation while having the worst-learned auxiliary task of the nine. The defensible wording
> is **"cannot manufacture a lift where the auxiliary gradient is orthogonal"**, not "where no
> alignment is measurable" — those differ, because a floor ratio near 1 bounds what the cosine
> resolves rather than what the gradient contains (CLAUDE.md: the trunk moves $|h|$ on its own).
> §14.4 names the ~0.5 GPU-h run that would settle which it is.

### 12.4 Recommendation: the measurement program is finished; what is left is editorial

**Do not run the nine-endpoint transport.** The three-endpoint probe already answered what transport
would answer, at 1/9 the cost, and the answer is *real but small*: **+0.737 points pooled, CI
excluding zero**, on a `joint` base of +3.33% pooled at $\lambda=3$ across nine endpoints. A full
transport run would tighten that interval; it would not change any decision that follows from it.
That is 25–75 GPU-h for precision nobody needs.

**What the series established, in one line each.** The regime is implementable and works (§7); its
apparent null was a missing baseline (§9.1–9.2); $\lambda$ anchors the trunk and head drift is a
symptom (§9.3); the warm start every recent applied paper uses is **negative** here (§9.4); at the
paper's own $\lambda$ it beats `joint` by +1.77 on the development endpoint (§10.1); the $\lambda$
axis and the inner loop **interact**, so `meta`'s optimum is $\lambda=1$ while `joint`'s is 3–10
(§12.1); and the effect replicates off its own seeds and onto three new endpoints at **about half**
the development estimate (§12.2).

**My recommendation for the manuscript — and the words are the user's, not mine.** This is a
methods/appendix result, not a headline: meta-training was implemented, pre-registered, and
measured at roughly **+0.7 points of $G_{\mathrm{self}}$ over joint training at matched $\lambda$**,
which answers the reviewer question the paper's own citations of `sun2023mttt` and `shen2025drugtta`
invite, without restructuring the method. Three things must travel with any such sentence: it is
**MLP-only** and the D-MPNN cannot run the regime (§8); it is **validation-fold** throughout, so no
number here is a test-fold claim; and the $\lambda$ at which it holds is **not** the $\lambda$ the
paper's `joint` recipe uses.

**The one cheap thing still undone**, if anything is: `meta` at $\lambda=1$ on the endpoints that
lack it (validation folds) would turn "+0.737 on three endpoints at $\lambda=3$" into a
nine-endpoint number at meta's *own* optimum, which is the arm the manuscript sentence would
ideally quote. §12.1 is the reason it is worth considering at all: every cross-endpoint number
above is at $\lambda=3$, which §12.1 now shows is **past** meta's peak.

> **Correction: "the remaining six endpoints" was wrong, and it under-counted the work.** At
> $\lambda=1$ on validation folds only **AqSolDB** exists — `lipophilicity`, `hlm_fang` and
> `ld50_zhu` ran at $\lambda=3$, not 1. So it is **eight** endpoints that lack $\lambda=1$, not
> six, and §13 runs all **nine** (AqSolDB included, deliberately — see there).

> **Done, and the effect size in this section is superseded (§14, 2026-11-27).** The cheap arm ran:
> nine endpoints at $\lambda=1$, 324 trunks, ~6 GPU-h. **Pooled +1.054** [+0.778, +1.333], 64 of 81
> folds, 9 of 9 endpoints positive, 4 of 4 predictions held. So **"roughly +0.7 points" above
> should read +1.054**, and the interval is less than half as wide as the one it replaces. Two
> things in this section survive intact: the recommendation **against** the transport run (§14.5
> argues it is now weaker still, since breadth has been bought at 1/5 the cost), and all three
> caveats that must travel with any sentence — MLP-only, validation-fold, and a $\lambda$ the
> paper's `joint` recipe does not use.

## 13. Pre-registered: nine endpoints at meta's own $\lambda$

Written and committed **2026-11-27, before the run started**. One config,
`meta_endpoints_lam1`: **324 cells over 324 trained trunks** (162 of them `meta`), all nine paper
endpoints × $\{$`meta`, `joint`$\}$ × $\lambda=1$ × seeds 0–2 × 3 splits × 2 auxiliary tasks,
$K=10$ matched train-and-test, validation folds, MLP (2,2) hidden 512, `instance_cap: null`,
`refit_main_head: false`.

**Why $\lambda=1$ and not $\lambda=3$.** §12.1 measured the inner loop's lift at four weights and
found it **peaks near $\lambda=1$** (+1.767) and decays to nothing by $\lambda=10$ (+0.420, CI
including zero). Every cross-endpoint number in §12.2 is at $\lambda=3$, which is **past** that
peak — so +0.737 is a lower bound on what `meta` does at its own optimum, and this run replaces it
with the matched thing. It is also the λ that any manuscript sentence would have to quote, since
§12.1 is the reason `meta`'s optimum differs from `joint`'s.

**Why AqSolDB is included even though it already has $\lambda=1$.** Two reasons, both cheap at 18
extra trunks. The nine-endpoint pool then comes from **one file**, so no cross-file pooling and no
`prefix(objective)` argument is needed to defend it. And the MLP path is deterministic, so
AqSolDB's new cells must reproduce `meta_select_k10_lam1`'s **exactly** — a free cross-file
reproducibility check, of the kind CLAUDE.md reserves for the MLP path.

### Predictions, as intervals

1. **The nine-endpoint pooled lift at $\lambda=1$ is in $[+0.4, +1.6]$ points.** Two forces
   oppose: $\lambda=1$ is meta's peak and should *raise* the +0.737 measured at $\lambda=3$, while
   the six new endpoints include `caco2_wang` and `mdr1_er_fang`, whose `joint` gains are ~0 and
   negative, and which should *dilute* it.
2. **$\lambda=1$ beats $\lambda=3$ on the three endpoints measured at both**, by $0$ to $+1.5$
   points — §12.1's "past the peak" claim, tested on endpoints where it was not established.
3. **The lift is positive on at least 6 of 9 endpoints.** It was 3 of 3 at $\lambda=3$, but those
   three were not the hard ones.
4. **On the endpoints with no useful alignment the lift stays in $[-1.0, +1.0]$** —
   `caco2_wang`, `mdr1_er_fang` and `ld50_zhu`, whose `joint` test-fold gains are +0.57%, −0.25%
   and −0.54%. §12.3's claim that `meta` *multiplies* an alignment rather than creating one, now
   tested on two endpoints where it has never been tested. A lift above +1.0 on any of them would
   contradict §12.3 and would be the more interesting outcome.

### What this still cannot establish

**Validation folds, MLP only.** Nine endpoints is the *breadth* of the paper's main table but not
its protocol: the paper reports test folds at 5 seeds, and this is val folds at 3. It makes the
~+0.7 figure a nine-endpoint figure at the right $\lambda$; it does not make it a paper number, and
the D-MPNN still cannot run the regime (§8).

## 14. §13 scored: nine endpoints, 4 of 4 predictions held, pooled +1.054

Scored 2026-11-27 from `results/meta_endpoints_lam1.jsonl` — 324 cells, 324 trunks, 0 duplicate
keys — by `scripts/exploratory/meta_followups.py`, whose `PREDICTIONS_13` reproduces §13's four verbatim. One
command reruns everything in §12 and §14: `./scripts/exploratory/meta_followups.sh`.

> **CONFIRMED AT THE PAPER'S PROTOCOL (§19.2, 2026-11-29).** Every number in this section is a
> *validation*-fold measurement at 3 seeds. §17's transport arm reran all nine endpoints on **test**
> folds at **5 seeds**, and the headline replicates: **+0.907 [+0.675, +1.153]**, 9/9 endpoints
> positive, 103/135 folds, with the `null_random` objective control at −0.020 and
> Spearman(validation lift, test lift) = **+0.900**. The 270 retrained `joint` cells reproduce
> `paper_main_full`/`paper_adme_full` **bitwise**. §19.3 adds the check this section never made —
> the gain survives as a **−0.904% [−1.538, −0.230]** lower *absolute* post-TTT MAE, so it is not an
> artifact of normalizing by each arm's own base. §19 holds the quotable numbers; these are the
> selection-stage ones.

**The reproducibility check first, because §13 said it gates everything below it.** AqSolDB's
`meta`, $\lambda=1$ cells in this file against the same cells in `meta_select_k10_lam1`, over the
9 shared (split, seed) pairs:

```
max |Δ base_mae| 0.000e+00   max |Δ delta_mae| 0.000e+00   -> EXACT
```

Bitwise identical across two separately launched sweeps, two different shard layouts and two
different GPUs. That is the invariant CLAUDE.md reserves for the MLP path, and it is the reason the
nine-endpoint pool can be read as one measurement rather than nine.

### 14.1 The four predictions

| # | prediction | interval | measured | verdict |
|---|---|---|---|---|
| 1 | nine-endpoint pooled lift | $[+0.4, +1.6]$ | **+1.054** [+0.778, +1.333], 64/81 | **HELD** |
| 2 | $\lambda=1$ beats $\lambda=3$ | $[0, +1.5]$ | **+0.584** mean over 3 endpoints | **HELD** |
| 3 | positive on $\geq 6$ of 9 endpoints | — | **9 of 9** | **HELD** |
| 4 | `caco2_wang`/`mdr1_er_fang`/`ld50_zhu` lift | $[-1.0, +1.0]$ | +0.353 / +0.135 / +0.085 | **HELD** |

Per endpoint, paired on the same (endpoint, split, seed) cells, `meta` − `joint` at $\lambda=1$:

| endpoint | $n_\text{test}$ | `joint` $G_\text{self}$ | `meta` $G_\text{self}$ | lift | CI | folds + |
|---|---|---|---|---|---|---|
| `aqsoldb` | 880 | +7.39% | +9.16% | **+1.767** | [+0.551, +2.959] | 6/9 |
| `hlm_fang` | 234 | +3.69% | +5.88% | **+2.194** | [+1.467, +2.918] | 9/9 |
| `lipophilicity` | 344 | +4.38% | +6.06% | **+1.683** | [+0.785, +2.634] | 8/9 |
| `rlm_fang` | 239 | +3.44% | +4.87% | **+1.426** | [+0.932, +1.912] | 9/9 |
| `clearance_microsome` | 108 | +0.77% | +1.98% | **+1.205** | [+0.788, +1.646] | 9/9 |
| `solubility_fang` | 167 | +0.95% | +1.59% | **+0.637** | [+0.037, +1.293] | 7/9 |
| `caco2_wang` | 64 | +0.69% | +1.04% | +0.353 | [−0.447, +1.248] | 5/9 |
| `mdr1_er_fang` | 264 | +0.12% | +0.26% | +0.135 | [−0.152, +0.397] | 6/9 |
| `ld50_zhu` | 683 | +0.32% | +0.40% | +0.085 | [−0.308, +0.468] | 5/9 |
| **pooled** | — | — | — | **+1.054** | **[+0.778, +1.333]** | **64/81** |

**The number to quote is now +1.054, not +0.737.** §12.2's +0.737 was three endpoints at
$\lambda=3$, which §12.1 had already shown is past `meta`'s peak; this is nine endpoints at the
peak, on 81 matched folds instead of 27, and the interval is less than half as wide
([+0.778, +1.333] against [+0.324, +1.166]). §12.2 is superseded as the headline and stands as the
$\lambda=3$ entry in prediction 2's comparison.

**Prediction 2 is where the λ argument paid.** On the three endpoints measured at both weights,
moving $\lambda=3 \to 1$ gained `hlm_fang` +1.473 (+0.722 → +2.194, a 3× lift), `lipophilicity`
+0.261 and `ld50_zhu` +0.017. So the $\lambda=1$ choice is worth roughly the whole difference
between §12.2's headline and this one, and it is concentrated on the endpoint with the most room.

### 14.2 The health gate

Run before any number above was read, as CLAUDE.md requires. The pattern is **the same as the
$\lambda=3$ arm §12 already reports**, so nothing here is new:

| check | `clogp` | `null_random` | reading |
|---|---|---|---|
| `main_train_falls` | 100% | 100% | — |
| `main_val_falls` | 95–96% | 95–96% | the gate demands 100%; 4 cells in 81 plateau |
| `aux_train_falls` | 100% | 99–100% | a big trunk fits noise as readily — not evidence |
| `aux_val_falls` | 96% | **4–5%** | the discriminating check |
| `aux_generalizes` | **100%** | **0%** | cLogP generalizes everywhere; noise never does |

`null_random` failing `aux_generalizes` in 0 of 81 cells is the designed outcome — a noise target
that generalized would be a leak — and the verdict column's `FAIL` is the 100% bar, not a defect.

### 14.3 Post-hoc: the five genuinely new endpoints, and why their number is lower

Not registered; labelled post-hoc in the scorer and here. Five of the nine had **never** carried a
`meta` number before this run (`caco2_wang`, `clearance_microsome`, `mdr1_er_fang`, `rlm_fang`,
`solubility_fang`); four did (§§10, 12).

- five new to `meta`: **+0.751** [+0.466, +1.051], 36/45 folds
- four with a prior number: **+1.432** [+0.935, +1.934], 28/36 folds

That looks like §12.2's shrinkage story a third time, and **it is not.** Regressing the per-endpoint
lift on the endpoint's own `joint` gain over all nine gives slope +0.253 points of lift per point of
base and intercept +0.443, and that one-regressor fit reproduces both groups to within 0.01:

| group | mean `joint` base | fit predicts | measured |
|---|---|---|---|
| five new to `meta` | +1.196% | +0.745 | **+0.751** |
| four with a prior number | +3.944% | +1.440 | **+1.432** |

The two groups differ by 3.3× in `joint` base — the prior four are the well-aligned endpoints,
because that is why they were chosen first — and alignment strength accounts for the whole gap.
Spearman $\rho = +0.917$ ($p = 0.0005$), Pearson $r = +0.804$ ($p = 0.0089$); leave-one-out keeps
$\rho$ in $[+0.881, +0.952]$ and the slope in $[+0.228, +0.398]$, so no single endpoint carries it.

**This is a different finding from §12.2's and does not weaken it.** §12.2's shrinkage was across
*seeds* on a fixed endpoint — +1.767 → +0.962, with nothing but sampling to explain it. The
old/new gap here is across *endpoints* and is explained, so there is no evidence of further
out-of-sample decay once alignment strength is controlled for. §10.3's "divide by AqSolDB's outlier
factor" model should be read as the special case of this regression at AqSolDB's base.

### 14.4 Post-hoc: one endpoint strains §12.3, and it was not in the registered set

Prediction 4 held on all three endpoints it named. But measuring every endpoint's lift against
**its own `null_random` floor in the same run** — the only legitimate alignment comparison
(CLAUDE.md) — shows the two endpoints it did not name are the awkward ones:

| endpoint | floor ×| aux/floor | lift | folds + |
|---|---|---|---|---|
| `aqsoldb` | 32.9 | 0.272 | +1.767 | 6/9 |
| `lipophilicity` | 11.0 | 0.325 | +1.683 | 8/9 |
| `rlm_fang` | 8.3 | 0.316 | +1.426 | 9/9 |
| `hlm_fang` | 7.6 | 0.303 | +2.194 | 9/9 |
| **`clearance_microsome`** | **3.9** | 0.503 | **+1.205** | **9/9** |
| `ld50_zhu` | 1.6 | 0.278 | +0.085 | 5/9 |
| `caco2_wang` | 1.5 | 0.315 | +0.353 | 5/9 |
| `mdr1_er_fang` | 1.5 | 0.345 | +0.135 | 6/9 |
| **`solubility_fang`** | **0.9** | 0.355 | **+0.637** | **7/9** |

Spearman(floor separation, lift) $= +0.750$ ($p = 0.0199$), so the headline ordering holds: the
lift tracks alignment. The two exceptions:

- **`solubility_fang` sits *at* its floor** — $|\cos|$ 0.0132 against its own `null_random`'s
  0.0148, i.e. cLogP is **not distinguishable from noise** on that trunk — and still lifts +0.637,
  CI [+0.037, +1.293], 7/9 folds. The lower bound clears zero by 0.037, so this is the weakest
  possible version of the claim, but it is the wrong sign for §12.3 read strictly.
- **`clearance_microsome`** has the *worst-learned* auxiliary task of the nine (0.503 of floor,
  where every other endpoint is 0.27–0.36) and only 3.9× separation, yet `meta` more than doubles
  `joint`'s entire gain (+0.77% → +1.98%) with **9/9 folds positive**.

**So §12.3's wording needs narrowing, and this is the honest statement of it:** the inner loop
cannot manufacture a lift where the auxiliary gradient is *orthogonal* to the main one — `ld50_zhu`
(+0.085 at 1.6×) and `mdr1_er_fang` (+0.135 at 1.5×) are as flat as registered — but "no
*measurable* alignment" is a weaker condition than "no alignment", and at `solubility_fang`'s
0.9× the per-sample cosine is simply not the instrument that can tell the two apart. CLAUDE.md
already says why: the trunk moves $|h|$ on its own, so a floor ratio near 1 bounds what the cosine
resolves, not what the gradient contains.

Two cautions against reading too much into either exception. Both have small folds (108 and 167
molecules, against `ld50_zhu`'s 683), so their per-cell gains are the noisiest in the file — though
the pairing removes fold variance and 9/9 and 7/9 are the relevant evidence. And with nine
endpoints, one point 1.3 residual-SDs above a fitted line is not an outlier worth a mechanism.

**What would settle it**, and it is cheap: `meta` on `solubility_fang` and `clearance_microsome`
with `null_random` as the *objective* rather than as the floor. If the lift survives a noise
auxiliary task, it is not alignment at all but a regularization effect of the inner loop, which
would be a different and larger claim than anything in this document. If it vanishes, §12.3 holds
and the cosine was just blind at that separation. ~0.5 GPU-h, 36 trunks, validation folds.

### 14.5 What the measurement program now says, in full

Nine endpoints, 81 matched folds, at the $\lambda$ the regime actually prefers:

> At matched $\lambda$, per-molecule meta-training of the auxiliary objective beats joint training
> by **+1.054 points** of $G_\text{self}$ [+0.778, +1.333], positive on 9 of 9 endpoints and 64 of
> 81 folds, with the per-endpoint lift tracking that endpoint's own TTT gain at about a quarter
> point per point.

Every caveat from §12.4 still travels with it, unchanged and none of them weakened by breadth:
**MLP-only** (the D-MPNN cannot run the regime, §8), **validation folds** throughout, $K=10$
matched train-and-test, 3 seeds, and it holds at $\lambda=1$ where the paper's `joint` recipe uses
3–10 — so adopting it means adopting a different auxiliary weight, which §9.2 priced at −0.811
points for `joint`. It is a methods/appendix result. **The sentences are the user's to write.**

**The transport run is still not recommended**, and this run strengthens that rather than weakening
it: the question transport would answer — does the effect hold across endpoints — now has a
nine-endpoint answer with an interval half the width of §12.2's, for ~6 GPU-h instead of 25–75.
What transport would add is test folds and 5 seeds, i.e. a paper-protocol number, and that is a
decision about whether `meta` enters the manuscript at all, not a measurement question.

## 15. Pre-registered: the inner-loop budget, and whether the λ peak is general

Written and committed **2026-11-27, before either run started.** Two axes, 180 cells over 180
trunks, both `eval_fold: val`, MLP (2,2) hidden 512, `instance_cap: null`, `refit_main_head: false`,
matched train-and-test inner loop throughout.

**First, a question §14.4 asked and the existing files already answer — so it is not being run.**
§14.4 proposed `meta` with `null_random` as the *objective* to test whether the lift is alignment or
inner-loop regularization. That arm already exists: under `joint`/`meta` the trunk is trained
through **one** auxiliary head, so an `aux: null_random` row *is* that arm (CLAUDE.md: `_trunk_key`
appends `aux` for `TRUNK_SEES_AUX`). Over the same nine endpoints and 81 matched folds:

| objective | pooled lift | CI | folds + |
|---|---|---|---|
| `clogp` | **+1.054** | [+0.778, +1.333] | 64/81 |
| `null_random` | **−0.037** | [−0.166, +0.086] | 42/81 |

`solubility_fang` gives **−0.124** [−0.47, +0.24] with a noise objective against **+0.637** with
cLogP, and `clearance_microsome` **−0.217** against **+1.205**. So the inner loop's lift is
**specific to a real auxiliary task**; it is not a regularization effect of adapting per molecule,
and §14.4's open question is closed in the negative without a new run. That is the second time in
this series that checking the existing files beat paying for an axis (§10.1 was the first), and it
is now twice worth the habit.

### 15.1 Axis A: `K` at λ = 1 — `meta_k1_lam1`, `meta_k4_lam1` (ungated, selection stage)

`docs/22` recipe item 4 records the divergence: every comparable paper uses few inner steps (MT3
$M{=}1$, PointMAC 1, MTTT 4, Point-TTA 5) and our argmax was $K=10$ at the **edge** of a
$\{1,4,10\}$ grid — a grid that ran only at $\lambda \in \{0, 0.1\}$. §12.1 then showed λ and the
inner loop **interact**, and §9.2 priced λ=0.1 at −0.811 points for `joint`. So the K argmax was
selected on the wrong slice, and K at λ=1 has never been measured.

The only prior, λ=0.1 on AqSolDB, paired on the same 9 cells:

| K | `joint` gain | `meta` gain | lift | CI | folds + |
|---|---|---|---|---|---|
| 1 | +0.22% | +0.30% | +0.082 | [+0.03, +0.15] | 8/9 |
| 4 | +1.83% | +2.86% | +1.027 | [+0.39, +1.78] | 8/9 |
| 10 | +6.58% | +8.15% | +1.571 | [+0.62, +2.54] | 8/9 |

At λ=1, `joint`'s own gain by K is +0.26% / +2.16% / +7.39% (`meta_select_base`), and the K=10 lift
is +1.767 (§10.1). **K=20 is deliberately not run:** the inner loop is a *training* cost, so K=20
is ~15× `joint` by §5's isolated pricing, the literature argues for *fewer* steps, and it is the
only arm that would not finish the window. The edge stays unbracketed from above, recorded here
rather than silently skipped.

**Predictions, as intervals.**

1. **The K=1 lift is in $[-0.2, +0.6]$.** There is almost nothing to lift: `joint` itself gains
   only +0.26% at K=1, and §14.3's cross-endpoint regression (+0.253 points of lift per point of
   base gain, intercept +0.443) would put it near +0.51 — while the λ=0.1 prior says +0.082. The
   interval deliberately spans both readings, because they disagree and that disagreement is the
   point: if the intercept is real, a near-zero base should still lift.
2. **The K=4 lift is in $[+0.4, +1.8]$** — the λ=0.1 value (+1.027) scaled by the 1.13× that λ=1
   bought at K=10 (+1.767 / +1.571) is ≈ +1.16.
3. **The lift is monotone increasing in K over $\{1, 4, 10\}$**, as it was at λ=0.1. So **K=10
   remains the argmax and the grid edge is still the argmax** — which would confirm the divergence
   from the literature is *not* an artifact of having selected it at λ=0.1. A non-monotone result,
   with K=4 at or above K=10, would be the more useful outcome: it would make the recipe ~2.3×
   cheaper for the same effect.
4. **Lift per inner step is highest at K=4**, as it is at λ=0.1 (0.082 / 0.257 / 0.157 per step for
   K=1/4/10). This is the practical question behind the axis, and it can hold while 3 holds.

### 15.2 Axis B: is the λ peak general? — `meta_lam_curve_hlm` (gated)

"`meta` wants λ≈1 while `joint` wants 3–10" is now load-bearing: it is why §13 ran nine endpoints at
λ=1 rather than 3, and why the headline is +1.054 rather than +0.737. But the **curve** behind it is
AqSolDB alone (+1.571 / +1.767 / +1.330 / +0.420 at λ = 0.1 / 1 / 3 / 10). Everywhere else there are
two points, and §13's prediction 2 — λ=1 beats λ=3 on 3 of 3 endpoints — is equally consistent with
a peak at 1 and a peak anywhere *below* 1. **Two points cannot locate a maximum.** This is the same
exposure §10.1 had when it called the axis separable over λ ∈ {0.1, 1} and was wrong outside that
range.

`hlm_fang` at λ ∈ {0.1, 0.3, 10}, which with the existing λ=1 (+2.194) and λ=3 (+0.722) cells gives
a **five-point curve** on a second endpoint. Chosen because it has the largest lift of the nine and
the steepest measured fall to λ=3, so the peak is easiest to resolve, and because it is cheap.

**Predictions, as intervals.**

1. **The λ=10 lift is in $[-0.5, +0.8]$** — decayed to nothing, as on AqSolDB (+0.420, CI including
   zero). **If λ=10 beats λ=1 here, "the two regimes have different optima" collapses** and §12.1,
   §13 and §14's choice of weight all need revisiting.
2. **The λ=0.3 lift is in $[+0.8, +2.6]$** — at or below λ=1's +2.194 if the peak is at 1.
3. **λ=1 is the argmax over the five weights $\{0.1, 0.3, 1, 3, 10\}$.** The direct test. If λ=0.1
   or λ=0.3 wins instead, the claim is **mis-stated rather than wrong** — it should read "`meta`
   wants λ ≤ 1", and §14's +1.054 would then be a **lower bound** measured below meta's own
   optimum, which is the more interesting outcome and the one that would justify a further run.
4. **The curve is single-peaked** — no interior minimum between two maxima across the five weights.

### 15.3 What neither axis can establish

Validation folds, MLP only, 3 seeds, one endpoint each. Axis A is a **selection** stage on the
development endpoint and nothing measured there may be quoted as a result — which is why it is
ungated, exactly as `meta_select_k1/k4/k10` were. Axis B is a **confirmation** of a claim the
headline already rests on, so it is gated on this document. Neither changes the §14 headline: that
number is at K=10 and λ=1 and stands whatever the curves around it look like. What they can change
is the *recommended recipe* (axis A) and whether +1.054 is a point estimate or a floor (axis B).

## 16. §15 scored: the K ordering is real; the λ "peak" is a plateau and my prediction was wrong

Scored 2026-11-29 from the three arms merged clean (36 + 36 + 108 rows, 0 duplicate keys, all nine
shards `exit 0`). Six of the eight predictions held. **The two that failed, failed because I
over-specified them**, and the correction matters more than the six that held.

### 16.1 Axis A: the K ordering is resolved, and K=10 is genuinely the argmax

| K | `joint` gain | `meta` gain | lift | CI | folds + | lift/step |
|---|---|---|---|---|---|---|
| 1 | +0.26% | +0.28% | **+0.023** | [−0.01, +0.05] | 6/9 | 0.0235 |
| 4 | +2.16% | +2.93% | **+0.770** | [+0.32, +1.19] | 7/9 | 0.1925 |
| 10 | +7.39% | +9.16% | **+1.767** | [+0.55, +2.96] | 6/9 | 0.1767 |

All four predictions held: K=1 in [−0.2, +0.6] (+0.023), K=4 in [+0.4, +1.8] (+0.770), monotone in
K, and lift-per-step highest at K=4.

**And unlike the λ axis below, the ordering survives the sharper test.** Pairing the two lifts on
the same folds rather than comparing intervals that each contain their own baseline's noise:

| comparison | difference | CI | folds + |
|---|---|---|---|
| lift(K=10) − lift(K=4) | **+0.997** | [+0.066, +1.868] | 7/9 |
| lift(K=4) − lift(K=1) | **+0.747** | [+0.319, +1.141] | 7/9 |
| lift(K=10) − lift(K=1) | **+1.743** | [+0.557, +2.913] | 6/9 |

Both steps exclude zero. So **the divergence from the literature is real and is not an artifact of
having selected K at λ=0.1** — which was the whole reason for the arm. MT3 uses $M{=}1$, PointMAC 1,
MTTT 4, Point-TTA 5; at the weight this regime actually prefers, $K{=}1$ buys **1.3%** of K=10's
lift and $K{=}4$ buys **43.6%**.

**There is no cheap recipe, and prediction 4 is weaker than it looks.** K=4's lift-per-step beats
K=10's by only 9% (0.1925 against 0.1767), and it delivers 43.6% of the effect for 40% of the inner
steps. The relation is close to proportional in this range, so K is a budget dial, not a free lunch:
K=4 is the honest *budget* option, K=10 the *effect* option, and nothing here recommends K=1.

**The edge is still unbracketed, and "argmax" means argmax over $\{1,4,10\}$.** The trend is
monotone up to the edge, so K=20 could be higher still; §15.1 declined it at ~15× `joint` in
training cost. That caveat was recorded before the run and stands unchanged after it.

### 16.2 Axis B: both failed predictions, and why the failure is mine

`hlm_fang`, the full five-point curve, each lift against its own matched `joint` at the same λ:

| λ | `joint` gain | `meta` gain | lift | CI | folds + |
|---|---|---|---|---|---|
| 0.1 | +3.37% | +6.29% | **+2.914** | [+2.44, +3.38] | 9/9 |
| 0.3 | +4.43% | +6.30% | +1.869 | [+0.97, +2.61] | 8/9 |
| 1 | +3.69% | +5.88% | +2.194 | [+1.47, +2.92] | 9/9 |
| 3 | +4.68% | +5.40% | +0.722 | [+0.12, +1.30] | 7/9 |
| 10 | +4.46% | +4.98% | +0.524 | [−0.27, +1.21] | 6/9 |

Predictions 1 and 2 held (λ=10 at +0.524 in [−0.5, +0.8]; λ=0.3 at +1.869 in [+0.8, +2.6]).
**Predictions 3 and 4 failed:** the nominal argmax is λ=0.1, not λ=1, and the curve is not
single-peaked (it dips at 0.3 and rises again at 1).

**But the registered reading of that failure does not survive the sharper test, and I am not
claiming it.** §15.2 said that if λ=0.1 or 0.3 won, the claim was "mis-stated rather than wrong",
should read "`meta` wants λ ≤ 1", and §14's +1.054 would then be a **lower bound**. The trigger
fired. The conclusion does not. Pairing the lifts on the same folds:

| comparison | difference | CI | folds + | reading |
|---|---|---|---|---|
| `hlm_fang` lift(0.1) − lift(1) | +0.720 | **[−0.352, +1.780]** | 5/9 | **not resolved** |
| `hlm_fang` lift(0.1) − lift(0.3) | +1.045 | [+0.021, +2.165] | 5/9 | barely excludes zero, 5/9 |
| `hlm_fang` lift(0.3) − lift(1) — the "dip" | −0.326 | **[−1.301, +0.699]** | 4/9 | **noise** |
| `hlm_fang` lift(1) − lift(3) | **+1.473** | [+0.572, +2.351] | 7/9 | **resolved** |
| `hlm_fang` lift(3) − lift(10) | +0.198 | [−0.619, +1.151] | 4/9 | not resolved |
| `aqsoldb` lift(0.1) − lift(1) | −0.196 | **[−1.763, +1.382]** | 5/9 | **not resolved** |

So λ=0.1 is **not** measurably better than λ=1 on `hlm_fang` (5 of 9 folds, CI spanning zero), the
non-single-peakedness is a 4-of-9 noise artifact, and on AqSolDB the same comparison points the
*other* way and is equally unresolved. **The honest statement is a plateau, not a peak:**

> `meta`'s lift is **flat over λ ∈ [0.1, 1]** — two endpoints disagree about the argmax inside that
> range and neither can resolve it — and **falls off above λ=1**, which *is* resolved
> (`hlm_fang` +1.473, CI excluding zero, 7/9 folds; AqSolDB's curve does the same). `joint` prefers
> 3–10. λ=1 sits at the **top edge of meta's plateau**, so §14's +1.054 is a fair estimate of the
> effect there — **not** a demonstrated floor.

**The failure is a pre-registration error of a kind this document has already recorded once.**
`docs/19` §11.1's lesson was to register intervals, not one-sided thresholds. I registered an
**argmax over five points**, which is a *point* claim wearing a selection's clothes, against an
axis whose per-λ CIs are ~±1 point wide while the differences between neighbours are ~0.3–1.0. No
amount of data at 9 folds was going to resolve it, and I should have registered "the argmax lies in
λ ∈ [0.1, 1]" — which is what the data says, and which both endpoints satisfy. Predictions 1 and 2
were intervals and both held; the two that were point claims both failed. That is the lesson, not
the λ axis.

### 16.3 A dissociation that protects §14.3 from being over-read

§14.3 fitted the lift against the endpoint's own `joint` gain **across endpoints** at fixed λ and K:
slope +0.253 points per point, Spearman +0.917. It would be easy to read that as a law about the
lift in general. **Along λ, within one endpoint, it does not hold at all.** On `hlm_fang` the
`joint` gain is nearly flat across the five weights (+3.37 to +4.68, a 1.4× spread) while the lift
moves from +0.524 to +2.914 — a **5.6× spread** — and the largest lift sits at the λ where `joint`
is *weakest*, which is the opposite sign. §14.3's regression is a **cross-endpoint** relation about
how much alignment an endpoint has, not a statement that a bigger baseline implies a bigger lift
along any axis. The K axis in §16.1 is the third behaviour again: there base and lift rise together,
because K moves both.

**One gate asymmetry supports that reading.** Every `meta` cLogP setting in this arm passes the
health gate outright, while `joint` fails `main_val_falls` at 7 of 9 cells at both λ=0.1 and λ=0.3
(and passes at λ=10). At low λ the `joint` trunk is the less well-trained of the two, and part of
meta's large low-λ lift is it not having that problem. cLogP generalizes in 100% of cells at every
weight and `null_random` in 0%, so the discriminating check is clean throughout.

### 16.4 What changes, and what does not

**Unchanged:** §14's headline. +1.054 pooled over nine endpoints [+0.778, +1.333] is measured at
K=10 and λ=1, both of which these arms confirm are defensible choices — K=10 is the resolved argmax
over the grid, and λ=1 is inside the plateau. ~~The recommendation against the transport run is
also unchanged.~~ **Withdrawn (§17.1): that recommendation rested on a cost figure I had derived
rather than measured, and the arm cost ~10–17 GPU-h, not 25–75. It ran; see §19.**

**Changed:** the λ claim is narrowed from "`meta`'s optimum is λ=1" to "`meta`'s optimum is a
plateau over λ ∈ [0.1, 1], falling off above 1". Any sentence that named λ=1 as the optimum should
name the plateau instead — the difference matters because it means `meta` is *insensitive* to λ over
a decade, which is a more useful property than a sharp optimum and a weaker claim than the one I
registered.

**Still open and deliberately not run:** K=20 (unbracketed edge, ~15× cost); whether the plateau's
left edge extends below λ=0.1; and the D-MPNN, which cannot run the regime at all (§8).

> **NARROWED TWICE OVER BY §19.4–19.5 (2026-11-29).** Two corrections, and the second is the
> important one.
>
> *The plateau is wider than this section could see.* λ ∈ {0.01, 0.03} had not been measured when
> this was written. In $G_\text{self}$ the plateau extends down to **at least 0.03**, whose +3.473
> is the largest value anywhere on the AqSolDB curve — though it is **not resolved** against either
> λ=0.1 or λ=1 pairwise, so there is no claimable peak there either, and §16.2's lesson lands a
> third time.
>
> *The λ conclusions in this section are stated in the wrong metric.* $G_\text{self}$ normalizes by
> each arm's **own** base, and λ moves the base — `meta`'s base is 4.8% worse than `joint`'s at
> λ=0.01 and slightly better at λ=1. Read in post-TTT **absolute** MAE, the λ axis has a single
> resolved optimum at **λ=1** (−0.0269 [−0.0340, −0.0202]), and at λ=0.01 the sign **reverses**
> (+0.0254: a +1.664 relative lift on a worse trunk). So "a plateau over [0.1, 1]" is a statement
> about a per-arm-normalized ratio, not about which λ to pick. λ=1 remains the right choice and λ=10
> remains wrong; everything this section says to the left of 0.1 should be read in §19.5 instead.

## 17. Pre-registered: the transport run, and a cost figure I got wrong four times

Written and committed **2026-11-29, before the run started.** `meta_transport`: **540 cells over
540 trunks**, nine endpoints × $\{$`meta`, `joint`$\}$ × λ=1 × $K=10$ × 3 splits × **seeds 0–4** ×
2 auxiliary tasks, **`eval_fold: test`**, MLP (2,2) hidden 512, morgan, `instance_cap: null`,
`refit_main_head: false`, matched train-and-test inner loop.

**This is the first arm in the series whose numbers may be quoted**, and the reason it is running
is that my recommendation against it rested on an arithmetic error.

### 17.1 The correction

§§7, 9.6, 10.4 and 12.4 each recommended against the transport run, pricing it at **25–75 GPU-h**.
That figure was **derived, not measured**: `joint`'s 12.3 recorded GPU-h at 5 seeds × §5's
*isolated* "7.7× per epoch" for the inner loop. It missed two things.

1. **`paper_main_full` scores four TTT cells per trunk** — `steps` $\{10, 30\}$ × `lrs`
   $\{10^{-3}, 10^{-2}\}$. A `meta` arm needs exactly **one**, the matched $K{=}10$/$10^{-3}$ cell.
   Three quarters of that 12.3 GPU-h is TTT scoring this arm does not do.
2. **The matched baseline is already built.** All **270** test-fold `joint` cells exist at exactly
   `(2,2)/λ=1/K=10/lr=1e-3/instance/trunk`, over nine endpoints × 3 splits × seeds 0–4 × 2
   auxiliary tasks, with `instance_cap: None`, `refit_main_head: False` and the same
   `aux_tasks: [clogp, null_random]` — so `prefix(objective)` matches and they are poolable
   (CLAUDE.md). Verified by direct count, not assumed.

Measured directly instead: `meta_endpoints_lam1`'s 324 cells took ~2.5 h on 3 GPUs. **The honest
cost is ~10–17 GPU-h.** At that price the recommendation inverts, because this is the only thing
that converts the result from internal to quotable — every arm in §§7–16 is `eval_fold: val` at 3
seeds. **Lesson for the next cost estimate in this repo: price an arm from a measured arm of the
same shape, not from a per-epoch multiplier measured in isolation.** §10.2 already recorded that
the wall-clock column is unusable across arms; this is the same trap one level up.

**`joint` is included although those 270 cells exist.** It adds ~10–15% (no inner loop) and buys
two things: §9.1's matched-baseline-in-the-same-file property, needing no pooling argument at all;
and, because the MLP path is deterministic, a check that the retrained `joint` cells **reproduce
`paper_main_full`/`paper_adme_full` exactly**. That is a stronger version of §13's check — run
against the actual baseline a manuscript sentence would rest on. It prints first, and a non-zero
difference stops the read.

### 17.2 The recipe is frozen by measurement, not chosen here

$K=10$ is the resolved argmax over $\{1,4,10\}$ at this weight (§16.1: it beats $K{=}4$ by +0.997
[+0.066, +1.868] paired, 7/9 folds), and λ=1 sits inside meta's plateau (§16.2: flat over
λ ∈ [0.1, 1], falling off above 1). **Nothing is re-selected on the test fold.**

### 17.3 Predictions, as intervals

§16.2 is why there is not an argmax or a shape among them: those were the two that failed last
time, on an axis that could only ever resolve a plateau. The test-fold `joint` bases are **measured
in advance** and sit close to the validation-fold ones (mean +2.519% against +2.417%), so §14.3's
cross-endpoint regression — lift $= 0.253\cdot\text{base} + 0.443$, **fitted on validation folds** —
gives a genuine out-of-sample prediction here:

| endpoint | test `joint` base | §14.3 predicts | val lift (measured) |
|---|---|---|---|
| `aqsoldb` | +7.09% | +2.236 | +1.767 |
| `lipophilicity` | +4.89% | +1.681 | +1.683 |
| `hlm_fang` | +3.65% | +1.365 | +2.194 |
| `rlm_fang` | +3.48% | +1.323 | +1.426 |
| `solubility_fang` | +1.32% | +0.778 | +0.637 |
| `clearance_microsome` | +1.09% | +0.719 | +1.205 |
| `caco2_wang` | +0.76% | +0.636 | +0.353 |
| `mdr1_er_fang` | +0.21% | +0.497 | +0.135 |
| `ld50_zhu` | +0.17% | +0.486 | +0.085 |
| **pooled** | **+2.52%** | **+1.080** | **+1.054** |

1. **The pooled nine-endpoint test-fold lift is in $[+0.6, +1.6]$ points.** Centred on the
   regression's +1.080 and the validation-fold +1.054, wide enough to absorb a fold-type shift of
   about ±0.5. Below +0.6 would mean the effect does not survive the protocol change; above +1.6
   would mean the development estimate was *pessimistic*, which nothing so far suggests.
2. **The lift is positive on at least 6 of 9 endpoints.** Validation gave 9/9, but `ld50_zhu`
   (+0.17% base) and `mdr1_er_fang` (+0.21%) are coin-flips at this size.
3. **The `null_random` *objective* control stays in $[-0.5, +0.5]$ pooled.** **This is the most
   important prediction in the arm.** §15's opening showed the lift is specific to a real auxiliary
   task (−0.037 [−0.166, +0.086] with noise as the objective); if that fails *high* here, the lift
   is not alignment and nothing else in this section may be quoted.
4. **`caco2_wang`, `mdr1_er_fang` and `ld50_zhu` each stay in $[-1.0, +1.0]$** — §13's prediction 4
   and §12.3's narrowed claim, now at test folds.
5. **Spearman(validation per-endpoint lift, test per-endpoint lift) over the nine is in
   $[+0.5, +1.0]$** — whether the per-endpoint *pattern* transports, not just the pooled mean. The
   two columns above already disagree in places (`hlm_fang` +2.194 measured against +1.365
   predicted), so this is not guaranteed by prediction 1.

### 17.4 What it still cannot establish

**MLP-only**: the D-MPNN cannot run the regime (§8), so this is not a claim about the paper's graph
results. **λ=1 is not the paper's `joint` weight** (3–10), so adopting `meta` means adopting a
different auxiliary weight, which §9.2 priced at −0.811 points for `joint` on its own. And it is one
architecture, `(2,2)`, where `paper_main_full` sweeps seven. **The sentences remain the user's.**

## 18. Pre-registered: where meta's λ plateau ends

`meta_lam_edge`, committed at the same time: **72 cells over 72 trunks**, AqSolDB, λ ∈ {0.01, 0.03},
$\{$`meta`, `joint`$\}$, $K=10$, 3 splits, seeds 0–2, `eval_fold: val`. ~1–2 GPU-h. Ungated —
selection stage on the development endpoint, like `meta_k1_lam1`.

§16.2 showed the lift is **flat over λ ∈ [0.1, 1]**. §9.3 measured the other end: at λ=0 the gain is
**−1.278**, 3.8 points behind λ=0.1 in 9/9 folds, with the auxiliary head drifting to 0.678 of its
floor because the only gradient it receives is the second-order one. So the plateau holds at 0.1 and
the floor falls out by 0, and **nothing has been measured in between**. With the existing cells this
gives a **seven-point curve** on AqSolDB: 0, 0.01, 0.03, 0.1, 1, 3, 10.

The question is mechanistic: §9.3 established that λ anchors the **trunk**, not the head — a ridge
refit of the drifted head did not restore the gain. This locates **how little anchor the trunk
needs**.

**Predictions, as intervals on differences rather than shapes.**

1. **The λ=0.03 lift is in $[+0.5, +2.0]$** — still on or near the plateau, whose λ=0.1 value is
   +1.571.
2. **The λ=0.01 lift is in $[-1.5, +1.5]$** — deliberately wide. This is where the collapse may
   begin, and λ=0's −1.278 is inside the interval on purpose: a value near the bottom would mean
   the anchor is already gone at 0.01.
3. **lift(λ=0.1) − lift(λ=0.01), paired per fold, is in $[0, +3.0]$** — the collapse *direction*, as
   a pairwise difference with its own CI. §16.2 showed this is the only form this axis can resolve;
   the full span from λ=0.1 to λ=0 is 3.8 points, so +3.0 is the physical ceiling if the collapse is
   complete by 0.01.
4. **The auxiliary head's drift at λ=0.01, `aux_loss_val / aux_floor_val`, is in $[0.30, 0.70]$** —
   between λ=1's 0.272 and λ=0's 0.678. This tests §9.3's anchor mechanism directly rather than only
   its consequence, and it is the prediction most likely to be informative if 1–3 come out flat.

---

## 19. §§17–18 scored: the transport holds on all five; the λ edge failed three of four, and the metric made the peak

Scored 2026-11-29 from `results/meta_transport.jsonl` (540 cells, 540 trunks) and
`results/meta_lam_edge.jsonl` (72 cells, 72 trunks), both merged with **0 duplicate keys** and all
eight shards `exit 0`. `scripts/exploratory/meta_followups.py` reproduces §17's five and §18's four predictions
verbatim as `PREDICTIONS_17` / `PREDICTIONS_18`. The eighteen earlier verdicts (§§11, 13, 15) came
back byte-identical, which is the regression test that the new blocks did not disturb the old ones.

**Five of nine predictions held. The four failures are all in §18, and they failed *upward* — which
turned out to be a measurement artifact of my own choice of metric, not a property of λ.**

### 19.1 The determinism gate, which had to pass before anything else was read

```
determinism gate vs paper_main_full/paper_adme_full (270 joint cells):
  max |d base_mae| 0.000e+00, max |d delta_mae| 0.000e+00  -> EXACT
```

All **270** retrained `joint` cells reproduce the paper's existing ones **bitwise**, on both
`base_mae` and `delta_mae`, across 9 endpoints × 3 splits × seeds 0–4 × 2 aux tasks. This is the
strongest provenance statement available in the series: the transport's baseline is not *comparable
to* the paper's baseline, it **is** the paper's baseline, recomputed from scratch in a different
config and landing on the same bits. §9.1's lesson — a missing baseline is how a confound hides — is
satisfied inside a single file, with no pooling argument and no appeal to the prefix rule.

It also retires a standing worry. CLAUDE.md records that a `joint` trunk depends on the config's aux
head prefix, and that two files disagreeing on it are not poolable; here the prefix matched *and the
result confirms it empirically* rather than by inspection of the YAML.

### 19.2 §17: all five predictions held

| endpoint | `joint` | `meta` | lift | CI | folds |
|---|---|---|---|---|---|
| `aqsoldb` | +7.09 | +8.58 | **+1.494** | [+0.64, +2.38] | 11/15 |
| `lipophilicity` | +4.89 | +7.42 | **+2.528** | [+2.06, +3.01] | 15/15 |
| `hlm_fang` | +3.65 | +5.25 | **+1.604** | [+1.07, +2.14] | 14/15 |
| `rlm_fang` | +3.48 | +4.98 | **+1.508** | [+0.96, +2.06] | 14/15 |
| `solubility_fang` | +1.32 | +1.61 | +0.280 | [−0.25, +0.85] | 9/15 |
| `clearance_microsome` | +1.09 | +1.64 | +0.552 | [−0.25, +1.21] | 11/15 |
| `caco2_wang` | +0.76 | +0.90 | +0.132 | [−0.27, +0.51] | 10/15 |
| `mdr1_er_fang` | +0.21 | +0.22 | +0.005 | [−0.32, +0.31] | 7/15 |
| `ld50_zhu` | +0.17 | +0.23 | +0.056 | [−0.28, +0.31] | 12/15 |
| **pooled** | | | **+0.907** | **[+0.675, +1.153]** | **103/135** |

1. **Pooled lift in [+0.6, +1.6] — HELD at +0.907** [+0.675, +1.153]. Registered on §14.3's
   cross-endpoint regression, which predicted +1.080 out of sample from test-fold `joint` bases; the
   validation-fold value was +1.054. The test-fold number is ~14% below the validation one, inside
   the interval and in the direction a fold-type shift predicts.
2. **Positive on ≥ 6 of 9 — HELD at 9/9.** The two I named as coin-flips (`ld50_zhu` +0.056,
   `mdr1_er_fang` +0.005) came out positive but indistinguishable from zero, which is what their
   near-zero `joint` bases predict.
3. **The `null_random` *objective* control in [−0.5, +0.5] — HELD at −0.020** [−0.143, +0.100],
   63/135 folds positive. The specificity result replicates at the paper's protocol: validation gave
   −0.037. This was the arm's load-bearing control — a failure high would have meant the lift is the
   inner loop's regularization rather than alignment, and nothing else could have been quoted.
4. **`caco2_wang`, `mdr1_er_fang`, `ld50_zhu` each in [−1.0, +1.0] — HELD, HELD, HELD.** §12.3's
   narrowed claim survives the move to test folds: meta multiplies an alignment, it does not
   manufacture one where the auxiliary gradient is orthogonal.
5. **Spearman(validation lift, test lift) over the nine in [+0.5, +1.0] — HELD at ρ = +0.900**
   (p = 0.0009). The per-endpoint *pattern* transports, not merely the pooled mean — so the
   validation-fold selection work in §§7–16 was not selecting on fold-type noise.

Health gate as required before any of the above was read: `clogp` passes `aux_generalizes` at 99%
(`joint`) and 100% (`meta`), `null_random` fails it at 0%. The `FAIL` verdicts come from the 100%
bar on `main_val_falls` at 93–96%, the established pattern rather than a defect.

### 19.3 The check I did not register, and which is what makes §17 quotable

$G_\text{self} = -100 \cdot \Delta\text{MAE} / \text{base MAE}$ is normalized by **each arm's own
base**. Two arms whose trunks differ therefore have different denominators, and a worse-trained
trunk with more headroom can post a larger *relative* gain while ending at a worse *absolute* error.
Nothing in §17's five predictions tested for that, so I checked it before writing this section.

Post-TTT MAE, `meta` minus `joint`, paired on the same 135 folds:

| endpoint | `joint` base | `meta` base | `joint` adapted | `meta` adapted | Δ adapted | CI | |
|---|---|---|---|---|---|---|---|
| `aqsoldb` | 1.1263 | 1.1096 | 1.0515 | 1.0197 | **−0.0317** | [−0.0436, −0.0204] | meta lower |
| `lipophilicity` | 0.6747 | 0.6772 | 0.6416 | 0.6269 | **−0.0147** | [−0.0214, −0.0085] | meta lower |
| `rlm_fang` | 0.4812 | 0.4789 | 0.4646 | 0.4551 | **−0.0095** | [−0.0163, −0.0029] | meta lower |
| `hlm_fang` | 0.4071 | 0.4042 | 0.3924 | 0.3831 | **−0.0092** | [−0.0136, −0.0043] | meta lower |
| `clearance_microsome` | 0.4289 | 0.4240 | 0.4245 | 0.4174 | −0.0071 | [−0.0149, +0.0002] | — |
| `solubility_fang` | 0.3853 | 0.3885 | 0.3803 | 0.3824 | +0.0021 | [−0.0034, +0.0075] | — |
| `ld50_zhu` | 0.5423 | 0.5438 | 0.5412 | 0.5427 | +0.0016 | [−0.0111, +0.0138] | — |
| `caco2_wang` | 0.4012 | 0.4043 | 0.3982 | 0.4010 | +0.0027 | [−0.0065, +0.0140] | — |
| `mdr1_er_fang` | 0.4176 | 0.4221 | 0.4167 | 0.4211 | +0.0044 | [−0.0024, +0.0133] | — |

**Pooled relative change in adapted MAE: −0.904% [−1.538, −0.230], 86 of 135 folds lower.** The CI
excludes zero. Four endpoints are individually resolved in `meta`'s favour, five are not resolved,
and **none is resolved in `joint`'s favour**.

Two things this establishes that §17's own predictions do not. The bases are near-identical
everywhere (`meta` 1.1096 against `joint` 1.1263 on `aqsoldb`, 0.4042 against 0.4071 on `hlm_fang`),
so at λ=1 the lift is **not** a handicap being undone — the two regimes start from the same place
and `meta` ends lower. And the +0.907 $G_\text{self}$ lift corresponds to a real ≈0.9% lower
absolute error, which is the form a manuscript sentence would need.

### 19.4 §18: three of four failed, and the direction was up

| λ | `joint` | `meta` | lift | CI | folds | aux/floor |
|---|---|---|---|---|---|---|
| 0 (§9.3) | — | — | −1.278 | — | 0/9 | 0.678 |
| **0.01** | +6.26 | +7.92 | **+1.664** | [−0.24, +3.73] | 7/9 | 0.453 |
| **0.03** | +5.82 | +9.29 | **+3.473** | [+2.24, +4.75] | 9/9 | 0.380 |
| 0.1 | +6.58 | +8.15 | +1.571 | — | — | 0.310 |
| 1 | +7.39 | +9.16 | +1.767 | — | — | 0.264 |
| 3 | +7.62 | +8.95 | +1.330 | — | — | 0.252 |
| 10 | +8.06 | +8.48 | +0.420 | — | — | 0.257 |

1. **λ=0.03 in [+0.5, +2.0] — FAILED at +3.473.** Nearly double the plateau, 9/9 folds.
2. **λ=0.01 in [−1.5, +1.5] — FAILED at +1.664**, above the interval rather than below it.
3. **lift(0.1) − lift(0.01) in [0, +3.0] — FAILED at −0.093** [−2.408, +2.072], not resolved.
4. **aux/floor at λ=0.01 in [0.30, 0.70] — HELD at 0.453.**

I had registered all three failures on the assumption that the plateau's left edge lies somewhere in
(0, 0.1) and that the collapse toward λ=0's −1.278 would be visible by 0.01. Both halves were wrong:
the lift at 0.01 is still strongly positive, and 0.03 is the largest value anywhere on the curve.

**But the apparent peak is not resolved.** Paired per fold, in the only form §16.2 showed this axis
admits:

```
lift(0.03) - lift(0.1)     +1.902  [-0.120, +3.871]  6/9  not resolved
lift(0.03) - lift(1)       +1.706  [-0.238, +3.531]  6/9  not resolved
lift(0.03) - lift(0.01)    +1.809  [+0.128, +3.951]  6/9  RESOLVED
lift(0.03) - lift(3)       +2.143  [+0.228, +4.238]  6/9  RESOLVED
lift(0.01) - lift(0.1)     +0.093  [-2.072, +2.408]  4/9  not resolved
```

So λ=0.03 is resolved above λ=0.01 and above λ=3, and **not** resolved against either λ=0.1 or λ=1 —
the plateau's interior. This is §16.2's lesson arriving a third time: a point estimate that nearly
doubles its neighbours still does not survive a paired test when the per-fold spread is this wide.
**There is no claimable peak at λ=0.03.** What is claimable is that the plateau extends at least down
to 0.03, which is further left than §16 concluded, and that λ=0.01 is the first λ whose own CI
includes zero.

### 19.5 Why §18's predictions failed: the metric made the peak

Predictions 1–3 were all registered on $G_\text{self}$, and §19.3's check applied to the λ axis
explains the whole shape. Post-TTT MAE on the same folds:

| λ | `joint` adapted | `meta` adapted | Δ adapted | CI | |
|---|---|---|---|---|---|
| 0.01 | 1.0067 | 1.0321 | **+0.0254** | [−0.0057, +0.0639] | not resolved, sign **reversed** |
| 0.03 | 1.0147 | 1.0039 | −0.0108 | [−0.0326, +0.0137] | not resolved |
| 0.1 | 1.0099 | 0.9943 | −0.0156 | [−0.0388, +0.0098] | not resolved |
| **1** | 0.9917 | **0.9648** | **−0.0269** | **[−0.0340, −0.0202]** | **meta lower** |
| 3 | 0.9969 | 0.9737 | −0.0232 | [−0.0356, −0.0117] | meta lower |
| 10 | 0.9854 | 0.9863 | +0.0009 | [−0.0122, +0.0149] | not resolved |

The two curves disagree, and the disagreement is systematic. In $G_\text{self}$ the apparent optimum
drifts **left** to 0.03; in adapted MAE the best value is **λ=1**, it is the largest in magnitude,
and it is one of only two λ resolved at all. At λ=0.01 the sign **reverses**: a +1.664 relative lift
corresponds to an adapted MAE **0.0254 worse** than `joint`'s.

The mechanism is in the base columns. `meta`'s base at λ=0.01 is 1.1233 against `joint`'s 1.0722 —
4.8% worse — and at λ=0.03 it is 1.1061 against 1.0758, 2.8% worse, while at λ=1 it is 1.0584
against 1.0684, slightly *better*. At small λ the trunk anchor is weak, `meta` trains a worse trunk
(and trains it longer: `best_epoch` 25.6 at λ=0.01 against 16.4 at λ=1), TTT then recovers more of
the ground it lost, and $G_\text{self}$ — dividing by that inflated base — reads the recovery as a
larger gain. The absolute error never gets there.

**The lesson, which generalizes past this axis:** a per-arm-normalized gain is a *diagnostic*, not a
model-selection criterion across arms whose bases differ. It is the $\Delta$MAE analogue of the rule
CLAUDE.md already states for cosines — never compare a raw cosine across runs whose trunks differ —
and of the `instance_cap` and refit traps, where the instruction is likewise to diagnose with a
quantity the nuisance parameter cannot reach. Every λ comparison in §§9, 15, 16 and 18 was made in
$G_\text{self}$, and §16's λ conclusions are the ones affected. It also explains, retroactively, why
the λ axis has resisted resolution across three attempts while the K axis resolved immediately:
along K all arms share λ=1 and therefore comparable bases, while λ moves the base itself.

### 19.6 The anchor mechanism, which is the one §18 prediction that held

`aux_loss_val / aux_floor_val` for `meta`, across the full curve: **0.678** (λ=0, §9.3), 0.453,
0.380, 0.310, 0.264, 0.252, 0.257 at λ = 0.01, 0.03, 0.1, 1, 3, 10. Monotone decreasing and
saturating near 0.25 — the auxiliary head is held progressively closer to a real fit on the auxiliary
task as λ grows, exactly the mechanism §9.3 proposed from the λ=0 collapse, now measured over three
orders of magnitude rather than inferred from one endpoint.

This is the sharpest thing §18 produced, and it is worth noting *why*: prediction 4 was the only one
of the four registered on a quantity that is not normalized per arm.

### 19.7 What changes in the earlier sections

**§14's headline is unchanged and is now confirmed at the paper's protocol.** +1.054 on validation
folds becomes **+0.907 [+0.675, +1.153]** on test folds at 5 seeds, 9/9 endpoints positive, with the
`null_random` objective control at −0.020 and the per-endpoint pattern transporting at ρ = +0.900.
The determinism gate is EXACT. This is the first number in the series that may be quoted — **at
matched λ, which §19.9 shows is a narrower claim than it sounds.**

**§16.2's conclusion is narrowed, not reversed.** "A plateau over [0.1, 1], falling off above 1" was
read off $G_\text{self}$. The plateau in $G_\text{self}$ in fact extends down to at least 0.03, and
in adapted MAE the λ axis has a single resolved optimum at λ=1 with λ=3 close behind. Both readings
agree that λ=1 is a defensible choice and that λ=10 is not; they disagree about everything to the
left of 0.1, and the adapted-MAE reading is the one to trust for selection.

**§16.3's three-way dissociation survives and gains a fourth leg.** Along λ the `joint` base rises
monotonically (+6.26 → +8.06 across 0.01 → 10) while `meta`'s $G_\text{self}$ stays nearly flat
(+7.92 to +9.29, no trend) — so the lift shrinks at large λ mostly because **`joint` catches up**,
not because `meta` degrades. That is a different statement from "meta's λ optimum is 1" and a better
one.

**§17.1's cost correction is confirmed.** The arm was priced at ~10–17 GPU-h against the ~25–75 I had
quoted four times; 612 cells finished in ~3.2 h wall on 3 GPUs, with one shard artificially slowed
because I put `meta_lam_edge` on a card that already held a transport shard.

### 19.8 What is still not established

- **MLP only.** §8 stands: the D-MPNN cannot run this regime without the engineering deferred to
  `docs/22`. Every number in §§17–19 is `mlp` (2,2) hidden 512 on Morgan fingerprints.
- **λ=1, chosen before §19.5 was known.** It survives the absolute-error test and is the resolved
  optimum there, so the choice is defensible — but it was made on $G_\text{self}$ evidence, and the
  λ axis has now failed to resolve under that metric three times.
- **No λ below 0.01, and λ=0 only on one endpoint.** The collapse to −1.278 happens somewhere in
  (0, 0.01] in $G_\text{self}$ and is already visible at 0.01 in adapted MAE, where the sign
  reverses. Locating it precisely would need a λ ∈ {0.001, 0.003} arm, and nothing currently rests
  on it.
- **The λ findings are AqSolDB-only**, 9 folds, validation. §16.2 already showed the λ axis behaves
  differently on `hlm_fang`, and §19.5 gives a reason to expect per-endpoint variation: the base
  moves with λ at a rate that depends on how much the endpoint's trunk relies on the auxiliary
  anchor.
- **Whether `meta` is the better *recipe*, as opposed to a real mechanism** — §19.9. The advantage
  is not resolved against `joint` at λ=3 or λ=10, and no `meta` arm exists at those λ on test
  folds. This is the gap that most limits what a manuscript sentence could claim.
- **Whether `meta` enters the manuscript, and in what words, is the user's call.** This document
  records measurements; the prose is not Claude's to write.

### 19.9 The check a reviewer would ask for, which narrows the headline

Not pre-registered, and found while answering the plainest possible question — *does `meta` beat
`joint`?* §§17 and 19.3 both compare the two regimes at **matched λ=1**. That is the right
comparison for the mechanism question and it is the paper's own `joint` recipe, but it is not the
only `joint` the paper has: `paper_main_full` and `paper_adme_full` run λ ∈ {0.3, 1, 3, 10}, and
`joint`'s adapted MAE improves as λ grows. Comparing against each λ separately — never selecting
`joint`'s λ on the test fold — gives:

| `joint` λ | n | `joint` adapted | `meta`(λ=1) adapted | rel % | CI | |
|---|---|---|---|---|---|---|
| 0.3 | 135 | 0.5263 | 0.5166 | **−1.539** | [−2.139, −0.947] | meta lower |
| 1 | 135 | 0.5234 | 0.5166 | **−0.904** | [−1.538, −0.230] | meta lower |
| 3 | 135 | 0.5201 | 0.5166 | −0.146 | [−0.938, +0.623] | **not resolved** |
| 10 | 135 | 0.5226 | 0.5166 | −0.493 | [−1.562, +0.551] | **not resolved** |

**`meta`'s advantage is resolved against `joint` at λ ≤ 1 and is *not* resolved against a λ-tuned
`joint`.** `meta` at λ=1 still has the lowest adapted MAE of any arm on the grid (0.5166 against
`joint`'s best fixed-λ 0.5201), but the margin against λ=3 is −0.146% with a CI four times its
width. Retuning `joint`'s auxiliary weight from 0.3 to 3 buys 1.18%; switching from `joint`(λ=1) to
`meta`(λ=1) buys 0.90%. **The two levers are the same size**, and the series has only ever pitted
them against each other at one λ.

So the honest split, and the two statements answer different questions:

- **Mechanism — established.** Holding the loss fixed at λ=1, adding the inner loop lowers error by
  0.904% [−1.538, −0.230], with the `null_random` *objective* control at −0.020 ruling out
  inner-loop regularization as the cause. The inner loop does something real and it is alignment.
- **Practice — not established.** "Use `meta` instead of `joint`" does not follow, because `joint`
  with a tuned λ closes most of the gap. A sentence claiming `meta` is the better recipe would need
  `meta` measured across λ ∈ {0.3, 3, 10} on test folds — which the series has never run, since
  every λ arm is AqSolDB-only, validation-fold, and read in $G_\text{self}$.

This is §9.1's lesson in its original form — a missing arm is how a confound hides — and I walked
into it from the other side. §9.1 made me include `joint`(λ=1) in the transport so the baseline
could not drift; what I did not include was `meta` at the λ values `joint` prefers. The determinism
gate guaranteed the baseline was *correct*, which is a different property from its being the
*strongest* baseline available.

**What would settle it:** a `meta` arm at λ ∈ {3, 10} on test folds, nine endpoints, seeds 0–4 —
the same shape as `meta_transport`, so ~10–17 GPU-h by §17.1's rule of pricing from a measured arm.
That is the one measurement the series still needs before `meta` could be recommended rather than
merely demonstrated. It is not started, and whether it is worth running is the user's call.
