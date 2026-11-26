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
folds, seeds 0–2 × {random, scaffold, umap}. Scored by `scripts/meta_select.py`, which reproduces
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
> varies only the inner step: its JT baseline minimises exactly $L_{CE} + \gamma L_{\rm BYOL}$ at
> $\gamma = 0.1$, the same number as our $\lambda = 0.1$. The matched arm for us is **joint at
> $\lambda = 0.1$**, which §6's grid never included. It is running as
> `experiments/configs/meta_select_joint01.yaml`; §9 reports it, and until then +0.76 is an upper
> bound on the inner loop's contribution, not a measurement of it.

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
agreeing at initialisation, collapsing to ≈chance (17 of 28) once training starts. And the head's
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
