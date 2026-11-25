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

`tests/test_meta_regime.py`, 35 cases. The suite is **456 passing** (was 421). The one failure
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
  loss falls 0.52 → 0.073 within 4 inner steps.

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

*Pending — the selection stage has not been run. Nothing above this line was written with knowledge
of its outcome.*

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
