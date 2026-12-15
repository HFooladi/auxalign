# The D-MPNN's split point, re-selected on validation by the paper's own protocol

**§1–3 record why the graph encoder's split point had to be re-selected and what the selection
stage found. §4–6 are the pre-registration** for the transport run, and
`scripts/exploratory/run_dmpnn_arch.sh dmpnn_transport_arch` refuses to launch until this file is committed —
the same device as `docs/09`, `docs/13`, `docs/14` and `docs/15`.

Everything here uses the paper's definitions. A *split point* is
$(d_{\mathrm{enc}}, d_{\mathrm{head}})$; the model is a shared encoder branching into two
architecturally identical heads; the frozen configuration is the *selected recipe*; and the three
reported effects are $G_{\mathrm{self}}$, $G_{\mathrm{prod}}$ and $G_{\mathrm{best}}$ of
Equation (2). **No new metric, notation or selection criterion is introduced anywhere in this
document.** Where this stage departs from `docs/15`, it departs *towards* the paper, not away.

## 1. Why the split point had to be re-selected

`docs/15` §3–4 chose (2,0) on $G_{\mathrm{self}}$ — Equation (2)'s gain relative to the same model
unadapted. $G_{\mathrm{self}} = 100\% \times (\mathrm{MAE_{base}} - \mathrm{MAE_{TTT}}) /
\mathrm{MAE_{base}}$ is a ratio against **each model's own baseline**, so a model with a worse
baseline can rank first on it while being the worst predictor in the grid. That is what happened.

`results/dmpnn_aqsoldb_recipe.jsonl`, AqSolDB, cLogP, $K = 10$, at the frozen $\lambda = 1$
(n = 6 per cell — 2 splits × 3 seeds):

| split point | unadapted MAE | adapted MAE | $G_{\mathrm{self}}$ |
|---|---|---|---|
| (3,2) | **0.9636** | **0.9924** | −2.99 |
| (2,1) | 0.9727 | 1.0035 | −3.17 |
| (3,1) | 0.9857 | 1.0074 | −2.21 |
| **(2,0) ← the frozen recipe** | **1.1676** | **1.1404** | **+2.33** |
| (3,0) | 1.1779 | 1.1788 | −0.08 |

The frozen recipe ranks **first on $G_{\mathrm{self}}$ and last on adapted MAE**. (3,2)'s
*unadapted* model beats (2,0)'s *adapted* model by 13%, and by 21% on the `umap` split (1.0239
against 1.2963). Pooling over $\lambda$ instead of fixing it at 1 gives the same ordering, and so
does `null_random`, so this is model quality and not an aux-task effect.

**The paper already contains the metric that settles it.** $G_{\mathrm{best}} = 100\% \times
(\mathrm{MAE_{best}} - \mathrm{MAE_{TTT}}) / \mathrm{MAE_{best}}$, where $\mathrm{MAE_{best}}$ is
"the lowest unadapted test MAE of any model in the grid", taken at the same endpoint, split and
seed. Because that denominator is **shared across the grid**, ranking on $G_{\mathrm{best}}$ is
ranking on adapted error: it is indifferent to *where* a model's capacity came from, which is
exactly the property $G_{\mathrm{self}}$ lacks. `scripts/max_gain.py` has computed all three gains,
plus the `null_random` floor through the identical argmax, since `docs/12`.

So this is not a new criterion invented for the graph encoder. It is Equation (2) applied unchanged,
and `docs/12` §2 already states the principle: *"'gain over the baseline' is three different
questions."* `docs/15` answered the wrong one of the three.

## 2. The mechanism: the split-point series is not parameter-conserving for a graph encoder

**The encoder stays weight-tied — the Chemprop and CheMeleon architecture the paper cites.** The
paper's *definition* is followed identically: total depth fixed at $d_{\mathrm{enc}} +
d_{\mathrm{head}} = 4$, the split point is $(d_{\mathrm{enc}}, d_{\mathrm{head}})$, seven points.
What does **not** carry over is the parameter-conservation *consequence*, and leaving that implicit
is what allowed §1 to happen.

Message passing reuses one matrix at every iteration (`models/trunks.py:58`), so
`build_trunk("dmpnn", depth=k)` is **205,800 parameters for k = 1, 2, 3 and 4 alike** (verified
directly). $d_{\mathrm{head}}$ then deepens both heads (`models/model.py:148`), so along the
conserving series the encoder does not shrink and total capacity grows:

| split point | MLP encoder / aux head | MLP total | D-MPNN encoder / aux head | D-MPNN total |
|---|---|---|---|---|
| (4,0) | 1,837,056 / 513 | **1,837,569** | 205,800 / 301 | **206,101** |
| (3,1) | 1,574,400 / 263,169 | **1,837,569** | 205,800 / 90,601 | **296,401** |
| (2,2) | 1,311,744 / 525,825 | **1,837,569** | 205,800 / 180,901 | **386,701** |
| (1,3) | 1,049,088 / 788,481 | **1,837,569** | 205,800 / 271,201 | **477,001** |

The MLP is conserved exactly — one 512-unit layer is 262,656 parameters in the encoder and in a head
alike — while the D-MPNN spans **2.3×**. `docs/15` §1 recorded the depth half of this ("shortening
it changes the receptive field rather than the capacity") but not the consequence for the head.

**The compensating virtue, and why weight-tying is a reasonable place to stand.** The paper's
*other* series — $d_{\mathrm{head}} = 0$ at $d_{\mathrm{enc}} = 1, 2, 3, 4$, which the paper added
"to isolate the effect of encoder depth" — is for a tied D-MPNN **exactly constant in capacity**:
206,101 parameters at every depth, so it varies receptive field and nothing else. For the MLP that
same series *does* change capacity (1,049,088 → 1,837,056). So the two series decompose a tied graph
encoder into **pure receptive field** and **pure head capacity**, which is a cleaner decomposition
than the MLP gets — just a different one. A reader comparing the two encoders' series must be told
they mean different things, which is what this section is for.

**Untying was considered and rejected.** One message matrix per iteration (as `GINEEncoder` already
does) would make the series parameter-conserving to **0.23%** — 386,101 to 387,001 across the four
points, against the MLP's exact 1,837,569, since an untied message matrix is 90,000 parameters
against a head layer's 90,300. It was rejected because it would stop being the published D-MPNN the
paper cites (the released `chemeleon_mp.pt` contains exactly one shared message matrix), would
require a `models/trunks.py` change, and would make the new arm inconsistent with roughly 97k
existing `dmpnn` rows, including the phase 1–3 encoder-invariance checks.

## 3. The MLP is a built-in control, and it confirms the diagnosis

§2 predicts that the quality/gain inversion appears **only** where the series fails to conserve
capacity. `dev/shards/` tests that directly: all three encoders on the same series, joint regime,
cLogP, divergent cells excluded by the paper's predefined rule.

| encoder | series conserves capacity? | unadapted MAE across the series | $G_{\mathrm{self}}$ |
|---|---|---|---|
| **mlp** | **yes** | **flat: 0.6138–0.6265** (range 0.013) | mildly *increasing* |
| **dmpnn** | no | **0.6310 → 0.5875 → 0.5502 → 0.5424 → 0.5418** | **+1.99 → +1.15 → +0.82 → +0.47 → −0.17** |
| **gine** | no | 0.6524 → 0.5845 | +2.04 → −0.99 → −4.77 → −37.44 |

For the D-MPNN the $G_{\mathrm{self}}$ ranking is the **exact reverse** of the quality ranking, on a
second dataset pool (aqsoldb + lipophilicity) and a second encoder. **The MLP shows neither
effect** — its unadapted MAE is flat to 0.013 across all seven split points, and its
$G_{\mathrm{self}}$ rises mildly with capacity rather than falling.

This is a stronger form of the headroom argument than `docs/15` §8 could make. §8.4 had to concede
that the cross-encoder cosine comparison *"cannot be corrected from what is on disk"*, because the
MLP and D-MPNN trunks differ 8.9× in width and `random_projection_cosine` is not a recorded field.
The version here needs no correction: it is **within one encoder**, the capacity-conserving MLP is
the control, and the mechanism is a parameter count already on every row
(`n_trunk_params`/`n_branch_params`, `sun.py:119`).

Whether this becomes a reported result rather than a protocol note is deferred until the transport
run is in hand (the user's decision). It is recorded here either way, because it is the reason §4
exists.

## 3.1 A second, independent defect: the models were epoch-truncated

Table S2 lists "Epochs / patience: 60 / 12" under *Fixed for every run*. For the MLP that cap is
slack. **For the graph encoder it is binding**, in `results/dmpnn_transport.jsonl`:

| endpoint | cells reaching the 60-epoch cap | mean best epoch |
|---|---|---|
| `lipophilicity` | **24 / 30 (80%)** | **51.7** |
| `mdr1_er_fang` | 20 / 30 (67%) | 49.7 |
| `aqsoldb` | 9 / 30 (30%) | 36.8 |
| **overall** | **53 / 90 (59%)**, and 52 of those 53 had their best epoch at ≥ 48 | 46.1 |

Not inferred from `best_epoch` alone — confirmed in `dmpnn_transport_curves.jsonl`, where several
cells have their best epoch at the *final* epoch with validation loss still falling
(`lipophilicity`/`random`/seed 3: 0.3320 at epoch 30 → 0.2882 at 45 → 0.2799 at 59). **80% of the
cells on the endpoint `docs/15` §5 named as the falsifier were truncated.**

The frozen split point is the worst offender, which ties back to §2 — with 301 head parameters,
(2,0) is both the weakest and the slowest-converging shape:

| split point | mean best epoch | reached the cap |
|---|---|---|
| **(2,0) ← frozen** | **37.7** | **30 / 96** |
| (3,0) | 32.1 | 18 / 96 |
| (2,1) | 26.6 | 14 / 96 |
| (3,1) | 23.5 | 6 / 96 |
| (3,2) | 20.9 | 2 / 96 |

CheMeleon's SI §S5 corroborates the reading rather than contradicting it: fine-tuning *from
pretrained weights* reaches minimum validation loss "within fewer than 10 epochs", so a
from-scratch graph encoder needing more than 60 is expected. The fix is one field — `epochs` — with
`patience` left at 12 so that patience does the stopping.

**The predicted direction matters, and it is the reason to do this at all.** By §1–3,
$G_{\mathrm{self}}$ is anti-correlated with model quality for this encoder, so training to
convergence and choosing a stronger split point should both make the encoder better and
$G_{\mathrm{self}}$ *smaller*. Both fixes are therefore expected to **strengthen** `docs/15` §7.3's
negative result, not threaten it. They remove the reviewer objection "you undertrained and
undersized your graph encoder" instead of inviting it.

## 3.2 What the selection stage ran

`experiments/configs/exploratory/dmpnn/dmpnn_arch_select.yaml`, committed before it ran (the launcher refuses an
uncommitted grid). It follows the paper's §"Hyperparameter selection protocol" **as written** —
hyperparameters "were selected once on a single development endpoint, AqSolDB, using its validation
folds (seeds 0–2; random, scaffold and UMAP splits), and then applied unchanged":

- **AqSolDB alone**, `eval_fold: val`, seeds 0–2, `random`/`scaffold`/`umap`. No test label enters
  the selection, which is what the paper's own open decision asks for. Because the protocol uses one
  development endpoint, `lipophilicity` and `mdr1_er_fang` stay genuinely held out, as `docs/15` §5
  requires.
- **The paper's seven split points**, not a new grid: the conserving series (1,3), (2,2), (3,1),
  (4,0) plus the $d_{\mathrm{head}} = 0$ series (1,0), (2,0), (3,0). `depth=1` is valid and performs
  zero message-passing updates — a meaningful anchor rather than an error.
- $K \in \{10, 30\}$, because the paper's selected recipe says 30 and `docs/15` §3 says 10, and $K$
  was chosen at the *old* split point. $\lambda$ is **not** re-selected; it stays at the paper's 1,
  since `docs/13` §10 is explicit that re-selecting an axis now would be selection on the re-run.
- `hidden: 300`, the graph-encoder convention. **No width axis**: the paper sweeps none for the MLP,
  and adding one only for the graph encoder would be a local invention.
- `epochs: 200`, `patience: 12`, `instance_cap: null`, `refit_main_head: false`.

**126 trained models, 252 cells.** Selection criterion declared in advance: **lowest
$G_{\mathrm{best}}$ on the validation folds**, equivalently the lowest adapted validation MAE, with
$G_{\mathrm{self}}$ recorded alongside so the §1 inversion is on the record rather than argued.

## 3.3 What the selection stage found

`results/dmpnn_arch_select.jsonl`: **252 cells over 126 trained models, 0 skips, 1 divergent cell**
(at K=30, excluded by the paper's predefined rule and counted here). Completed 2026-11-24 in 51
minutes on two cards.

**The health gate is a clean pass.** All **7 of 7** cLogP settings pass every measurable check at
**100%** — main loss falls on train and on validation, aux loss falls on both, and the aux
validation loss beats its trivial floor. All 7 `null_random` settings fail `aux_val_falls` and
`aux_generalizes` at 0%, which is what they are *meant* to do: a noise target that generalized would
be a leak. Excluding `null_random`, **0 of 7 settings failed anything**.

**§3.1's truncation is gone.** Not one cell of 252 reached the 200-epoch budget; kept/run epochs
span 30/43 to 52/65. The two shapes that would still have been truncated at the old cap are exactly
the two §3.1 predicted — (2,0) at 46/59 and (1,0) at 52/65 — so the old 60-epoch budget was
clipping the branchless shapes specifically, and the capacity story and the truncation story are the
same story.

### Model quality: the split point matters enormously, and the frozen one was far from best

Unadapted validation MAE, cLogP trunks, mean over 3 splits × 3 seeds:

| split point | unadapted val MAE | random | scaffold | umap | total params |
|---|---|---|---|---|---|
| **(2,2)** | **0.7525** | 0.6373 | 0.8635 | 0.7566 | 386,701 |
| **(3,1)** | **0.7526** | 0.6334 | 0.8742 | 0.7501 | 296,401 |
| (4,0) | 0.7967 | 0.6756 | 0.8960 | 0.8183 | 206,101 |
| (1,3) | 0.7986 | 0.6454 | 0.9013 | 0.8491 | 477,001 |
| (3,0) | 0.8267 | 0.7021 | 0.9145 | 0.8636 | 206,101 |
| **(2,0) ← `docs/15`'s frozen point** | **0.8950** | 0.7736 | 0.9902 | 0.9213 | 206,101 |
| (1,0) | 1.0364 | 0.9173 | 1.1320 | 1.0600 | 206,101 |

The ordering is **identical on all three splits**, so it is not a pooling artifact. `docs/15`'s
frozen (2,0) is **19% worse** than the best available split point, and (1,0) is 38% worse.

**(2,2) and (3,1) are a dead statistical tie.** The paired per-cell difference is
**−0.00009 ± 0.01675** (n = 9), with (2,2) lower in 4 of 9 cells — **0.011% of the MAE**, against
the 2.46% mean run-to-run difference `docs/15` §9.2 measured for this encoder. They are
unseparable by roughly two orders of magnitude.

### §1 reproduces, out of sample and more extremely

| | best on $G_{\mathrm{self}}$ | its rank on model quality | its $G_{\mathrm{best}}$ |
|---|---|---|---|
| **(1,0), K=10** | **+3.25%** [+1.62, +4.80] — the only positive $G_{\mathrm{self}}$ in the grid | **worst of seven** (1.0364) | **−34.63%** |

The one split point where adaptation genuinely helps is the **weakest model in the grid**, and even
after adapting, (1,0) sits at 1.0039 — still **33% worse** than (2,2) does with no adaptation at
all. Every other setting has negative $G_{\mathrm{self}}$. The $G_{\mathrm{self}}$ and
$G_{\mathrm{best}}$ orderings are near-inverses, exactly as §1–3 said they would be, and this is now
on validation folds the diagnosis never saw.

### The headline: no adapted model beats simply choosing the right split point

$G_{\mathrm{best}} < 0$ for **all 14 settings**, from −1.65% to −42.59%:

- best **unadapted** model in the grid: **(2,2)**, validation MAE **0.7525**
- best **adapted** model anywhere in the grid: **(3,1) at K=30**, validation MAE **0.7570**
- so adapting is **0.60% worse** than just picking the best architecture.

### cLogP does not separate from noise on a good model

$G_{\mathrm{self}}$ at K=10, where the floor is well behaved:

| split point | unadapted MAE | cLogP | `null_random` floor | signal − floor |
|---|---|---|---|---|
| (2,2) | 0.7525 | −2.61 | −2.78 | **+0.17** |
| (3,1) | 0.7526 | −2.35 | −2.22 | **−0.13** |
| (4,0) | 0.7967 | −2.15 | −1.88 | −0.26 |
| (1,3) | 0.7986 | −3.11 | −5.66 | +2.55 |
| (3,0) | 0.8267 | −2.89 | −0.74 | −2.15 |
| (2,0) | 0.8950 | −1.85 | −0.17 | −1.68 |
| (1,0) | 1.0364 | **+3.25** | −0.37 | **+3.62** |

**On the two best models cLogP is indistinguishable from random noise** (+0.17 and −0.13 points).
It separates from its floor only at (1,0) and (1,3) — the degenerate and the most head-heavy shapes.
At `docs/15`'s (2,0) the separation is *negative*: adapting on cLogP is **worse** than adapting on
noise.

**A trap worth naming, because it reads backwards.** At K=30 cLogP appears to beat its floor by 25
to 49 points at almost every split point. That is **the floor collapsing, not cLogP helping**: the
`null_random` floor reaches −32.9% at (2,2), −33.3% at (3,1) and −50.2% at (1,3), while cLogP itself
is still *negative* everywhere (−0.77% to −6.44%). A margin over a floor that has fallen through
the floor is not evidence of anything. This re-confirms `docs/15` §3's finding — *"K = 30 breaks the
noise control, not just the signal"* — now on validation folds and at every split point.

## 4. The frozen recipe for the graph encoder

**Split point (2,2) · $\lambda = 1$ · $K = 10$ at $\eta = 10^{-3}$ · instance · encoder-only ·
joint · hidden 300 · epochs 200 / patience 12.**

Two choices in that line were close, and both are resolved against the paper rather than against
this run's own maximum:

**(2,2) over (3,1), on a tie-break, because (2,2) is the paper's own selected split point.** The two
are unseparable (0.011% of the MAE, 200× inside this encoder's run-to-run noise), so the deciding
consideration is that freezing (2,2) makes the graph encoder's recipe differ from the paper's
selected recipe in **exactly one axis** — the step budget. A reader comparing the two encoders
should not have to wonder whether the split point did it. This is the same reasoning `docs/15` §4
used to decline its own $\lambda$ maximum when that axis was within noise.

**$K = 10$ over $K = 30$, on the floor, against this run's own better signal.** At (2,2), K=30 gives
the better cLogP number (−1.25% against −2.61%) *and* the better adapted MAE (0.7606 against
0.7707). It is declined because its noise control collapses: the `null_random` floor at (2,2)/K=30
is **−32.94%**, against **−2.78%** at K=10. `docs/15` §5 registered a floor within ±1.5% as the
condition that makes a result interpretable at all, and a step budget that costs a third of the MAE
when adapting on pure noise does not meet it. So the paper's $K = 30$ does not transport to this
encoder, and `docs/15`'s $K = 10$ is re-confirmed — now at the new split point, which is what made
re-confirming it necessary.

$\lambda$ is **not** re-selected; it stays at the paper's 1.

## 5. The transport run, and what is predicted

`experiments/configs/exploratory/dmpnn/dmpnn_transport_arch.yaml`: three endpoints (`aqsoldb`, `lipophilicity`,
`mdr1_er_fang`) × 3 splits × 5 seeds × {cLogP, `null_random`} at the §4 recipe, **plus the (2,0)
continuity arm** so the new result and `docs/15`'s are comparable inside one file. Test folds, whole
fold, no main-head refit.

`aqsoldb` is the development endpoint for this recipe and is labelled as such wherever it appears.
`lipophilicity` and `mdr1_er_fang` were never touched by the selection, which scored only AqSolDB's
validation folds.

Predicted, before the run:

1. **At (2,2), $G_{\mathrm{self}}$ is ≤ 0 on all three endpoints** — test-time training does not
   improve a graph encoder that is actually a good model. This is the central prediction and the
   sharpest departure from `docs/15` §7, which reported +1.04% to +2.10%.
2. **cLogP does not separate from its `null_random` floor at (2,2) on any endpoint**, |signal −
   floor| < 1 point. On validation it was +0.17.
3. **$G_{\mathrm{best}}$ is negative on all three endpoints** — no adapted model beats the best
   unadapted one.
4. **The (2,0) arm shows a larger $G_{\mathrm{self}}$ than (2,2) on every endpoint.** This is the
   weak-model artifact reproducing on endpoints the diagnosis never saw, and it is the prediction
   that would most directly vindicate §1–3.
5. **The `lipophilicity` null persists or strengthens** — `docs/15` §5's falsifier, now measured on
   converged models.
6. **No cell reaches the 200-epoch budget**, on any endpoint.
7. **The tail diagnostic stays symmetric at (2,2)** — 48–55% of molecules helped, harm/benefit
   within ~10% of 1.

**What would falsify the reading in §1–3:** prediction 4. If (2,0) and (2,2) show the same
$G_{\mathrm{self}}$ on held-out endpoints, then the quality/gain inversion is an AqSolDB artifact
rather than a property of the method, and §1–3 should be withdrawn to a protocol note.

**What would falsify this document's own conclusion:** prediction 1 or 2. A clear positive
$G_{\mathrm{self}}$ at (2,2) that also separates from its floor would mean test-time training does
work on a well-specified graph encoder, and that `docs/15`'s negative result was an artifact of a
badly chosen split point rather than being understated by one.

## 6. What this will not establish

- **One graph encoder.** GINE is in `dev/shards/` and is not re-run. Its behaviour in §3 is
  consistent with the D-MPNN's but it had unstable cells and no selection stage of its own.
- **One development endpoint, as the paper's protocol specifies.** The split point was selected on
  AqSolDB alone; whether a different endpoint would prefer a different split point is untested.
- **$\lambda$ and the adaptation learning rate are not re-selected**, only inherited. $K$ was
  re-confirmed; those two were not.
- **No encoder width axis.** `hidden` is 300 throughout. Whether a wider graph encoder behaves
  differently is open, and deliberately so: the paper sweeps no width for the MLP.
- **Three endpoints, not nine.** The transport run is a three-point description, as `docs/15` §6
  said of its own.
- **Selection used 3 splits × 3 seeds = 9 folds per cell**, which is thin against this encoder's
  run-to-run noise. That is exactly why §4 declines a 0.011% margin and a within-noise $K$ signal
  rather than treating either as real.
- **Nothing here is bitwise reproducible.** GNN runs are CUDA-nondeterministic (`index_add_`
  atomics), so verification is by record-schema identity and resume idempotency, and **no single
  D-MPNN cell may be quoted** — pooled means over trained models only.
- **Whether §1–3 become a reported result** rather than a protocol note is deferred until the
  transport run is in hand.

---

# 7. What the transport run returned (completed 2026-11-24)

`results/dmpnn_transport_arch.jsonl`: **180 cells over 180 trained models, 0 skips, 0 divergent**
under the paper's rule. One cLogP cell is excluded from every table below —
`aqsoldb`/`scaffold`/seed 3 at (2,2), whose aux head blew up (`aux_loss_val` 11.15 against a floor
of 1.16, a ratio of 9.6). CLAUDE.md requires it: *"Alignment measured on a task sitting at its
trivial-predictor floor is uninterpretable and is excluded from headline tables."* 89 of 90 cLogP
cells are informative; `lipophilicity` and `mdr1_er_fang` are 30/30.

The health gate otherwise passes: main loss falls on train and validation in 100% of cells at both
split points, `null_random` fails `aux_generalizes` in 100% as it must, and **prediction 6 is
confirmed** — maximum `n_epochs` is 138 of the 200 budget and **0 of 178 cells reached the cap**.
That 138 is itself the clearest statement of §3.1: some of these models needed more than twice the
old 60-epoch budget.

## 7.1 The headline, on shifted splits at the frozen (2,2)

| endpoint | \|r\| | $G_{\mathrm{self}}$ | 95% CI | floor | signal − floor | $G_{\mathrm{best}}$ | helped | harm/benefit |
|---|---|---|---|---|---|---|---|---|
| `aqsoldb` (dev) | 0.72 | −2.53% | [−7.25, +1.71] | −2.02% | **−0.51** | −5.20% | 47.4% | 1.17 |
| `lipophilicity` | 0.42 | +1.87% | [−1.16, +5.66] | −3.30% | +5.17 | −0.44% | 52.5% | 0.96 |
| `mdr1_er_fang` | 0.04 | **+4.93%** | **[+3.34, +6.81]** | −1.52% | **+6.45** | **+4.93%** | **56.1%** | **0.83** |

And the (2,0) continuity arm, at the same seeds, splits and epoch budget:

| endpoint | (2,2) $G_{\mathrm{self}}$ | (2,0) $G_{\mathrm{self}}$ | (2,2) unadapted MAE | (2,0) unadapted MAE | (2,2) better by |
|---|---|---|---|---|---|
| `aqsoldb` | −2.53% | **+2.60%** | 0.9225 | 1.1246 | **+17.97%** |
| `lipophilicity` | **+1.87%** | +1.62% | 0.5243 | 0.5418 | +3.23% |
| `mdr1_er_fang` | **+4.93%** | +2.39% | 0.3682 | 0.4098 | **+10.14%** |

## 7.2 Scoring §5 — four of seven predictions failed

| # | prediction | outcome |
|---|---|---|
| 1 | $G_{\mathrm{self}} \le 0$ at (2,2) on all three endpoints | ❌ **falsified** — `mdr1_er_fang` +4.93% with a CI excluding zero. Held only on `aqsoldb`. |
| 2 | cLogP does not separate from its floor, \|signal − floor\| < 1 | ❌ **falsified** — +6.45 on `mdr1_er_fang`, +5.17 on `lipophilicity`. Held on `aqsoldb` (−0.51). |
| 3 | $G_{\mathrm{best}}$ negative on all three | ❌ **falsified** — `mdr1_er_fang` +4.93% [+3.34, +6.81]. Held on `aqsoldb` and `lipophilicity`. |
| 4 | the (2,0) arm shows a larger $G_{\mathrm{self}}$ than (2,2) on **every** endpoint | ❌ **falsified** — holds only on `aqsoldb` (+2.60 vs −2.53); **reversed** on both held-out endpoints, and strongly on `mdr1_er_fang` (+2.39 vs +4.93). **This was the prediction that would have vindicated §1–3.** |
| 5 | the `lipophilicity` null persists or strengthens | ✅ confirmed on the registered criterion — CI [−1.16, +5.66] overlaps zero, 52.5% helped, harm/benefit 0.96 — though the mean rose from `docs/15`'s +1.04% to +1.87% and it now separates from its floor |
| 6 | no cell reaches the 200-epoch budget | ✅ confirmed (max 138, 0 of 178) |
| 7 | the tail stays symmetric at (2,2), 48–55% helped, harm/benefit within ~10% of 1 | ❌ falsified on `mdr1_er_fang` (56.1%, 0.83) — **in the favourable direction**. Confirmed on `lipophilicity`; `aqsoldb` is inside the band on `helped` but at 1.17 on the tail ratio. |

**§5 named two falsifiers and both fired, pointing opposite ways.** Prediction 4 was to vindicate
§1–3 and did not. And §5's stated condition for overturning this document — *"a clear positive
$G_{\mathrm{self}}$ at (2,2) that also separates from its floor would mean test-time training does
work on a well-specified graph encoder"* — is met on `mdr1_er_fang`: +4.93% with a CI excluding
zero, +6.45 clear of its floor, 56.1% of molecules helped with the benefit tail the heavier one, and
robust across all three splits (+3.32 random, +3.76 scaffold, +6.09 umap) rather than resting on
one.

## 7.3 What has to be withdrawn, and what survives

> **SUPERSEDED BY §11 (2026-11-25).** The reversed dose-response claimed below rested on
> three endpoints. Over nine it is Spearman −0.18 — absent, not reversed. The claim is
> withdrawn in §11.2; everything else in this section stands.

**Withdrawn: §1–3's inversion does not generalize beyond AqSolDB.** The claim that TTT gain is
anti-correlated with model quality held on the development endpoint and **reversed on both held-out
endpoints** — the better model gains *more* on `lipophilicity` and `mdr1_er_fang`. §1 and §2 remain
correct as statements about `docs/15`'s *selection*: (2,0) was chosen on $G_{\mathrm{self}}$, it is
19% worse as a predictor on AqSolDB validation and 3–18% worse on the test folds of all three
endpoints, and the split-point series is genuinely not parameter-conserving for a weight-tied graph
encoder. But the *mechanism story* — that the TTT benefit is an artifact of model weakness — is
falsified. On held-out endpoints a better graph encoder adapts better, not worse. §3's MLP control
stands as measured; it just does not license the generalization §1–3 drew from it.

**Survives, and is now better supported: the re-selection was worth doing.** (2,2) produced a better
model on every endpoint, including the two it was never selected on (+17.97%, +3.23%, +10.14%). The
split point transported even though it was chosen on one endpoint's validation folds, which is what
the paper's protocol asks of a selected hyperparameter.

**New, and the most interesting result here: the dose-response does not merely fail to transport —
it inverts.**

| | Spearman(\|r\|, $G_{\mathrm{self}}$) over the three endpoints |
|---|---|
| MLP (`docs/15` §7) | **+1.00** |
| D-MPNN at `docs/15`'s (2,0) | +0.50 |
| **D-MPNN at the re-selected (2,2)** | **−1.00** |

On the MLP the benefit tracks `|corr(cLogP, y)|`; on a well-specified graph encoder the ordering is
exactly reversed — the **least** cLogP-related endpoint gains most (+4.93% at |r| = 0.04) and the
**most** cLogP-related one is where adaptation hurts (−2.53% at |r| = 0.72). At n = 3 this is a
description and not a test, exactly as `docs/15` §7 said of its own +0.50. But it is a sharper
statement than `docs/15` §7.3's, and it is now measured on converged models at that encoder's own
re-selected split point, so the two obvious objections — undertrained, badly split — are closed.

**What this does to the paper.** `docs/15` §7.3's wording ("no molecule-level benefit on any
endpoint tested") is **no longer accurate** and should not be carried forward: there is a
molecule-level benefit on `mdr1_er_fang`, by the tail diagnostic as well as the mean. The claim that
survives is narrower and about the *axis*, not the *existence*, of the effect:

> On fingerprint-based MLPs the benefit tracks |corr(cLogP, y)|. On a D-MPNN trained to convergence
> at its own re-selected split point, test-time training on cLogP does produce a molecule-level
> benefit on one of three endpoints — and the cross-endpoint ordering is reversed rather than
> absent, with the gain largest where cLogP is least correlated with the label.

Writing that sentence, and deciding whether it belongs in the paper at all, is the user's call.

## 7.4 What remains unexplained, and what it would take

The inversion has no mechanism yet, and the obvious candidate is **not** supported: `docs/15` §8.2's
"the GNN has already absorbed cLogP" would predict the *largest* deficit where cLogP matters most,
which is the direction observed — but §8.3 also measured that aux-residual-left barely predicts the
MLP's own ordering (Spearman −0.35), so it cannot carry the explanation on its own. Nothing here
records `random_projection_cosine`, so the §8.4 caveat still applies and no cross-encoder gradient
comparison can be corrected from what is on disk.

Three things would move this from description to finding, none of them done here:

1. **More endpoints.** Three points cannot distinguish a reversed dose-response from `mdr1_er_fang`
   being idiosyncratic. The paper's nine endpoints at this recipe is the obvious run.
2. **Fresh seeds, for two different reasons.** On `aqsoldb` seeds 0–2 overlap the selection
   stage (on its validation folds rather than these test folds, but the same endpoint), so that
   endpoint is the one with a selection-overlap caveat. `lipophilicity` and `mdr1_er_fang` have no
   such caveat — the selection never touched them at any seed — but `mdr1_er_fang` is the single
   positive result in the run, and this encoder's run-to-run noise moves gain by a mean 0.76
   points (`docs/15` §9.2), so it needs independent confirmation on trunks that had no part in
   producing it. Seeds 5–9 is the `docs/12` screen-then-confirm arm for both purposes.
3. **A pre-registered mechanism run** that records `random_projection_cosine` and the per-sample
   alignment at (2,2), so the inversion can be attributed rather than narrated.

Until then this section is a measured outcome with its predictions scored, not an explanation.

---

# 8. The fresh-seed confirmation arm (pre-registered; written before it ran)

`experiments/configs/exploratory/dmpnn/dmpnn_transport_arch_confirm.yaml`: §4's recipe and §5's grid, unchanged in
every axis except the seeds, which are **5–9**. 180 cells over 180 trained models. The `docs/12`
screen-then-confirm device — *"the winner was chosen in Stage A and re-measured in Stage B on
trunks that had no part in choosing it."*

**Why, and the reason differs by endpoint.** On `aqsoldb` the split point was selected at seeds 0–2
(validation folds), so §7's seeds 0–4 share three seeds with the stage that chose the recipe; 5–9
removes that overlap. `lipophilicity` and `mdr1_er_fang` carry no such caveat — the selection never
touched them at any seed — so for them this is an independent **replication**, needed because
`mdr1_er_fang` is the only positive result in §7 while this encoder's run-to-run noise moves gain by
a mean 0.76 points and up to 2.26 (`docs/15` §9.2). A single positive of that size on an instrument
with that much noise is a shortlist entry, not a result.

**The two files are compared, never merged.** Appending seeds 5–9 to
`results/dmpnn_transport_arch.jsonl` would be legal — `seed` is a key field — and would silently
yield one ten-seed mean in which screen and confirmation are indistinguishable, destroying the only
property that makes the confirmation worth anything. Declared in advance: **the confirmation arm is
the headline on `aqsoldb`** (it has no overlap); on the other two neither arm is privileged and the
honest statement is the spread across all ten trunks.

Predicted, before the run, with §7's measured values as the calibration:

1. **`mdr1_er_fang` at (2,2) replicates: $G_{\mathrm{self}} > 0$ with a 95% CI excluding zero.**
   This is the whole point of the arm. §7 measured +4.93% [+3.34, +6.81].
2. **Its tail replicates too: > 55% of molecules helped and harm/benefit < 0.90.** §7 measured
   56.1% and 0.83. A mean that replicates with a tail that does not would mean the mean is being
   carried by a few molecules.
3. **`mdr1_er_fang` stays > 3 points clear of its `null_random` floor.** §7 measured +6.45.
4. **Spearman(\|r\|, $G_{\mathrm{self}}$) at (2,2) over the three endpoints stays ≤ 0** — the
   inversion is a property of the encoder, not of seeds 0–4. §7 measured −1.00.
5. **`aqsoldb` at (2,2) shows $G_{\mathrm{self}} \le +1\%$** — no benefit, now with the
   selection overlap removed. §7 measured −2.53%.
6. **(2,2) remains the better model than (2,0) on all three endpoints**, by unadapted MAE. §7
   measured +17.97%, +3.23%, +10.14%.
7. **The `null_random` floor at K=10 stays within ±4% on all three endpoints.** §7 measured
   −0.27% to −3.30%. Note this is deliberately looser than `docs/15` §5's ±1.5%, which
   `lipophilicity` already exceeded at −3.30%; registering the tighter bound would be registering a
   condition already known to fail.

**What falsifies §7.3's revised claim:** prediction 1. If `mdr1_er_fang`'s interval overlaps zero
at fresh seeds, the one molecule-level benefit in the run did not replicate, and the correct
statement reverts to a null on all three endpoints — closer to `docs/15` §7.3 than to §7.3 here,
and §7.3 would have to be rewritten rather than merely softened.

**What falsifies the selection-overlap explanation:** prediction 5. If `aqsoldb` turns positive once
its overlapping seeds are gone, then its negative reading in §7 was not about selection overlap and
the per-endpoint pattern needs a different account.

---

# 9. What the confirmation arm returned (completed 2026-11-25)

`results/dmpnn_transport_arch_confirm.jsonl`: **180 cells over 180 trained models, 0 skips, 0
divergent**. **Six of §8's seven predictions confirmed, one marginal** — against four of seven
*failing* in §7. The recipe replicates.

## 9.1 Screen against confirmation, at (2,2) on shifted splits

| endpoint | screen (seeds 0–4) | confirmation (seeds 5–9) | floor (confirm) | signal − floor |
|---|---|---|---|---|
| `aqsoldb` (dev) | −2.53% [−7.25, +1.71] | **−2.94%** [−7.28, +1.24] | −1.94% | **−1.00** |
| `lipophilicity` | +1.87% [−1.16, +5.66] | **+1.13%** [−0.63, +2.98] | −1.85% | +2.98 |
| `mdr1_er_fang` | +4.93% [+3.34, +6.81] | **+3.84%** [+1.83, +5.76] | −1.12% | +4.96 |

Pooled over all **twenty** trunks, which §8 declared in advance as the reading for the two held-out
endpoints:

| endpoint | n | $G_{\mathrm{self}}$ | 95% CI | floor | signal − floor | helped | harm/benefit |
|---|---|---|---|---|---|---|---|
| `aqsoldb` (dev) | 16 | −2.71% | [−6.01, +0.36] | −1.98% | **−0.73** | 47.3% | 1.17 |
| `lipophilicity` | 20 | +1.50% | [−0.25, +3.48] | −2.57% | +4.07 | 51.8% | 0.98 |
| **`mdr1_er_fang`** | 20 | **+4.38%** | **[+3.09, +5.76]** | −1.32% | **+5.71** | **55.7%** | **0.87** |

## 9.2 Scoring §8

| # | prediction | outcome |
|---|---|---|
| 1 | `mdr1_er_fang` replicates with a CI excluding zero | ✅ **confirmed** — +3.84% [+1.83, +5.76]; +4.38% [+3.09, +5.76] over twenty trunks |
| 2 | its tail replicates: > 55% helped **and** harm/benefit < 0.90 | ⚠️ **marginal** — 55.3% helped ✅, harm/benefit **exactly 0.90**, i.e. *at* the registered threshold rather than below it. Pooled over twenty trunks it is 0.87, which clears it. Reported as marginal because the registered bound was for this arm alone. |
| 3 | stays > 3 points clear of its floor | ✅ confirmed — +4.96 (+5.71 pooled) |
| 4 | Spearman(\|r\|, $G_{\mathrm{self}}$) ≤ 0 | ✅ confirmed — **−1.00**, identical to §7 |
| 5 | `aqsoldb` at (2,2) shows $G_{\mathrm{self}} \le +1\%$ | ✅ confirmed — −2.94%, *more* negative than the screen's −2.53% |
| 6 | (2,2) remains the better model on all three endpoints | ✅ confirmed — +24.28%, +2.98%, +11.91% by unadapted MAE |
| 7 | the `null_random` floor stays within ±4% | ✅ confirmed — −1.94%, −1.85%, −1.12% |

Neither falsifier fired. **Prediction 1 held**, so §7.3's revised claim stands rather than reverting
to a null on all three endpoints. **Prediction 5 held**, so `aqsoldb`'s negative reading is *not* an
artifact of selection overlap — with the three overlapping seeds gone it is slightly more negative,
not less. The per-endpoint pattern needs no selection-overlap account.

Prediction 6 is the quietly important one: the split point chosen on one endpoint's validation folds
produced a better model at **ten** independent seeds on all three endpoints, including the two it
never saw. Selecting on $G_{\mathrm{best}}$ transported.

## 9.3 Where this leaves the graph-encoder arm

> **PARTLY SUPERSEDED BY §11 (2026-11-25).** Items 1–3 stand and item 1 is strengthened.
> The closing claim that the ordering is "the reverse of the MLP's" is withdrawn: it held
> over three endpoints and not over nine (§11.2).
>
> **ITEM 1 ALSO SUPERSEDED, by `docs/20` §7 (2026-11-25).** `mdr1_er_fang`'s benefit does
> not survive a readout that fits the auxiliary task properly: +4.38% at `mean` becomes
> +0.09% [−0.45, +0.56] at `norm`, with 50.5% of molecules helped. It was real as a
> measurement and an artifact as a finding.

Three statements now rest on twenty trunks each, with the health gate passed and the floor measured
through the identical pipeline:

1. **Test-time training on cLogP produces a real molecule-level benefit on `mdr1_er_fang`** —
   +4.38% [+3.09, +5.76], 55.7% of molecules helped, benefit tail 1.15× the harm tail, 5.71 points
   clear of its noise floor, replicated across two independent seed blocks and all three splits.
   This is weaker than the MLP's real effects (61% helped, harm/benefit 0.63–0.73) and clearly
   outside the null band (48–55%, 0.90–1.05) that `docs/15` §7.1 used to dissolve its own positives.
2. **It is a null on `lipophilicity`** — +1.50% [−0.25, +3.48], 51.8% helped, harm/benefit 0.98.
   The CI includes zero and the tail is a coin flip, so this remains `docs/15` §5's falsifier
   falsified, on converged models at a re-selected split point.
3. **It is absent on `aqsoldb`**, where adaptation is mildly harmful (−2.71%, 47.3% helped,
   harm/benefit 1.17) and **indistinguishable from its own noise floor** (−0.73).

And the cross-endpoint ordering is **the reverse of the MLP's**, now measured twice independently:
Spearman(\|r\|, $G_{\mathrm{self}}$) = −1.00 in both arms, against +1.00 for the MLP. The gain is
largest where cLogP is *least* correlated with the label.

## 9.4 A new limitation this arm exposed

**The (2,2) aux head is unstable on `aqsoldb` specifically.** Uninterpretable cells — cLogP sitting
at or above its validation floor, excluded under CLAUDE.md — are **1 of 90 in the screen and 4 of 90
in the confirmation, and all five are `aqsoldb` at (2,2)** (ratios 2.7× to 9.6× the floor).
`lipophilicity` and `mdr1_er_fang` are 30/30 informative in both arms, and (2,0) never fails.

So `aqsoldb`'s (2,2) row rests on 16 of 20 shifted cells rather than 20, and the deeper head on the
largest, widest-range endpoint is the one place this recipe is fragile. That does not change the
sign of `aqsoldb`'s result — it is negative on the cells that are interpretable, and its floor is
right beside it — but a run that wanted to *claim* something about `aqsoldb` at (2,2) would need to
fix the head fit first rather than exclude a sixth of its cells. It is also a candidate reason that
endpoint reads negative at all, and that is untested.

Max `n_epochs` 136 of the 200 budget, 0 of 176 cells at the cap, so §3.1's truncation stays fixed.

---

# 10. The nine-endpoint dose-response run (pre-registered; written before it ran)

`experiments/configs/exploratory/dmpnn/dmpnn_dose_response.yaml`: §4's recipe at the **six endpoints not yet
measured**, seeds 0–4, 180 cells. §7.4 item 1 named this run.

**Why.** §7.3 and §9.3 found Spearman(\|r\|, $G_{\mathrm{self}}$) = **−1.00** at (2,2) in both
arms, against **+1.00** for the MLP on the same three endpoints and **+0.90** for the MLP across all
nine (`docs/15` §8.3). But at n = 3 Spearman can take only four values, and −1.00 means no more than
"the order came out exactly backwards". Nine points make it a statistic rather than an anecdote:
two-sided significance at n = 9 needs \|ρ\| ≥ 0.683.

**Six, not nine, to avoid duplicate cells.** `aqsoldb`, `lipophilicity` and `mdr1_er_fang` are
already measured at this recipe, split point and seeds in `results/dmpnn_transport_arch.jsonl`.
Re-running them would write cells with identical `SUN_KEY_FIELDS` and identical provenance into a
second file, and since this encoder is nondeterministic the copies would differ — which is what
`record_gates.dedup_cells` exists to catch. The nine-point statistic reads six endpoints from the
new file and three from the transport run, **all at seeds 0–4 on shifted splits**, so every endpoint
rests on ten trunks. The originals' seeds 5–9 are deliberately *not* folded in: twenty trunks
against ten would weight three endpoints above the other six.

The axis the six add: `hlm_fang` 0.48, `rlm_fang` 0.42, `solubility_fang` 0.35, `caco2_wang` 0.33,
`ld50_zhu` 0.22, `clearance_microsome` 0.09. With the measured three the nine run 0.04 to 0.72.
`clearance_microsome` is the sharpest single new test: at \|r\| = 0.09 the inversion predicts it
behaves like `mdr1_er_fang` (+4.38%), while the MLP's dose-response predicts nothing at all.

**This is a screen, not a confirmed result.** Seeds 0–4 only. If one of the six comes back positive
and interesting it earns its own fresh-seed arm, exactly as `mdr1_er_fang` did in §8.

Predicted, before the run:

1. **Spearman(\|r\|, $G_{\mathrm{self}}$) over all nine endpoints at (2,2) is ≤ 0**, against the
   MLP's +0.90. The inversion generalizes beyond three points. (Ties at \|r\| = 0.42 —
   `lipophilicity` and `rlm_fang` — take average ranks.)
2. **It reaches \|ρ\| ≥ 0.683**, i.e. two-sided p < 0.05 at n = 9. This is the bolder half of
   prediction 1 and is registered separately because it is genuinely uncertain: a real but noisy
   inversion could easily land at −0.5.
3. **`clearance_microsome` (\|r\| = 0.09) shows positive $G_{\mathrm{self}}$.**
4. **`hlm_fang` (\|r\| = 0.48) shows $G_{\mathrm{self}} \le +1\%$.**
5. **At least one of the six has a CI excluding zero *and* a favourable tail** (> 55% helped,
   harm/benefit < 0.95) — `mdr1_er_fang` is not unique.
6. **The `null_random` floor stays within ±4% on all six**, as in §9.
7. **No cell reaches the 200-epoch budget.**
8. **If the §9.4 aux-head instability recurs, it is on `ld50_zhu`** — the largest of the six, where
   §9.4's account (the deeper head fails on the largest, widest-range endpoint) says it should be.
   The three small endpoints showing it instead would falsify that account.

**What falsifies the inversion:** prediction 1. A Spearman of ≥ +0.3 over nine endpoints would mean
the reversal was a three-point artifact, that the graph encoder merely *attenuates* the MLP's
dose-response rather than reversing it, and that §7.3 and §9.3 must be rewritten rather than
extended. A value between 0 and +0.3 would mean the axis is simply absent on this encoder — the
`docs/15` §7.3 position — with §9.3's `mdr1_er_fang` benefit standing as a single-endpoint result
that the axis does not explain.

---

# 11. What the nine-endpoint screen returned (completed 2026-11-25)

`results/dmpnn_dose_response.jsonl`: **180 cells over 180 trained models, 0 skips, 0 divergent, 0
uninterpretable.** Combined with the transport run's (2,2) rows at seeds 0–4, the axis now has nine
points, ten trunks each, on identical settings.

**The headline: the inversion does not survive nine endpoints, and §7.3/§9.3 must be withdrawn.**

| endpoint | \|r\| | n | $G_{\mathrm{self}}$ | 95% CI | floor | signal − floor | helped | harm/benefit |
|---|---|---|---|---|---|---|---|---|
| `aqsoldb` (dev) | 0.72 | 9 | −2.53% | [−7.25, +1.71] | −2.02% | −0.51 | 47.4% | 1.24 |
| `hlm_fang` | 0.48 | 10 | +1.99% | [−0.09, +3.95] | −1.13% | +3.11 | 53.5% | 0.99 |
| `lipophilicity` | 0.42 | 10 | +1.87% | [−1.16, +5.66] | −3.30% | +5.17 | 52.5% | 0.98 |
| `rlm_fang` | 0.42 | 10 | **+1.93%** | **[+0.35, +3.44]** | −0.24% | +2.17 | 52.0% | 0.89 |
| `solubility_fang` | 0.35 | 10 | +2.00% | [−1.26, +6.85] | +0.07% | +1.93 | 50.8% | 0.96 |
| `caco2_wang` | 0.33 | 10 | +1.47% | [−3.55, +6.26] | −1.32% | +2.79 | 50.7% | 0.85 |
| `ld50_zhu` | 0.22 | 10 | +0.27% | [−0.32, +0.86] | −0.29% | +0.56 | 50.0% | 0.95 |
| `clearance_microsome` | 0.09 | 10 | +0.16% | [−0.96, +1.39] | +0.17% | **−0.01** | 53.2% | 1.08 |
| **`mdr1_er_fang`** | 0.04 | 10 | **+4.93%** | **[+3.34, +6.81]** | −1.52% | +6.45 | 56.1% | 0.84 |

**Spearman(\|r\|, $G_{\mathrm{self}}$) over nine endpoints = −0.176.** Against +0.90 for the MLP
over its nine (`docs/15` §8.3) and −1.00 for this encoder over the three of §7. Two-sided
significance at n = 9 needs \|ρ\| ≥ 0.683, so **−0.176 is not a relationship at all** — the axis is
*absent* on this encoder, not reversed.

## 11.1 Scoring §10, including a threshold I registered badly

| # | prediction | outcome |
|---|---|---|
| 1 | Spearman ≤ 0 | ⚠️ **technically met (−0.176), but the threshold was too weak to be informative** — see below |
| 2 | \|ρ\| ≥ 0.683 | ❌ **falsified decisively.** This was the substantive half and it is the answer. |
| 3 | `clearance_microsome` (\|r\| = 0.09) shows positive $G_{\mathrm{self}}$ | ⚠️ technically met (+0.16%) and substantively failed — its CI includes zero and it sits **exactly on its floor** (−0.01). The inversion's sharpest single test did not fire. |
| 4 | `hlm_fang` (\|r\| = 0.48) ≤ +1% | ❌ falsified — +1.99% |
| 5 | ≥ 1 of the six with a CI excluding zero **and** > 55% helped **and** harm/benefit < 0.95 | ❌ failed on the conjunction — `rlm_fang` clears the CI (+1.93% [+0.35, +3.44]) and the tail ratio (0.89) but is at **52.0%** helped, not > 55% |
| 6 | `null_random` floor within ±4% on all six | ✅ confirmed — −1.32% to +0.17% |
| 7 | no cell reaches the 200-epoch budget | ✅ confirmed — max 69 |
| 8 | if the §9.4 instability recurs it is on `ld50_zhu` | ✅ the aqsoldb-specific reading holds — **0 of 90 cells** uninterpretable here, against 5 of 30 `aqsoldb` cells. The "largest endpoint" half of the account is untested, since it did not recur at all. |

**Predictions 1 and 3 are the cautionary ones, and the fault is mine.** Registering "Spearman ≤ 0"
as the test of an inversion was badly calibrated: ρ = −0.176 satisfies it while meaning "no
relationship", so the prediction could not have failed in the direction that mattered. The same for
prediction 3 — "positive" is satisfied by +0.16% sitting on its own floor. Prediction 2 was the only
one of the three that could discriminate, which is the reason it was registered separately, and it
failed. **A one-sided threshold on a quantity whose null value is zero is not a test**, and the next
protocol in this series should register an interval, not a sign.

## 11.2 What is withdrawn, and what the nine points actually show

**Withdrawn: the reversed dose-response of §7.3 and §9.3.** It was a three-point artifact. At n = 3
Spearman takes four values and −1.00 means only "the order came out backwards"; with nine points it
is −0.18. `docs/15` §7.3's own wording — *"what mean effect there is does not track
|corr(cLogP, y)|"* — turns out to have been right, and this document's extension of it to "inverts"
was wrong. §7.3 and §9.3 are marked as superseded by this section rather than edited, so the error
and its correction both stay on the record.

**What the nine points do show, pooled over all of them:**

| | n | $G_{\mathrm{self}}$ | 95% CI |
|---|---|---|---|
| cLogP | 89 | **+1.39%** | **[+0.27, +2.51]** |
| `null_random` floor | 90 | −1.06% | [−1.51, −0.65] |

A **small, broad, +2.45-point separation from the floor**, with a positive mean on 8 of 9 endpoints
and a CI excluding zero pooled. But the molecule-level evidence pooled is a coin flip — **51.9%
helped, harm/benefit 0.97** — squarely inside the 48–55% / 0.90–1.05 null band `docs/15` §7.1 used
to dissolve its own positives. CLAUDE.md's rule applies as written: a mean is not a benefit.

So only **2 of 9** endpoints have a CI excluding zero — `mdr1_er_fang` (+4.93%) and `rlm_fang`
(+1.93%) — and only **`mdr1_er_fang`** passes both the mean and the tail (56.1% helped,
harm/benefit 0.84), and it is the one endpoint also replicated at fresh seeds (§9: +3.84%, 55.3%,
0.90). `rlm_fang` clears the interval but its tail is a coin flip at 52.0%.

> **SUPERSEDED BY `docs/20` §7.5 (2026-11-25).** The statement below rests on
> `mdr1_er_fang`, which does not survive the `norm` readout. At a properly fitted auxiliary
> task the arm is a clean null on all nine endpoints.

**The honest statement of the graph-encoder arm, replacing §7.3 and §9.3:**

> On a D-MPNN trained to convergence at its own re-selected split point, test-time training on
> cLogP produces a small pooled improvement across nine endpoints (+1.39% [+0.27, +2.51], 2.45
> points clear of its noise floor) whose molecule-level tail is nonetheless a coin flip (51.9%
> helped, harm/benefit 0.97). The benefit does **not** track |corr(cLogP, y)| — Spearman −0.18
> against +0.90 for the fingerprint MLP — and it concentrates in a single endpoint,
> `mdr1_er_fang` (+4.93% [+3.34, +6.81], 56.1% helped, harm/benefit 0.84, replicated at fresh
> seeds), which the correlation axis does not explain.

**`mdr1_er_fang` is now the open question, not the dose-response.** It is the least cLogP-correlated
endpoint of the nine, it is the only one with a replicated molecule-level benefit, and nothing in
this document explains why. `clearance_microsome` at \|r\| = 0.09 is its nearest neighbour on the
axis and shows exactly nothing (+0.16%, on its floor), which rules out "low \|r\| causes the
benefit" as the account. Whatever distinguishes `mdr1_er_fang` is not its cLogP correlation.
