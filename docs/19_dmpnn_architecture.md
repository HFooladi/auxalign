# The D-MPNN's split point, re-selected on validation by the paper's own protocol

**§1–3 record why the graph encoder's split point had to be re-selected and what the selection
stage found. §4–6 are the pre-registration** for the transport run, and
`scripts/run_dmpnn_arch.sh dmpnn_transport_arch` refuses to launch until this file is committed —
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

`experiments/configs/dmpnn_arch_select.yaml`, committed before it ran (the launcher refuses an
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

<!-- RESULTS PENDING: §3.3 (what it found), §4 (the frozen split point), §5 (pre-registered
     predictions) and §6 (what this will not establish) are written once the sweep completes and
     the health gate has been read. The transport run is gated on this file being committed, so
     those sections land before it launches, not after. -->
