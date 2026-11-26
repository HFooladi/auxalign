# How published TTT work applies meta-training, and the recipe that follows

Written 2026-11-26, after `docs/21` §7 reported the `meta` regime as a null and the question came
back: *what is pure MTTT actually doing — I thought the inner loop is the aux loss and the outer
loop the main task?* It is, and that is exactly what our $\lambda = 0$ arm computes. Asking it
exposed that the explanation in §7 was incomplete and that one of its comparisons moves two axes at
once.

Every paper below was read at implementation level from the primary source — the published PDF or
the arXiv HTML, not a summary. Verbatim quotes are marked as such; anything I could not find in the
source is marked *not stated* rather than inferred.

## 1. The comparative table

| paper | venue | outer loss | aux params get a **direct** aux gradient? | order | inner steps | inner params | warm-start? |
|---|---|---|---|---|---|---|---|
| TTT (Sun et al. 2020) | ICML'20 | — (joint training) | yes — it *is* joint | — | 10 @ test | feature extractor | no |
| **MTTT (Sun et al. 2023)** | arXiv | post-adapt main **only** | **no — it learns the task instead** | 2nd | $T{=}4$, $\eta{=}1$ | encoder $W$ only | no |
| **MT3 (Bartler et al.)** | AISTATS'22 | post-adapt main **+ $\gamma L_{\rm BYOL}$, $\gamma{=}0.1$** | **yes**, the $\gamma$ term | 2nd | **$M{=}1$**, $\alpha{=}0.1$ | all but the classifier head | no |
| Sketch3T | CVPR'22 | post-adapt primary only | via the inner loop; **learns $\alpha$** | 2nd | learned $\alpha$ | $\theta_e,\theta_p,\theta_a$ | no |
| Point-TTA | ICCV'23 | post-adapt primary only | **yes**, Alg. 1 line 7 | not stated | 5, train = test | all | **yes** |
| Highlight-TTA | 2025 | post-adapt primary ($\theta_s,\theta_p$ only) | **yes**, Alg. 1 line 7 | 2nd | "a few" | $\theta_s,\theta_a$ | **yes** |
| PointMAC | 2025 | post-adapt primary only | **yes**, Eq. 8 | **1st** | 1 per branch | shared enc + aux branches | not stated |
| **Drug-TTA** (`shen2025drugtta`) | ICML'25 | post-adapt primary only | **yes**, Alg. 1 | not stated | per batch | **LayerNorm affines + aux heads only** | **yes** |

**The headline: 6 of 7 meta-TTT papers give the auxiliary-specific parameters a direct auxiliary
gradient.** The sole exception is MTTT — and MTTT *learns its auxiliary task*, so it has no fixed
target to drift away from. Our $\lambda = 0$ arm is the one configuration in this literature that
nobody uses: a **fixed** auxiliary target with **no** direct auxiliary gradient.

## 2. The evidence, verbatim

### MT3 states our measured problem as its reason for the $\gamma$ term

> "Additionally, the BYOL-like loss function weighted by $\gamma$ is minimized here since
> $L_{CE}$ is not differentiable with respect to the parameter of the predictor $p$ and the
> projector $q$."

Its outer objective is $L_{\rm total} = L_{CE} + \gamma \cdot L_{\rm BYOL}$ (Eq. 3) at the
**adapted** parameters $\phi_i$, with **$\gamma = 0.1$** — the same number as our $\lambda = 0.1$,
on the same kind of term. So `docs/21` §6's registered diagnosis for prediction 5 ("a large
$\lambda$ effect would mean the head is *not* being trained properly through the inner gradient")
is not just corroborated after the fact: it is MT3's stated design rationale, published in 2022.

### MT3's own numbers are the closest comparison that exists

CIFAR-10-Corrupted, severity 5, 15 corruption types, mean ± sd over 3 runs (their Table 2):

| arm | avg accuracy |
|---|---|
| Baseline | 64.3 ± 0.42 |
| **JT** (joint, $\gamma{=}0.1$) | **74.0 ± 0.77** |
| TTT (joint + test adapt) | 73.5 ± 0.80 |
| **MT** (meta, *un-adapted*) | **71.4 ± 0.42** |
| **MT3** (meta + test adapt) | **75.6 ± 0.30** |

Three things to take from it:

1. **Meta beats joint by +1.6 points** — the same order as our +0.76, on a far larger shift.
2. **Their non-meta TTT is negative** (73.5 against JT's 74.0): "Applying test-time training to our
   jointly trained model, the average accuracy drops down to 73.5 %, contrary to our expectation."
3. **Their un-adapted meta model is 2.6 points worse than joint** — which is `docs/21`
   prediction 2, measured independently and three years earlier. Our λ=0 arm degraded the
   un-adapted validation MAE by +5.0% / +6.7%; MT3 sees the same sign and a similar size.

MT3's other settled choices: $M = 1$ inner step at $\alpha = 0.1$, the **same** $\alpha$ and step
count at test time ("since the same parameters are used during training"); SGD meta-optimizer at
$\beta = 0.01$, momentum 0.9; GroupNorm (16 groups) in place of BatchNorm; **gradient $\ell_2$-norm
clipping at 10 applied to both the inner and the meta gradient** "to stabilize the training (Finn
et al., 2017)"; and at test time an artificial batch of $K_T = 32$ augmentation pairs built from the
single test image.

### MTTT is not the shift-TTT reference `docs/21` §2 treats it as

Confirmed by reading it: **the outer objective contains no $\lambda$ term and no pre-adaptation
self-supervised term at all.** But two things make it the wrong anchor for our setting:

- **It learns the auxiliary task.** Footnote 4: "$\theta_g$ and $\theta_\phi$ parameterize the
  self-supervised task", and both are outer-loop parameters — "they will all be learned in the outer
  loop". So MTTT has no fixed target, and head drift is not a failure mode for it; it is the
  mechanism. With cLogP fixed by this paper's design, we cannot borrow that.
- **It never compares against non-meta TTT**, and MTTT-MLP (74.6) sits *below* plain self-attention
  (76.5) on its own ImageNet-from-patches benchmark. The inner "dataset" is one image's
  $n = 196$ patch tokens — in-context learning, not distribution-shift adaptation. It is a
  sequence-modelling architecture paper that uses TTT as a layer.

The comparable papers are **MT3, Point-TTA and Drug-TTA**. `docs/21` §2's quotes are accurate and
stand; its framing of MTTT as "the direction taken" from Sun 2020 oversells what MTTT demonstrates.

### Drug-TTA — the closest published work to this repo's setting — names our failure mode

`references.bib` already annotates `shen2025drugtta` as "the closest published work to this paper's
setting", and it is: molecular, auxiliary-task TTT, meta-trained. Verbatim:

> "To prevent the parameters updated by the auxiliary loss from becoming overly focused on improving
> the auxiliary tasks at the expense of the primary task … we propose a meta-auxiliary task
> approach that jointly trains both the main and auxiliary tasks."

Its ablation is the mirror image of ours: "without the meta-learning based TTA approach (w/o
meta-learning), the model's performance is even lower than DrugCLIP" — i.e. **auxiliary TTT without
meta-training is actively harmful there**, and meta-training rescues it to +9.86% AUROC. In our MLP
setting `joint` + TTT already works (+7.39% $G_{\rm self}$), which is a coherent explanation for why
meta has little headroom to add: *we are not in the regime meta-training was invented to fix.*

Two Drug-TTA design choices differ sharply from ours and are worth recording:

- **The adapted set is only the encoder's normalization-layer affines plus the auxiliary heads**
  ($\theta_{\rm aux} = \{\phi_{\rm norm}, \sigma_{\rm aux}\}$), not the whole encoder. We adapt
  `model.trunk_params` entirely.
- **The auxiliary loss weights are input-dependent at test time** (the ALBM), explicitly rejecting
  the fixed-weight alternative: "one naive approach is to learn the weights for different losses
  during training and fix them for testing. However, this leads to overfitting of the weights to the
  training data, which contradicts the purpose of TTA."

### Point-TTA and Highlight-TTA: the anchor as a separate update step

Both keep the outer loss primary-only and give the auxiliary parameters their own direct gradient on
a separate line of the algorithm, which is functionally MT3's $\gamma$ term with a different
implementation. Highlight-TTA is the most explicit: "As the primary branch involves $\theta_s$ and
$\theta_p$, only these parameters are updated using $L_{pri}$ in the outer loop. Whereas,
$\theta_a$ is updated using the auxiliary loss in the inner loop." Point-TTA likewise, and it is
two-stage: "The model learned from Eq. 7 is then used as the initialization for the meta-auxiliary
learning." Point-TTA's ablation on 3DMatch/DGR (recall): 91.31 baseline → 91.42 joint aux → 91.86
TTA without meta → **92.28 meta-aux without TTA** → 92.45 full.

### MAML++ is the stability reference

Antoniou et al. (ICLR'19) report that the largest individual gains come from **learned per-step
per-layer inner learning rates** and **per-step BatchNorm**, plus a **multi-step outer loss** (the
target loss weighted after *every* inner step, with the weights annealed toward the final step) that
"substantially improves the training stability and speed". Also **derivative-order annealing**:
first-order early in training, second-order later. None of this is TTT-specific; it is what to reach
for if our inner loop turns out to be unstable, which so far it has not.

## 3. The recipe, ranked for this repo

Each item marked **adopted** / **deferred** / **rejected, with the reason**.

1. **Keep a direct auxiliary gradient on the auxiliary head.** Near-universal; MT3's $\gamma = 0.1$
   is our $\lambda = 0.1$. **Adopted — already present.** The consequence for `docs/21` is that
   $\lambda = 0$ should be read as an *ablation* of this item, not as "MTTT applied faithfully".
2. **Warm-start meta-training from a jointly-trained model.** Point-TTA, Highlight-TTA and Drug-TTA
   all do; `docs/21`'s stage trained from scratch. **Adopted** — `MetaConfig.warm_start_epochs`,
   `SunSpec.meta_warm_start`, and the `meta_select_k10_warm` run. This is the largest gap the review
   found and it targets the measured head drift directly.
3. **Match the train-time and test-time inner loop.** MT3 and Point-TTA both state it explicitly.
   **Adopted — already present** (`meta_steps` defaults to the test-time `steps`, and both are
   recorded per row so the headline is read at the matched cell).
4. **Prefer few inner steps.** MT3 $M{=}1$, PointMAC 1, MTTT 4, Point-TTA 5. Our argmax was
   $K = 10$, at the *edge* of the grid. **Recorded as a divergence**; the grid is not re-opened
   here, because re-selecting it on a re-run is what `docs/13` §10 refuses.
5. **Adapt a small surface, not the whole trunk.** Drug-TTA adapts only the normalization affines
   and the auxiliary heads. **Deferred:** this is a change to `ttt_adapt`, an axis the paper froze,
   so it is a question about the adaptation step rather than about meta-training, and it would need
   its own selection stage. Worth noting as a candidate explanation for why our joint + TTT baseline
   is already strong: a 1.3M-parameter trunk is a large surface to move from one molecule.
6. **Gradient-clip both the inner and the outer gradient.** MT3 clips at norm 10, citing Finn et al.
   **Deferred, with the reason recorded:** `torch.nn.utils.clip_grad_norm_` is in-place and not
   differentiable, so the inner half needs a functional re-implementation. `meta.py` divergence 3
   already declares the inner optimizer as plain GD for the same family of reasons.
7. **Learned inner learning rate, or per-step per-layer rates.** Sketch3T learns $\alpha$; MAML++
   finds per-step per-layer rates to be one of its two biggest wins. **Deferred.**
8. **Multi-step outer loss** (MAML++). **Deferred** — reach for it only if the inner loop shows
   instability, which it has not.
9. **Input-dependent auxiliary loss weights** (Drug-TTA's ALBM). **Rejected for this repo:** we have
   one auxiliary task per trunk by design, so there is nothing to balance. The idea would only
   become relevant to a multi-task auxiliary arm.
10. **Manufacture more units of learning per episode.** MT3 builds $K_T = 32$ augmentation pairs
    from one test image; MTTT gets 196 tokens per instance. We get exactly one molecule with one
    scalar target. **Rejected:** inventing molecular augmentations is the local invention the user
    ruled out, and it would change the published adaptation step this repo is measuring. It remains
    the registered risk it has been since `docs/21` §2 — and this review confirms that *both*
    reference papers get their inner-gradient quality from a mechanism we deliberately lack.

## 4. What this says about `docs/21`'s result

- **The headline comparison moves two axes.** §7 reads meta($\lambda{=}0.1$) against
  joint($\lambda{=}1.0$). MT3's comparison holds the loss fixed and varies only the inner step. The
  matched arm — joint at $\lambda = 0.1$ — was never run, so the +0.76 point lift is **provisional**
  until `meta_select_joint01` lands. `docs/21` §7 now says so.
- **Prediction 2 replicates a published finding.** MT3's un-adapted meta model is 2.6 points below
  its joint model. We registered [−2%, +8%] and measured +0.26% … +6.67%. Two independent settings,
  same sign.
- **Prediction 5's registered diagnosis is MT3's design rationale**, which upgrades it from "a
  reading we wrote down in advance" to "the reason the field already had".
- **The $\lambda = 0$ arm is not the natural baseline it looked like.** It is an ablation of recipe
  item 1, and the literature predicts it should underperform — for the structural reason that we
  have a fixed auxiliary target where MTTT has a learned one.
- **Our null may be a statement about our baseline, not about meta-training.** Drug-TTA and MT3 both
  reach for meta-training because auxiliary TTT *without* it was harmful or flat in their settings.
  Ours is already +7.39%. That is the most useful single sentence this review produces, and it is a
  hypothesis about regimes rather than a defence of the result.

## 5. Sources

Primary, all read directly:

- Sun, Wang, Liu, Miller, Efros, Hardt. *Test-Time Training with Self-Supervision for
  Generalization under Distribution Shifts.* ICML 2020. (`sun2020ttt`)
- Sun, Li, Dalal, Xu, Vikram, Zhang, Tian, Keutzer, Wang. *Learning to (Learn at Test Time).*
  arXiv:2310.13807. (`sun2023mttt`)
- Bartler, Bühler, Wiewel, Döbler, Yang. *MT3: Meta Test-Time Training for Self-Supervised
  Test-Time Adaption.* AISTATS 2022, PMLR 151. arXiv:2103.16201.
- Sain, Bhunia, Potlapalli, Chowdhury, Xiang, Song. *Sketch3T: Test-Time Training for Zero-Shot
  SBIR.* CVPR 2022. arXiv:2203.14691.
- Hatem, Qian, Wang. *Point-TTA: Test-Time Adaptation for Point Cloud Registration Using Multitask
  Meta-Auxiliary Learning.* ICCV 2023. arXiv:2308.16481.
- Shen, Yuan, Ma, Du, Huang, Wang. *Drug-TTA: Test-Time Adaptation for Drug Virtual Screening via
  Multi-task Meta-Auxiliary Learning.* ICML 2025, PMLR 267. (`shen2025drugtta`)
- Islam, Paul, Rochan. *Test-Time Adaptation for Video Highlight Detection Using Meta-Auxiliary
  Learning and Cross-Modality Hallucinations.* arXiv:2508.04924.
- Jiang, Ma, Gu, Wang, Zuo, Wang. *PointMAC: Meta-Learned Adaptation for Robust Test-Time Point
  Cloud Completion.* arXiv:2510.10365.
- Antoniou, Edwards, Storkey. *How to train your MAML.* ICLR 2019. arXiv:1810.09502.
- Liu, Davison, Johns. *Self-Supervised Generalisation with Meta Auxiliary Learning.* NeurIPS 2019.
  arXiv:1901.08933. (MAXL — the meta-auxiliary ancestor Highlight-TTA and Drug-TTA both cite.)

`sun2020ttt`, `sun2023mttt` and `shen2025drugtta` are already in `references.bib`. MT3, Point-TTA
and Sketch3T are **not**, and MT3 in particular is the paper a reviewer would expect to see cited
beside a meta-training arm. Adding them is a `references.bib` change and therefore mine to make;
whether and how the arm enters the manuscript is the user's.
