# The graph readout: `norm` beats `mean` on AqSolDB, and cLogP is why

**Exploratory, not pre-registered.** `experiments/configs/exploratory/dmpnn/dmpnn_pool_{sum,norm}.yaml` are a search,
like `dmpnn_arch_select`, and nothing here may be quoted as a result. It is written up because it
changes a default that every D-MPNN number in `docs/15` and `docs/19` was measured at.

## 1. The question

`models/trunks._pool` divided the summed atom states by the atom count until 2026-11-25, so a
60-atom molecule and a 6-atom molecule produced representations of the same magnitude. That is
CheMeleon's choice — and the reason this repo made it — but Chemprop v2's own CLI default is
different, and for an extensive label it is not obviously right.

Three readouts, all parameter-free and all functions of one molecule's atoms only:

| readout | definition | size-respecting? |
|---|---|---|
| `mean` | `Σ h_v / |V|` | no — this repo's default, and CheMeleon's |
| `sum` | `Σ h_v` | yes |
| `norm` | `Σ h_v / 100` | yes — **Chemprop v2's CLI default** (`--aggregation-norm`) |

`norm` is the one worth noticing: it is a sum divided by a **fixed constant**, not by the atom
count, so it keeps the size dependence while putting the magnitude back in mean-like range for a
~100-atom molecule.

Batch-independence is what makes any of them admissible: TTT takes per-single-molecule gradients, so
a readout reducing across the batch would make a molecule's adapted prediction depend on what else
was scored beside it. `tests/test_pooling.py` pins it directly — a molecule pools identically alone
and in a batch — and it is the same constraint that rules out BatchNorm here.

**AqSolDB, because it is where the case is strongest and the model weakest.** logS falls with
molecular size, so size is signal rather than nuisance; the graph encoder is furthest from its
ceiling there (unadapted MAE 0.92 at (2,2) against 0.37 on `mdr1_er_fang`); TTT is mildly *harmful*
rather than merely null; and it is the only endpoint where the (2,2) aux head is unstable
(`docs/19` §9.4).

## 2. What it found

The frozen recipe with only the readout moved: (2,2), λ=1, K=10, seeds 0–4, all three splits, whole
test fold, no refit. 30 cells per arm. The `mean` arm is the existing
`results/dmpnn_transport_arch.jsonl` rows at the same seeds and splits. Both new arms pass the
health gate at **100% on every cLogP check**.

Unadapted MAE, shifted splits (scaffold + umap):

| readout | unadapted MAE | random | scaffold | umap | unusable cells |
|---|---|---|---|---|---|
| `mean` | 0.9225 | 0.6391 | 0.9011 | 0.9397 | 1/30 |
| `sum` | 0.8845 | 0.6056 | 0.8418 | 0.9272 | **0/30** |
| **`norm`** | **0.8422** | **0.5970** | **0.8076** | **0.8767** | **0/30** |

Paired per-cell, which is the comparison that matters since the arms share seeds and splits:

| comparison | MAE reduction | 95% CI (paired bootstrap) | better in |
|---|---|---|---|
| `norm` vs `mean`, shifted | **+8.24%** | **[+4.37, +11.86]** | 8/9 |
| `norm` vs `mean`, all splits | **+7.63%** | **[+4.96, +10.23]** | 13/14 |
| `sum` vs `mean`, shifted | +3.28% | [−5.02, +10.52] | 7/9 |
| `norm` vs `sum`, shifted | +4.14% | [+0.62, +7.96] | 7/10 |

**`norm` is a real improvement: ~8% lower MAE with a paired interval well clear of zero, better on
every split and in 13 of 14 cells.** `sum` improves the mean but its interval includes zero — the
aggressive variant, exactly as expected: on AqSolDB the median molecule has ~17 heavy atoms, so
`sum` produces embeddings ~17× larger than `mean` against a fixed learning rate, while `norm` lands
at ~0.17×. `norm` also beats `sum` directly, so the useful ingredient is **size dependence at a
sane scale**, not size dependence alone.

## 3. Why: Crippen cLogP is an atom-contribution sum

The auxiliary fit is the tell. Validation cLogP loss against a trivial-predictor floor of ~1.18:

| readout | `aux_loss_val` | fraction of floor |
|---|---|---|
| `mean` | 0.0948 | 0.080 |
| `sum` | 0.0124 | 0.011 |
| `norm` | **0.0113** | **0.010** |

**An 8× better cLogP fit**, and there is a mechanism rather than a coincidence: RDKit's Crippen
cLogP is computed as a **sum of per-atom contributions**. A sum-like readout matches the target's
functional form exactly, while a mean readout must re-derive the molecule's size internally in
order to undo its own division. The aux task we chose is additive over atoms, and until now we were
pooling in the one way that destroys additivity.

That also explains why the *main* task improves on this endpoint specifically: logS is itself
size-dependent, so the representation that helps cLogP helps solubility for the same reason.

## 4. What it does to the TTT picture, and what it does not

| readout | $G_{\mathrm{self}}$ | `null_random` floor | signal − floor | helped | harm/benefit |
|---|---|---|---|---|---|
| `mean` | −2.53% | −2.02% | −0.51 | 47.4% | 1.24 |
| `sum` | −1.29% | −1.27% | −0.02 | 48.1% | 1.15 |
| `norm` | **−0.07%** | −0.40% | +0.33 | 51.4% | 1.06 |

**The harm `docs/19` reported on AqSolDB was substantially an artifact of the weaker readout.** At
`norm` it is gone: $G_{\mathrm{self}}$ is −0.07%, the tail is 51.4% helped at 1.06, i.e. a clean
coin flip rather than a mildly destructive one. But **cLogP still does not separate from its noise
floor** at any readout (−0.51, −0.02, +0.33), so AqSolDB remains a null — a cleaner null, not a
benefit. `docs/19` §9.3 item 3 should read "absent" rather than "mildly harmful"; the conclusion is
unchanged.

**The aux-head instability did not recur** (0/30 at both new readouts against 1/30 here), which is
consistent with §9.4's story — an aux head struggling against a readout that fights its target — but
1 versus 0 is weak evidence. The real test is seeds 5–9, where `mean` failed **4 of 15** cells.

## 5. What this does not establish, and the caveat that matters most

- **One endpoint, one architecture, 10 trunks per arm.** AqSolDB was chosen as the most favourable
  case for a size-respecting readout, so this is close to an upper bound on the effect, not a
  typical one. An intensive or ratio-valued label has no reason to behave the same way —
  `mdr1_er_fang` is a log efflux **ratio**, and it is the one endpoint with a real TTT benefit.
- **The recipe is not re-frozen on this evidence.** Doing so would be selecting a second axis on
  one endpoint, which is what `docs/19` §1 exists to warn about.
- **The caveat that matters: every D-MPNN number in `docs/15` and `docs/19` was measured at
  `mean`.** Those comparisons are internally valid — the readout was identical across every arm —
  but the *recipe* is now known not to be the best available, and the auxiliary task is fit 8×
  better under a readout none of them used. Whether `norm` changes `mdr1_er_fang`'s +4.38%, or the
  absent dose-response of §11, is open and is the obvious next run: the nine endpoints at `norm`,
  against the nine already measured at `mean`.
- **`sum` is not ruled out as a representation**, only as a drop-in at this learning rate. Its
  interval includes zero and it trains to an earlier best epoch (23.6 against 34.5), both
  consistent with a scale problem rather than a representational one.

---

## 6. The readout, chosen on validation folds, and the nine-endpoint run (pre-registered)

§2's margin was measured on **test** folds, so it could not choose the readout — that would be
selecting on test outcomes, which `sections/02-methods.tex`'s own open-decision note refuses.
`dmpnn_pool_val_{sum,norm}` re-chose it under the paper's protocol as written: AqSolDB alone, its
**validation** folds, seeds 0–2, all three splits, criterion declared in advance as lowest unadapted
validation MAE paired per `(split, seed)`. The `mean` arm was not re-run — `dmpnn_arch_select`
already holds the identical grid.

| comparison (validation folds, paired, n=9) | MAE reduction | 95% CI | better in |
|---|---|---|---|
| **`norm` vs `mean`** | **+5.81%** | **[+2.92, +8.64]** | 8/9 |
| `sum` vs `mean` | +2.98% | [−0.74, +6.03] | 7/9 |
| `norm` vs `sum` | +2.86% | [+1.61, +4.13] | 8/9 |

Unadapted validation MAE: `mean` 0.7525, `sum` 0.7316, **`norm` 0.7097**. The validation margin is
smaller than the test-fold one (+5.81% against +8.24%) and in the same direction, and it clears both
zero and this encoder's 2.46% run-to-run noise. **`norm` is frozen.** `sum`'s interval contains zero
on both folds, so it is declined.

Validation cLogP loss against a floor of ~1.18: `mean` 0.1045, `sum` 0.0119, **`norm` 0.0095** — an
**11× better auxiliary fit**.

`experiments/configs/exploratory/dmpnn/dmpnn_norm_nine.yaml` transports it to all nine endpoints at seeds 0–4 on test
folds, against the nine already measured at `mean`. Nothing else is re-selected.

### Why this is a real test rather than a cosmetic re-run

The TTT gradient **is** the auxiliary residual. Fitting cLogP 11× better shrinks it by an order of
magnitude, which acts directly on the quantity under study — and `docs/15` §8.2's own argument ("a
trunk that already encodes lipophilicity has little to learn from a lipophilicity gradient")
predicts the benefit should **shrink**. So this run can move `docs/19`'s conclusions, not just its
decimals.

### Predicted, before the run

Registered as **intervals, not signs**. `docs/19` §11.1 is the reason: "Spearman ≤ 0" was satisfied
by −0.176 while meaning *no relationship*, and "`clearance_microsome` shows positive
$G_{\mathrm{self}}$" was satisfied by +0.16% sitting on its own floor. A one-sided threshold on a
quantity whose null value is zero is not a test.

1. **`norm` improves the extensive labels.** Paired MAE reduction with a CI excluding zero on
   `aqsoldb` *and* `solubility_fang` (both solubilities, both size-dependent).
2. **It does not transport to the ratio label.** On `mdr1_er_fang` (log efflux ratio) the paired
   interval **contains zero** and the point estimate is **below +3%**. This is the transport hazard
   named above, and it is registered as a prediction rather than a caveat.
3. **The auxiliary fit improves on all nine**, including the endpoints where the main task does not.
   cLogP's atom-additivity is a property of cLogP, not of the endpoint, so this should be universal
   — and it is the cleanest test of §3's mechanism.
4. **The pooled benefit shrinks.** Pooled $G_{\mathrm{self}}$ across nine endpoints lands in
   **[−1.0%, +1.0%]**, below the `mean` arm's +1.39% [+0.27, +2.51].
5. **`mdr1_er_fang`'s benefit survives**, $G_{\mathrm{self}}$ with a CI excluding zero. It is the
   least readout-sensitive label by prediction 2, so this is where the §9/§11 result should hold.
   **This is the key prediction**: it is the only positive in the whole graph-encoder arm.
6. **The dose-response stays absent**: \|Spearman(\|r\|, $G_{\mathrm{self}}$)\| **< 0.683** over the
   nine, i.e. still not significant at n = 9.
7. **No cell reaches the 200-epoch budget.**

**What would overturn §11.2:** prediction 6 failing with a *positive* ρ ≥ 0.683 — the MLP's
dose-response appearing on the graph encoder once its readout matches the aux task's functional
form. That is not what I expect, but it is the outcome that would most change the paper.

**What would overturn §9.3 and §11.2's surviving claim:** prediction 5 failing. If
`mdr1_er_fang` loses its interval at a better readout, the graph-encoder arm becomes a clean null on
all nine endpoints — simpler than the current story, and closer to `docs/15` §7.3 than anything
since.

---

## 7. What the nine endpoints at `norm` returned (completed 2026-11-25)

`results/dmpnn_norm_nine.jsonl`: **270 cells over 270 trained models, 0 skips, 0 divergent, 0
uninterpretable.** The health gate passes at **100% on every cLogP check across all 135 cells** —
against 5 of 30 AqSolDB cells unusable at `mean` (`docs/19` §9.4), so §9.4's instability is a
`mean`-pooling artifact and is now closed.

**Headline: the graph encoder's TTT benefit was an artifact of a readout that fit the auxiliary task
badly. At `norm` it is a clean null on all nine endpoints — and `mdr1_er_fang`'s benefit is gone.**

### 7.1 `norm` is a better encoder everywhere, including where I predicted it would not be

Paired MAE reduction, `norm` vs `mean`, shifted splits, matched seeds:

| endpoint | \|r\| | kind | MAE reduction | 95% CI | better in |
|---|---|---|---|---|---|
| **`mdr1_er_fang`** | 0.04 | **ratio** | **+13.77%** | **[+8.92, +18.27]** | 9/10 |
| `aqsoldb` | 0.72 | extensive | +8.66% | [+5.07, +12.24] | 8/9 |
| `caco2_wang` | 0.33 | other | +6.47% | [−2.44, +14.34] | 8/10 |
| `rlm_fang` | 0.42 | other | +5.45% | [+2.64, +8.01] | 8/10 |
| `hlm_fang` | 0.48 | other | +5.19% | [+3.01, +7.11] | 9/10 |
| `solubility_fang` | 0.35 | extensive | +2.98% | [−0.87, +7.06] | 7/10 |
| `ld50_zhu` | 0.22 | other | +2.86% | [+0.93, +4.97] | 7/10 |
| `lipophilicity` | 0.42 | other | +2.43% | [−1.56, +6.02] | 6/10 |
| `clearance_microsome` | 0.09 | other | +2.18% | [−0.62, +4.83] | 7/10 |

Better on **9 of 9** endpoints, with five intervals excluding zero. The readout transported.

### 7.2 Scoring §6 — the two failures are mine, and one of them is the important one

| # | prediction | outcome |
|---|---|---|
| 1 | `norm` improves `aqsoldb` **and** `solubility_fang`, CIs excluding zero | ⚠️ **half** — `aqsoldb` +8.66% [+5.07, +12.24] ✅; `solubility_fang` +2.98% [−0.87, +7.06], interval contains zero ❌ |
| 2 | it does **not** transport to `mdr1_er_fang`: interval contains zero, estimate < +3% | ❌ **falsified decisively** — **+13.77% [+8.92, +18.27]**, the *largest* gain of the nine |
| 3 | the auxiliary fit improves on all nine | ✅ **confirmed** — 9/9, between 3.8× and 7.6× |
| 4 | pooled $G_{\mathrm{self}}$ in [−1.0%, +1.0%] and below +1.39% | ✅ confirmed — **−0.33% [−0.88, +0.19]** |
| 5 | **`mdr1_er_fang`'s benefit survives with a CI excluding zero** | ❌ **falsified** — **+0.09% [−0.45, +0.56]**, 50.5% helped, harm/benefit 1.00 |
| 6 | \|Spearman\| < 0.683 | ✅ confirmed — −0.134 |
| 7 | no cell reaches the 200-epoch budget | ✅ confirmed — max 121 |

**Prediction 2 was wrong because its reasoning was wrong.** I argued that an intensive or
ratio-valued label has no reason to benefit from a size-respecting readout. `mdr1_er_fang` is a log
efflux ratio and it gained the most of any endpoint. The extensive/intensive distinction simply does
not predict which endpoints a size-respecting readout helps — and the "extensive" pair I named,
`aqsoldb` and `solubility_fang`, split (one of the largest gains and one that does not clear zero).
Size information appears to be useful to the *encoder* generally, not to size-dependent *labels*
specifically, and I had no evidence for the narrower claim when I registered it.

### 7.3 The TTT benefit is gone, on every endpoint

| endpoint | \|r\| | $G_{\mathrm{self}}$ | 95% CI | floor | signal − floor | helped | harm/benefit |
|---|---|---|---|---|---|---|---|
| `aqsoldb` | 0.72 | −0.06% | [−0.60, +0.39] | −0.20% | +0.14 | 51.4% | 1.08 |
| `hlm_fang` | 0.48 | −0.46% | [−1.62, +0.53] | −0.95% | +0.49 | 49.8% | 1.04 |
| `lipophilicity` | 0.42 | −0.10% | [−1.01, +0.83] | −2.54% | +2.44 | 49.5% | 1.00 |
| `rlm_fang` | 0.42 | +0.07% | [−0.54, +0.68] | −0.41% | +0.48 | 50.6% | 1.01 |
| `solubility_fang` | 0.35 | −1.93% | [−4.94, +0.35] | +0.05% | −1.98 | 44.7% | 1.18 |
| `caco2_wang` | 0.33 | +0.06% | [−3.13, +3.43] | +0.89% | −0.83 | 47.4% | 1.10 |
| `ld50_zhu` | 0.22 | −0.08% | [−0.36, +0.15] | −0.18% | +0.09 | 50.1% | 1.06 |
| `clearance_microsome` | 0.09 | −0.52% | [−1.53, +0.39] | −0.44% | −0.09 | 49.4% | 1.09 |
| `mdr1_er_fang` | 0.04 | +0.09% | [−0.45, +0.56] | −0.83% | +0.93 | 50.5% | 1.00 |
| **pooled** | — | **−0.33%** | **[−0.88, +0.19]** | −0.51% | +0.18 | **49.3%** | **1.06** |

**Not one of the nine has an interval excluding zero.** At `mean` there were two
(`mdr1_er_fang` +4.93%, `rlm_fang` +1.93%) and a pooled +1.39% [+0.27, +2.51]. Both are gone, and
the pooled tail is 49.3% helped at 1.06 — a coin flip by any reading. Spearman stays −0.134, so §11's
"axis absent" conclusion is unchanged and now measured on a better encoder.

### 7.4 Why, measured rather than argued

| | `mean` | `norm` | ratio |
|---|---|---|---|
| test cLogP loss | 0.2625 | 0.0372 | **7.1× smaller** |
| aux gradient norm | 9.2391 | 2.4550 | **3.8× smaller** |
| prediction shift per molecule | 0.1129 | 0.0465 | **2.4× smaller** |
| mean per-sample cosine | +0.0531 | +0.0078 | — |

A nearly-solved auxiliary task has a nearly-zero residual; the residual **is** the TTT gradient; so
the inner loop has almost nothing to follow and the prediction barely moves. This is `docs/15`
§8.2's own argument — *"a trunk that already encodes lipophilicity has little to learn from a
lipophilicity gradient"* — but produced **on purpose** rather than observed after the fact: we
improved the cLogP fit deliberately, and the benefit disappeared as predicted. That is the
strongest mechanistic result in the graph-encoder arm.

### 7.5 What this withdraws, and what it leaves standing

**Withdrawn: `mdr1_er_fang`'s benefit** (`docs/19` §9.3 item 1, §11.2). It was +4.38% [+3.09, +5.76]
over twenty trunks with a favourable tail, and it replicated at fresh seeds — but it does not
survive a readout that fits the auxiliary task properly. It was real as a measurement and an
artifact as a finding: an encoder that fits cLogP badly leaves a large residual, and a large
residual is a large gradient. `docs/19` §9.3 and §11.2 are marked superseded rather than edited.

**Standing, and now better supported:** `docs/15` §7.3's original claim — *"test-time training on
cLogP produces no molecule-level benefit on any endpoint tested, and what mean effect there is does
not track |corr(cLogP, y)|"*. It was right. `docs/19` §7.3 and §9.3 weakened it on the basis of an
encoder that was undertrained *and* badly pooled; §11.2 withdrew half of that; this section
withdraws the rest. The honest statement for the graph encoder is now:

> On a D-MPNN trained to convergence at its own selected split point and readout, test-time
> training on cLogP produces no benefit on any of nine endpoints: pooled $G_{\mathrm{self}}$
> −0.33% [−0.88, +0.19], no single endpoint's interval excluding zero, 49.3% of molecules helped
> with a harm/benefit ratio of 1.06, and no relationship to |corr(cLogP, y)| (Spearman −0.13). The
> mechanism is measurable: the better the encoder fits the auxiliary task, the smaller the residual
> that test-time training has to work with — fitting cLogP 7× better shrank the adaptation gradient
> 3.8× and the benefit to nothing.

### 7.6 What this does not establish

- **One readout comparison, selected on one endpoint.** `norm` was chosen on AqSolDB validation
  folds and transported; it improved all nine, but the readout *grid* was three options at one
  split point.
- **The split point, λ and K were not re-selected at `norm`.** (2,2) and K=10 were chosen under
  `mean`. Re-opening them is a cross-product, and `docs/13` §10 refuses selection on a re-run — but
  it does mean the recipe is jointly optimal in no sense stronger than coordinate-wise.
- **The mechanism in §7.4 is correlational across two readouts**, not a controlled sweep of the
  auxiliary fit. A run that varied the aux fit directly — e.g. by holding the readout fixed and
  weakening the aux head — would test it properly.
- **`random_projection_cosine` is still not recorded**, so the cross-readout cosine comparison in
  §7.4 carries the `docs/15` §8.4 caveat, though here both arms share a trunk width so the
  correction that was unavailable there is not needed.

---

## 8. The probe arm (pre-registered), and a duplication I should not have created

### 8.1 A duplication, recorded rather than quietly dropped

`dmpnn_pool_norm` (§2, exploratory) and `dmpnn_norm_nine` (§7) both measured AqSolDB at (2,2),
`norm`, seeds 0–4, all three splits, K=10, test folds — **30 cells with identical key fields,
identical provenance and the same readout, in two files.** That is precisely the collision
`record_gates.dedup_cells` exists to catch, and it is the one place I did not check before launching
after being careful about it everywhere else. Nothing is corrupted: the files are separate and the
pooled analyses in §7 read `dmpnn_norm_nine` only. But **the two files must never be pooled**, and
the §7 tables use the pre-registered run.

It does yield one free measurement, the same natural experiment `docs/15` §9.2 ran at `mean`:

| | `mean` (§9.2, 12 cells) | `norm` (30 cells) |
|---|---|---|
| bitwise identical | 0/12 | **0/30** |
| `base_mae` mean \|diff\| | 2.46% | **2.14%** (max 6.91%) |
| $G_{\mathrm{self}}$ mean \|diff\| | 0.76 pts | **0.44 pts** (max 1.61) |

**The readout change did not reduce the nondeterminism**, so `docs/15` §9.2's rule stands unchanged:
no single D-MPNN cell may be quoted, pooled means over trunks only.

### 8.2 The probe arm

`experiments/configs/exploratory/dmpnn/dmpnn_norm_probe.yaml`: 540 cells over 270 trained models, at §7's settings
with `regime: probe` and two architectures — **(3,0)**, the graph encoder's production shape, which
is the $G_{\mathrm{prod}}$ denominator, and **(2,2)**, the frozen split point, so probe and joint can
be compared at the *same* shape.

Two things it closes:

1. **$G_{\mathrm{prod}}$ does not exist for the graph encoder.** The paper reports three gains and
   this arm supports the third. `scripts/max_gain.py` also pinned its anchor at the MLP's depth 2,
   so on a D-MPNN file $G_{\mathrm{prod}}$ came back blank behind a warning rather than an error;
   `anchor_for(encoder)` now derives it from `DEFAULT_CAPACITY`.
2. **Does joint training on cLogP help the graph encoder at all?** Never asked in this project —
   every D-MPNN number in `docs/15`, `docs/19` and `docs/20` is joint-trained. With cLogP now fit
   ~7× better the answer could go either way.

It is also the **transplant condition** CLAUDE.md names as the headline one: under `probe` the trunk
never sees the aux loss during training, so TTT adapts an already-trained model, which is what
MolTTT and BindTTT do.

Predicted, before the run, as intervals:

1. **$G_{\mathrm{prod}}$ is negative on at least 7 of 9 endpoints** — the adapted joint (2,2) model
   does not beat the plain production (3,0) model. Note this comparison is confounded by design, as
   the paper's own $G_{\mathrm{prod}}$ is: it mixes regime *and* architecture, which is what "versus
   current practice" means.
2. **Joint training is close to neutral at a matched shape**: the paired difference in unadapted
   MAE between probe (2,2) and joint (2,2) lies in **[−3%, +3%]** on at least 6 of 9 endpoints.
3. **TTT on a probe trunk shows no benefit either**: $G_{\mathrm{self}}$ intervals contain zero on
   at least 7 of 9 endpoints. If adaptation worked anywhere it should work best here, where the
   trunk has *not* already been pushed onto cLogP during training and the residual is largest —
   so this is the strongest remaining test of §7.4's mechanism.
4. **No cell reaches the 200-epoch budget.**

**What would be a genuine surprise:** prediction 3 failing — TTT helping on probe trunks while doing
nothing on joint ones. That would mean joint training, not the readout, is what removes the
headroom, and it would reopen the whole arm rather than close it.

---

## 9. What the probe arm returned (completed 2026-11-25)

`results/dmpnn_norm_probe.jsonl`: **540 cells over 270 trained models, 0 skips, 0 divergent, 0
uninterpretable.** `main_val_falls` is 99% (one or two cells of 135) and `aux_generalizes` is 100%
for cLogP and 0% for `null_random`, as it must be.

**On `ridge_interior` failing (73% at (3,0), 95% at (2,2)):** the boundary is the grid's **low**
end — α = 1e-08 in 24/90 and 7/90 cells, and **zero** cells at the maximum. The fit wanted *less*
shrinkage than the grid's smallest value, i.e. the head is well-determined and needs none.
CLAUDE.md's concern is the opposite case: alignment is monotone in the ridge, so a **high**-α
boundary would inflate it. A low-end boundary is the honest fit, so this failure is benign and in
the safe direction. (My first reading of it was backwards and is corrected here.)

### 9.1 Scoring §8

| # | prediction | outcome |
|---|---|---|
| 1 | $G_{\mathrm{prod}}$ negative on ≥ 7 of 9 | ❌ **falsified** — **positive on 9 of 9**, +2.10% to +23.20% |
| 2 | joint vs probe at (2,2) within [−3%, +3%] on ≥ 6 of 9 | ✅ **confirmed — 9 of 9** |
| 3 | $G_{\mathrm{self}}$ intervals contain zero on ≥ 7 of 9 under probe | ✅ confirmed — 8/9 at (3,0), 9/9 at (2,2) — **but my stated reason was wrong**, see §9.3 |
| 4 | no cell reaches the 200-epoch budget | ✅ confirmed — max 139 |

### 9.2 $G_{\mathrm{prod}}$ is large and positive — and has nothing to do with adaptation

| endpoint | $G_{\mathrm{prod}}$ | | endpoint | $G_{\mathrm{prod}}$ |
|---|---|---|---|---|
| `aqsoldb` | **+23.20%** | | `caco2_wang` | +12.98% |
| `mdr1_er_fang` | +17.94% | | `hlm_fang` | +12.01% |
| `solubility_fang` | +16.24% | | `lipophilicity` | +11.68% |
| `rlm_fang` | +9.54% | | `ld50_zhu` | +4.97% |
| | | | `clearance_microsome` | +2.10% |

I predicted this would be negative and it is positive everywhere. **But the reason is the split
point, not the adaptation.** $G_{\mathrm{prod}}$ compares adapted joint (2,2) against unadapted
production (3,0), which mixes three things, and the other two are already measured: TTT contributes
−0.33% (§7.3) and joint training +0.16% to +2.80% (§9.4 below). The remainder — the bulk of 2–23%
— is the **(2,2) split point beating the (3,0) production shape**, which `docs/19` §3.3 established
independently (validation MAE 0.7525 against 0.8267).

So the honest reading: **the recipe does beat current practice, by a lot, and test-time training
contributes none of it.** That is a real result for the architecture work and irrelevant to the TTT
claim, and conflating the two is exactly what a single pooled $G_{\mathrm{prod}}$ number invites.
`docs/12` §2's warning — *"'gain over the baseline' is three different questions"* — applies here in
its sharpest form yet.

### 9.3 Why TTT fails: §7.4's mechanism was too simple

> **SUPERSEDED BY §10 — the word "orthogonal" in this subsection is wrong.** The cosine column
> below is the *signed* mean of fold-level `mean_cosine`, and reading it as a magnitude was my
> error. Against the empirical `null_random` floor measured on the same trunks, this encoder's
> cLogP alignment is **2.0× the floor at `norm` and 4.7× at `mean`**, against the MLP's 5.3×. The
> gradients are not orthogonal. What `norm` destroys is the alignment's **consistent sign**, not
> its magnitude. The table's numbers are correct; the conclusion drawn from them is not. §10
> replaces it.

§7.4 said benefit ∝ auxiliary residual. That predicts **probe should work best**, since its trunk
was never pushed onto cLogP and its residual is largest. It does not:

| arm | test cLogP loss | \|grad_aux\| | mean cosine | \|pred shift\| | $G_{\mathrm{self}}$ |
|---|---|---|---|---|---|
| probe (3,0) | **0.1040** | **59.65** | **+0.0012** | **0.0009** | +0.01% |
| probe (2,2) | 0.1500 | 11.20 | +0.0062 | 0.0232 | +0.03% |
| joint (2,2) | 0.0372 | 2.46 | +0.0078 | 0.0465 | −0.33% |

Probe has the **largest residual and a 24× larger gradient**, and moves the prediction **50× less**.
So a residual is not sufficient. The quantity that tracks the prediction shift is the **cosine**,
and it is +0.0012 to +0.0078 — essentially orthogonal — everywhere.

The corrected account, and it is the simplest statement of the whole arm:

> On this graph encoder the cLogP gradient is **very nearly orthogonal** to the main-task gradient
> (per-sample cosine 0.001–0.008) under every readout and both regimes. A benefit needs a residual
> **and** alignment. `norm` removes the residual; `probe` removes what little alignment there is.
> Both end at zero, and they end there for different reasons.

That is this project's central question — *is the gradient actually aligned?* — answered for the
graph encoder: **no, and not marginally.**

**One mechanical caveat on that table.** `TTTConfig.grad_clip` is 1.0, so the inner step is
norm-bounded and the prediction shift is **not** proportional to `|grad_aux|`. Probe (3,0)'s
gradient of 59.65 is clipped by ~60×, which contributes to its tiny prediction shift independently
of the cosine. The cosine comparison stands — it is scale-free — but the gradient-norm column should
not be read as a step size.

### 9.4 Does joint training on cLogP help the graph encoder at all?

Barely, and the question had never been asked. Unadapted MAE at a matched (2,2), probe vs joint:

| endpoint | probe | joint | joint better by | 95% CI |
|---|---|---|---|---|
| `clearance_microsome` | 0.4481 | 0.4309 | +2.80% | [−2.96, +8.52] |
| `hlm_fang` | 0.3577 | 0.3480 | **+2.65%** | **[+0.60, +4.43]** |
| `ld50_zhu` | 0.5821 | 0.5684 | +2.30% | [−0.25, +4.91] |
| `solubility_fang` | 0.3484 | 0.3375 | +2.02% | [−2.67, +6.06] |
| `mdr1_er_fang` | 0.3184 | 0.3160 | +0.61% | [−2.53, +3.65] |
| `caco2_wang` | 0.3684 | 0.3656 | +0.47% | [−2.28, +3.24] |
| `rlm_fang` | 0.3981 | 0.3962 | +0.42% | [−1.85, +2.72] |
| `aqsoldb` | 0.8419 | 0.8405 | +0.16% | [−0.88, +1.46] |
| `lipophilicity` | 0.5048 | 0.5094 | −0.96% | [−2.97, +0.91] |

Positive on 8 of 9 and **within ±3% on 9 of 9**, with one interval excluding zero (`hlm_fang`).
So cLogP as a **training** auxiliary is mildly and mostly-unmeasurably positive on this encoder —
worth about 1% on average, against the split point's 2–23% and the readout's 2–14%. It is the
smallest of the three levers this project has measured, and it is the one the method is named after.

### 9.5 Where the graph-encoder arm now rests

Four measurements, each over ≥ 135 trunks at `norm`, every one with the health gate passed and the
floor measured through the same pipeline:

1. **Test-time training on cLogP does nothing**, on nine endpoints, in both regimes: pooled
   $G_{\mathrm{self}}$ −0.33% [−0.88, +0.19] joint, +0.01% [+0.00, +0.02] probe, no endpoint's
   interval excluding zero under either, ~50% of molecules helped throughout.
2. ~~**Because the gradients are orthogonal** (cosine 0.001–0.008)~~ — **WRONG, see §10.** The
   gradients are 2.0× the empirical noise floor at `norm`. The correct statement is that the
   alignment is **present but not consistently signed** across folds (70% positive at `norm`
   against the MLP's 88.9%), so its fold-level mean collapses toward zero while its magnitude does
   not. The rest of the sentence stands: headroom, the step budget and the split point were all
   varied and none rescued the result.
3. **Joint training on cLogP is worth ~1%**, mostly not separable from zero.
4. **The split point is worth 2–23%**, which is where $G_{\mathrm{prod}}$'s large positive comes
   from, and it has nothing to do with the auxiliary task at test time.

What is still not done: λ and K were never swept at `norm` (§7.6), and `docs/20` §8.2's λ sweep
remains the one run that would test §9.3's corrected mechanism by moving the residual deliberately
while holding the readout fixed. Given §9.3, its expected value has dropped: the binding constraint
is the cosine, and λ moves the residual.

---

## 10. Scored against the paper's own Figure 10, which corrects §9.3

Asked directly: *is this the same quantity as Figure 10(a,b), and is our number much lower?*
The answer is **yes, the same quantity — and no, not much lower.** §9.3's "orthogonal" was my
misreading of a signed mean, and this section replaces it.

### 10.1 It is literally the same statistic

`fig:alignment` panel (a) plots `mean_cosine` against the realized improvement, one point per
fold, through `figures.alignment_rows()`. That function already takes `encoder` as a parameter, and
the D-MPNN rows carry an **identical record schema** to the MLP rows — the only field either has
that the other lacks is `pool`. So the comparison needs no new code and no new metric: it is
`alignment_rows(records, encoder="dmpnn")` at the graph encoder's own frozen point
(`steps: 10` in place of the MLP's 30; everything else in `HEADLINE_FROZEN` unchanged), on the
paper's own shifted splits.

### 10.2 The error: a signed mean is not a magnitude

`mean_cosine` can be near zero two ways — every fold near zero, or folds of both signs cancelling.
§9.3 quoted the first reading and the data are the second. The decisive control is the one CLAUDE.md
asks for and which is already on the rows: **`null_random` on the same trunks.**

| arm | cLogP \|cos\| | `null_random` \|cos\| | **ratio to floor** | signed mean | folds positive |
|---|---|---|---|---|---|
| **MLP** (the paper's figure cells) | 0.0553 | 0.0105 | **5.3×** | **+0.0527** | **88.9%** |
| D-MPNN, `mean` pooling | 0.0755 | 0.0160 | **4.7×** | **+0.0531** | 82.2% |
| D-MPNN, `norm` pooling | 0.0369 | 0.0184 | **2.0×** | +0.0078 | 70.0% |

Three things follow, and the second was invisible under §9.3's framing.

1. **No arm is orthogonal.** Every one separates from its own measured noise floor. The analytic
   per-sample chance level is $1/\sqrt{d}$ — 0.0007 for the MLP trunk (1,837,056 parameters) and
   0.0022 for the D-MPNN's (205,800) — and the D-MPNN's observed 0.0369 is 17× its own. Note the
   dimensional bias runs *against* the §9.3 reading: the graph trunk is 9× smaller, so chance
   alignment is *larger* there, not smaller.
2. **At `mean` pooling the D-MPNN's alignment is indistinguishable from the MLP's**: signed +0.0531
   against +0.0527, magnitude 0.0755 against 0.0553. Whatever else differs between the encoders,
   gradient alignment at that readout does not.
3. **What `norm` changes is the sign consistency**, not the existence of alignment. Magnitude falls
   2.0× (0.0755 → 0.0369) while the fraction of positively-aligned folds falls 82.2% → 70.0%, and
   the signed mean — the quantity panel (a) plots — collapses 6.8× to +0.0078, which is where it
   sits against its own floor of +0.0032.

### 10.3 Panels (a), (b) and (c) all reproduce on the graph encoder

| | MLP | D-MPNN `norm` | D-MPNN `mean` |
|---|---|---|---|
| **(a)** $r$(cosine, improvement), per fold | **+0.903** | **+0.861** | +0.871 |
| **(b)** median within-fold $\rho$(alignment, benefit) | −0.780 | **−0.834** | −0.779 |
| **(b)** folds with $\rho < 0$ | 90/90 | **90/90** | 90/90 |
| **(c)** label-free gate AUC, median | 0.509 | 0.493 | 0.501 |

So the paper's central mechanistic claim — *alignment predicts the benefit between folds and within
them, but only in the form that needs the label* — **replicates on a second encoder**, panel for
panel, with panel (b) slightly stronger on the D-MPNN than on the MLP. This is a result, not a
caveat, and it was available the whole time in the existing fields.

### 10.4 The corrected mechanism

> The graph encoder's null is **a position on Figure 10(a)'s line, not a departure from it.**
> Adaptation moves the prediction as far as the alignment warrants; at `norm` the fold-level
> alignment averages +0.0078 and the realized gain is −0.33%, and both sit where the MLP's
> regression predicts. Fitting the auxiliary task better did not remove the gradient — it removed
> the *agreement between folds about which way the gradient points*.

That reframes §7.4 and §7.5 rather than overturning them. The `mean`-pooled encoder had MLP-level
alignment (+0.0531) and showed a gain (+1.39% pooled, `mdr1_er_fang` +4.93%); the `norm`-pooled
encoder is the better predictor on all nine endpoints and has neither. The tension is real and is
the sharpest thing this arm found:

> **A readout that fits cLogP well makes a better model and a less usable auxiliary gradient.**

§7.5 called `mdr1_er_fang`'s benefit "an artifact". On this evidence that word is too strong: it was
a genuine alignment-driven gain on an encoder whose auxiliary residual was large, and it does not
survive improving the encoder. "Readout-dependent" is the accurate word, and the withdrawal of the
*finding* stands for the reason §7.5 gives — it is not a property of the endpoint.

### 10.5 A caveat this raised about the paper's own panel (b)

`null_random` reaches a median within-fold $\rho$ of **−0.689** on the MLP and **−0.879 / −0.885**
on the two D-MPNN arms — i.e. on the graph encoder the *random* target's within-fold correlation is
**stronger** than cLogP's. Panel (b)'s claim ("within each fold, better-aligned molecules benefit
more") is therefore true but **not specific to a meaningful auxiliary task**: it describes the
geometry of a norm-bounded gradient step, not evidence that the auxiliary was well chosen. The
paper's panel (b) does not claim specificity, so nothing in it is wrong — but a reader could take
it that way, and the floor is already on the rows if it is worth drawing.

Whether any of §10 enters the manuscript, and in what words, is the user's call.

---

## 11. The two encoders side by side

§7–§10 measured the graph encoder against itself. This section sets it beside the MLP at each
encoder's own selected recipe, because "the D-MPNN shows no benefit" and "the D-MPNN is a worse
model that had benefit to show" are different claims and only one of them is true.

Everything below comes from **`scripts/exploratory/encoder_compare.py`**, which reads one frozen configuration
per encoder and computes every statistic through the pipeline the paper already uses —
`stats.pooled.pool` for the trunk-clustered bootstrap, `stats.pooled.divergent` for the paper's
predefined divergence rule, and the `null_random` floor through the identical argmax. No number
here is typed by hand; regenerate with

```
uv run python scripts/exploratory/encoder_compare.py              # each encoder at its own recipe
uv run python scripts/exploratory/encoder_compare.py --steps 10   # step-matched
uv run python scripts/exploratory/encoder_compare.py --splits all # add the `random` split
```

Shifted splits (scaffold + umap), seeds 0–4, whole test fold, no main-head refit, 90 cells over
90 trunks per arm.

### 11.1 Each encoder at its own recipe

**MLP, joint (2,2), K=30** — the paper's selected recipe:

| endpoint | \|r\| | base MAE | TTT MAE | $G_{\mathrm{self}}$ | 95% CI | floor | helped | harm/ben |
|---|---|---|---|---|---|---|---|---|
| AqSolDB | 0.72 | 1.2526 | 1.1255 | **+10.88%** | [+7.12, +13.94] | −5.16% | 59.7% | 0.77 |
| HLM | 0.48 | 0.4242 | 0.3950 | **+6.95%** | [+5.85, +8.00] | −0.81% | 59.1% | 0.64 |
| Lipophilicity | 0.42 | 0.7248 | 0.6434 | **+10.99%** | [+9.38, +12.64] | −1.28% | 62.5% | 0.67 |
| RLM | 0.42 | 0.4808 | 0.4520 | **+6.03%** | [+4.53, +7.42] | −7.04% | 58.1% | 0.75 |
| Kinetic sol. | 0.35 | 0.3830 | 0.3737 | **+2.51%** | [+1.47, +3.74] | −0.65% | 52.2% | 0.67 |
| Caco-2 | 0.33 | 0.4278 | 0.4243 | +0.81% | [−1.65, +3.26] | −4.19% | 50.1% | 0.94 |
| LD50 | 0.22 | 0.5944 | 0.5942 | −0.04% | [−0.56, +0.59] | −3.34% | 50.6% | 1.02 |
| Clearance | 0.09 | 0.4589 | 0.4563 | +0.59% | [−2.24, +3.15] | −1.37% | 50.6% | 0.91 |
| MDR1-MDCK | 0.04 | 0.4205 | 0.4195 | +0.24% | [−0.05, +0.52] | −1.19% | 48.3% | 0.89 |
| **pooled** | — | — | — | **+4.33%** | **[+3.25, +5.44]** | **−2.78%** | 54.6% | 0.81 |

5/9 intervals exclude zero; Spearman(|corr|, gain) **+0.850**.

**D-MPNN, `norm`, joint (2,2), K=10** — §7.3's table, repeated here for adjacency: pooled
**−0.33% [−0.88, +0.19]**, floor −0.51%, 0/9 intervals excluding zero, Spearman **−0.100**, 49.3%
helped at 1.06.

### 11.2 Step-matched, which is the comparison to read

The recipes differ in $K$ by selection, not oversight: the paper froze $K=30$ for the MLP, and
`docs/15` §3 froze $K=10$ for the graph encoder after $K=30$ drove its null floor to −8.4% pooled.
Comparing +4.33% against −0.33% therefore compares step budgets as well as encoders. At matched
$K=10$:

| | MLP, K=10 | D-MPNN `norm`, K=10 |
|---|---|---|
| pooled $G_{\mathrm{self}}$ | **+2.38%** [+1.87, +2.89] | **−0.33%** [−0.88, +0.19] |
| `null_random` floor | −0.09% | −0.51% |
| intervals excluding zero | **7/9** | **0/9** |
| Spearman(\|corr\|, gain) | **+0.900** | **−0.100** |
| molecules helped | 56.2% | 49.3% |
| harm / benefit tail | 0.86 | 1.06 |

The conclusion is unchanged and the margin is smaller: **+2.38% against −0.33%**, 7/9 against 0/9,
and the dose-response axis present at +0.900 against absent at −0.100. Two incidental points worth
keeping: the MLP's floor is far cleaner at $K=10$ (−0.09% against −2.78% at $K=30$), so the
step-matched arm is the better-controlled one for *both* encoders; and the MLP's benefit tail is
heavier than its harm tail (0.86) while the D-MPNN's are equal (1.06), which is the tail asymmetry
`docs/12` requires reported and it points the right way only for the MLP.

### 11.3 The comparison that reframes §11.2

The two encoders are not equally good models, and it is the **worse** one that benefits:

| endpoint | MLP base | MLP **+TTT** (K=30) | D-MPNN base | D-MPNN base vs MLP base | **vs MLP +TTT** |
|---|---|---|---|---|---|
| AqSolDB | 1.2526 | 1.1255 | **0.8405** | +32.9% | **+25.3%** |
| Lipophilicity | 0.7248 | 0.6434 | **0.5094** | +29.7% | **+20.8%** |
| MDR1-MDCK | 0.4205 | 0.4195 | **0.3160** | +24.8% | **+24.7%** |
| HLM | 0.4242 | 0.3950 | **0.3480** | +18.0% | +11.9% |
| RLM | 0.4808 | 0.4520 | **0.3962** | +17.6% | +12.3% |
| Caco-2 | 0.4278 | 0.4243 | **0.3656** | +14.5% | +13.8% |
| Kinetic sol. | 0.3830 | 0.3737 | **0.3375** | +11.9% | +9.7% |
| Clearance | 0.4589 | 0.4563 | **0.4309** | +6.1% | +5.6% |
| LD50 | 0.5944 | 0.5942 | **0.5684** | +4.4% | +4.3% |
| **mean** | — | — | — | **+17.8%** | **+14.3%** |

> **The unadapted D-MPNN beats the fully adapted MLP on 9 of 9 endpoints, by 14.3% on average**
> (15.9% against the step-matched MLP). So the MLP's +4.33% recovers part of what a better
> architecture supplies for free, and the architecture that supplies it has no adaptation headroom
> left to show.

This is the same pattern as `docs/19` §1's diagnosis, one level up. There, $G_{\mathrm{self}}$ was
a ratio against each model's own baseline and it selected the weakest of seven split points. Here
the same ratio, applied across encoders, favours the weaker of two encoders — and for the same
reason, because its denominator is the model's own error. It is a property of the metric, not a
finding about either encoder, and `docs/12` §2's rule ("gain over the baseline is three different
questions") is the existing statement of it.

It also fits §10's mechanism without adding anything: a model with more error has a larger
auxiliary residual, and §10 measured that the `mean`-pooled D-MPNN — the *worse* graph model — had
MLP-level gradient alignment (+0.0531 against +0.0527) while the better `norm` model had +0.0078.
Alignment and headroom move together, and both move opposite to model quality.

### 11.4 What this does and does not say

**It does not withdraw the MLP result.** +2.38% at matched $K$, 7/9 intervals excluding zero and a
Spearman of +0.900 against a −0.09% floor is a real, replicated, dose-responsive effect, and it has
five seeds, a fresh-seed confirmation arm and the descriptor sweep behind it. Nothing in §11 is
evidence against it.

**What it bounds is the claim's reach.** Three statements are supported:

1. The effect is **not architecture-independent**: measured on nine endpoints with a second
   encoder, it is absent (0/9, Spearman −0.100).
2. $G_{\mathrm{self}}$ **cannot be compared across models of different quality**, including across
   encoders. Any cross-encoder claim must quote absolute MAE beside the gain.
3. On these nine endpoints, **choosing the D-MPNN beats adapting the MLP**, by 14.3% against the
   MLP's own adapted error. A practitioner's first question is which model to ship, and on this
   evidence the answer is not "the MLP, adapted".

**What it does not establish.** One graph encoder (GINE was never re-run at the corrected recipe);
the D-MPNN arm has seeds 0–4 only at `norm`, with no fresh-seed confirmation (§9.5); the MLP's
hyperparameters were selected on AqSolDB and the D-MPNN's independently on the same endpoint, so
neither is tuned on the other's terms; and the D-MPNN's advantage in absolute MAE is a comparison
of two separately-selected recipes, not a controlled architecture experiment — it was not the
question either selection stage was built to answer.

Whether any of §11 enters the manuscript, and in what words, is the user's call. §11.4's three
statements are the form they would take if it does.
