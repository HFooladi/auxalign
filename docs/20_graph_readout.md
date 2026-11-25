# The graph readout: `norm` beats `mean` on AqSolDB, and cLogP is why

**Exploratory, not pre-registered.** `experiments/configs/dmpnn_pool_{sum,norm}.yaml` are a search,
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

`experiments/configs/dmpnn_norm_nine.yaml` transports it to all nine endpoints at seeds 0–4 on test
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
