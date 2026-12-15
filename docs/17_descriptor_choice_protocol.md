# Protocol for the descriptor-choice run, frozen before it is launched

**This file is the pre-registration**, the same device as `docs/09`, `docs/13` and `docs/14`:
`scripts/run_paper_descriptors.sh` refuses to launch until it is committed and clean, so "the
candidate set and the predictions were fixed before the numbers existed" is checkable from the
commit timestamp rather than asserted afterwards. Nothing in the recipe is re-chosen; this is a
**substitution test** of the recipe frozen in `docs/13` §2.

This run is **not part of the paper's Results**. The Results report cLogP and only cLogP. It exists
for the Discussion, where the obvious follow-up question has to be either answered or conceded.

## 1. The question this run exists to answer

`docs/13` and `docs/14` establish that TTT on cLogP lowers error, and that the gain tracks
`|corr(cLogP, y)|` across nine endpoints. Every one of those results is about **cLogP**. So:

> Is cLogP special, or is it one instance of a rule — *train jointly on, and adapt to, whatever
> cheap computable property correlates with your label*?

The distinction matters for anyone who would use this. If cLogP is special, the method applies to
endpoints that happen to be lipophilicity-driven. If correlation is what matters, the method applies
wherever a correlated descriptor exists, and the practitioner's job is to find it — which they can
do with train-fold labels they already have.

Two of the nine endpoints make the question sharp, because they are precisely where cLogP fails
**and** where another, equally cheap, already-registered descriptor is far better correlated:

| endpoint | cLogP gain, shifted splits (`docs/13`/`docs/14`) | `\|r(cLogP, y)\|` | best other Tier-A |
|---|---|---|---|
| `caco2_wang` | **+1.00%** `[−0.87, +2.99]` — CI spans zero | 0.333 | `hbd` 0.675 |
| `mdr1_er_fang` | **+0.14%** `[−0.16, +0.44]` — CI spans zero | 0.036 | `mw` 0.484 |

If the rule is correlation, those two nulls are not "TTT does not work on permeability and efflux".
They are "cLogP was the wrong auxiliary for permeability and efflux", and the right one was sitting
in the registry the whole time.

### 1.1 The second deliverable: the learnability confound, killed

`docs/14` §1 is explicit that `|r|` and *learnability* are collinear across the five endpoints of
`docs/13` (Spearman +0.90), and that no re-analysis of those records can separate them — it needs
endpoints where the two come apart. The Biogen four provide that, and partial Spearman over all nine
(`\spearPartial`) is the paper's current answer.

A within-endpoint sweep is a **stronger** answer and a different kind of evidence. Sweeping seven
descriptors on a *fixed* endpoint holds dataset, size, assay provenance, chemical space, curation,
splits and learnability **exactly** constant — they are properties of the endpoint, and the endpoint
does not change. Whatever is left when gain still tracks `|r|` cannot be learnability, because
learnability did not vary. Nine endpoints × eight candidates turns a 9-point between-endpoint
correlation into a fixed-effects regression.

## 2. The candidate set — fixed here, and not by the correlation scan

The candidates are the **registered Tier-A scalars** of `auxtasks/tier_a_computable.py::_SCALARS`,
as that module already defined them:

`clogp`, `tpsa`, `mw`, `hbd`, `hba`, `rotb`, `fcsp3`, `aromprop`

plus `null_random` as the floor. All eight are deterministic RDKit functions of the molecule, so all
eight are available for an unlabeled test molecule; all eight are `scalar_mse`, so the `h`
decomposition is exact for each; and `morgan` is a permitted featurizer for all of them
(`forbidden_featurizers` bars them from `rdkit2d`, where the target would be an input column).

**A wider scan was run, and is deliberately not used to choose candidates.** Correlating all ~210
`Descriptors.descList` entries against each endpoint finds slightly better options than the
registered set — `NHOHCount` on Caco-2 (0.678 against `hbd`'s 0.675), `Chi0n` on MDR1 (0.517 against
`mw`'s 0.484), `NumAromaticRings` on kinetic solubility (0.368 against `clogp`'s 0.346). **None of
them is added.** Choosing candidates after seeing which correlate best would put the selection
inside the result, and the gain would then be conditional on a search this protocol cannot bound.
The registered set is the one the repo had before the question was asked, it costs nothing in
implementation, and it already contains both of §1's alternatives. The scan is reported in the
Discussion as a statement about *headroom*, never as a result.

### 2.1 The descriptive axis, generated

`|r(descriptor, y)|` over every molecule in the curated endpoint, from
`scripts/descriptor_axis.py` (`results/descriptor_dominance.json`) — **descriptive, and it
selects nothing** (§5). Endpoints in the paper's order; the largest value in each row is bold,
and the last column is what the blind rule of §6 picks from *train-fold* labels alone, over the
15 folds.

| endpoint | `clogp` | `tpsa` | `mw` | `hbd` | `hba` | `rotb` | `fcsp3` | `aromprop` | blind pick (15 folds) |
|---|---|---|---|---|---|---|---|---|---|
| `aqsoldb` | **0.720** | 0.129 | 0.440 | 0.223 | 0.037 | 0.226 | 0.226 | 0.298 | `clogp`×15 |
| `hlm_fang` | **0.476** | 0.081 | 0.320 | 0.116 | 0.048 | 0.205 | 0.100 | 0.104 | `clogp`×15 |
| `rlm_fang` | **0.424** | 0.196 | 0.224 | 0.180 | 0.027 | 0.186 | 0.003 | 0.055 | `clogp`×15 |
| `lipophilicity` | **0.416** | 0.156 | 0.157 | 0.198 | 0.038 | 0.030 | 0.060 | 0.171 | `clogp`×15 |
| `solubility_fang` | **0.346** | 0.131 | 0.213 | 0.086 | 0.113 | 0.035 | 0.333 | 0.287 | `clogp`×9, `fcsp3`×6 |
| `caco2_wang` | 0.333 | 0.644 | 0.353 | **0.675** | 0.417 | 0.298 | 0.069 | 0.137 | `hbd`×15 |
| `ld50_zhu` | 0.221 | 0.114 | **0.323** | 0.031 | 0.249 | 0.056 | 0.056 | 0.056 | `mw`×15 |
| `clearance_microsome` | 0.092 | 0.005 | 0.100 | 0.022 | **0.172** | 0.149 | 0.073 | 0.038 | `hba`×13, `rotb`×2 |
| `mdr1_er_fang` | 0.036 | 0.448 | **0.484** | 0.303 | 0.255 | 0.310 | 0.187 | 0.206 | `mw`×15 |

Read against the cLogP column, this is the whole experiment in one table. On the four
endpoints where `clogp` is already the row maximum, the blind rule picks it on all 15 folds —
so on those endpoints the rule *is* the paper's recipe, and §4's prediction 4 is the
statement that it should stay that way. On `caco2_wang` and `mdr1_er_fang` the maximum is
somewhere else by a factor of 2 and 13, and the rule moves with it on all 15 folds.
`clearance_microsome` is the row where every candidate is weak (max 0.172), so it is where a
rescue should NOT be expected — the descriptor is not there to be found.

## 3. The frozen recipe — unchanged from `docs/13` §2

`joint`, architecture `(2,2)`, `aux_weight` 1.0, `instance`, K=30, lr 1e-3, `ttt_adapt=trunk`,
`morgan`, `hidden` 512, 60 epochs, patience 12, `curation=v1`, `instance_cap: null` (the whole test
fold), splits `random`/`scaffold`/`umap`, seeds 0–4. `slides/build_data.py::FROZEN` is the
authority; `experiments/configs/paper_descriptors.yaml` restates it as single-element lists.

Every axis that is a grid in `paper_main_full` is a **single value** here. That is the point: a
descriptor that would win only at some other K, λ or split point is not a result this run claims.
The sensitivity around the frozen point is already measured for cLogP and is not re-measured per
descriptor.

`clogp` and `null_random` are re-run although the existing files already hold them at this exact
setting. This keeps every comparison inside one file — and that turns out to be **necessary, not a
convenience**. See §3.1.

### 3.1 Under `joint`, the trained trunk depends on the config's aux task LIST

Measured 2026-11-08, while checking that the re-run `clogp` rows reproduced `paper_main_full`. They
do not, and they cannot:

| aqsoldb / random / seed 0, `clogp`, frozen point | `base_mae` | `best_epoch` |
|---|---|---|
| `paper_main_full` (`aux_tasks: [clogp, null_random]`) | 0.853527 | 22 |
| this run (`aux_tasks:` nine of them) | 0.886305 | 10 |

A 3.8% difference — larger than most of the effects this paper reports. It is **not**
nondeterminism and **not** a provenance drift. Everything that could be checked was checked: the
featurizer, epochs, patience, `instance_cap`, `device_kind`, `hidden`, `n_trunk_params`,
`n_branch_params` and `test_fold_sha` are all identical; the same cell run through the driver in
isolation reproduces `paper_main_full` **exactly** (0.853526718659, epoch 22) on all four GPUs of
this host, and the shard's value reproduces exactly too when the shard's own command is repeated.
Both are deterministic; they are deterministically *different*.

The cause is `sun.py`'s `head_names = sorted(...)`: aux heads are built in **alphabetical** order,
not config order. So `clogp`'s head is built first when the list is `[clogp, null_random]` and
second when `aromprop` precedes it. `CLAUDE.md`'s invariant is intact — trunk and main head are
bitwise identical across the two lists, because `build_model` builds them before any aux head — but
the **aux head's initialization is not**, and under `regime: joint` the trunk is trained *through*
that head. Verified directly: with the two lists sorted as the driver sorts them, trunk checksum
−16.12909110 in both and main head 16.19051179 in both, while the `clogp` head is 15.88754251
against 11.32082429.

Three consequences, and the first is the one to remember:

1. **A `joint` cell is comparable across runs only if the two configs list the same aux tasks.**
   `CLAUDE.md` says two configs listing different aux tasks once trained different trunks via the
   *main* head and that this was fixed. The *aux* head channel remains, and it is inherent rather
   than a bug: under `joint` the aux head is part of the objective, so its initialization is part of
   the model being trained. It is not expressible in `KEY_FIELDS`, because the offending quantity is
   the whole task list rather than the row's own `aux`.
2. **This run's `clogp` baseline must come from this run**, which is exactly what re-running it
   does. No number here may be compared against `\gainAqsoldb` and friends; the within-run
   `clogp` column is the only legitimate reference.
3. **The within-run comparison is unaffected.** All nine objectives share one task list, so they
   share a trunk init and a main head init, and each one's aux head is drawn from its own position
   in the seed's RNG stream. A descriptor sits at a *fixed* alphabetical position, but the position
   indexes a different draw for every seed, so across the five seeds each descriptor gets five
   independent head initializations and no descriptor is systematically favoured.

`scripts/paper_descriptor_results.py` §1 therefore checks the **invariant that does hold** — trunk
and main head init independent of the task list — and reports the cross-run `clogp` delta as
expected context rather than as a gate.

## 4. What I expect, stated so it can be wrong

1. **Within an endpoint, gain rises with the auxiliary's train-fold `|r|`.** The fixed-effects slope
   is positive, and the mean within-endpoint Spearman is positive with a CI excluding zero.
2. **Caco-2 is rescued.** `hbd` (and probably `tpsa`) beats `clogp` there by a margin whose paired
   CI excludes zero, and clears the `null_random` floor.
3. **MDR1 is rescued.** `mw` (and probably `tpsa`) beats `clogp` there on the same terms. This is
   the sharper of the two: cLogP's `|r|` is 0.036, essentially nothing, so there is no way to read a
   gain here as cLogP's own effect leaking in.
4. **The negative control holds.** On `aqsoldb`, `lipophilicity`, `hlm_fang` and `rlm_fang` — where
   cLogP is already the best-correlated Tier-A descriptor — **no descriptor beats cLogP** at
   q < 0.05. A sweep in which every descriptor wins on every endpoint would be measuring something
   other than correlation (an extra objective of any kind, a regularization effect), and would
   invalidate 1–3 rather than supporting them.
5. **Weakly correlated descriptors sit at the floor.** `hba` and `rotb` are below `|r|` ≈ 0.25 on
   most endpoints and should give gains indistinguishable from `null_random`.
6. **The blind rule beats always-cLogP**, by less than the test-optimal ceiling. If it does not, the
   honest conclusion is that the *rule* is not yet deployable even though the *mechanism* is real —
   which is a result, and is reported as one.

A clean failure of 2 and 3 is also publishable: it would say the gain needs cLogP specifically, which
would narrow the paper's claim and is worth knowing.

## 5. The two correlation axes, and which one may select

This is the methodological crux, and the repo already has both quantities.

- **Descriptive axis** — `|r(descriptor, y)|` over every molecule in the curated endpoint. This is
  `figures.CLOGP_DOMINANCE`'s convention, and `figures/common.py` documents exactly why it may read test
  labels: it *orders and labels*, and never fits, selects or gates. Used here for the same purpose,
  for the figure's endpoint ordering and the tables above.
- **Selection axis** — `measure.design.target_stats`'s `corr_train_pearson`, computed on the
  **train fold alone**. Nothing from `y[test]` enters it. This is the only quantity permitted to
  *choose* an auxiliary, and it is what §6's blind rule reads.

Both are generated by `scripts/descriptor_axis.py` into `results/descriptor_dominance.json` — not
typed into a module, because a hand-copied table is a second number waiting to disagree.

**A caveat carried over from `figures/common.py`, stated in advance.** A *property* split strips the
train-fold correlation of the property it splits on: Caco-2's train-fold `|r(cLogP, y)|` is 0.419 on
the `mw` split and **0.012** on the `logp` split. This run uses only `random`, `scaffold` and `umap`,
so no split is constructed on any candidate descriptor and the effect is mild — but the per-fold
train `|r|` is reported, not just the dataset-level value, so any residual version of it stays
visible.

## 6. The deployable rule, specified before it is evaluated

Per fold: compute `|corr_train_pearson|` for each of the eight candidates on the **train fold**,
pick the argmax, and use that descriptor as the auxiliary. Three numbers are reported together:

| quantity | what it is |
|---|---|
| **blind rule** | the realized gain of the argmax-train-`\|r\|` choice |
| **always cLogP** | the paper's recipe, on the same folds, paired |
| **test-optimal** | the best descriptor *per fold judged on the test outcome* — a **CEILING, not a result** |

The third is reported only as an upper bound and is labelled as one everywhere it appears. This is
the `docs/12` lesson restated: a setting chosen on test outcomes bounds what is reachable and claims
nothing. How often the rule picks cLogP is reported too; on the four control endpoints it should.

## 7. Gate, before any TTT number is read

1. `scripts/training_health.py results/paper_descriptors` — the trunk must have learned its
   auxiliary on the **validation** fold. A descending *train* aux loss is not evidence: a 1.3M-
   parameter trunk drives `train_loss_aux` down for `null_random` exactly as readily as for `clogp`.
2. `aux_informative_val` per cell. A descriptor sitting at its own trivial-predictor floor is
   **uninterpretable**, not weakly aligned, and is excluded from the headline with a printed reason
   (BindTTT's ambiguous null was exactly this). `hba` and `rotb` are the likely candidates.
3. `floor_pass` for `null_random` must be ≈ 0. A noise head that generalized on the val fold means
   the rig leaks.
4. Multiplicity: 63 descriptor-vs-cLogP comparisons. Report the pooled effect and `bh_qvalues`
   q-values; **never** a count of significant cells (CLAUDE.md).
5. Clustering: trunk-clustered bootstrap CIs for levels, fold-paired differences for comparisons
   (under `joint` each objective has its own trunk, so `_trunk_key` already separates them).

## 8. What this run does not establish

- **Not the transplant condition.** Every cell is `regime: joint` — the auxiliary was present during
  training. MolTTT and BindTTT adapt an already-trained model, and `docs/12` measures the probe-only
  gain at +5.71% against joint's +14.87%. Whether descriptor *choice* matters under `probe` is a
  separate run and is not claimed here.
- **Not the feature baseline.** `docs/14` §13 showed that for cLogP, feeding the descriptor in as an
  input column matches joint+TTT, and that the "4×" claim had to be withdrawn. **That comparison
  exists for cLogP only.** Whether `hbd`-as-a-column would do as well as `hbd`-as-an-auxiliary on
  Caco-2 is untested, and the Discussion must say so rather than imply the TTT route is preferred.
  Adding it later needs `featurize.UNSCALED_LEADING`'s `morgan_clogp_rawbits` generalized to an
  arbitrary Tier-A column, plus `_EXTRA_FORBIDDEN` extended so each descriptor task is refused on
  its own feature variant (the guard that keeps a self-prediction a recorded skip). One probe-only
  config, ~135 models per descriptor. Deferred by the user's decision, 2026-11-08.
- **One architecture, one K, one λ, one encoder** (MLP on Morgan). No claim about the D-MPNN.
- **Eight candidates, not a search.** The headroom above the registered set (§2) is unmeasured.

## 9. The run

`experiments/configs/paper_descriptors.yaml`, launched by `scripts/run_paper_descriptors.sh` into
tmux session `auxalign-descriptors`, sharded four ways by endpoint.
9 endpoints × 3 splits × 5 seeds × 9 aux = **1,215 cells over 1,215 trunks** (under `joint` a cell
*is* a trunk). Records: `results/paper_descriptors.jsonl` (+ `_bins`, `_curves`). Analysis:
`scripts/paper_descriptor_results.py`.

Judge progress by **row counts**, never `tmux ls`: a dead shard still looks alive because its window
falls back to `exec bash` (CLAUDE.md).

# 10. What the run returned (completed 2026-11-08)

1,215 cells, 1,215 trunks, **0 skips** and **0 divergent cells**. Merged to
`results/paper_descriptors.jsonl` (+ `_bins`, `_curves`); the report is
`results/paper_descriptors_report.txt` from `scripts/paper_descriptor_results.py`. Headline is the
shifted splits (scaffold + umap), n = 10 folds per cell.

## 10.1 The models are trained, and the floor is not a training failure

`aux_informative_val` is **100%** for every (endpoint, descriptor) pair but one — `hba` on Caco-2 at
90% — so no cell is excluded for sitting at its trivial floor. `null_random`'s val aux loss beats its
floor in 0–13% of trunks by endpoint, i.e. the noise target does **not** generalize, which is the
leak check passing.

`training_health.py` prints `FAIL` for all nine settings, and that needs its calibration stated:
**`paper_main_full`'s own cLogP row at this identical setting scores `main_val_falls` 93%,
`aux_val_falls` 91%, `aux_generalizes` 99% and also reads `FAIL`.** This run scores 94–97% /
89–98% / 99–100%. The gate demands 100% and nothing in this repo has ever met it; the run is at
least as healthy as the headline it sits beside.

## 10.2 Scoring §4's predictions

| # | prediction | verdict |
|---|---|---|
| 1 | gain rises with train-fold `\|r\|` **within** an endpoint | **CONFIRMED** |
| 2 | Caco-2 rescued by `hbd`/`tpsa`, paired CI excluding zero | **PARTIAL** — see §10.4 |
| 3 | MDR1 rescued by `mw`/`tpsa` | **CONFIRMED**, emphatically |
| 4 | no descriptor beats cLogP on the four control endpoints | **CONFIRMED** |
| 5 | weakly correlated descriptors sit at the floor | **CONFIRMED**, with a correction |
| 6 | the blind rule beats always-cLogP | **NOT ESTABLISHED** — see §10.6 |

## 10.3 Prediction 1 — the axis, with the confound removed

720 (fold, descriptor) points over nine endpoints. Spearman(train-fold `|r|`, gain) **within** each
endpoint:

| endpoint | ρ | | endpoint | ρ |
|---|---|---|---|---|
| `mdr1_er_fang` | **+0.78** | | `lipophilicity` | +0.40 |
| `rlm_fang` | +0.55 | | `solubility_fang` | +0.35 |
| `hlm_fang` | +0.51 | | `caco2_wang` | +0.30 |
| `aqsoldb` | +0.48 | | `ld50_zhu` | −0.03 |
| | | | `clearance_microsome` | −0.03 |

**Mean within-endpoint Spearman +0.37 [+0.20, +0.53]**, positive in 7 of 9. Fixed-effects slope with
endpoint dummies: **+12.27 [+7.86, +16.28] points of gain per unit `|r|`**, the CI resampling
endpoints (the conservative choice, as `spearNineCI` is).

This is the result that matters most, because the endpoint is **held fixed**. Its learnability,
dataset size, assay provenance, chemical space, curation and splits are constants inside each ρ
above, so none of them can be the explanation — which is exactly what the nine-point
between-endpoint curve could not say, with `|r|` and learnability collinear at +0.90 there.

The two null endpoints are the two where *no* candidate is correlated: `clearance_microsome`'s best
candidate is `hba` at `|r|` 0.172 and `ld50_zhu`'s is `mw` at 0.323, and every descriptor there
lands within ~1 point of zero. §2.1 predicted clearance would have nothing to find, and it did not.

## 10.4 Predictions 2 and 3 — one emphatic rescue and one that does not survive correction

**MDR1 efflux, the decisive cell of `docs/14`.** cLogP is at **−0.11% [−0.56, +0.30]** — the null
that run reported. Five descriptors beat it at **q = 0.0033**:

| aux | `\|r\|` | gain | 95% CI | paired vs cLogP | q |
|---|---|---|---|---|---|
| `tpsa` | 0.448 | **+8.52%** | [+6.78, +10.54] | **+8.64** [+6.76, +10.67] | 0.0033 |
| `mw` | 0.484 | +6.56% | [+4.94, +8.19] | +6.67 [+5.04, +8.32] | 0.0033 |
| `rotb` | 0.310 | +5.13% | [+3.52, +6.81] | +5.24 | 0.0033 |
| `hba` | 0.255 | +4.08% | [+2.94, +5.43] | +4.19 | 0.0033 |
| `hbd` | 0.303 | +3.01% | [+2.08, +4.07] | +3.12 | 0.0033 |

Against a floor of −1.12%. So the endpoint that was **least** cLogP-related (0.036) and **most**
learnable — the cell `docs/14` built its confound test around — carries the largest TTT gain in this
run outside AqSolDB and lipophilicity, once the auxiliary is chosen for the endpoint. Its null was
never evidence that TTT fails on efflux.

**Caco-2 is suggestive and does not clear the bar.** `hbd` reaches +5.26% [+1.21, +8.24] against
cLogP's +1.65% [−0.71, +3.93], a paired +3.61 whose own interval [+0.54, +6.62] excludes zero — but
at **q = 0.0926** across the 63 comparisons it does **not** survive BH, and `tpsa` is +2.05
[−3.59, +7.17], q = 0.59. Prediction 2 is therefore **not** confirmed. Caco-2 is the smallest
endpoint here (820 molecules, an 82-molecule test fold), which is visible in every interval on that
row. Reported as a direction consistent with the mechanism, not as a rescue.

## 10.5 Prediction 4 — the control holds, and holds hard

On `aqsoldb`, `lipophilicity`, `hlm_fang` and `rlm_fang`, **no descriptor beats cLogP at q < 0.05**.
The stronger statement is what the BH list actually contains: of its 38 entries, **33 are other
descriptors being significantly WORSE than cLogP** on those four endpoints — down to −11.54 points
(`hba` on AqSolDB) and −10.34 (`hba` on lipophilicity).

This is the control doing its job. Had every descriptor helped everywhere, the finding would have
been "a second objective of any kind regularizes the trunk" and predictions 1–3 would have meant
nothing. Instead the sign of the effect follows `|r|` in both directions: pick well and TTT gains,
pick badly and it costs up to 11 points.

## 10.6 Prediction 6 — the mechanism is real; the RULE is not yet established

The deployable rule of §6, reading train-fold labels only, over all 90 shifted-split folds:

| | gain | 95% CI |
|---|---|---|
| blind rule (argmax train-fold `\|r\|`) | **+5.02%** | [+2.70, +7.48] |
| always cLogP | +4.08% | [+1.72, +6.71] |
| test-optimal | +6.47% | [+4.47, +8.63] — **CEILING, not a result** |

**blind rule − always cLogP = +0.94 points [−0.43, +2.69].** The interval spans zero, so **the rule
is not shown to beat always-cLogP.** §4 said in advance that this outcome would be reported as "the
rule is not yet deployable even though the mechanism is real", and that is the honest reading: the
within-endpoint axis (§10.3) and the MDR1 rescue (§10.4) are solid, while the single prospective
rule built on them is directionally right and underpowered at 90 folds.

Why the averaging washes it out is visible in the picks: the rule chose cLogP on **47 of 90 folds**
(`mw` ×20, `hbd` ×10, `hba` ×10, `fcsp3` ×3), so on more than half the folds the two arms are the
*same model* and contribute only noise to the difference. The nine endpoints also weight the mean
equally, and the rule's large win on MDR1 is diluted by the four endpoints where it correctly
changes nothing and by Caco-2's wide intervals. A rule evaluated only where it actually switches
would be a different and more favourable statistic — and selecting that subset after seeing these
numbers is exactly the move this protocol exists to prevent, so it is not reported.

## 10.7 What this run does not establish (restating §8 against the numbers)

- **Not the transplant condition.** Every cell is `joint`. Whether descriptor choice matters under
  `probe` is untested here.
- **Not the feature baseline.** Whether `tpsa`-as-an-input-column would match `tpsa`-as-an-auxiliary
  on MDR1 is **unknown**; `docs/14` §13 established that equivalence for cLogP only, and the
  Discussion must say so rather than imply the TTT route is preferred.
- **Not a rescue of Caco-2** (§10.4), and not a deployable selection rule (§10.6).
- One architecture, one K, one λ, one encoder; eight candidates, not a search.

## 11. Amendment (2026-11-15): the main head is no longer refit after training

Written and committed BEFORE the re-run it describes. Files re-run under this amendment:
`paper_descriptors`.

**What changes.** Until now every sweep, after restoring the best epoch, replaced the output layer
of the main head with its ridge-regression solution on the frozen trunk (`train.fit_main_head`,
penalty selected on validation). No driver ever switched it off, so every number in this document
above this section was measured through a refit head. The re-run sets `refit_main_head: false`:
the main head is exactly what training produced. Rows record it as `main_head_fit` (`"sgd"` new,
`"ridge"` old) and `harness/provenance.py` refuses to mix the two in one file.

**Why.** The refit exists for the alignment rig (`docs/01` §2: `h` reads the main head's weights,
so a head short of its optimum lowers every alignment number). It is not a step of test-time
training as Sun et al. describe it, and a method section that has to explain it invites a question
the result does not depend on.

**What it is expected to do, measured before launch.** 36 twin models at the frozen recipe
(aqsoldb, lipophilicity, caco2_wang x scaffold, umap x seeds 0-2 x clogp, null_random), each
trained twice on this host with only the switch changed. `best_epoch`, `n_epochs` and
`aux_loss_val` are identical in 36/36, so the twins are one trained trunk. Mean over six models,
ridge / sgd:

| endpoint | aux | base MAE | TTT gain |
|---|---|---|---|
| aqsoldb | clogp | 1.3023 / 1.3130 (+0.82%) | +10.41% / +9.51% |
| aqsoldb | null_random | 1.2946 / 1.3219 (+2.11%) | -4.89% / -5.51% |
| lipophilicity | clogp | 0.7368 / 0.7357 (-0.15%) | +10.58% / +11.06% |
| lipophilicity | null_random | 0.7458 / 0.7446 (-0.16%) | -1.07% / -1.43% |
| caco2_wang | clogp | 0.4397 / 0.4430 (+0.74%) | +1.45% / +1.54% |
| caco2_wang | null_random | 0.4422 / 0.4389 (-0.74%) | +0.47% / +0.45% |

**Prediction.** No verdict in this document changes sign; pooled gains move by less than one
point; single cells may flip (one aqsoldb/umap seed went +1.36% -> -1.02%). Alignment quantities
(`mean_cosine`, `mean_gate`) are head-dependent and are expected to move more than the gains.

**What is NOT redone.** The recipe was frozen under the refit head and stays frozen: re-selecting
it now would be selection on the re-run. The training-health gate and every `*_curves` quantity
are unaffected by construction (curves are written before the refit; the aux head never sees it).
The probe regime's second stage -- fitting the AUX head on the frozen trunk -- is the definition of
that regime and is unchanged.

**Where the old numbers are.** `results/ridge_head/`, untouched, as the ridge arm of the
head-fit comparison. `scripts/paper_preflight.py` now proves this host reproduces those rows
bitwise with the refit on before any `sgd` row is written.

## 11.1 What the re-run returned (completed 2026-11-16)

Gate and method as `docs/13` §10.1: `scripts/paper_head_fit_checks.py` passes on
`paper_descriptors` (1,215 rows), and `scripts/training_health.py` reads exactly as in §10.1 of
this document, as it must -- the curves are bitwise identical. `paper_descriptor_results.py` was
re-run; ridge -> sgd:

| quantity | ridge | sgd |
|---|---|---|
| always-cLogP | +4.08% | +4.27% |
| train-fold-only rule | +5.02% | +5.09% |
| rule minus always-cLogP | +0.94 [-0.43, +2.69] | +0.82 [-0.68, +2.79] |
| test-optimal ceiling | +6.47% | +6.86% |
| fixed-effects slope, points per unit \|r\| | +12.27 [+7.86, +16.28] | +13.27 [+8.81, +17.08] |
| endpoints with a positive within-endpoint rank correlation | 7 of 9 | 8 of 9 |
| mdr1_er_fang / tpsa | +8.52% [+6.78, +10.54] | +8.64% [+6.84, +10.66] |
| mdr1_er_fang / mw | +6.56% [+4.94, +8.19] | +7.48% [+5.50, +9.70] |
| caco2_wang / hbd | +5.26% [+1.21, +8.24], q = 0.09 | +3.60% [-4.31, +8.44], q = 0.54 |

**Scoring the prediction of §11.** No verdict changes. The axis (§10.3) is, if anything, slightly
firmer; the MDR1 rescue (§10.4) stands; the rule (§10.6) is still not established, its interval
still spanning zero. The Caco-2 result was already "does not survive correction" and is now
further from surviving: its own interval spans zero as well, so it should no longer be described
as a positive result that fails only on multiplicity.

The sections above this one are the ridge run and are kept as the record.
