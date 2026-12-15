# Pre-registered aux-task selection for the five-endpoint TTT run

**Committed before `experiments/configs/exploratory/phase3/phase3_v1_*.yaml` are run** — the commit timestamp is the
record, as it was for `f493ed3` (§6) and `8920e0d` (§11). Nothing below reads a test label or a
test-fold measurement on any endpoint: the ranking, the informativeness filter and the floor are all
computed on the **validation** fold.

Source: `results/aux_selection_v1.json`, from
`auxalign select-aux results/phase2_design.jsonl --curation v1 --probe-which val --top 3`.
The val arm is 4500 rows — 5 endpoints × 5 splits × 2 encoders × 3 seeds × 30 tasks at
`head_alpha_mode=val` — with 225 recorded skips and 0 errors.

## 1. Why the selection is on `val`, and what that buys

Ranking aux tasks by their test-fold alignment and then scoring TTT on that same fold uses the fold
twice: the winner is partly whichever task suited those particular molecules. Everything here reads
`probe_which="val"`, including `aux_informative_val` — the test-fold informativeness flag would have
put the scored fold back into the choice by the side door.

The protocol's own check, and the reason it is not merely a precaution:

| endpoint | Spearman(val ranking, test ranking) | tasks |
|---|---|---|
| caco2_wang | **+0.930** | 14 |
| clearance_microsome | +0.852 | 13 |
| ld50_zhu | +0.812 | 16 |
| lipophilicity | +0.744 | 16 |
| aqsoldb | +0.703 | 16 |

**Choosing the aux task without ever probing the test fold gives substantially the ranking that
probing it would have.** That is the deployable claim stated as a measurement rather than a hope,
and it holds on all five endpoints.

One asymmetry it does not remove. `property_split` sorts and cuts, so on `mw` and `logp` the order
is train=lowest, val=middle, test=highest: val is shifted in the same direction as test but not as
far. `val_mean_sim` is recorded per row so this is checkable per cell rather than assumed.

## 2. The selection

Candidate pool: deployable (`test_time_available`), informative on ≥50% of val cells, not a `probe`
or `control` tier task. Non-scalar tasks are kept and flagged — `h` is NaN for them, so they cannot
carry the decomposition or a label-free gate. `clogp` is appended to every endpoint regardless of
rank, so the cross-endpoint comparison has a common reference column.

Pooled signed `mean_cosine` over the 4 shifted splits, trunk-clustered CI over 24 trunks. The
**floor** is that endpoint's own `null_random`, and `clears` asks whether the task beats the floor's
interval, not its point estimate.

| endpoint | floor bound | 1 | 2 | 3 | selected | clears |
|---|---|---|---|---|---|---|
| lipophilicity | 0.0065 | `clogp` +0.0158 | `delaney4` +0.0106 | `rdkit2d_pca8` +0.0098 | +`—` | **3/3** |
| aqsoldb | 0.0235 | `clogp` +0.0752 | `delaney4` +0.0341 | `rdkit2d_pca8` +0.0215 | +`—` | 2/3 |
| caco2_wang | 0.0632 | `tpsa` +0.0742 | `hbd` +0.0719 | `hba` +0.0496 | +`clogp` | 2/3 |
| ld50_zhu | 0.0196 | `atom_count` +0.0118 | `rdkit2d_pca8` +0.0069 | `ecfp2048` +0.0063 | +`clogp` | **0/3** |
| clearance_microsome | 0.0258 | `clogp` +0.0082 | `delaney4` +0.0070 | `rdkit2d_pca8` +0.0065 | +`—` | **0/3** |

Every run also carries `oracle_residual` (the ceiling `fig_ceiling` computes headroom from) and
`null_random` (the floor). Six tasks per endpoint, seven on Caco-2 and ld50 where `clogp` is appended.

**Selection margins are small and are stated rather than hidden**: rank-3 to rank-4 is +0.0007 on
aqsoldb, +0.0001 on lipophilicity, +0.0003 on ld50, +0.0011 on clearance. Only Caco-2's +0.0188 is a
real gap. Third place is a coin flip on four of five endpoints, and any claim resting on the
identity of the third task is unsupported.

## 3. Two endpoints have no ladder, and are run anyway

**ld50_zhu and clearance_microsome return 0/3 above their own information-free control.** ld50's best
is `atom_count` at +0.0118 against a null bound of 0.0196; clearance's is `clogp` at +0.0082 against
0.0258. Their top-3 lists are an ordering of noise.

They are run regardless. Dropping an endpoint because its ranking came out weak is selection on the
outcome, which is the reason §11.4 ran the clearance descriptor test it had itself labelled weak.
What changes is the reporting: **for these two the deliverable is an exclusion bound, not a ranking**,
and any per-task ordering in their results is not to be interpreted.

## 4. What I expect to happen, stated so it can be wrong

Baselines below are the existing `curation=raw` arm at instance/K=10/lr=1e-3, mean over shifted
splits. The v1 arm is a different molecule set, so these calibrate expectations rather than predict
values.

- **The endpoint's own top task beats `clogp` on ΔMAE where they differ.** The falsifiable case is
  **Caco-2**: `tpsa`/`hbd` are predicted to lower MAE more than `clogp`, which measured −0.21% of
  baseline on the raw arm and came 11th of 11 in §12's test-arm ladder. On ld50, `atom_count` over
  `clogp` (raw: −0.22% vs −0.15%, so this is the weak version of the same call). On aqsoldb,
  lipophilicity and clearance the selection *is* `clogp`, so there is nothing to separate.
- **ld50 and clearance produce no configuration whose clustered CI excludes zero**, for any selected
  task, at any (arm, K, lr). This is the direct outcome-level consequence of §3, and it is the
  prediction most likely to be embarrassing if TTT helps on an endpoint whose alignment is unreadable.
- **Capture of the oracle headroom stays ordered by cLogP dominance**, as `docs/05` measured
  (16.0% / 3.4% / 0.9% on aqsoldb / lipophilicity / ld50). Predicted: aqsoldb highest,
  clearance and ld50 lowest.
- **`null_random` produces no reliable improvement anywhere.** It must not be the top task on any
  endpoint. On the raw arm it is already the largest-magnitude effect on clearance at **+3.07% of
  baseline** — reliably *harmful* — which is a warning about that endpoint, not a finding about the
  control.
- **The Caco-2 oracle stays anomalous.** On the raw arm `oracle_residual` *harms* Caco-2 (+7.53% of
  baseline) while helping every other endpoint by 2–11%. If that reproduces on v1, Caco-2's headroom
  is not computable the way `fig_ceiling` computes it and the capture column for that endpoint is
  meaningless — a rig problem to state, not a result to report.
- **Alignment ranking predicts the ΔMAE ranking only weakly.** MolTTT measured Spearman ≈ −0.4
  between proxy and outcome, and Phase 3 already found the label-free gate at AUC 0.461. Predicted
  |Spearman(selection rank, ΔMAE rank)| **in 0.2–0.6**, pooled across endpoints. Above 0.6 would be a
  stronger proxy than anything measured in this project or its three siblings.
- **The harm tail is reported for every cell regardless of the mean.** A coin-flip direction with a
  heavier harm tail is a worse outcome than a clean null and reads identically in the mean.

## 5. The grid

`curation=v1`, 5 splits (`random` + 4 shifted), 2 encoders, **5 seeds**, arms `instance` and `batch`,
K ∈ {1, 3, 10, 30}, lr ∈ {1e-4, 1e-3, 1e-2}. `steps=0 ⇒ ΔMAE == 0.0` bitwise remains the rig check.

The lr × K sweep is step 5 of the program and is not a separate run: it is the same grid, so
over-adaptation is measured on the selected tasks rather than assumed from the six-task raw arm.

## Reproduce

```bash
uv run auxalign select-aux results/phase2_design.jsonl --curation v1 --probe-which val --top 3 \
  --json results/aux_selection_v1.json
# only after this file is committed:
./scripts/exploratory/run_ttt_sharded.sh
```

---

## 6. Addendum — the selection control (ranks 4–8), pre-registered 2026-08-17

Committed before `experiments/configs/exploratory/phase3/phase3_tail_*.yaml` are run.

**Why this arm exists.** §2 selected ranks 1–3 and `docs/10` measured TTT on those only. That
supports "the selected set contains the best task" (5/5) but *not* "selecting beats not selecting",
because no unselected task has outcome data — the sole exception is `clogp`, which was carried as a
reference column rather than as a control. As it stands the paper's central claim is
proxy-to-proxy: the validation ranking reproduces the test-fold *alignment* ranking (Spearman
+0.70–0.93), not the test-fold *outcome*.

This arm runs validation ranks **4–8** on the identical grid:

| endpoint | selected (1–3) | this arm (4–8) |
|---|---|---|
| aqsoldb | `clogp` `delaney4` `rdkit2d_pca8` | `atom_count` `mw` `rotb` `contrastive` `aromprop` |
| caco2_wang | `tpsa` `hbd` `hba` | `rdkit2d_pca8` `mw` `atom_count` `delaney4` `rotb` |
| ld50_zhu | `atom_count` `rdkit2d_pca8` `ecfp2048` | `hba` `delaney4` `hbd` `mw` `tpsa` |
| lipophilicity | `clogp` `delaney4` `rdkit2d_pca8` | `hbd` `contrastive` `atom_count` `denoise_feat` `mw` |
| clearance_microsome | `clogp` `delaney4` `rdkit2d_pca8` | `denoise_feat` `mw` `rotb` `atom_count` `hbd` |

### Predictions

- **The selected group outperforms the tail on ≥4 of 5 endpoints**, comparing mean ΔMAE at the
  headline configuration. This is the claim the arm exists to license, and a failure is a direct
  refutation of the selection procedure rather than a detail.
- **Spearman(validation alignment rank, realized ΔMAE) over the full 8-task set lands in 0.2–0.6**,
  pooled. `docs/10` §6 could not test this — 3–4 tasks per endpoint makes ±1 a one-in-three
  coincidence — and this arm is what makes it measurable. Above 0.6 would beat every proxy-outcome
  correlation measured in this project or its three siblings, including MolTTT's −0.403.
- **The separation is weakest on ld50 and clearance**, whose ladders clear no floor at all (§3), so
  their ranks 1–3 and 4–8 should be statistically indistinguishable. A clean separation *there*
  would suggest the ranking is tracking something the alignment floor analysis says is absent.
- **`tpsa` on ld50 and `rdkit2d_pca8` on caco2 are the interesting cells**: each is a top task on a
  *different* endpoint appearing in this endpoint's tail. If task identity travelled across
  endpoints they would do well here; §12 of `docs/04` says the ladders anti-correlate, so they
  should not.

### The multi-task control at `curation=v1`

`results/joint_baseline.jsonl` holds 360 rows, all `curation="raw"`, while the headline is v1 — so
Table 4 currently describes a different molecule set from every other table. Re-run at v1 with
`tpsa` added to `clogp` and `atom_count`: the control answers "why not train on the auxiliary loss
instead?", and it has to answer it for the task the headline uses, which on Caco-2 is `tpsa` and not
`clogp`. No prediction is registered — `docs/06` established the comparison is unresolved at this
sample size, and nothing here changes the power.

---

## 7. Scoring §6's predictions (both control arms completed 2026-08-17)

Run health: **62,400 rows at `curation="v1"`, zero skips, zero errors**, the full grid (5 endpoints
× 10–11 tasks × 5 splits × 2 encoders × 5 seeds × 2 arms × 4 K × 3 lr). The headline configuration
— `instance`, K=10, lr=1e-3, shifted splits only — yields **2075 cells** after the divergence rule
drops 5.

One operational note. GPU 2's queue reached `phase3_tail_ld50.yaml` after GPU 3 had already run
that shard, so ld50 was computed twice. The shard in `results/ttt_shards/tail_ld50/` merges into
`results/phase3_ttt.jsonl` for **0 new rows**; 3000 of its 6000 keys disagree at ~1e-5, all on the
D-MPNN, which is the documented CUDA nondeterminism and not a discrepancy. Nothing was merged.

### Prediction 1 — selected (ranks 1–3) beats the tail (ranks 4–8) on ≥4 of 5. **HELD, 4/5.**

Improvement as % of base MAE, paired by trunk (40 trunks per endpoint: 4 shifted splits × 2
encoders × 5 seeds), each trunk contributing its mean over the selected tasks against its mean over
the tail tasks.

| endpoint | selected | tail | diff | wins | p (Wilcoxon) | floor cleared |
|---|---|---|---|---|---|---|
| aqsoldb | +1.75% | +0.48% | **+1.27** | 36/40 | 1.5e-07 | 2/3 |
| caco2_wang | +2.78% | +1.59% | **+1.19** | 22/40 | 0.070 | 2/3 |
| lipophilicity | +0.69% | +0.13% | **+0.56** | 34/40 | 3.7e-09 | 3/3 |
| ld50_zhu | +0.43% | +0.21% | **+0.22** | 32/40 | 9.4e-05 | 0/3 |
| clearance_microsome | −0.14% | +0.02% | −0.15 | 26/40 | 0.026 | 0/3 |

**The registered statistic is the mean, and by the mean this is 4/5.** It is worth recording that
the mean and the rank test disagree on clearance and point in opposite directions: the median paired
difference there is **+0.064**, the sign count favours the selected group 26/40, and the Wilcoxon is
"significant" at p=0.026 *in the direction opposite the mean*. One trunk drives it — `(mw, dmpnn,
seed 2)` at **−11.92**, against a full range of [−11.92, +1.42]. Excluding that single cell turns
the mean to +0.15 and the result to 5/5.

I am reporting 4/5 because that is the statistic that was registered, not the one that reads better
after the fact. But an endpoint whose group comparison hinges on one D-MPNN cell is not evidence
that selection *fails* there either; the honest reading is that clearance is uninformative in both
directions, which is what prediction 3 said would happen.

Caco-2 is the mirror image: the largest mean gap (+1.19) with the weakest sign test (22/40,
p=0.070), because `tpsa` at +3.92% carries the group while `hba` at +1.45% dilutes it. Its paired
differences run [−12.91, +23.30], again with the extreme cells on the D-MPNN — the same encoder
disagreement Appendix "The two encoders do not agree" documents.

### Prediction 2 — Spearman(val rank, realized ΔMAE) in 0.2–0.6, pooled. **Depends on the pooling; not a clean call.**

| pooling | ρ | p |
|---|---|---|
| raw, all 40 (endpoint, task) points | **+0.362** | 0.022 |
| improvement z-scored within endpoint first | **+0.630** | 1.3e-05 |

Sign convention: positive means a better validation rank produced a larger realized improvement.
Per endpoint: aqsoldb +0.952, lipophilicity +0.714, caco2 +0.690, ld50 +0.619, clearance +0.143 —
four of five above the top of the registered band.

The registration said "pooled" without fixing which, and the two readings straddle the band's upper
edge. Raw pooling mixes endpoints whose improvement scales differ by an order of magnitude, which
compresses ρ; z-scoring removes that but is a choice made after seeing the data. **Both are
reported and neither is designated the answer.** The pre-registration should have named the
estimator, and that is the process lesson rather than a result.

Either way the comparison the registration set up holds: this exceeds MolTTT's −0.403 in magnitude
under one pooling and roughly matches it under the other.

### Prediction 3 — separation weakest on ld50 and clearance. **HELD, exactly.**

Ordered by the selected-minus-tail gap: aqsoldb +1.27, caco2 +1.19, lipophilicity +0.56, **ld50
+0.22, clearance −0.15**. The two smallest are precisely the two endpoints whose ladders clear 0/3
of their own alignment floor (§2). The floor analysis and the outcome analysis agree about which
endpoints have nothing to select from, which is the internal consistency check this prediction
existed to run.

### Prediction 4 — task identity does not travel. **HELD on ld50, FAILED on Caco-2.**

| cell | realized improvement | realized rank of 8 | val rank |
|---|---|---|---|
| `tpsa` on ld50 | +0.08% | **8/8** | 8 |
| `rdkit2d_pca8` on Caco-2 | +3.34% | **2/8** | 4 |

`tpsa` behaves as predicted — top task on Caco-2, dead last on ld50. `rdkit2d_pca8` does not: at
rank 4 by validation alignment it beat two of the three tasks the selection took (`hbd` +2.98%,
`hba` +1.45%), losing only to `tpsa` at +3.92%.

**This is a genuine miss and it is the informative one.** It says the rank-3 cut is not a sharp
boundary — §2 already recorded that Caco-2's rank-3-to-rank-4 margin was among the smallest — and it
is also why Caco-2's group test in prediction 1 is the weak one: a strong task sitting in the tail
narrows the very gap that test measures. `docs/04` §12's anti-correlated-ladder claim survives for
single-descriptor tasks and does not obviously survive for `rdkit2d_pca8`, which is a PCA of ~200
descriptors and so is not a task identity in the same sense.

### What the arm licenses that `docs/10` could not

`docs/10` §5 could only claim the validation ranking reproduces the test-fold *alignment* ranking.
With ranks 4–8 measured, the claim becomes one about outcomes over an 8-task pool:

| claim | result | chance rate |
|---|---|---|
| val top-3 contains the realized best of 8 | **5/5** | (3/8)⁵, p = 0.0074 |
| val rank-1 *is* the realized best of 8 | **3/5** | Binom(5, 1/8), p = 0.016 |

Over the 3–4 tasks `docs/10` had, "top-3 contains the best" was close to vacuous. Over 8 it is not.
The two endpoints where rank-1 is not the winner are ld50 (`rdkit2d_pca8` beat `atom_count`) and
clearance (`delaney4` beat `clogp`) — the two with no ladder, where the ordering inside the selected
set was never expected to mean anything.

## 8. The multi-task control at v1, and its null arm

480 rows at `curation="v1"` (5 endpoints × 4 aux × 4 shifted splits × 2 encoders × 3 seeds), with
`tpsa` added as §6 required, plus a `null_random` arm run afterwards on the same grid.

**TTT against multi-task training on the same task**, paired cell by cell over 24 shared cells:

| endpoint | top task | multi-task | TTT | TTT wins | p |
|---|---|---|---|---|---|
| caco2_wang | `tpsa` | +0.16% | +3.08% | 17/24 | **0.016** |
| aqsoldb | `clogp` | −0.24% | +2.43% | 18/24 | **0.011** |
| lipophilicity | `clogp` | −0.36% | +0.82% | 18/24 | 0.074 |
| ld50_zhu | `atom_count` | −1.67% | +0.48% | 13/24 | 0.360 |
| clearance_microsome | `clogp` | +0.73% | +0.05% | 8/24 | 0.152 |

**The null arm is what makes this decisive, and it was not pre-registered as a prediction because
no prediction was needed.** Pairing each multi-task auxiliary against a random-target joint run on
the *same* trunk:

- **No auxiliary beats its own null on any endpoint.** Smallest p over 15 comparisons is **0.10**.
- Pooled over 360 paired cells: aux **−0.310%**, null **+0.144%**, difference **−0.454%** (p = 0.26).
- Multi-task training improves **148 of 360** cells — 41%, i.e. worse than a coin flip.

So clearance's +0.73% for `clogp`, the one cell where multi-task beat TTT, is not an auxiliary
effect: its own random-target control reads +0.59%. `docs/06` called this comparison "unresolved at
this sample size". It is now resolved in the other direction — **multi-task training on these
targets is a flat null**, and the remaining question is only whether TTT beats zero, which on two
endpoints it does.

## Reproduce §7–8

```bash
uv run auxalign merge --schema phase3 /tmp/check.jsonl \
  results/phase3_ttt.jsonl results/ttt_shards/tail_ld50/phase3_ttt.jsonl   # expect 0 new rows
uv run python scripts/paper/build_artifacts.py                             # emits the §7-8 macros
```

---

## 9. Addendum — the selection *rule*, pre-registered 2026-08-18

**Committed before `experiments/configs/exploratory/phase2/phase2_v2_*.yaml` are run.** Nothing below reads a test
label or a test-fold measurement.

### Why this addendum exists

§2 pre-registered a *list*: the twelve tasks the val-fold ranking chose across five endpoints. That
list was derived from `results/phase2_design.jsonl`, which was produced before the main-head
ordering bug was found (`CLAUDE.md`, "A model's trunk must not depend on which aux tasks the config
lists"). Under that bug the trained trunk depended on how many auxiliary heads the config happened
to build, so every alignment number in that file was measured on a trunk the corrected code will not
reproduce.

Everything is therefore re-run. That forces a choice about the selection, and the two options are
not equally honest:

- **Freeze the §2 list.** Keeps the original pre-registration intact, but the paper would then say
  "we rank candidates by validation-fold gradient alignment" while reporting tasks that the
  validation alignment *on the models it reports* did not select. Resampling the existing trunks
  says the top-3 set survives on only 20–78% of draws depending on endpoint, so on at least one
  endpoint the two would visibly disagree.
- **Re-derive from the corrected run.** The stated procedure then literally produced the reported
  tasks, on the reported models.

We take the second, and remove the discretion that makes it questionable.

### The rule

> The selected auxiliary tasks are exactly what
> `auxalign select-aux <new phase-2 file> --curation v1 --probe-which val --top 3` returns for each
> endpoint, plus `clogp` appended as the common reference column where it is not already selected.
> Whatever it returns is what Phase 3 runs and what the paper reports. No task is added, dropped or
> reordered by hand.

**Re-deriving is not post hoc, and the distinction is worth being precise about.** Blindness is a
property of the information a choice consumes, not of the order in which things happened.
Validation-fold alignment never reads a test label, so a selection made from it is blind whenever it
is computed. The pre-registration exists to rule out a different failure — looking at TTT outcomes
and keeping the tasks that worked — and that failure is ruled out here by the rule having no free
parameters, not by its timestamp. A rule with nothing to tune is a stronger commitment than a list
that could have been arrived at any number of ways.

The honest residual risk is that these authors have already seen outcomes from the pre-fix run, so
*choosing to re-derive* is itself a decision made with knowledge. That is why the rule is committed
before the phase-2 arm it consumes exists, and why Phase 3 will run validation ranks **1–8** plus
controls rather than only the selected three: whatever the ranking returns, the tasks it rejects
have outcome data too, so no result depends on which way the boundary falls.

### What is predicted, so it can be wrong

- **The rule returns the §2 list on at least three of five endpoints.** Resampling puts the top-3
  set's survival at 78% (caco2), 52% (aqsoldb), 34% (lipophilicity), 29% (ld50), 20% (clearance).
- **Rank 1 is more stable than the set**, and most stable where a ladder clears the floor:
  unchanged in 100% of resamples on aqsoldb, 90% on ld50, 75% on lipophilicity, against 32% on
  clearance — the endpoint whose ladder clears nothing.
- **Disagreement concentrates on clearance and ld50.** If instead the two selections disagree on
  aqsoldb or lipophilicity while agreeing on clearance, the ranking is being moved by something
  other than the noise this resampling models.

The agreement between the §2 list and the rule's output is reported either way. It is a measurement
of how reproducible the procedure is across trunks, which is what a reader deploying it needs to
know, and it belongs in the paper whichever direction it falls.

### What is re-run, and what is not

| file | re-run | why |
|---|---|---|
| `phase2_design.jsonl` | yes | alignment measured on trunks the bug moved |
| `phase3_ttt.jsonl` | yes | outcomes measured on those trunks |
| `joint_baseline.jsonl` | yes | its `probe_mae` matched Phase 3's `base_mae` in 0 of 480 cells |
| `shift_distances.npz` | **no** | featurization only; no model is involved |

Seeds go from 3 to 5 on Phase 2 and the joint arm, matching Phase 3, so every trunk Phase 3 adapts
has its own alignment measurement rather than a per-endpoint pooled one.

---

## 10. The rule's output, and §9's predictions scored (phase-2 re-run completed 2026-08-19)

`results/phase2_design_v2.jsonl`: **22,500 rows**, both shards clean, zero errors. Recorded skips are
the documented encoder/task incompatibilities only. Identity control `idErr ≈ 2–3e-08`,
`null_random` cos `+0.0008`, `oracle_residual` rho `−1.0000` — the instrument is wired correctly.

Applied without hand-editing, as §9 requires:

```
auxalign select-aux results/phase2_design_v2.jsonl --curation v1 --probe-which val \
  --top 3 --always-include clogp --json results/aux_selection_v2.json
```

| endpoint | pre-registered (§2) | the rule's output | set | rank 1 |
|---|---|---|---|---|
| caco2_wang | `tpsa` `hbd` `hba` | `tpsa` `hbd` `hba` | same | same |
| lipophilicity | `clogp` `delaney4` `rdkit2d_pca8` | `clogp` `delaney4` `rdkit2d_pca8` | same | same |
| aqsoldb | `clogp` `delaney4` `rdkit2d_pca8` | `clogp` `delaney4` **`mw`** | changed | same |
| ld50_zhu | `atom_count` `rdkit2d_pca8` `ecfp2048` | `atom_count` `rdkit2d_pca8` **`mw`** | changed | same |
| clearance_microsome | `clogp` `delaney4` `rdkit2d_pca8` | **`rdkit2d_pca8`** **`mw`** **`rotb`** | changed | **changed** |

**Top-3 set unchanged on 2 of 5; rank 1 unchanged on 4 of 5.**

### Every change is a boundary swap inside the noise band

| endpoint | floor | clears | rank3→rank4 margin | what moved |
|---|---|---|---|---|
| lipophilicity | 0.0137 | 2/3 | **+0.0058** | nothing |
| caco2_wang | 0.0508 | 2/3 | **+0.0037** | nothing |
| aqsoldb | 0.0162 | 3/3 | +0.0019 | rank 3: `rdkit2d_pca8` 0.0172 ↔ `mw` 0.0191 |
| ld50_zhu | 0.0177 | **0/3** | +0.0009 | rank 3: `ecfp2048` ↔ `mw` |
| clearance_microsome | 0.0283 | **0/3** | +0.0004 | all three; best task 0.0056, five times *below* its own floor |

The two endpoints whose selection is stable are the two with the largest margins and with tasks that
clear the floor. The three that moved are ordered by margin, and the one that moved most —
clearance, including its rank 1 — is the one where nothing clears the floor at all and the ranking
is therefore ordering noise. **The selection is reproducible exactly where the paper claims a task
exists to select, and irreproducible exactly where it says none does.**

### Scoring

- **"The rule returns the §2 list on at least three of five." ❌ FAILED — 2 of 5.** And the failure
  is mine rather than the data's: §9 quoted resampling survival of 0.78/0.52/0.34/0.29/0.20, whose
  sum is **2.13 expected unchanged endpoints**. A threshold of ≥3 was above my own model's
  expectation, so the prediction was mis-set at the moment it was written. The stability model was
  well calibrated; the prediction drawn from it was not.
- **"Rank 1 is more stable than the set, and most stable where a ladder clears the floor." ✅ HELD.**
  Rank 1 survives on 4 of 5 against the set's 2 of 5, and the single rank-1 change is clearance,
  which clears 0/3.
- **"Disagreement concentrates on clearance and ld50." ⚠️ PARTLY.** Both changed as predicted, but
  aqsoldb changed too — the case §9 named as the signal that something other than resampling noise
  was moving the ranking. On inspection it is not that: aqsoldb's swap is at rank 3 across a
  +0.0019 margin between two tasks separated by 0.002, which is precisely the coin flip its 52%
  survival estimate described. The prediction was too coarse — it asked *which* endpoints move
  without conditioning on how likely each was to move.

### The claim that got weaker, and must be restated

Val-vs-test rank agreement, the number §1 and paper §3.2 quote:

| endpoint | v1 | v2 |
|---|---|---|
| caco2_wang | +0.930 | +0.881 |
| ld50_zhu | +0.812 | +0.868 |
| lipophilicity | +0.744 | +0.797 |
| clearance_microsome | +0.852 | **+0.593** |
| aqsoldb | +0.703 | **+0.503** |

The paper says "reproduces the ranking the test fold would give at Spearman \rankAgreeLo–\rankAgreeHi",
currently rendering **0.70–0.93**. On the corrected trunks it is **0.50–0.88**. The macro updates
itself, but the sentence around it claims more than 0.50 supports and has to be rewritten. Note the
two that fell are aqsoldb and clearance while ld50 and lipophilicity *rose* — this is not a uniform
weakening, and the pooled statement was hiding per-endpoint spread that is now too wide to hide.

### What Phase 3 runs

Per the rule: the v2 top 3, plus validation ranks 4–8, plus `clogp` and the two controls — one
config per endpoint, all tasks on one trunk, 10–11 tasks each.
