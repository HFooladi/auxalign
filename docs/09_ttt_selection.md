# Pre-registered aux-task selection for the five-endpoint TTT run

**Committed before `experiments/configs/phase3_v1_*.yaml` are run** — the commit timestamp is the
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
./scripts/run_ttt_sharded.sh
```

---

## 6. Addendum — the selection control (ranks 4–8), pre-registered 2026-08-17

Committed before `experiments/configs/phase3_tail_*.yaml` are run.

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
