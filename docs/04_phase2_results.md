# Phase 2 — the design law

**Status: Gate 2 — 4 of 6 checks pass; the mechanism is established and the predictive rule is
not** (2026-08-09, `results/phase2_design.jsonl`, 3600 rows / 2850 measured cells: 30 aux x 2
encoders x 5 splits x 3 seeds x 2 alpha-modes x 2 endpoints, 0 errors)

Phases 0–3 answered the project's original question. What they did not answer is the one with
transfer value: **why does `clogp` align when `tpsa`, `mw` and `hba` do not, and can a candidate aux
task be scored before any of this is run?** Phase 1's answer is a prose conjecture ("what separates
them is how much the target says about *solubility*") and Phase 3's transplant advice ("predict the
endpoint's dominant physicochemical descriptor") is flagged in its own doc as an extrapolation from
**n = 1 endpoint**.

## 1. What re-analysis of the Phase-1 records showed

`CLAUDE.md` states: *"`h` belongs to the trunk; `rho_sign` belongs to the aux task … every aux task
sharing a trunk sees the same Jacobian geometry, so `h` says nothing about the aux task."* Within a
**fixed trunk**, across tasks, on the 576 Phase-1 cells:

| | across-task CV | Spearman with \|cos\| |
|---|---|---|
| `\|h\|` | 1.52 | **+0.62** |
| `\|rho_sign\|` | 1.26 | +0.49 |

The algebra says why. For linear heads on a shared trunk `∇_θ ŷ = Jᵀw_main` and `∇_θ ẑ = Jᵀw_aux`
with `J = ∂z/∂θ`, so

```
h  =  cos(Jᵀw_main, Jᵀw_aux)  =  cos_M(w_main, w_aux),      M := J Jᵀ
```

`J` (hence `M`) is a trunk object, but `w_aux` is **task-specific**. `h` is a Mahalanobis cosine
between the two *head* vectors under the trunk metric — a joint property, not a trunk property.

**This is not yet an established finding.** Phase 0 §5 measured `h` as strongly monotone in the aux
head's ridge, and α is validation-selected per cell. `train.py:173` has always computed `head_alpha`;
`runner.py` dropped it before writing, so the Phase-1 file **cannot separate a cross-task spread in
`h` from a cross-task spread in the selected ridge**. Gate 2c is that control, and the reframing
above is withdrawn if it fails. The pilot data already show the confound is large: on one synthetic
trunk, the validation-selected α was 1e-4 for `clogp`, 10 for `clogp_resid_y` and 1e4 for
`null_random`.

## 2. The two factors dissociate

On shifted splits, Phase-1 records:

| task | \|cos\| | \|h\| | \|rho\| | reading |
|---|---|---|---|---|
| `clogp` | 0.083 | 0.256 | 0.254 | both high — the only task that is |
| `mw` | 0.021 | 0.078 | 0.249 | informative about `y`, wrong gradient direction |
| `null_random` | 0.018 | **0.309** | 0.037 | right direction, no information |

`mw`'s `rho_sign` is within 2% of `clogp`'s and it aligns 4× worse. So "pick the most
label-informative computable descriptor" is not the rule, and the factor carrying more of the
ranking is the one computable **without test labels**.

## 3. Gate 2a — the identity, verified

`h_closed = cos_M(w_main, w_aux)` reproduces the measured `h` to **3e-9** (`tests/test_design_score.py`,
two trunk widths, an aligned task and the floor control). This is arithmetic, not a finding; it is
reported because everything below it is unreadable if it fails.

Two implementation notes came out of getting it to hold:

- **`M v` costs two backward passes, not `hidden`.** `M v = J(Jᵀv)`, and the second half is a
  Jacobian-vector product reachable by differentiating `⟨∇_θ(cᵀz), Jᵀv⟩` w.r.t. a dummy `c`. At
  hidden=512 that is a 256× saving, and it is what makes `h_closed` a real column in the sweep
  rather than a small-trunk-only rig check. Verified against an explicit `J Jᵀ` to 5e-8.
- **`sample_alignment` did not set eval mode.** It relied on the caller; `probe_samples` wraps it
  correctly, so no production path was affected, but a new caller probing a model left in train mode
  measured dropout noise — `h` missed the closed form by up to **0.67**, with nothing in the record
  marking the number as meaningless. Now enforced in `sample_alignment` itself and pinned by a test.

## 4. The dissociation probes

The fourteen RDKit descriptors are an *observational* sample: `h` and `rho_sign` cannot be set
independently, so a correlation over fourteen points cannot say which factor causes alignment.
Six probes were added (`src/auxalign/auxtasks/probes.py`). Pilot values on one ESOL trunk
(hidden=64, mw split) — **not the sweep**, which is what settles them:

| task | \|cos\| | \|h\| | \|rho\| |
|---|---|---|---|
| `oracle_label` | 1.0000 | 1.000 | 1.000 |
| `probe_label_snr0p25` | 0.677 | 0.837 | 0.807 |
| `clogp_monotone` | 0.240 | 0.268 | 0.895 |
| `clogp` | 0.212 | 0.272 | 0.772 |
| `clogp_resid_y` | 0.082 | 0.128 | 0.667 |
| `probe_label_snr4p0` | 0.029 | 0.198 | 0.228 |
| `null_random` | 0.033 | 0.781 | 0.035 |
| `probe_embed_orth` | 0.016 | **0.009** | 0.053 |

Three things to read off it:

1. **`probe_embed_orth` and `null_random` bracket the claim from opposite sides.** One has `h ≈ 0`
   with `rho_sign` free; the other has the largest `|h|` in the table and no information. Both sit
   at the alignment floor, for different reasons. Each factor alone is insufficient.
2. **The SNR ladder interpolates cleanly** from the oracle to the floor, which is what makes a
   design score expressible in alignment units.
3. **`clogp_monotone` failed its own prediction, and that is a result.** It was built to hold F1 and
   move F2; it moved neither (|h| 0.268 vs `clogp`'s 0.272). The head direction is set by the
   target's *ordering*, not its scale — a monotone reparameterization is close to a no-op for the
   geometry.

One construction note, because the first version of the probe was wrong in a way that would have
read as a result: `probe_embed_orth` originally orthogonalized under the embedding **covariance**
as a stand-in for the trunk metric and measured `|h| = 0.33` — mid-ladder, *above* `clogp`'s 0.27.
It forced nothing while appearing to, and would have been reported as another null. Orthogonalizing
under the exact metric (via `metric_apply`) drops it to 0.009.

## 5. Results — AqSolDB

**Gate 2 on AqSolDB: 3 of 4 pass, 2b fails** (1800 rows, 1425 measured, 0 errors; 30 aux × 2
encoders × 5 splits × 3 seeds × 2 α-modes).

| | Check | Value | Threshold | |
|---|---|---|---|---|
| 2a | `h == cos_M(w_main, w_aux)` | **9.4e-08** over 1020 cells | ≤ 1e-5 | PASS |
| 2b | a score form ranks the ladder | **+0.455** (`euclid_partial`) | ≥ 0.6 | **FAIL** |
| 2c | `\|h\|` spread survives a matched ridge | **0.819** (CV 0.996 → 0.816) | ≥ 0.5 | PASS |
| 2d-i | `probe_embed_orth` collapses `\|cos\|` | **9.0×** | ≥ 3 | PASS |

### 5.1 The mechanism is settled; the predictive rule is not

2a, 2c and 2d-i together establish the two-factor account:

- The identity holds at production width on both encoders.
- The cross-task `|h|` spread is **not** a ridge artifact. Validation-selected α ranges over
  **1e-8 to 1e5** across cells — the confound was real and large — and pinning every head to α = 1.0
  still leaves CV 0.816 against 0.996.
- Forcing `h → 0` collapses alignment **9×** (`clogp` +0.049 vs `probe_embed_orth` +0.005), while
  `null_random` carries the **largest `|h|` in the ladder** (0.297) with no alignment at all. The
  two probes bracket the claim from opposite sides: each factor is necessary, neither is sufficient.

2b is the failure, and it is the deliverable this phase was aimed at. **No candidate score form
reaches ρ ≥ 0.6.** The best is `euclid_partial` at +0.455, and its in-distribution value is
**+0.600** — higher than its shifted value, the signature of a form tracking a trunk or target
artifact rather than the shift mechanism. The forms with clean ID profiles score lower still
(`rep_corr+shift` +0.355 at ID +0.218; `rep_partial+shift` +0.300 at ID +0.150).

So: the factors that govern alignment are identified and causally demonstrated, but multiplying an
`h`-estimator by an informativeness term does not rank the ladder well enough to select an aux task
a priori. That is a reportable negative result at the stated effect size, not a tuning problem — the
threshold was fixed before the run and is left where it was.

### 5.2 A retracted number, caught by the pre-registration step

An earlier reading of this sweep put 2b at **+0.555** and `partial_corr_train` alone at **+0.536**,
and would have concluded that *unique* informativeness is the operative factor. **That is withdrawn.**

`partial_corr_train` residualizes a target against the other Tier-A descriptors. `clogp_resid_y` is
`clogp − (a·y + b)`, so on a basis that still contains `clogp` the residual is `−a·resid(y)` and its
correlation with `resid(y)` is exactly **±1 by construction** — measured at 1.0000 on AqSolDB and
−1.0000 on lipophilicity. Dropping the two `clogp`-derived probes moves the fit from +0.555 to
+0.408 and `partial_corr` alone from +0.536 to +0.308; with `basis_exclude` in place and the 120
affected cells refilled, 2b settles at **+0.455**.

The artifact surfaced only because the out-of-sample prediction had to be computed *before* running
the second endpoint — a ±1.0000 at the top of a pre-registered ranking is impossible to miss, where
the same value buried in a 1425-cell fit was not. `AuxTask.basis_exclude` and
`tests/test_probes.py::test_derived_probes_drop_their_parent_from_the_partial_basis` close it.

### 5.3 By task — shifted splits, validation-selected α, signed

| task | tier | cos | h | rho | sig |
|---|---|---|---|---|---|
| `oracle_label` | control | +1.0000 | +1.0000 | +1.0000 | 24/24 |
| `oracle_residual` | control | +0.7157 | −0.7299 | −0.9811 | 24/24 |
| `probe_label_snr0p25` | probe | +0.7061 | +0.9439 | +0.7498 | 24/24 |
| `probe_label_snr1p0` | probe | +0.3222 | +0.8568 | +0.3740 | 24/24 |
| `probe_label_snr4p0` | probe | +0.0964 | +0.7732 | +0.1209 | 15/24 |
| **`feat_stat_match`** | **D** | **−0.0627** | — | — | 10/24 |
| `clogp_monotone` | probe | +0.0496 | −0.2030 | −0.2539 | 21/24 |
| **`clogp`** | **A** | **+0.0463** | −0.1987 | −0.2085 | 20/24 |
| `clogp_resid_y` | probe | +0.0279 | +0.0870 | +0.2375 | 17/24 |
| `delaney4` | A | +0.0243 | — | — | 17/24 |
| `mw` | A | +0.0148 | −0.1413 | −0.1442 | 15/24 |
| `null_random` | control | −0.0106 | +0.1345 | −0.0228 | **2/24** |
| `probe_embed_orth` | probe | +0.0054 | +0.0201 | +0.0540 | — |

The SNR ladder interpolates monotonically from the oracle to the floor (1.000 → 0.706 → 0.322 →
0.096 → 0.018), which is what lets a design score be quoted in alignment units.

### 5.4 Three probe results that overturned the predictions they were built on

1. **`clogp_resid_y` kept its `rho_sign`.** Zeroing the target's linear correlation with the train
   label left `|rho_sign| = 0.313` — the **highest** of any deployable task, above `clogp`'s 0.222 —
   while `|h|` fell 2.3× (0.199 → 0.087). The probe was built to strip F1 and collapse `rho_sign`;
   instead it degraded the **geometry** term and left the residual-sign term intact. So
   informativeness acts through `h`, not through `rho_sign`, which inverts the roles the two factors
   were assigned in §1 and is the most useful thing this phase produced about *why* a target aligns.
2. **`clogp_monotone` is `clogp`.** cos +0.0496 vs +0.0463, `h` −0.203 vs −0.199, over 24 trunks.
   A monotone reparameterization is a no-op for head geometry: the head direction is set by the
   target's ordering, not its scale.
3. **Tier D is reliably harmful, and it is now the largest deployable effect.** `feat_stat_match`
   measures **−0.063** overall and **−0.160** on the `mw` split, 10/24 cells significant. Phase 1 put
   it at −0.071 and Phase 3 found no realized harm at K = 10; the sign is confirmed at scale here,
   and it is the strongest reason to re-examine the TENT-style family at a larger step budget.

## 6. Pre-registered prediction for lipophilicity

**Committed before `experiments/configs/exploratory/phase2/phase2_lipo_ladder.yaml` is run** (commit timestamp is the
record). Scoring a form on an endpoint that was available while choosing it is not an out-of-sample
test, and the ordering of these two commits is the only thing enforcing that. Everything below uses
train labels and unlabeled test molecules only — no trained model on lipophilicity exists yet.

### 6.1 The label-side structure genuinely differs between the endpoints

`corr_train(t, y)`, averaged over the four shifted splits × 3 seeds:

| descriptor | AqSolDB | lipophilicity |
|---|---|---|
| `clogp` | **−0.632** | **+0.344** |
| `mw` | −0.387 | +0.100 |
| `aromprop` | −0.257 | +0.181 |
| `rotb` | −0.222 | −0.015 |
| `hbd` | +0.197 | −0.201 |
| `fcsp3` | +0.176 | −0.067 |
| `tpsa` | +0.114 | −0.171 |
| `hba` | +0.036 | +0.032 |

Four of eight descriptors **flip sign** (`clogp`, `hbd`, `tpsa`, `fcsp3`) and `rotb` all but
vanishes. `clogp` remains the single most correlated descriptor on both, but its dominance shrinks:
it is 1.6× the runner-up on AqSolDB and 1.7× on lipophilicity while falling from 0.63 to 0.34, and
`hbd`/`aromprop`/`tpsa` bunch together just behind it.

### 6.2 The predicted ranking

By `|partial_corr_train| × tanh(|target_shift|)`, the label-side half of the best-scoring form:

| | task | score |
|---|---|---|
| 1 | `clogp_resid_y` | 0.2489 |
| 2 | `clogp_monotone` | 0.1556 |
| 3 | `clogp` | 0.1522 |
| 4 | `hba` | 0.1064 |
| 5 | `rotb` | 0.0862 |
| 6 | `tpsa` | 0.0711 |
| 7 | `aromprop` | 0.0656 |
| 8 | `mw` | 0.0588 |
| 9 | `fcsp3` | 0.0355 |
| 10 | `hbd` | 0.0020 |
| 11 | `null_random` | 0.0006 |

### 6.3 What I expect to happen, stated so it can be wrong

- **2d-ii (score transfers, ρ ≥ 0.5): predicted FAIL.** The same form reaches only +0.455 in-sample
  on AqSolDB, and an out-of-sample value should not exceed an in-sample one. Recording this so that
  a pass would be genuinely surprising rather than retro-fitted.
- **2d-iii (rankings differ, ρ < 0.8): predicted PASS, but narrowly.** The sign flips and the
  reshuffled mid-ladder should move the ranking, yet `clogp` is the top-correlated descriptor on
  *both* endpoints and will likely stay top on both — so the correlation between the two rankings
  is expected around **0.4–0.7**, driven by agreement at the extremes and disagreement in the
  middle. A value ≥ 0.8 would mean the ladder ordering is endpoint-invariant.
- **`clogp` stays the top deployable task on lipophilicity**, with `hbd` and `tpsa` rising and
  `rotb` and `fcsp3` falling relative to their AqSolDB positions.

Gate 2d-iii is the confound-breaker. Phase 1 cannot distinguish *"`clogp` aligns because it is
informative about solubility"* from *"`clogp` is an easy, high-variance, well-conditioned regression
target"* — both predict the same Phase-1 table. If the two endpoints rank the ladder identically,
the ladder measures a property of the descriptors and the trunk rather than of the task–label
relationship, informativeness was never the operative factor, and §5.1's two-factor account needs
rewriting rather than extending. That is a publishable negative result, not a failed run.

## 7. Results — lipophilicity, out of sample

**Gate 2 complete: 4 of 6 pass** (2850 measured cells, 0 errors; both endpoints).

| | Check | Value | Threshold | |
|---|---|---|---|---|
| 2a | identity | 9.4e-08 | ≤ 1e-5 | PASS |
| 2b | a score form ranks the ladder | **+0.396** | ≥ 0.6 | **FAIL** |
| 2c | `\|h\|` spread survives matched ridge | 0.763 | ≥ 0.5 | PASS |
| 2d-i | `probe_embed_orth` collapses `\|cos\|` | 6.0× | ≥ 3 | PASS |
| 2d-ii | score transfers out of sample | **+0.296** | ≥ 0.5 | **FAIL** |
| 2d-iii | rankings differ between endpoints | **+0.364** | < 0.8 | PASS |

### 7.1 The confound is broken — the ladder is about the task, not the descriptors

**2d-iii is the result this whole phase existed to obtain.** The two endpoints rank the ladder at
Spearman **+0.364** over the 11 gate-eligible tasks (+0.589 over all 24, both well under 0.8). The
ranking is *not* endpoint-invariant, so the alternative reading of Phase 1 — that `clogp` aligns
because it is an easy, high-variance, well-conditioned regression target rather than because it is
informative about solubility — **is ruled out**. The ladder measures a property of the task–label
relationship. Everything Phases 0–3 concluded from n = 1 endpoint survives that test.

The mechanism's sign semantics are confirmed in the sharpest possible way. `corr_train(clogp, y)`
flips from **−0.632** on AqSolDB to **+0.344** on lipophilicity, and *both* decomposition terms flip
with it:

| | `cos` | `h` | `rho_sign` |
|---|---|---|---|
| `clogp` on AqSolDB | +0.0463 | **−0.199** | **−0.209** |
| `clogp` on lipophilicity | +0.0220 | **+0.101** | **+0.322** |

Their product stays positive on both. This is `CLAUDE.md`'s "the sign is direction, not quality"
holding across an endpoint whose target relationship is inverted — and it is why a gate written on
signed `h` would fail the best task on one endpoint and pass it on the other.

### 7.2 Scoring the pre-registered predictions (committed in `f493ed3`, before the run)

| Prediction | Outcome |
|---|---|
| 2d-ii FAIL | **correct** — +0.296 against a 0.5 threshold |
| 2d-iii PASS, ρ ≈ 0.4–0.7 | **correct in direction, magnitude outside** — +0.364, i.e. the rankings differ *more* than expected |
| `clogp` stays top deployable on lipophilicity | **correct** (+0.0220, 18/24 cells significant) |
| `tpsa` rises | correct (#5 → #3) |
| `hbd` rises | correct (#8 → #5) |
| `fcsp3` falls | correct (#6 → #8) |
| `rotb` falls | **wrong** — it rose, #7 → #4 |

Six of seven. Recorded because a pre-registration that is never scored is decoration.

### 7.3 A finding from §5.4 that did NOT replicate

§5.4 reported that `clogp_resid_y` kept `|rho_sign| = 0.313` — the highest of any deployable task —
with its train-label correlation zeroed, and concluded that **informativeness acts through the
geometry term rather than the residual-sign term**. On lipophilicity it does not replicate:

| | `cos` | `h` | `rho_sign` |
|---|---|---|---|
| `clogp_resid_y` on AqSolDB | +0.0346 | +0.100 | **+0.237** |
| `clogp_resid_y` on lipophilicity | **+0.0002** | +0.018 | +0.139 |

On the second endpoint, stripping the label information collapses alignment to the floor and both
terms fall together. **The §5.4 claim is therefore endpoint-specific and is withdrawn as a general
statement**; what survives is the weaker and still useful one, that removing label information
removes alignment. Which factor it travels through is not settled by two endpoints.

### 7.4 What replicates cleanly

- **Tier-D harm is the most reproducible effect in the study.** `feat_stat_match` measures −0.0627
  on AqSolDB and −0.0649 on lipophilicity (10/24 and 11/24 cells significant) — the largest
  deployable magnitude on *both* endpoints, and negative on both. For the TENT-style family that is
  a concrete, replicated negative finding.
- **`clogp` is the top deployable task on both**, at 20/24 and 18/24 significant cells.
- **`clogp_monotone` ≈ `clogp` on both** (+0.0217 vs +0.0220 on lipophilicity). Monotone
  reparameterization is a no-op for head geometry, on two endpoints and 48 trunks.
- **`null_random` carries a large `|h|` and no alignment on both** (−0.322 on lipophilicity),
  which is the standing demonstration that geometry alone buys nothing.

### 7.5 Where this leaves the deliverable

The a-priori design rule **does not exist at the pre-registered effect size**. Best in-sample
+0.396, out-of-sample +0.296, against a 0.6/0.5 bar fixed before either run.

What does exist, and is now demonstrated causally and replicated across two endpoints, is the
*decomposition*: alignment requires both a compatible head direction (`h`, label-free, verified to
1e-7) and residual-sign co-variation (`rho_sign`), neither factor alone suffices, and the ranking
they produce is a property of the endpoint rather than of the descriptor set. That is a mechanism
result, not a selection rule — and the honest statement of Phase 2 is that the mechanism is
understood well enough to explain the ladder after the fact and not well enough to order it in
advance.

Two follow-ups the data pointed at are resolved in §8. Both are re-analysis of the same records; no
new sweep was run, and both are **exploratory** — the pre-registered gate is the one in §7.

## 8. Two follow-ups, resolved — and a third result that matters more than either

### 8.1 `h_rep` is dominated by `h_euclid` and should be dropped, not rank-corrected

`h_rep = cos(Z_cᵀ y_c, Z_cᵀ t_c)` is saturated: over 816 shifted-split cells its median `|h_rep|` is
**0.933** with 47% above 0.95, against a measured `|h|` median of **0.077**. It is worse on the MLP
(median 0.969, 60% above 0.95) than on the D-MPNN (0.835, 34%).

That is mis-specification, not noise. `Zᵀt` is the **α → ∞** limit of the ridge solution (Phase 0
§5), so `h_rep` estimates `h` in a regime the heads never occupy — the validation-selected α has
median 1e-2. The correctly-specified version of "the head direction implied by this target" *is* the
ridge solve, which is `h_euclid`.

Ranking is what a design score needs, and `h_euclid` wins there too — Spearman against the measured
`h`, per trunk across tasks, 48 trunks:

| estimator | vs `\|h\|` | vs `h` (signed) |
|---|---|---|
| `h_euclid` | **+0.778** | **+0.855** |
| `h_rep` | +0.646 | +0.827 |

So `h_rep` is dominated on rank *and* uncalibrated in magnitude, while costing one closed-form ridge
solve less. **Recommendation: retire the `rep_*` forms.** Its one virtue — needing no head fit — buys
nothing that a ridge solve does not buy better.

### 8.2 Shifted-minus-ID is *not* a better selection criterion — nothing is

§7.5 conjectured that ranking candidate forms by *shifted-minus-ID* margin, rather than by shifted
score alone, is better posed. With two endpoints this is testable properly: select on AqSolDB, test
on lipophilicity, which was never used to select.

| form | AqSolDB shifted | AqSolDB ID | margin | **lipophilicity** |
|---|---|---|---|---|
| `rep_partial+shift` | +0.300 | +0.150 | **+0.150** | +0.327 |
| `rep_corr+shift` | +0.355 | +0.218 | +0.136 | +0.277 |
| `rep_partial` | +0.282 | +0.245 | +0.036 | +0.341 |
| `euclid_corr+shift` | +0.382 | +0.373 | +0.009 | +0.464 |
| `rep_corr` | +0.373 | +0.382 | −0.009 | +0.350 |
| `euclid_partial+shift` | +0.418 | +0.559 | −0.141 | +0.164 |
| `euclid_corr` | +0.305 | +0.450 | −0.145 | **+0.477** |
| `euclid_partial` | **+0.455** | +0.600 | −0.145 | +0.223 |

Margin-selection picks `rep_partial+shift` → +0.327 out of sample; naive selection picks
`euclid_partial` → +0.223. **That +0.327 vs +0.223 is not evidence that the margin criterion works**,
and reporting it as such would be reading one draw as a trend. Across all eight forms:

| AqSolDB-side criterion | Spearman vs lipophilicity transfer |
|---|---|
| shifted ρ (naive) | **−0.429** |
| ID ρ | −0.190 |
| margin (shifted − ID) | **−0.048** |

The margin is **uncorrelated** with transfer. It is not better than the naive criterion in any sense
that generalizes; it merely fails to be actively harmful, and its single-draw advantage sits well
inside the noise of a near-zero correlation over eight points. §7.5's conjecture is **withdrawn**.

### 8.3 The result that matters: in-sample fit anti-predicts transfer

The naive criterion is not merely uninformative — it is **negatively** correlated with out-of-sample
transfer at −0.429. The best-fitting form on AqSolDB (`euclid_partial`, +0.455) is the second-*worst*
transferring (+0.223), while the best transferring (`euclid_corr`, +0.477) ranks sixth of eight
in-sample.

This reframes what Gate 2b's failure means. The problem is not that the right functional form has
yet to be found among these eight; it is that **one endpoint does not contain the information needed
to tell which form is right.** A search over more candidate forms scored on a single endpoint would
select *worse* rules on average, not better — which is exactly the trap a larger form-space and a
tuned threshold would have walked into.

The practical consequence for anyone extending this: a design rule for aux-task selection cannot be
validated on the endpoint it was fitted on, and two endpoints is the minimum for even a noisy read.
That is a stronger claim than "no rule was found," and it is what the two-endpoint design bought.

## 9. H3 revisited: shift *direction* beats shift *magnitude*

Phase 1 named this and could not test it: *"the operative variable is not how far the test set has
moved but whether it has moved along a direction the aux task can see"*
(`docs/02_phase1_results.md` §H3). The `logp` splitter existed and had never been run; it runs here,
and `target_shift` — the displacement of the aux target's own distribution between train and test,
in train-fold standard deviations, **computable with no labels at all** — is recorded per cell.

### 9.1 The statistic

Spearman against `|rho_sign|`, over every deployable scalar task on the shifted *and* ID splits
(n = 330 cells per endpoint). Shift magnitude is proxied by `−test_mean_sim`, so both predictors
point the same way (larger = more shifted).

| endpoint | magnitude (`−sim_to_train`) | **direction (`\|target_shift\|`)** |
|---|---|---|
| AqSolDB | +0.141 | **+0.338** |
| lipophilicity | +0.232 | **+0.531** |

Direction predicts **~2.3× better than magnitude on both endpoints**. Magnitude is not useless — it
is a weak positive predictor — but it is not what carries the mechanism.

### 9.2 The split-level case that makes it concrete

`clogp` on lipophilicity (logD7.4), by split:

| split | sim-to-train | `\|rho_sign\|` | `\|cos\|` |
|---|---|---|---|
| `random` (ID control) | 0.539 | 0.136 | 0.0129 |
| **`umap`** — most shifted | **0.280** | **0.131** | **0.0122** |
| `mw` | 0.293 | 0.409 | 0.0340 |
| **`logp`** — along the label axis | 0.344 | **0.560** | 0.0257 |

The most-shifted split by similarity sits **at the in-distribution level**, while the `logp` split —
*less* shifted, but displaced along the axis the endpoint actually measures — carries 4× the
residual-sign co-variation. The `mw > umap` inversion that Phase 1 spotted on AqSolDB and could not
explain appears on lipophilicity too, and this is the explanation.

### 9.3 What this does and does not license

It is a statement about **the ladder in aggregate, not about any single task.** Restricted to
`clogp` alone (n = 30 cells per endpoint) the pattern holds on lipophilicity (direction +0.612 vs
magnitude +0.251) and **reverses on AqSolDB** (direction +0.116 vs magnitude +0.292). Thirty cells
is too few to adjudicate, and the honest reading is that the aggregate result is the reliable one.

H3 as originally written — *"`|rho_sign|` grows with shift"* — is therefore **too coarse to be right
or wrong as stated**. The refinement it needs:

> `|rho_sign|` grows with shift **along the aux target's own axis**, which is label-free and
> measurable before adaptation, and only weakly with shift magnitude.

This is the most directly actionable design factor the project has produced, because unlike `h` and
`rho_sign` it needs neither a trained model nor any label: given a candidate aux target and a bag of
unlabeled test molecules, `|target_shift|` is one RDKit pass and a mean.

**Caveat that keeps it honest:** it does not rescue the deployable gate. Phase 3 killed
`sign(r_aux)·h` at AUC 0.461, and `target_shift` is a *fold-level* quantity — it says which
deployment situations are favourable, not which molecules to adapt. Whether it supports a
fold-level "adapt or not" policy is Phase 3b and is untested.

## 10. Consolidation: what the rig can actually resolve, and what the nulls exclude

Three defects in how every table so far has been read, all fixed by `stats/pooled.py` and
`auxalign pooled`. No new sweep; the same 2850 cells.

### 10.1 The per-cell noise floor

The median clustered CI half-width on a cell's mean cosine is **0.018** (p90 0.080, 684 cells).
Against that:

| | `\|cos\|` | vs the floor |
|---|---|---|
| `clogp`, AqSolDB | 0.046 | 2.6× |
| `clogp`, lipophilicity | 0.022 | **1.2×** |
| Tier C | 0.001–0.003 | **6–18× below** |

So a per-cell "CI excludes zero" resolves almost nothing, and the 21–42% significant-cell rates
reported in §5 and §7 largely measure fold size. **Pooled intervals are the trustworthy object;
per-cell counts are not.** Every table that quotes an `n/24` should be read as descriptive only.

### 10.2 The exclusion bounds the nulls were missing

`CLAUDE.md` requires a negative result to name the effect size it excludes, and no phase had done
it. Pooled over cells, clustering by trunk:

| tier | AqSolDB mean [CI] | excl. bound | lipophilicity mean [CI] | excl. bound |
|---|---|---|---|---|
| A computable | +0.0125 [+0.0082, +0.0167] | 0.017 | +0.0065 [+0.0045, +0.0088] | 0.009 |
| B structure | +0.0081 [+0.0023, +0.0146] | 0.015 | −0.0063 [−0.0137, +0.0017] | 0.014 |
| **C generic SSL** | **+0.0012 [−0.0006, +0.0030]** | **0.0030** | **−0.0028 [−0.0076, +0.0019]** | **0.0076** |
| D output-space | −0.0239 [−0.0439, −0.0044] | 0.044 | −0.0239 [−0.0430, −0.0049] | 0.043 |

**The headline null is now quotable: generic reconstruction SSL is excluded above |cos| ≈ 0.003
(AqSolDB) and 0.008 (lipophilicity).** That is the number MolTTT and BindTTT's nulls never carried,
and it is what makes this a bounded negative rather than an absence of evidence.

Tier D's harm and Tier A's benefit both have pooled CIs excluding zero on both endpoints, so the
A > B > C > D ordering survives pooling — but note Tier A's advantage over Tier C is ~0.01, i.e.
*below* the per-cell resolution. It is a real effect visible only in aggregate.

### 10.3 Multiplicity control changes several per-task readings

`bh_qvalues` had been in `stats/clustered.py` since the start and no gate called it. Applying BH
across the ladder (both endpoints, shifted splits, 48 cells per task):

| task | pooled mean [CI] | CI-sig cells | **BH-sig cells** |
|---|---|---|---|
| `feat_stat_match` | −0.0638 [−0.1033, −0.0247] | 21 | 19 |
| `clogp` | +0.0341 [+0.0232, +0.0493] | 38 | **36** |
| `delaney4` | +0.0196 [+0.0143, +0.0251] | 32 | 31 |
| `tpsa` | +0.0044 [−0.0001, +0.0093] | 15 | 6 |
| `rotb` | +0.0026 [−0.0008, +0.0061] | 13 | 5 |
| `variance_min` | −0.0063 [−0.0105, −0.0026] | 9 | **0** |
| `hbd` | +0.0010 [−0.0013, +0.0030] | 9 | **0** |
| `fcsp3` | +0.0014 [−0.0005, +0.0037] | 8 | **0** |
| `aromprop` | +0.0044 [+0.0017, +0.0075] | 6 | **0** |
| `mask_atom` | +0.0033 [+0.0016, +0.0050] | 3 | **0** |
| `aug_consistency` | −0.0015 [−0.0037, +0.0006] | 3 | **0** |

`clogp`, `delaney4` and `feat_stat_match` are essentially untouched — they were never resting on
marginal cells. Six tasks drop to **zero** surviving cells. Any statement of the form "task X was
significant in N cells" for those six should be withdrawn.

### 10.4 H2 needs a more careful statement than "≈ 0"

H2's stated falsifier is *"any masking/denoising/contrastive task with a CI excluding 0"*. Pooled,
two Tier-C tasks meet it literally — `mask_atom` at **+0.0033 [+0.0016, +0.0050]** and
`denoise_feat` at **−0.0044 [−0.0089, −0.0003]** — in *opposite* directions, which is why the tier
mean is indistinguishable from zero on both endpoints.

Neither is a live counterexample in any useful sense: both sit at or below the tier's own exclusion
bound, both are 5–10× under the per-cell resolution, and **neither has a single BH-surviving cell**
(0/24 and 10/48). But the literal falsifier as written is met, and the honest repair is to state H2
in magnitude rather than in significance:

> Generic reconstruction SSL carries alignment bounded by |cos| ≲ 0.008 — two orders of magnitude
> below the oracle and ~10× below `clogp` — with individual tasks scattering to both signs at that
> scale.

That is a stronger claim than the original, not a weaker one: it is falsifiable by an effect size
rather than by a p-value, and it is what a transplant to MolTTT/BindTTT would actually need.

### 10.5 Reproduce

```bash
uv run auxalign pooled results/phase2_design.jsonl --by tier --shifted --endpoint aqsoldb
uv run auxalign pooled results/phase2_design.jsonl --by tier --shifted --endpoint lipophilicity
uv run auxalign pooled results/phase2_design.jsonl --by aux  --shifted
```

## 11. Pre-registered prediction for Caco-2 and microsomal clearance

**Committed before `experiments/configs/exploratory/phase2/phase2_caco2_ladder.yaml` and
`phase2_clearance_ladder.yaml` are run** (the commit timestamp is the record). Everything below uses
train labels and unlabeled test molecules only — no trained model on either endpoint exists yet.
`target_stats` reads `y[train]` and the test *molecules*; nothing here touches `y[test]`.

### 11.0 Why these two, and what is different about this round

Phase 2 covered three of the paper's five endpoints. Two facts make the other two worth the compute:

**The rule §3.2 states has never been tested in advance.** "Pick the computable descriptor most
correlated with the label on the training fold" was written into `docs/05_tier3_results.md` *after*
the LD50 ladder was measured. There is no §6-equivalent for it, no committed ranking. It replicates
on curated data — LD50's measured top is `mw` (+0.0140) with `clogp` at rank 4/11 (+0.0063) — but a
confirmation written after the measurement restates the rule rather than testing it. Caco-2 and
clearance are its first genuine pre-registered tests.

**§3.2 also states something false.** It says the rule picks cLogP "for four of our five endpoints,
and is therefore untestable on them". Measured over the shifted splits × seeds, it is cLogP on
**two** of five: on Caco-2 the rule picks `hbd` with `clogp` at rank 6/8, and on clearance it picks
`hba` with `clogp` at rank 7/8. The picks are identical on the raw and curated arms, so this was
wrong when written rather than a consequence of curation.

**The form is fixed here, not after the run.** `gate_2`'s 2b used to select the winning form by
pooling every endpoint in the file, including the one passed as `--oos`, so the out-of-sample test
chose its own statistic from the held-out data. That is fixed (commit `b25e2cb`); 2b now selects
over the fit endpoints only, and the selection set is recorded in the result. On the three curated
fit endpoints the selected form is:

> **`rep_corr` = `h_rep` × `corr_train_pearson`, median Spearman +0.300 over 72 trunks.**
> 2b FAILs at the 0.6 bar, as it did on the raw arm (+0.441) and on the original two-endpoint run
> (+0.396). This is the form 2d-ii will use for both held-out endpoints.

Two caveats recorded now rather than after the result:

- §8.1 recommends **retiring the `rep_*` forms**, and the selector picked one anyway. The best
  non-retired form is `euclid_corr+shift` at +0.205. Both are reported in §12.
- `rep_corr` scores **+0.295 on the in-distribution split against +0.300 on the shifted splits**.
  A form that ranks the ladder equally well where H3 predicts nothing to rank is tracking a trunk or
  target artifact rather than the shift mechanism. Its selection is a statement about a weak field,
  not about a good rule.

### 11.1 Label-side evidence

`|corr_train(descriptor, y)|`, averaged over the four shifted splits × three seeds, curated:

| descriptor | aqsoldb | caco2_wang | clearance_microsome |
|---|---|---|---|
| `clogp` | **0.719** | 0.267 | 0.047 |
| `mw` | 0.448 | 0.341 | 0.056 |
| `tpsa` | 0.149 | 0.602 | 0.021 |
| `hba` | 0.081 | 0.353 | **0.188** |
| `hbd` | 0.234 | **0.642** | 0.049 |
| `rotb` | 0.225 | 0.291 | 0.129 |
| `fcsp3` | 0.186 | 0.030 | 0.067 |
| `aromprop` | 0.260 | 0.077 | 0.055 |

Caco-2 is a hydrogen-bonding endpoint, not a lipophilicity one: `hbd` (0.642) and `tpsa` (0.602)
both clear `clogp` (0.267) by a wide margin, which is chemically what permeability should look like.
Clearance has no dominant descriptor at all — the largest is `hba` at 0.188 and everything else sits
under 0.13, so its ladder is expected to be nearly flat and its predictions correspondingly weak.

### 11.2 The predicted rankings

By `|partial_corr_train| × tanh(|target_shift|)`, the label-side half of the best-scoring form —
the same statistic §6.2 used for lipophilicity, over the same 11 gate-eligible tasks
(`test_time_available and scalar_mse`):

| | caco2_wang | score | | clearance_microsome | score |
|---|---|---|---|---|---|
| 1 | `clogp_resid_y` | 0.1745 | 1 | `hba` | 0.0817 |
| 2 | `hbd` | 0.1168 | 2 | `fcsp3` | 0.0391 |
| 3 | `tpsa` | 0.0853 | 3 | `aromprop` | 0.0380 |
| 4 | `hba` | 0.0840 | 4 | `rotb` | 0.0350 |
| 5 | `aromprop` | 0.0638 | 5 | `mw` | 0.0348 |
| 6 | `clogp` | 0.0293 | 6 | `tpsa` | 0.0342 |
| 7 | `rotb` | 0.0290 | 7 | `clogp_resid_y` | 0.0236 |
| 8 | `fcsp3` | 0.0280 | 8 | `clogp` | 0.0231 |
| 9 | `clogp_monotone` | 0.0180 | 9 | `clogp_monotone` | 0.0223 |
| 10 | `null_random` | 0.0079 | 10 | `hbd` | 0.0182 |
| 11 | `mw` | 0.0060 | 11 | `null_random` | 0.0018 |

Note the spread: Caco-2's top score is 22× its bottom, clearance's is 45× but across a range an
order of magnitude smaller. Clearance's top six sit between 0.034 and 0.082 — close enough that the
ordering within them should not be expected to survive.

### 11.3 What I expect to happen, stated so it can be wrong

- **2d-ii (score transfers, ρ ≥ 0.5): predicted FAIL on both.** The selected form reaches only
  +0.300 in-sample, and an out-of-sample value should not exceed an in-sample one. With the leak
  removed, the raw-arm de-leaked values were +0.086 (LD50) and +0.233 (lipophilicity). Expected
  range **0.0–0.3 for Caco-2** and **−0.2 to +0.2 for clearance**, whose ladder is flat enough that
  the sign is not predictable.
- **2d-iii (rankings differ, ρ < 0.8): predicted PASS on both, comfortably.** Pairwise ladder
  correlations among the three curated fit endpoints are +0.173 (aqsoldb/lipo), +0.255
  (aqsoldb/LD50) and +0.527 (LD50/lipo) — all far from 0.8. Both new endpoints are compared against
  `aqsoldb` (2d-iii uses the alphabetically-first non-OOS endpoint). Expected **0.0–0.4 for Caco-2**
  and **−0.2 to +0.3 for clearance**, i.e. clearance lower than Caco-2.
- **`clogp` is NOT the top deployable task on Caco-2.** It is rank 6/8 by the rule and rank 6/11 by
  the predicted score. This is the single most falsifiable call here: on all three fit endpoints
  `clogp` came first or fourth.
- **Directional calls, scored individually in §12:** on Caco-2, `hbd` and `tpsa` rise relative to
  their AqSolDB positions and `mw` and `fcsp3` fall; on clearance, `hba` and `rotb` rise and `clogp`
  and `hbd` fall.
- **Sanity, not a prediction:** `null_random` must read ≈ 0 on the shifted splits of both endpoints.
  It reads −0.0043, −0.0130 and +0.0085 on the three fit endpoints. If an information-free target
  aligns on either new endpoint, the head fit is wrong and nothing else on that run is readable.

### 11.4 The descriptor rule, stated separately so it can fail on its own

This is the rule the paper claims in §3.2, and it is a different and weaker object than the Phase-2
score forms: it needs no trained model, only `corr_train`.

> **Caco-2 → `hbd`.** Predicted to out-align `clogp` on the measured ladder. **This is the strong
> test**: `hbd` leads at 0.642 against `clogp`'s 0.267, a +0.375 margin with `clogp` at rank 6 of 8.
> A miss here is a real refutation.
>
> **Clearance → `hba`.** Predicted to out-align `clogp`. **This is the weak test**, and is labelled
> so in advance: the margin is +0.141 and every descriptor score on this endpoint is under 0.19, so
> a miss is close to uninformative and a hit is close to a coin flip. It is run because excluding an
> endpoint *because* its prediction is weak would be selection on the outcome.

Scored on the same criterion LD50 was: is the rule's pick the top-aligned deployable task, and does
it beat `clogp`?

## 12. Results — Caco-2 and clearance, out of sample

Both sweeps are complete: 1800 rows each, 30 cells per endpoint (5 splits × 2 encoders × 3 seeds ×
30 tasks × 2 α-modes), **0 errors** and 750 recorded `skip_reason` rows per pair — the
(encoder, aux) incompatibilities, visible rather than absent. `results/phase2_v1_oos.log` finished
at 00:11 on 2026-08-16, after `8920e0d` at 23:56 and after the fit arm closed at 23:53; the
filesystem does not record when it *started*, so the ordering rests on that sequence and on the
commit, exactly as `f493ed3` did. Every number below is `head_alpha_mode=val`, shifted splits only,
`curation=v1`.

### 12.0 A second leak, found while scoring this

`--oos` scores **one** endpoint, and 2b excludes exactly that one from its form selection. With two
endpoints pre-registered as held out, running `--oos caco2_wang` alone left `clearance_microsome` —
also held out — in the pool that chooses the statistic. That is `b25e2cb`'s leak one endpoint over,
and it fired: the first run selected **`rep_partial+shift`** at +0.232 over 96 trunks, against the
**`rep_corr`** at +0.300 over 72 trunks that §11.0 pre-registered.

`gate_2` now takes `fit_exclude`, and the CLI `--exclude-from-fit`, naming the *other* held-out
endpoints. With both named, 2b reproduces the pre-registered selection exactly — `rep_corr`, +0.300,
72 trunks, id +0.295 — so §11.0's committed form is what §12 scores. The leaked run is reported here
rather than discarded: it moved 2d-ii on Caco-2 from **+0.188 to +0.054**, i.e. *downward*, so it
would have made the FAIL look stronger than it is. `tests/test_gate2_oos.py` pins all three
properties, including one test that asserts the leak still happens when only one holdout is named.

### 12.1 The gate

| Check | Caco-2 | Clearance | Predicted |
|---|---|---|---|
| 2a identity (pooled, all endpoints) | **FAIL** 2.64e-04 | **FAIL** 2.64e-04 | — |
| 2b form ranks the ladder (`rep_corr`, 72 trunks) | FAIL +0.300 | FAIL +0.300 | FAIL, as §11.0 said |
| 2c \|h\| spread survives a matched ridge | PASS 0.515 | PASS 0.515 | — |
| 2d-i `probe_embed_orth` collapses \|cos\| | PASS 4.18 | PASS 4.18 | — |
| **2d-ii score transfers** | **FAIL +0.188** | **FAIL −0.058** | **FAIL both** ✓ |
| **2d-iii rankings differ** | **PASS −0.536** | **PASS +0.436** | **PASS both** ✓ |

**2d-ii and 2d-iii both came out as predicted, and 2d-ii landed inside both stated intervals**
(0.0–0.3 for Caco-2, −0.2 to +0.2 for clearance). 2d-iii passed on both but *outside* its intervals
in each case, and on the safe side: the rankings do not merely differ, Caco-2's **anti**-correlates
with AqSolDB's at −0.536. The one ordering call in §11.3 — "clearance lower than Caco-2" — is
**wrong** as stated (+0.436 against −0.536); it is right only if read as magnitudes.

**2a's failure is confined to a single trunk.** All 7 offending rows are
`caco2_wang / random / dmpnn / seed2`. Excluding that one trunk, the maximum over the remaining
**8123 rows is 1.34e-07** — four orders of magnitude inside the 1e-5 tolerance. The 7 rows have
median \|h\| = 0.59 against 0.15 for the rest, so the error concentrates where `w_main` and `w_aux`
are nearly parallel under `M` and the float32 double-backward in `metric_apply` is computing a
cosine close to ±1; but |h| ≈ 1 occurs on many clean trunks too, so that is a correlate and not yet
a mechanism. The tolerance is **not** being relaxed to make this pass — `h_closed` should record its
denominators `qa`, `qb` so the conditioning is visible instead of inferred, and that cell should be
re-measured. Until then 2a is a **FAIL with a localized cause**, and it does not touch
`mean_cosine`, `mean_h` or `rho_sign`, which is what everything below reads.

### 12.2 The measured ladders, against §11.2's predicted rankings

11 gate-eligible tasks, \|mean cosine\| over the 4 shifted splits × 2 encoders × 3 seeds:

| | Caco-2 | cos | pred. rank | | Clearance | cos | pred. rank |
|---|---|---|---|---|---|---|---|
| 1 | `tpsa` | +0.0906 | 3 | 1 | `null_random` | +0.0097 | 11 |
| 2 | `hbd` | +0.0885 | 2 | 2 | `clogp` | +0.0074 | 8 |
| 3 | `clogp_resid_y` | +0.0327 | 1 | 3 | `clogp_monotone` | +0.0070 | 9 |
| 4 | `hba` | +0.0324 | 4 | 4 | `clogp_resid_y` | +0.0053 | 7 |
| 5 | `mw` | +0.0322 | 11 | 5 | `mw` | +0.0052 | 5 |
| 6 | `null_random` | +0.0257 | 10 | 6 | `hba` | +0.0045 | 1 |
| 7 | `clogp_monotone` | −0.0059 | 9 | 7 | `rotb` | +0.0039 | 4 |
| 8 | `aromprop` | +0.0051 | 5 | 8 | `hbd` | +0.0023 | 10 |
| 9 | `rotb` | +0.0048 | 7 | 9 | `aromprop` | +0.0009 | 3 |
| 10 | `fcsp3` | +0.0044 | 8 | 10 | `fcsp3` | +0.0004 | 2 |
| 11 | `clogp` | **−0.0026** | 6 | 11 | `tpsa` | +0.0003 | 6 |

**Spearman(predicted, measured) = +0.518 on Caco-2 and −0.564 on clearance.**

### 12.3 Scoring the pre-registered calls

- **`clogp` is NOT the top deployable task on Caco-2** — §11.3's "single most falsifiable call".
  Measured **rank 11 of 11**, and negative (−0.0026). On all three fit endpoints it came 1st or 4th.
  **Correct, and by a wider margin than predicted.**
- **§11.4, Caco-2 → `hbd`. Half a hit, and the half it misses is inside the noise.** `hbd` is rank
  **2** at +0.0885, beating `clogp` (−0.0026) decisively — the part §11.4 called the real refutation
  risk. It is not rank 1: `tpsa` edges it by **+0.0021**, against a per-cell CI half-width of 0.025
  on this endpoint. The rule picked one of the two hydrogen-bonding descriptors and they finished in
  a statistical dead heat, with the third-placed task a factor of 2.7 behind both.
- **§11.4, clearance → `hba`. Miss**, as pre-labelled weak. `hba` is rank 6 and `clogp` rank 2, so
  the rule's pick does not beat `clogp`. Per §11.4 this is "close to uninformative", and §12.4 says
  why it is uninformative rather than merely weak.
- **Directional calls: 4/4 on Caco-2, 2/4 on clearance.** Caco-2: `hbd` #11→#2 and `tpsa` #10→#1
  both rose (+9 each), `mw` #4→#5 and `fcsp3` #9→#10 both fell. Clearance: `hba` rose (#8→#6) ✓ and
  `clogp` fell (#1→#2) ✓, but `rotb` fell (#5→#7) ✗ and `hbd` rose (#11→#8) ✗ — a coin flip.

### 12.4 The sanity check failed, and it is the most important number here

§11.3: *"`null_random` must read ≈ 0 on the shifted splits of both endpoints. If an information-free
target aligns on either new endpoint, the head fit is wrong and nothing else on that run is
readable."* Pooled with trunk-clustered CIs, 24 trunks each:

| endpoint | `null_random` pooled | excludes 0 | exclusion bound | per-cell resolution |
|---|---|---|---|---|
| aqsoldb | −0.0043 [−0.0126, +0.0049] | no | 0.0126 | 0.0154 |
| lipophilicity | **+0.0085 [+0.0004, +0.0175]** | **yes** | 0.0175 | 0.0123 |
| ld50_zhu | **−0.0130 [−0.0221, −0.0040]** | **yes** | 0.0221 | 0.0170 |
| caco2_wang | +0.0257 [−0.0154, +0.0660] | no | **0.0660** | 0.0251 |
| clearance_microsome | +0.0097 [−0.0067, +0.0261] | no | **0.0261** | 0.0184 |

Three things follow, and none of them were visible before the two small endpoints were added:

1. **The floor is not at zero on any endpoint.** On two of the three *fit* endpoints the
   information-free control's pooled interval excludes zero. §11.3's criterion, read strictly, fails
   on lipophilicity and ld50 — the endpoints the design law was fitted on.
2. **Clearance is not measurable at this rig's resolution.** Its entire ladder spans 0.0003 to
   0.0097; the null's own interval reaches 0.0261. **Every task on clearance sits inside the
   information-free control's confidence interval.** The −0.564 rank correlation in §12.2 is not
   evidence the prediction was backwards; it is noise being ranked. The honest statement is an
   exclusion bound: *on clearance, deployable-task alignment is excluded above |cos| ≈ 0.026*, and
   no ordering within that band is supported.
3. **Caco-2 survives, but only its top two do.** `tpsa` (+0.0906) and `hbd` (+0.0885) clear the
   null's 0.0660 upper bound by 1.4×. Everything from `clogp_resid_y` (+0.0327) down — including
   `mw` at +0.0322, which the predicted ranking put last — is at or below it. So Caco-2's readable
   result is "the two hydrogen-bonding descriptors, tied", not an 11-task ranking.

`null_random` ranking **1st of 11 on clearance and 6th of 11 on Caco-2** is exactly the diagnostic
the control exists to give, and it is why §11.3 wrote it down in advance as a condition rather than
reporting it afterwards as a caveat.

### 12.5 What this leaves

The design law fails out of sample for a third and fourth time, now with the form fixed in advance
and the selection leak closed: 2d-ii reaches +0.188 and −0.058 against a 0.5 bar. 2d-iii passes on
both, so the confound-breaker holds — the ladders genuinely differ by endpoint, and on Caco-2 they
anti-correlate.

The **descriptor rule** comes out better than the score forms, which is the reverse of what the
phase was designed to find. Its Caco-2 prediction was made from train labels alone, with no trained
model, and it named one of the two tasks that clear the floor while putting `clogp` — the task three
sibling projects treated as the default — at the bottom of the ladder it predicted 6th. That is one
pre-registered hit on the endpoint where the rule made a strong claim, one miss on the endpoint where
it pre-labelled its own claim weak, and one endpoint (clearance) where the rig cannot resolve any
claim at all.

## Reproduce

```bash
nvidia-smi                      # occupancy moves; GPUs 2 and 3 were the idle ones on 2026-08-16
CUDA_VISIBLE_DEVICES=2 uv run auxalign phase2 experiments/configs/exploratory/phase2/phase2_design_law.yaml
uv run auxalign gate2 results/phase2_design.jsonl --curation v1
# only after the prediction in §6 is committed:
CUDA_VISIBLE_DEVICES=2 uv run auxalign phase2 experiments/configs/exploratory/phase2/phase2_lipo_ladder.yaml
uv run auxalign gate2 results/phase2_design.jsonl --curation v1 --oos lipophilicity

# only after §11 is committed. --exclude-from-fit names the OTHER held-out endpoint, or it helps
# choose the form it is about to be judged by (§12.0).
CUDA_VISIBLE_DEVICES=2 uv run auxalign phase2 experiments/configs/exploratory/phase2/phase2_caco2_ladder.yaml
CUDA_VISIBLE_DEVICES=2 uv run auxalign phase2 experiments/configs/exploratory/phase2/phase2_clearance_ladder.yaml
uv run auxalign gate2 results/phase2_design.jsonl --curation v1 \
  --oos caco2_wang --exclude-from-fit clearance_microsome
uv run auxalign gate2 results/phase2_design.jsonl --curation v1 \
  --oos clearance_microsome --exclude-from-fit caco2_wang
```
