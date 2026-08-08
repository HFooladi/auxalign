# Phase 2 — the design law

**Status: IN PROGRESS** (started 2026-08-08, `results/phase2_design.jsonl`)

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

## 5. Results

Pending — the AqSolDB sweep is running. This section will carry the by-task table, the score-form
comparison, and Gate 2a–2d-i.

## 6. Pre-registered prediction for lipophilicity

Pending §5. **The predicted ranking is written here and committed before
`experiments/configs/phase2_lipo_ladder.yaml` is run.** Scoring a form on an endpoint that was
available while the form was chosen is not an out-of-sample test, and the order of these two runs is
the only thing enforcing that.

Gate 2d-iii is the confound-breaker: the measured lipophilicity ranking must **differ** from
AqSolDB's. Phase 1 cannot distinguish *"`clogp` aligns because it is informative about solubility"*
from *"`clogp` is an easy, high-variance, well-conditioned regression target"* — both predict the
same Phase-1 table. If the two endpoints rank the ladder identically, the ladder measures a property
of the descriptors and the trunk rather than of the task-label relationship, and informativeness was
never the operative factor. That is a publishable negative result, not a failed run.

## Reproduce

```bash
nvidia-smi                      # occupancy moves; GPU 0 was the idle one on 2026-08-08
CUDA_VISIBLE_DEVICES=0 uv run auxalign phase2 experiments/configs/phase2_design_law.yaml
uv run auxalign gate2 results/phase2_design.jsonl
# only after the prediction in §6 is committed:
CUDA_VISIBLE_DEVICES=0 uv run auxalign phase2 experiments/configs/phase2_lipo_ladder.yaml
uv run auxalign gate2 results/phase2_design.jsonl --oos lipophilicity
```
