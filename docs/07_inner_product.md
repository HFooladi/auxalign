# Gradient inner product vs cosine — measured, and not adopted

**Status: the inner product adds NOTHING for any deployable aux task. Its entire apparent advantage
is the oracle, where it reads the label.**
(2026-08-11, `results/inner/phase3_inner.jsonl` 288 cells + `results/inner_attrib/` 48 cells)

## Why the question

Sun et al. (2020, Fig. 4) correlate TTT improvement with the gradient **inner product**. This repo
has used the **cosine** throughout. They differ by exactly the two gradient norms:

```
⟨∇L_main, ∇L_aux⟩ = 4·r_main·r_aux·‖∇ŷ‖·‖∇ẑ‖·h        (keeps magnitudes)
cos(∇L_main, ∇L_aux) = sign(r_main)·sign(r_aux)·h      (discards all four)
```

To first order `ΔL_main ≈ −η·⟨∇L_main, ∇L_aux⟩`, so the inner product is the predicted *size* of the
improvement and the cosine only its direction. Sun et al. are therefore asking the better-posed
question, and "does it rank outcomes better here?" had never been tested.

**No extra backward pass was needed.** `sample_alignment` already computed `r_main`, `norm_yhat` and
`norm_aux` per molecule and discarded the norms. Since the main loss is MSE,
`‖∇L_main‖ = 2·|r_main|·‖∇ŷ‖`, so

```
⟨∇L_main, ∇L_aux⟩ = 2·|r_main|·norm_yhat·norm_aux·cos_full
```

which holds for **any** aux loss — it never touches `h`. `test_inner_product_identity` pins it.

## 1. The headline: it is the oracle, not the metric

Paired within cell (same molecules, same deltas, so no cross-trunk comparability problem), 288 cells:
2 endpoints × 4 shifted splits × 2 encoders × 6 aux × 3 seeds, instance, K=10, lr 1e-3.

| task set | paired \|ρ_inner\| − \|ρ_cos\| | inner wins |
|---|---|---|
| all six tasks | **+0.086** [+0.066, +0.106]\* | 157/288 (55%) |
| **deployable only** (5 tasks) | **+0.006** [−0.004, +0.017] | 114/240 (**48%**) |
| `oracle_residual` only | **+0.487** [+0.397, +0.567]\* | 43/48 (90%) |

**On tasks usable at test time the inner product is indistinguishable from the cosine, and wins in
fewer than half the cells.** The significant-looking pooled `+0.086` is an artifact of averaging in
the one task that requires the label.

The residual deployable effect is not even consistent in sign: **MLP −0.020** [−0.034, −0.006],
**D-MPNN +0.032** [+0.026, +0.039]. Two encoders, opposite directions, both excluding zero — that is
architecture noise, not signal.

## 2. Attribution: it is the magnitude, and the magnitude is the label

Each factor of the inner product correlated with ΔMAE separately (48 cells, AqSolDB):

| aux | cos | inner | **\|r_main\| alone** | **magnitude alone** | ‖∇L_aux‖ alone |
|---|---|---|---|---|---|
| `oracle_residual` | −0.499 | −0.824 | **−0.663** | **−0.747** | −0.756 |
| `clogp` | −0.841 | −0.899 | −0.227 | −0.311 | −0.232 |
| `atom_count` | −0.886 | −0.833 | −0.148 | −0.112 | −0.013 |
| `feat_stat_match` | −0.903 | −0.934 | −0.022 | +0.057 | +0.103 |
| `null_random` | −0.881 | −0.939 | +0.008 | +0.020 | +0.024 |
| `denoise_feat` | −0.544 | −0.521 | +0.010 | +0.032 | +0.050 |

On the oracle the **magnitude term alone beats the cosine** (−0.747 vs −0.499) and nearly matches the
full inner product; the direction term is close to redundant. On every deployable task the magnitude
terms carry almost nothing (|ρ| ≤ 0.23), which is exactly why `inner ≈ cos` there.

The mechanism: `oracle_residual`'s aux target **is** the residual, so `r_aux ≈ r_main` and
`⟨∇L_main, ∇L_aux⟩ ∝ r_main²`. The inner product on that task is largely reading *how wrong the model
already is on this molecule* — the dominant determinant of available headroom, and precisely the
label information TTT does not have.

## 3. What this does to the project's claims

**It deepens the deployability result rather than rescuing it.** The gate fails because
`sign(r_main)` needs the label. The inner product needs `r_main` *with its magnitude* — strictly more
label information — and buys nothing without it.

**It does not become the project's metric**, for the reason `CLAUDE.md` already gives about cosines:
the inner product carries two gradient norms that scale with trunk width, device and endpoint
variance, so it is not comparable across cells. The measured spread makes this concrete — mean inner
product ranges 2.88 to 55.7 across four (endpoint, encoder) combinations that the paper compares
directly. It is a within-cell quantity; the five-endpoint comparison is not.

**It costs one sentence in the paper**, not a restructuring.

## 4. Two things worth recording about the re-measurement

- **MLP cells reproduce the merged file bitwise** (max |Δ mean_cosine| = 0.00e+00, max |Δ delta_mae|
  = 1.1e-03), so re-running the trunks did not change what is being compared.
- **D-MPNN cells drift far more than the repo's notes imply**: max |Δ mean_cosine| = **0.403**, max
  |Δ delta_mae| = 0.259. CUDA nondeterminism in `index_select`/`index_add_` compounds through 60
  epochs of training into a materially different trunk — not just a different measurement of the
  same trunk. Every graph-encoder claim must therefore rest on the seed average, never on a single
  cell, and no graph cell can be reproduced exactly from its seed.

## 5. A hypothesis this killed

The first explanation offered for the oracle gap was that a well-fit aux head drives `r_aux → 0`,
making the true step tiny while the cosine still reports `sign(r_aux) = ±1` at full strength. That is
wrong: `oracle_residual` has the **highest** aux loss of the six (17.2 against 0.03–2.5), and across
tasks ρ(paired gain, aux_loss) = **+0.49**, positive, when the story predicted negative. The
`r_aux ≈ r_main` account in §2 replaced it, and §2's per-factor table is what distinguishes them.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=<idle> uv run auxalign phase3 \
    experiments/configs/exploratory/phase3/phase3_inner_product.yaml --results-dir results/inner
CUDA_VISIBLE_DEVICES=<idle> uv run auxalign phase3 \
    experiments/configs/exploratory/phase3/phase3_inner_attrib.yaml --results-dir results/inner_attrib
```
