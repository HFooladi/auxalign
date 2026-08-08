# Phase 0 — rig validation on ESOL

**Status: PASS** (2026-08-02, `results/phase0.json`, 3 seeds, MLP h=512, mw split, probe regime)

The instrument is calibrated. Three findings came out of getting it there, and two of them change
how later phases must be read.

## The gate

| Check | Statistic | Value | Threshold |
|---|---|---|---|
| Gate 0a — oracle is exactly linear | R² | 1.000000 | ≥ 0.999 |
| `oracle_label` is the ceiling | mean cosine | **+1.0000** | ≥ 0.95 |
| `null_random` is the floor | \|mean cosine\| | **0.0373** | ≤ 0.05 |
| `clogp` separated from the floor | cos / \|floor cos\| | **6.87** | ≥ 5 |
| `clogp` geometry term is nonzero | \|mean h\| | **0.342** | ≥ 0.10 |
| sign term and geometry term agree | rho_sign × h | +0.240 | > 0 |
| clustered CI excludes zero | min lower bound | +0.0997 | > 0 |
| both decompositions reconstruct | max recon error | **0.0** | ≤ 1e-6 |

Per-seed, `clogp`: cosine +0.491 / +0.159 / +0.119, with 83–89% of molecules positively aligned and
`rho_sign` between −0.65 and −0.77. The seed-to-seed spread is real and traces to the
validation-selected head ridge differing per seed — see §5.

> The magnitude thresholds in this table are **not** the ones in the original plan. §5 explains why
> an absolute threshold on the cosine turned out to be ill-posed and what replaced it.

## 1. The dataset's own ESOL column is not the oracle

Gate 0a originally regressed the CSV's `ESOL predicted log solubility` column on our RDKit
descriptors and got **R² = 0.944** — close, but the refit rotatable-bond coefficient came out
**−0.014 against Delaney's published +0.066**, i.e. the wrong sign. Delaney used a different cLogP
implementation than RDKit's Crippen.

That is close enough for a secondary endpoint and not close enough for a gate meant to fail only
when the instrument is broken. The control is therefore `esol_delaney_exact`: Delaney's published
coefficients evaluated on **our** descriptors, exactly linear by construction. `esol_delaney` is
retained as a secondary, more realistic arm.

## 2. An uncalibrated aux head reports ≈0 alignment for *every* task

For linear heads on a shared trunk, `∇_θ ŷ = w_main·J` and `∇_θ ẑ = w_aux·J`. At initialization
`w_main` and `w_aux` are independent, so the two trunk gradients are near-orthogonal **however
related the two targets are**:

| aux head | main head | mean \|h\| for `oracle_label` |
|---|---|---|
| random init | random init | 0.12 |
| least-squares fit | random init | 0.15 |
| least-squares fit | least-squares fit | **1.00** |

`oracle_label`'s target *is* the main label, and it still measures ≈0 until both heads are at their
optimum. So a null result under an uncalibrated head says nothing about the aux task.

**This is a live candidate explanation for the prior nulls.** MolTTT's `recipe=probing` froze the
SSL head as well as the encoder, so its 422-fold null was measured in exactly the top row of that
table — and its own results doc already names `recipe=joint` as "the single highest-value
follow-up". Whether calibrating the head is enough to move MolTTT's result is now a directly
testable question rather than a speculation.

Consequences, both implemented: `aux_head_regime ∈ {random, probe, joint}` is a recorded axis with
`probe` (LS-fit on the frozen trunk) as the default, and `refit_main_head=True` puts the main head at
its exact optimum after training so optimizer noise does not leak into every `h`.

## 3. The sign of `h` is direction, not quality

`clogp` on a solubility endpoint gives **h = −0.67 and rho_sign = −0.93**, whose product is the
+0.63 cosine. Solubility falls with lipophilicity, so a well-aligned cLogP task has *both* terms
negative.

The original gate was written `h >= 0.50` and failed the best-aligned task in the ladder. The
correct statement of H3 is about **|rho_sign|** — whether residual signs are systematically related
rather than random — together with rho_sign and h agreeing in sign. The deployable gate
`gate = sign(r_aux)·h` already handles this correctly and needs no change; only the hypothesis
wording did.

## 4. A retracted finding: `delaney4` does *not* align worse than `clogp`

An earlier draft of this document reported that `delaney4` aligned three times worse than `clogp`
(+0.18 vs +0.63) and offered a mechanism for it. **That was an artifact and the claim is withdrawn.**

`fit_aux_heads` routed on `scalar_mse`, so `clogp` (1-dimensional) got the closed-form ridge fit
while `delaney4` — the same linear head with the same MSE loss, just 4-dimensional — fell through to
an SGD fit. The comparison was between two fitting methods, not two aux tasks. `scalar_mse` is about
whether the `h`-decomposition is exact; it was never the right predicate for choosing a fitting path.

With both on the ridge path (`mse_head` now marks the fitting path separately), the two measure
comparably: `clogp` +0.49 / +0.16 / +0.12 against `delaney4` +0.24 / +0.18 / +0.16 across three
seeds, with `delaney4` ahead on two of them.

The test that pinned the old number has been replaced by one that pins the *invariant* — every
linear-MSE task must be fit the same way — because the invariant is what was actually learned.

## 5. Alignment is strongly monotone in how hard the aux head is regularized

The measurement has a free parameter that was not obvious. Sweeping the aux head's ridge on a fixed
trunk and a fixed task (`clogp`, ESOL, mw split):

| ridge α | val MSE | test MSE | cos | h |
|---|---|---|---|---|
| 1e-8 | 0.276 | 0.752 | +0.119 | −0.121 |
| 1e-4 | 0.263 | 0.712 | +0.144 | −0.146 |
| 1e-2 | 0.222 | 0.602 | +0.311 | −0.317 |
| 1.0 | **0.144** | **0.354** | +0.621 | −0.800 |
| 1e2 | 0.172 | 0.363 | +0.773 | −0.957 |
| 1e4 | 0.528 | 0.877 | +0.941 | −0.957 |

Same trunk, same task, cosine spanning +0.12 to +0.94. The reason is structural: as α → ∞ the ridge
solution tends to `Zᵀt`, and the main head tends to `Zᵀy`; when the two targets correlate, those are
parallel and `|h| → 1`. At α → 0 both heads chase noise directions specific to their own target, and
those are mutually uncorrelated, so `h → 0`.

Two consequences, both implemented:

- **The head ridge is selected on validation**, so it is set by the data rather than chosen by us,
  and it is recorded per cell (`head_alpha`, `n_train_per_feature`, `underdetermined`). The head that
  generalizes is also the head TTT would actually deploy, so this is the right selection criterion
  rather than a convenience.
- **The Phase-0 magnitude thresholds were replaced by a separation-from-floor ratio.** An absolute
  threshold on the cosine would be gating on a nuisance parameter. The gate now asks whether the
  instrument *separates* a known-aligned task from an information-free one measured in the same run
  (`clogp / |null_random|` ≥ 5; measured 6.9), together with a clustered CI excluding zero. The
  original `cos ≥ 0.30` / `|h| ≥ 0.50` constants were pre-data guesses calibrated against a head fit
  with an accidentally scale-dependent ridge, and they are not recoverable as written.

This also matters for reading the prior work: MolTTT's SSL head was a *pretrained* MLM head and
BindTTT's aux heads were trained jointly. Neither is the same point on this axis as the other, or as
a validation-selected probe, so their alignment numbers are not directly comparable to each other.

## 6. The floor control belongs on `rho_sign`, not on the cosine

`cos = rho_sign · h`, and the two factors belong to different objects:

- **`h` is a property of the trunk.** Every aux task sharing a trunk sees the same Jacobian
  geometry, so `h` says nothing about the aux task.
- **`rho_sign` is a property of the aux task** — whether its residual sign co-varies with the main
  residual's.

So an absolute floor stated on the cosine is partly a statement about trunk conditioning, and it
moves with it even when the instrument is working perfectly. That is not hypothetical: the same code
and seeds on CPU and on GPU produced

| device | `null_random` \|h\| | `null_random` cosine | `null_random` \|rho_sign\| | `clogp` rho_sign |
|---|---|---|---|---|
| GPU | 0.34 | **0.037** | **0.1170** | −0.77 |
| CPU | 0.95 | **0.085** | **0.1170** | −0.67 |

On CPU, `null_random` and `clogp` came back with *identical* |h| within each seed (0.948/0.948,
0.981/0.991, 0.230/0.232) — the signature of a near-rank-1 trunk Jacobian, which forces |h| → 1 for
every task whatever its target. A 902-molecule train fold under a 512-wide layer is heavily
overparameterized, so the learned representation's effective rank is sensitive to float arithmetic.

The cosine floor moved by a factor of 2.3 across that. **`rho_sign` did not move at all** — 0.1170 on
both — while still separating cleanly from `clogp`'s −0.67 to −0.77. The gate now states the floor on
`rho_sign` (≤ 0.25). The trunk-invariant version of the magnitude question is the
`clogp`/`null_random` separation ratio, where `h` cancels; that check was already present and passed
throughout (5.9 CPU, 6.9 GPU).

Reading rule that follows: **never compare a raw cosine across runs whose trunks differ** — devices,
widths, seeds. Compare `rho_sign`, or compare ratios within a run.

## 7. A bug this rig would have hidden

The first version of the head fit used a fixed `1e-6` ridge — an absolute constant, not scaled to the
embedding magnitude. On a 128-molecule fold with a 512-wide trunk it turned a test MAE of 0.51 into
**2.49**, and made `null_random` — the floor control — report a cosine of **+0.90**. Both heads were
dominated by the same null-space blow-up, so the measurement reflected shared degeneracy rather than
either target.

The floor control is what caught it. `tests/test_head_fitting.py` now pins it at three trunk widths.

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=2 uv run auxalign phase0 --device cuda --json results/phase0.json
uv run pytest tests/ -m slow -q          # the same gate, as assertions
```
