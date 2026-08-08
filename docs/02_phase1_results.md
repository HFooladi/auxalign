# Phase 1 — ladder screen on AqSolDB

**Status: Gate 1 PASS** (2026-08-02, `results/phase1_aqsoldb_ladder.jsonl`, 576 cells:
24 aux tasks × 2 encoders × 4 splits × 3 seeds, `probe` regime, morgan featurizer)

Two tasks survive; the ranking agrees across encoders at Spearman **+0.89**; and the genuine-SSL
tier reproduces MolTTT's and BindTTT's nulls on the same rig.

## The gate

| Check | Value | Threshold |
|---|---|---|
| A task survives clustering in ≥2 shifted splits at both encoders, with shift ≥2× | **2 tasks** | ≥ 1 |
| Aux-task ranking agrees across encoders | **Spearman +0.89** | ≥ 0.5 |

Survivors: **`clogp`** (shift ×9.9; scaffold, umap and mw at *both* encoders) and **`atom_count`**
(shift ×2.7; borderline — see the caveat below).

The encoder agreement matters for scope. H4's stated falsifier was a rank correlation below 0.5,
which would have meant the ranking was architectural and triggered adding the SMILES-transformer and
3D encoders. At +0.89 it does not: a fingerprint MLP and a D-MPNN — focalign's two ends of the
representational-entanglement axis — order the ladder the same way.

## By tier

| tier | ID cos | shift cos | ratio | frac significant | cells |
|---|---|---|---|---|---|
| **A** computable | +0.0072 | **+0.0134** | 1.9 | 0.37 | 180 |
| **B** structure | +0.0034 | +0.0047 | 1.4 | 0.25 | 63 |
| **C** genuine SSL | −0.0009 | +0.0030 | 3.0 | **0.13** | 54 |
| **D** output-space | −0.0018 | **−0.0312** | −16.9 | 0.04 | 54 |
| oracle (not deployable) | +0.9064 | +0.8169 | 0.9 | 1.00 | 36 |

## By task, mean cosine

| aux | tier | ID | scaffold | umap | mw | shift | ratio | sig |
|---|---|---|---|---|---|---|---|---|
| oracle_label | control | +1.000 | +1.000 | +1.000 | +1.000 | +1.000 | — | 18/18 |
| oracle_residual | control | +0.813 | +0.826 | +0.539 | +0.537 | +0.634 | — | 18/18 |
| **clogp** | **A** | +0.014 | +0.030 | +0.091 | **+0.128** | **+0.083** | **5.9** | **15/18** |
| delaney4 | A | +0.014 | +0.025 | +0.005 | +0.031 | +0.020 | 1.4 | 13/18 |
| rdkit2d_pca8 | A | +0.021 | +0.027 | −0.000 | +0.022 | +0.016 | 0.8 | 14/18 |
| atom_count | B | +0.006 | +0.011 | +0.008 | +0.020 | +0.013 | 2.1 | 11/18 |
| mw | A | +0.010 | +0.015 | −0.008 | +0.026 | +0.011 | 1.1 | 10/18 |
| bit_mlm | C | −0.002 | +0.005 | +0.007 | +0.014 | +0.009 | 3.8 | 1/9 |
| contrastive | C | −0.001 | +0.005 | +0.003 | +0.012 | +0.007 | 4.6 | 5/18 |
| mask_atom | C | −0.002 | −0.003 | +0.005 | +0.003 | +0.002 | 1.1 | 1/9 |
| ecfp1024 / ecfp2048 | B | +0.003 | +0.006 | −0.006 | −0.001 | ~0.000 | — | 0–2/18 |
| denoise_feat | C | +0.001 | +0.002 | −0.005 | −0.004 | −0.003 | −2.7 | 0/18 |
| null_random | control | +0.005 | −0.017 | +0.005 | −0.010 | −0.007 | — | **0/18** |
| aug_consistency | D | −0.004 | −0.013 | −0.006 | +0.001 | −0.006 | −1.7 | 0/18 |
| variance_min | D | +0.007 | −0.014 | −0.023 | −0.013 | −0.017 | −2.5 | 0/18 |
| feat_stat_match | D | −0.009 | −0.046 | −0.039 | **−0.128** | **−0.071** | −8.1 | 2/18 |

(TPSA, HBA, HBD, fCsp3, rotatable bonds and aromatic proportion all sit between −0.004 and +0.006 —
omitted for space, present in the JSONL.)

## What this says about the hypotheses

**H2 holds, and it is the load-bearing result.** Tier C — masked-atom, coordinate/feature denoising,
masked-bit modelling, contrastive — is the exact family MolTTT and BindTTT deployed, and here it
sits at **+0.003 with 13% of cells significant**, against `clogp`'s +0.083 at 83%. `denoise_feat`,
BindTTT's own objective, is *negative* (−0.003, 0/18). Reproducing both prior nulls on the same
instrument is what licenses believing anything this rig says about Tier A.

**H1 holds as a tier ordering** (A > B > C by mean cosine and by significance rate), but the
sharper statement is *within* Tier A. Every Tier-A target is equally computable at test time, and
they span +0.128 (`clogp`) to −0.004 (`tpsa`). What separates them is how much the target says about
*solubility*, not whether it can be computed. Computability is necessary; informativeness is what
does the work.

**H3 is supported, with a refinement.** `clogp`'s alignment is +0.014 in-distribution and rises to
+0.030 / +0.091 / +0.128 on scaffold / umap / mw — a 9× spread driven by shift. But the ordering is
not by shift *magnitude*: umap is the most shifted split by similarity-to-train (0.276 vs mw's
0.353) yet mw gives the larger alignment. The likely reason is **shift direction**: the mw split
holds out the heaviest molecules, and molecular weight correlates with lipophilicity, so the shift
runs *along the axis `clogp` predicts*. If that holds up, the operative variable is not how far the
test set has moved but whether it has moved along a direction the aux task can see — which is a
sharper and more useful claim than H3 as originally stated. **Not yet tested**; see the gap below.

**H4 holds**: Spearman +0.89 across encoders.

**Tier D contradicts my prediction, in the interesting direction.** I expected output-space
objectives (`variance_min`, `aug_consistency`, `feat_stat_match`) to show *nonzero* alignment because
their gradient lies in `span(∇ŷ)` by construction. It is nonzero — and **negative**: −0.031 as a
tier, with `feat_stat_match` at −0.071 and −0.128 on the mw split. Minimizing prediction variance, or
pulling batch feature statistics back toward the training distribution, moves the trunk *away* from
the main loss under shift. For the TENT-style family that is a concrete negative finding rather than
a null, and it is the tier most worth a Phase-3 realized-ΔMAE check, because a reliably negative
alignment predicts reliable *harm*.

## Caveats

- **`atom_count` is borderline.** It clears the gate per-cell but fails an all-cells
  `aux_informative` check — its aux loss does not clear the 0.9×floor bar everywhere. Treat
  `clogp` as the single survivor until Phase 2 says otherwise.
- **`rdkit2d_pca8` has a shift ratio below 1** (0.8): it is as aligned in-distribution as under
  shift, so whatever it is picking up is not a shift mechanism.
- **Effect sizes are small in absolute terms.** `clogp` at +0.083 is ~160× MolTTT's panel median
  (+0.0005) and clearly separated from the `null_random` floor (−0.007, 0/18 significant), but it is
  still an order of magnitude below the ESOL oracle's +0.49. Whether +0.08 moves a TTT step is a
  Phase-3 question. **Alignment remains a proxy**; MolTTT measured only ρ ≈ −0.4 between it and
  realized ΔMAE.
- **Significance is cheap at this n.** AqSolDB test folds hold ~1000 near-singleton scaffolds, so
  the clustered standard error is ~0.003 and cosines of +0.015 clear "CI excludes zero" — 18 cells
  do so on the in-distribution control. This is why Gate 1 requires a shift *ratio* as well as
  significance; read the ratio column, not the significance column, as the evidence.

## The H3 gap, named

Testing "alignment grows with shift" properly means comparing *within* a split across
similarity bins — hundreds of points — not across four split-level means (Spearman −0.80 on 4 points,
p ≈ 0.33, which is not evidence). Per-molecule `sim_bin` is computed by the probe but only fold-level
aggregates are persisted, so the per-bin analysis needs a second JSONL with its own record shape.
That is Phase-2 work and was deliberately not bolted on mid-sweep.

The shift-*direction* refinement above needs the same machinery plus a split whose direction is
orthogonal to cLogP (the `logp` splitter exists and was not run) to separate "shift along the aux
axis" from "more shift".

## Reproduce

```bash
CUDA_VISIBLE_DEVICES=2 make ladder
uv run auxalign summarize results/phase1_aqsoldb_ladder.jsonl
uv run auxalign gate1     results/phase1_aqsoldb_ladder.jsonl
```

Two aux tasks were fixed mid-sweep for being undefined at batch size 1 (`contrastive` returned a
zero gradient, `feat_stat_match` an unbiased std with zero degrees of freedom). Their stale cells
were refilled with `auxalign invalidate` + a resume; the numbers above are all post-fix.
