# Structure curation (v1) — what it does, what it cost, and what it fixed

**Landed 2026-08-15.** Every result written before this date is a `curation="raw"` result and has
been backfilled as such. This document is the audit trail: the reasons, the counts, and the two
places where the obvious implementation is wrong.

## Why

Nothing in the load path curated molecular structure. Between a raw `.tab` file and a fingerprint
the only hygiene applied to a SMILES string was `Chem.MolFromSmiles(...) is None → silently drop the
row` (`data/featurize.py`), with the RDKit logger disabled repo-wide. No canonicalization, no
desalting, no charge neutralization, no duplicate detection, no element filtering.

Three consequences, all measured on the actual files:

**1. The in-distribution control arm leaked.** Under the `random` split at seed 0 — the arm every
shifted result is measured against — **9.0% of AqSolDB's test fold and 11.0% of Caco-2's were
molecules already present in train**, as a different salt form or a different enantiomer. Our
featurizers cannot tell those apart: `GetMorganGenerator` defaults to `includeChirality=False` and
`murcko_scaffold` passes `includeChirality=False`, so the pairs have bit-identical `X` and different
`y`.

| endpoint | n_test | leaked from train | median \|Δy\| | max \|Δy\| |
|---|---|---|---|---|
| aqsoldb | 998 | **90 (9.0%)** | 0.25 | 5.01 |
| caco2_wang | 91 | **10 (11.0%)** | 0.09 | 1.00 |
| lipophilicity | 420 | 14 (3.3%) | 0.10 | 0.60 |
| clearance_microsome | 111 | 1 (0.9%) | 0.17 | 0.17 |
| ld50_zhu | 739 | 6 (0.8%) | 0.14 | 0.35 |
| esol_measured | 114 | 0 | — | — |

Counted on the identity the pipeline itself uses — the curated canonical SMILES, with structures
curation rejects given a unique key. An earlier draft quoted 13.0%/13.2% from a looser identity
(bare `ChargeParent` on every record, keyed on InChIKey). That over-counts twice over: it collapses
*different* inorganic salts onto a shared fragment — calcium and sodium phosphate both become
phosphate — and InChIKey merges tautomers, which this pipeline deliberately does not.

**2. AqSolDB carried 525 rows that are not organic molecules.** 367 with no organic fragment at all
(`[Cr].[F].[F].[F]`, `O.[K].[Li].[Ti]`, lead and molybdenum salts, tetrabutyltin) and 158 whose
metal *is* the substance (ferrocene, phenylmercury, lanthanide salts). Each carried a real logS
label, one ECFP and one Murcko scaffold.

**3. Duplicate labels were averaged by nobody and split by the sampler.** 429 AqSolDB structures
appeared more than once, 103 of those groups disagreeing by more than a log unit — up to 9.12.

## The pipeline

Derived from the Landrum/Riniker ChEMBL curation in `../chembl_curation` and the ALineMol-lineage
preprocessing in `../MolTTT`, with the divergences recorded in `data/curate.py`'s header.

```
 1. MolFromSmiles                        → unparseable
 2. finite label                         → nonfinite_label
 3. molecule contains carbon             → no_organic_parent
 4. organic parent fragments = carbon-bearing, elements ⊆ ORGANIC_ELEMENTS; none → no_organic_parent
 5. parent = max(organic, key=(heavy_atoms, canonical_smiles))     ← SMILES tie-break = determinism
 6. every DISCARDED fragment ⊆ COUNTERION_ELEMENTS  → metal_or_exotic_counterion
 7. rdMolStandardize.ChargeParent(parent)           → standardization_error / empty_after_standardize
 8. Chem.RemoveStereochemistry
 9. parent heavy atoms ≥ 2                          → too_small
10. canonical SMILES = retained structure AND dedup key
11. group: spread ≤ 1.0 → mean;  spread > 1.0 → drop the group  → label_conflict
```

`ORGANIC_ELEMENTS = {H} | models.graph.ELEMENTS` = H B C N O F Si P S Cl Br I. **Derived by import,
never retyped.** `models/graph.py` already declares the D-MPNN's element vocabulary, and anything
outside it collapses into that encoder's single "other" one-hot slot. Deriving the filter from it
keeps the fingerprint path and the graph path on the same molecule set — in a repo whose subject is
comparing encoders, an endpoint whose membership depends on the encoder would be a confound.

`COUNTERION_ELEMENTS` adds only Li, Na, K, Mg, Ca. Zn/Ba/Al are excluded deliberately: AqSolDB holds
the same carboxylate as both its zinc and its barium salt with logS differing by **1.84 log units**,
so those are different substances, not a salt to be stripped.

Tautomers are **not** canonicalized. Neither reference pipeline does it, and RDKit's
`TautomerEnumerator` has documented chirality-loss and non-idempotency problems. That is a `v2`
question, and the version axis exists to ask it.

### Two places the obvious implementation is wrong

Both were caught by measurement, both are pinned by tests in `tests/test_curation.py`, and both
produce a *plausible molecule* rather than an error — which is what makes them dangerous.

**The element whitelist cannot run on the whole molecule.** Sodium acetate is `CC(=O)[O-].[Na+]`; a
whitelist that sees the Na rejects it, along with **515 other legitimate AqSolDB carboxylates**. The
whitelist has to apply to the parent, after the counterion is gone.

**A bond-based metal check is not enough either.** `ChargeParent` does not reject organometallics —
it mangles them and returns something that looks fine:

| input | what a naive pipeline returns | what it is |
|---|---|---|
| `[Cr].[F].[F].[F]` | `[Cr]` | chromium trifluoride |
| `O.[K].[Li].[Ti]` | `O` — *water* | a mixed-metal oxide |
| `N.N.Cl[Pt]Cl` | `N` — *ammonia* | cisplatin |
| `[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1` | `C1=CCC=C1` | ferrocene |
| `c1ccccc1.[Hg+2]` | `c1ccccc1` — *benzene* | a phenylmercury salt |

The first three are caught by "must contain carbon". The last two are not: an Fe(2+) or Hg(2+)
written as a separate ionic fragment carries **no bonds at all**, so "reject anything with a bonded
metal" passes it. Only auditing the *discarded* fragments catches them.

## What it cost

| endpoint | raw → v1 | kept | multicomponent | rows merged | conflict groups | `\|r(cLogP,y)\|` |
|---|---|---|---|---|---|---|
| esol_measured | 1128 → 1113 | 98.7% | 0 | 12 | 1 | 0.828 → 0.826 |
| aqsoldb | 9982 → **8808** | 88.2% | 515 | 368 | 103 | **0.609 → 0.720** |
| lipophilicity | 4200 → 4100 | 97.6% | 1 | 97 | 1 | 0.415 → 0.416 |
| ld50_zhu | 7385 → 7338 | 99.4% | 0 | 38 | 4 | 0.221 → 0.221 |
| caco2_wang | 910 → 820 | 90.1% | 9 | 85 | 1 | 0.354 → 0.333 |
| clearance_microsome | 1102 → 1088 | 98.7% | 0 | 14 | 0 | 0.090 → 0.092 |

"Rows merged" counts input rows folded into a duplicate group (Caco-2: 85 rows in 61 groups); it
was headed "merged groups" until 2026-10-15. The four Biogen endpoints, which this table predates,
are in `docs/16_paper_data.md` §3: no duplicates, no conflicts, no structural rejections.

AqSolDB drop reasons: `no_organic_parent=367, label_conflict=277, metal_or_exotic_counterion=158,
too_small=2, unparseable=2`.

**Caco-2 loses 10% of its rows to deduplication alone** — zero structural rejections, just 61
duplicate groups that were previously split across folds. That is the second-largest effect here and
it will move every Caco-2 number.

**The dominance axis survives.** 0.720 > 0.416 > 0.333 > 0.221 > 0.092 is the same ordering as
before, and the range widens from 6.8× to 7.8×. `figures.CLOGP_DOMINANCE` is re-pinned to the
curated values, with `CLOGP_DOMINANCE_RAW` kept alongside; `tests/test_dominance_axis.py` now checks
both arms and separately checks that the ordering holds.

One knock-on for the write-up: `ld50_zhu`'s docstring argued that its cLogP dominance is "roughly a
third of AqSolDB's". At 0.221 against 0.720 it is now roughly a *fifth* — the confound-control
argument gets stronger, not weaker.

### The ladder is 21 candidates, not 30 registered tasks

`registry.available()` returns 30, but they are three different kinds of object and the paper counts
only the first:

| role | n | in the ladder? |
|---|---|---|
| candidate auxiliary objectives (tiers A/B/C/D) | **21** | yes — Appendix B, `tab_auxtasks.tex` |
| bracket controls (`null_random`, `oracle_label`, `oracle_residual`) | 3 | no — they bracket the instrument |
| design-rule / instrument probes | 6 | no |

Six of the nine non-candidates are not computable at test time at all: two controls whose targets are
the label and the fitted model's residual, and four probes built from the label plus calibrated noise
(`probe_label_snr*`) or from the trained main head (`probe_embed_orth`). Reporting all 30 as
"auxiliary tasks measured" would inflate the apparent search by ~40% and include three objects that
read the test label.

Four candidates reached Phase 3 — `clogp`, `atom_count`, `denoise_feat`, `feat_stat_match` — exactly
one per tier. That is the answer to "were the tested tasks chosen after seeing which worked": it is
a structural sample, and Appendix B now says so.

### Two thresholds, and why they are where they are

**`MIN_HEAVY_ATOMS = 2`, not 3.** The filter's original job was catching a single atom returned by
`ChargeParent` (`[Cr]`, or the `Cl` of NaCl). The fragment audit now rejects those upstream, so
everything reaching the size check is already a carbon-bearing organic molecule, and a threshold of
3 only truncated the small end of the distribution — which for solubility is the *most soluble* end.
At 3 it removed methanol (logS +1.57, the highest-solubility compound in ESOL) along with ethane,
ethylene, acetylene and the methyl halides. At 2 it excludes only lone atoms, the one case where the
D-MPNN has no bond to pass a message along.

**Acyclic molecules keep the standard Bemis-Murcko convention.** A molecule with no ring system has
no scaffold, so all such molecules share the empty scaffold key and form one group — 25-28% of
AqSolDB, LD50 and ESOL. Two consequences, both measured and both accepted deliberately: under the
scaffold split that group is assigned whole to training, so those test folds contain no acyclic
molecules; and where acyclic molecules do reach a test fold under the other splits, treating them as
one bootstrap cluster widens the clustered CI by up to 3.2x on pure noise (ESOL/UMAP, 5 effective
clusters on 91 molecules; AqSolDB/UMAP 1.7x; LD50/MW 1.9x).

We keep it because it is what DeepChem and Chemprop do, so the split remains the same object other
work reports, and because the error is conservative in both places — it cannot manufacture a
positive, only widen an interval. The cost is statistical power in the per-cell CI, which this
project explicitly does not build claims on (headline numbers pool with a trunk-resampling
bootstrap). Revisit only if a per-cell criterion ever becomes load-bearing.

## The instrument still works

`uv run auxalign phase0` on curated ESOL: **Gate 0a and Gate 0b both PASS.**

```
oracle_label is the ceiling                      mean cosine = +1.0000   (need >= 0.95)
null_random shows no residual-sign co-variation  |rho_sign|  = +0.2024   (need <= 0.25)
clogp is separated from the null_random floor    ratio       = +10.7182  (need >= 5)
clogp geometry term is nonzero                   |mean h|    = +0.2074   (need >= 0.10)
clogp sign and geometry terms agree in sign      rho x h     = +0.1519   (need > 0)
clogp CI excludes zero (scaffold-clustered)      min lower   = +0.0883   (need > 0)
both decompositions reconstruct the cosine       max error   = +0.0000   (need <= 1e-6)
```

The exact-zero reconstruction is the one that matters most: curation changed the molecules, not the
algebra.

## The axis, and the state of the results

`curation` is a recorded dimension (`"raw" | "v1"`, default `v1`) in **five** key-field sets —
`KEY_FIELDS`, `PHASE2_KEY_FIELDS`, `TTT_KEY_FIELDS`, `JOINT_KEY_FIELDS`, and `stats.pooled.
TRUNK_KEYS`. The last is the one that does not announce itself: `_trunk_key` reads with
`record.get`, so omitting it would not crash — a raw trunk and a v1 trunk on the same
`(endpoint, split, encoder, seed)` would silently merge into one bootstrap cluster and the pooled
interval would come out wrong.

Readers take `--curation` (`summarize`, `gate1`, `gate2`, `gate3`, `pooled`, `invalidate`). A
results file legitimately holds both arms, so a reader that ignores the axis would describe two
molecule sets as one dataset; passing no flag against a mixed file is an **error**, not a
default, because the right arm is not knowable from the file. Single-arm files still read
without the flag.

Adding a field to `KEY_FIELDS` makes `Checkpoint._key` raise `KeyError` on every pre-existing row,
because it indexes with a bare `r[f]`. **That is correct and was deliberately not softened.** Using
`.get()` would key a legacy row `(..., None, ...)` and a fresh one `(..., "raw", ...)` — two keys for
one cell, so a re-run would duplicate every historical row instead of resuming past it.

All eight `results/*.jsonl` files were instead backfilled with `curation: "raw"` via
`auxalign backfill`, each with a `.pre_curation.bak` alongside — 21,851 rows. That value is truthful
and it makes the historical corpus the raw arm of the comparison for free. `results/gate{1,2,3}.json`
and `phase0.json` are pass/fail verdicts about the current data and must be regenerated rather than
backfilled.

### The in-distribution note in Gate 1

Gate 1 reports alignment on the `random` split. This is **expected**, not a defect, and the wording
was corrected on 2026-08-15 to say so. A fitted model shrinks toward the mean, so `sign(r_main)`
tracks the label — and therefore any label-correlated auxiliary target — with no shift at all.
Measured on the curated AqSolDB in-distribution fold: slope of ŷ on y = **0.741**,
corr(r_main, y) = **−0.513**, corr(r_main, cLogP) = **+0.230**, giving `rho_sign` = −0.176 with no
shift involved. What the gate actually tests is the shift *ratio* (≥2×), which cLogP passes at 2.6×.

Label-dependent tasks are excluded from that note: `oracle_label` has cosine ≡ +1 identically,
`oracle_residual`'s target *is* the residual, and the `probe_label_*` instruments are built from the
label. Listing those five per encoder taught the reader to skim, which mattered because the one
entry that would indicate a real defect was buried among them — `null_random` is information-free
but *label-free*, so alignment on it is the measurement manufacturing signal. It reads **−0.0003**
in-distribution on curated AqSolDB, and the note now escalates explicitly if it ever does not.

### Still to do

- Re-run Phase 1 → 2 → 3 → joint at `curation: v1`. Every prior result sits on a different molecule
  set, so by this repo's own rule none of it transfers.
- Run `experiments/configs/exploratory/phase1/curation_sensitivity.yaml` (aqsoldb + caco2_wang × raw/v1 × 4 splits ×
  3 seeds, MLP). This is the deliverable that justifies making curation an axis rather than a silent
  default: it answers whether the ladder's conclusions are curation-invariant. What would make this
  a problem rather than a footnote is the aux-task ordering moving between arms, or a task crossing
  the `null_random` floor in one arm and not the other.
- Regenerate `paper/tables/generated/numbers.tex` (`\domAqsoldb` 0.61 → 0.72, `\domCaco` 0.35 →
  0.33) and fix the hardcoded prose "a sevenfold range" in `paper/sections/02-setup.tex` and
  `03-results.tex` — the range is now 7.8×.
- Add a curation paragraph to `paper/sections/appendix.tex`, which is the canonical data description
  and currently says nothing about structure standardization.
- Re-execute the notebooks; `notebooks/02_data_and_splits.py` enumerates four data decisions and
  curation is now the fifth.
