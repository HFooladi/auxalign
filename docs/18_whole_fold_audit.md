# 18 — Which files the paper may read: the whole-fold rule and the joint-head prefix

**Date:** 2026-11-08. **Status:** audit complete; the two re-measurements it called for are run.

This document exists because two different things can make two record files silently
incomparable, they look identical in the numbers, and the repo had one of each. It is the
authoritative record of what was checked, what was found, and what now enforces it.

The audit was prompted by one question — *does the paper pair `joint` rows across result files?* —
and the answer to that question alone is **no**. Everything else here was found while checking.

---

## 1. The question as asked: does the paper pair `joint` rows across files?

**No.** Every site that reads a `joint` row was enumerated and checked.

| reader | files pooled | aux task lists | verdict |
|---|---|---|---|
| `fig:headline`, `fig:alignment`, `fig:response`, `fig:splits`, `tab:headline`, `tab:baselines`, `tab:si:breakdown` | `paper_main_full` + `paper_adme_full` | both `[clogp, null_random]` | comparable |
| `fig:recipe`, `fig:si:grid` (before this audit) | `sun_aqsoldb_max` + `sun_aqsoldb_confirm` | both `[clogp, null_random]` | comparable |
| `fig:health` | `sun_aqsoldb_max_curves` + `sun_aqsoldb_confirm_curves` | both `[clogp, null_random]` | comparable |
| `fig:si:splitpoint` (before) | `sun_split_mlp` alone | — | within-file |
| `fig:descriptor_choice`, `tab:descriptor_rescue`, every `\desc*` | `paper_descriptors` alone | — | within-file, deliberately |
| `slides/build_data.py` (every `\gain*`/`\ci*`/`\floor*`/`\feat*`/`\tttvs*`) | `paper_main_full` + `paper_adme_full` + `paper_clogp_rawbits_full` | the feature file is **`probe`-only** | exempt: under `probe` one trunk serves every task, so the task list cannot matter |

The `anc` anchor in `build_data.py` is `regime: probe` and comes from the same file family as the
`joint` cell it is paired against, so the headline's "vs standard" comparison is within-family and
probe-anchored. Nothing pools `paper_descriptors` with anything.

## 2. What the audit found instead

### 2.1 The task-list rule in CLAUDE.md was stricter than the invariant

The rule read "never compare a `joint` cell across two result files whose configs list different
aux tasks". `sun_split_mlp` lists **three** tasks (`[clogp, null_random, oracle_label]`) and would
have been condemned by it. It should not be: only the heads built *before* the objective's head
consume RNG ahead of it, and `sun.py` builds them alphabetically, so what must match is

```
prefix(objective) = sorted(h for h in head_names if h <= objective)
```

Measured, using `val_mae` and `best_epoch` as the witness rather than `base_mae` (see §2.2 for why
that distinction is load-bearing):

| objective | file A | file B | prefix equal? | trunks |
|---|---|---|---|---|
| `clogp` | `sun_split_mlp` `[clogp, null_random, oracle_label]` | `sun_aqsoldb_max` `[clogp, null_random]` | yes | **identical**, `base_mae` 0.0 over 63 cells |
| `clogp` | `paper_descriptors` (nine tasks, `aromprop` first) | `paper_main_full` | no | differ, `val_mae` to 6.4e-2, `best_epoch` mismatched in 10/15 |
| `null_random` | `paper_descriptors` (position 7 of 9) | `paper_main_full` (position 2 of 2) | no | differ, `val_mae` to 5.0e-2 |

`sun_split_mlp` also turned out to hold **five** joint aux tasks, not the three its config lists —
`tpsa` for `caco2_wang` and `atom_count` for `ld50_zhu`, from per-endpoint overrides run into the
same file over time. The head list is therefore per endpoint, and the check is keyed by endpoint.

### 2.2 `instance_cap` moves every MAE and does not move the model

The sibling trap, and the more dangerous one, because it mimics a model bug. Over the 1,008 `joint`
cells `paper_main_full` (cap `null`) and `sun_aqsoldb_max` (cap 256) share at the same key:

- `val_mae` agrees to **exactly 0.0**; `best_epoch` in **1008/1008**. The trunks are the same.
- `base_mae` differs by a **median 3.04%, max 8.69%**. The scored subset differs.
- `clearance_microsome` is the natural control: its 110-molecule test fold is *under* the cap, so
  there `sun_split_mlp` and `paper_main_full` agree **bitwise** while `aqsoldb` (882) and
  `lipophilicity` (410) do not.

So an 8% `base_mae` gap between a capped and an uncapped file is **not** evidence of a trunk
difference, and chasing it as one is a day lost. Diagnose with `val_mae`.

This matters beyond diagnosis because `docs/17` §3.1 measured the head-order effect in `base_mae`.
That diagnosis is unaffected — both files there are `instance_cap: null` — but it would have been
confounded had either been capped, which is why the witness is now `val_mae` everywhere.

## 3. The policy: the paper reports whole test folds only

**The user's decision, 2026-11-08.** No capped run, no subsampled fold, no rescaled estimate. A
capped percentage cannot be converted into a whole-fold one, because the cap changes *which*
molecules were scored.

Capped at 256: `sun_aqsoldb_max`, `sun_aqsoldb_confirm`, `sun_split_mlp`, `paper_main`,
`paper_adme`, `sun_weights_full` (whose name is misleading — it is not whole-fold).
Uncapped: `paper_main_full`, `paper_adme_full`, `paper_descriptors`,
`paper_clogp_rawbits_full`, and the two runs below.

`*_curves` and `split_stats` carry **no test-fold measurement at all** — they are train/validation
quantities, which the cap never touches — so `fig:health` and `tab:si:health` remain legitimate
from the capped screens. That exemption is declared in `build_artifacts.TRAINING_ONLY` with its
reason and echoed on every build, rather than left as a thing someone knows.

### 3.1 What had to be re-measured, and what did not

Three artifacts read capped measurements. Re-running the three screens whole would have cost
~164 GPU-h (`sun_aqsoldb_max` 51, `sun_aqsoldb_confirm` 52, `sun_split_mlp` 61). Almost none of it
was necessary, because `paper_main_full` already holds most of what they displayed, uncapped:

| artifact | fix | new compute |
|---|---|---|
| `fig:si:splitpoint` | re-source to `paper_main_full` + `paper_adme_full`, which hold the whole architecture grid under both regimes at cap `null`. Gains nine endpoints instead of five and five seeds; loses nothing, since the figure only ever read scaffold and umap | **none** |
| `fig:recipe`, `fig:si:grid` | `paper_main_full` for the architecture and lambda axes + `sun_aqsoldb_recipe_full` for the axes it lacks: both further arms, `trunk+aux_head`, K ∈ {1,3}, lr 1e-4, lambda 0.1 | ~10 GPU-h |
| the "replicates at fresh seeds" claim (prose, `03-results.tex`) | `sun_aqsoldb_freshseeds_full`: the frozen recipe at held-out seeds 5–9 | ~1.5 GPU-h |

`experiments/configs/sun_aqsoldb_recipe_full.yaml` holds `aux_tasks: [clogp, null_random]` —
identical to `paper_main_full` — so `clogp`'s head is built first in both and the trunks are the
same models. It also overlaps `paper_main_full` at the frozen point *on purpose*: `dedup_cells`
keeps one row per cell and raises if the shared ones disagree, so `make artifacts` **is** the
reproduction check and there is no script to remember to run.

The screens' **selection** history (`docs/12` Stage A/B) stands and is not redone. The recipe was
chosen on capped measurements; that is a historical fact about how the setting was picked, not a
number the paper reports. What is re-measured is the selected point, where the paper quotes it.

### 3.2 Two figures got better, not just uncapped

- `fig:recipe` regains the **adaptation-arm axis**. It was dropped because `online` and `batch` had
  never been run at the frozen architecture, so no one-factor comparison existed and their marginal
  means inverted the ordering. `sun_aqsoldb_recipe_full` runs all three arms there, at matched K,
  lr and lambda, so the controlled contrast now exists.
- `fig:si:grid` now **holds the architecture and lambda** at the frozen values. It did not, and with
  the new pool that would have averaged the `instance`/`trunk` row over seven architectures and
  every other row over one — an architecture comparison wearing an arm label.

## 4. What enforces this now

`src/auxalign/stats/record_gates.py`, called from `build_artifacts.py::check_inputs()` before any
number is computed:

- `assert_whole_fold(INPUTS, training_only=TRAINING_ONLY)` — fails the build if a file carrying a
  test-fold measurement was capped, unless declared train/val-only with a reason;
- `assert_joint_comparable(group, aux=...)` — fails if two pooled files would build a different
  head prefix. The groups listed mirror exactly what `build_figures` pools, so a stale group cannot
  masquerade as a guarantee;
- `dedup_cells(rows, SUN_KEY_FIELDS)` — one row per cell when two files are pooled, raising if a
  shared cell disagrees beyond float noise.

`tests/test_record_gates.py` pins all three, including the case the old wording got wrong (a longer
task list that is nonetheless comparable) and the case that is easy to under-test (the exemption
applies only to the file named).

CLAUDE.md carries both findings. Earlier text claiming the task-list rule "cannot be guarded"
referred to `KEY_FIELDS`, which is still true; it does not follow that the build cannot check it.

## 5. Incidental corrections made during the audit

- `tab:si:hyperparameters` hard-coded `Molecules scored: whole test fold` while every other row was
  read from the code or the config — in a table whose caption promises exactly that. Now read from
  `instance_cap`.
- `scripts/paper_results.py` defaulted to the **capped** `paper_main.jsonl`/`paper_adme.jsonl`
  while defaulting `--feature` to the uncapped `paper_clogp_rawbits_full.jsonl`. Its own
  `section_baselines` guard raises on that mix, so it was loud rather than wrong, but the defaults
  are now the `_full` files.
- `scripts/prepare_deposit.py` described the three capped screens without saying they were capped.
  The deposit is what a reviewer downloads; each line now says so.
- `whole_fold_summary` printed "whole fold" for capped files on the path that does not raise.
