# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

A search for an auxiliary objective whose gradient is **actually aligned** with a molecular
property-prediction task under chemical-space shift, so that test-time training on it lowers the main
loss. It exists because three sibling projects (MolTTT, BindTTT, RxnTTT — separate repositories, not
part of this one) failed for the same reason, and because a fourth, focalign, established how to
measure the quantity honestly.

**Do not assume the hypothesis wins.** The prior on generic SSL alignment is a hard zero — MolTTT
ruled it out over 422 folds, BindTTT over five aux tasks. A clean negative result here (naming the
best ladder position reached and the effect size at which it was excluded) is a publishable outcome
and is what several phases are explicitly designed to produce.

## Environment & commands

```bash
uv sync                                   # .venv (Python 3.12), editable install of src/auxalign
make hooks                                # ONCE per clone — see the note below; not optional
uv run pytest tests/ -q                   # unit + integration (slow/gpu excluded by addopts)
uv run pytest tests/ -q -m ""             # everything, including the phase gates
make lint                                 # ruff check + format check over src, tests, scripts
uv run auxalign smoke                     # offline synthetic end-to-end, needs no data
make notebooks                            # sync + execute the notebook series (outputs are local)
make artifacts                            # results/ -> artifacts/ (figures, tables, numbers.tex)
make check-numbers                        # fail if artifacts/tables/numbers.tex is stale
make phase0                               # rig gate on ESOL (exploratory phases)
make ladder                               # Phase-1 ladder screen on AqSolDB (exploratory)
```

**`.pre-commit-config.yaml` existing does not mean the hook is installed**, and the difference is
invisible until you inspect what got committed. This repo had the config from its first commit and
the hook was never installed, so seven notebooks went in carrying **2.4 MB of base64 PNGs** (205 KB
once stripped). Run `make hooks`. Committed notebooks are output-free, which means they render blank
on GitHub by design — `make notebooks` puts the figures back locally, and `make notebooks-check`
verifies every notebook still runs from its stripped state.

**Environment gotchas:**
- Always go through `uv run` / `uv sync`, or `uv pip install --python .venv/bin/python`. A bare
  `pip` targets whatever interpreter the system puts first, which is rarely this venv's.
- **The venv runs on a uv-managed interpreter, never the system `python3.12`** — `[tool.uv]
  python-preference = "only-managed"` in `pyproject.toml` enforces it. A distro patches its
  interpreter in place; `.venv/pyvenv.cfg` then records a `version_info` the interpreter no longer
  has, and uv answers that mismatch by calling the environment "incompatible" and **deleting and
  recreating it** — under a running sweep if there is one. Do not hand-edit `pyvenv.cfg` and do not
  relax the preference. Nothing moves a managed interpreter except an explicit `uv python
  install/upgrade/uninstall`; do not run those against 3.12 while a sweep is live.
  **`.python-version` stays at `3.12`, not a patch pin**: a patch version uv's index does not
  carry makes the pin unsatisfiable on every host. If `.venv` is ever deleted, `uv sync` rebuilds
  it on the managed interpreter from the lock.
- **GPU occupancy moves; read `nvidia-smi` before every run rather than trusting a default.** The
  Makefile defaults to `GPU=2` because that card was idle the day it was written, and a week later
  it was the busiest. Every GPU command sets `CUDA_VISIBLE_DEVICES`; override with
  `make GPU=0 ...`, or `GPUS="0 1"` for the sharded launchers.
- **A tmux window started with `tmux new-window "cmd"` does not run a login shell, so it loses
  whatever `~/.bashrc` exports — including `LD_LIBRARY_PATH`.** On a host where that variable pins
  the userspace NVIDIA libraries to the version of the loaded kernel module, every process then
  dies instantly on `cudaGetDeviceCount() ... Error 803: system has unsupported display driver /
  cuda driver combination`. That reads like a broken driver and is not — the identical command
  works from any interactive shell, which is what makes it so misleading. The launchers forward
  the variable explicitly (`ENV_PREFIX` in `scripts/run_*.sh`). Two further traps: a shard sent
  with `tmux send-keys` into an `exec bash` window *does* source the profile and survives, so a
  sharded launch can come up half-working; and a dead shard **looks alive from outside**, because
  its window falls back to `exec bash`. Check the shard's row count (`--status`), never `tmux ls`.
- **The MLP path is bitwise deterministic on one GPU model and not across GPU models** (the same
  cell re-trained on a different card stopped at epoch 17 against a recorded 24). GNN runs are
  CUDA-nondeterministic outright (`index_select` / `index_add_`). Golden-diff exact values only on
  the MLP path, on one host; verify GNN changes by record-schema identity + resume idempotency (a
  re-run appends 0 lines).

## Where the paper lives in this tree

- `experiments/configs/*.yaml` and `scripts/*` are the paper's runs; `exploratory/` under each
  holds the earlier studies (`experiments/configs/README.md`, `docs/README.md` index them).
- `scripts/paper_journal/build_artifacts.py` turns `results/*.jsonl` into `artifacts/` (figures,
  tables, `numbers.tex`). `make artifacts` / `make check-numbers` from the repo root.
  `REPRODUCING.md` is the map from result file to command to figure.
- The manuscript's LaTeX (`paper_journal/`) and an archived workshop submission (`paper/`,
  `scripts/paper/`) are local and gitignored. `paper_journal/figures/generated` and
  `tables/generated` are symlinks into `artifacts/`, so there is one copy of every artifact.
- `scripts/prepare_deposit.py` must ship every file the builder reads;
  `tests/test_deposit_covers_inputs.py` fails when it does not.

## The identity everything rests on

For MSE main loss, `∇_θ L_main = 2·r_main·∇_θ ŷ` with `r_main = ŷ − y`, so for **any** aux loss:

```
cos(∇L_main, ∇L_aux)  ≡  sign(r_main) · g,        g := cos(∇ŷ, ∇L_aux)
```

That is MolTTT's identity (`molttt/analysis/alignment_mechanism.py` in that project). When the aux task is
additionally a **scalar MSE regression**, `∇L_aux = 2·r_aux·∇ẑ` and `g` itself splits:

```
cos(∇L_main, ∇L_aux)  ≡  sign(r_main) · sign(r_aux) · h,     h := cos(∇ŷ, ∇ẑ)
```

Three named quantities appear in every record:
- **`h`** — pure Jacobian geometry, label-free, target-free.
- **`rho_sign = mean(sign(r_main)·sign(r_aux))`** — residual-sign co-variation, the shift mechanism.
- **`gate = sign(r_aux)·h`** — label-free and computable at test time. The transplant deliverable.

**`h` is a joint property of the trunk *and* the aux head; `rho_sign` belongs to the aux task.** For
linear heads `∇_θ ŷ = Jᵀw_main` and `∇_θ ẑ = Jᵀw_aux`, so

```
h  =  cos(Jᵀw_main, Jᵀw_aux)  =  cos_M(w_main, w_aux),      M := J Jᵀ
```

`J` and `M` are trunk objects, but `w_aux` is task-specific — so `h` varies across tasks on a fixed
trunk, and it carries *more* of the aux-task ranking than `rho_sign` does. Verified to 9.4e-08 over
1020 cells (`gate2` check 2a); the cross-task `|h|` spread survives pinning every head to one ridge
(CV 0.996 → 0.816, `gate2` check 2c), so it is geometry rather than a head-regularization artifact.
An earlier version of this file said `h` "says nothing about the aux task"; that was wrong, and
`docs/04_phase2_results.md` §1 records what corrected it.

`cos = rho_sign · h` still confounds the two, and the trunk still moves `h` on its own: the same code
and seeds on CPU vs GPU gave `null_random` cosines of 0.085 vs 0.037 (a near-rank-1 trunk on CPU
forced |h| toward 1 for *every* task) while `|rho_sign|` was 0.1170 on both. **Never compare a raw
cosine across runs whose trunks differ** — device, width, seed. Compare `rho_sign`, or compare ratios
within a run. `measure/design.py` computes `h` in closed form (`M v` costs two backward passes, not
`hidden`), which is what makes the decomposition checkable rather than assumed.

**The sign of `h` and `rho_sign` is direction, not quality.** Solubility falls with lipophilicity, so
a well-aligned `clogp` task measures `h = −0.67` and `rho_sign = −0.93`, whose product is a `+0.63`
cosine. Always threshold on `|h|` and `|rho_sign|` plus sign agreement between them; a gate written
`h >= 0.5` fails the best-aligned task in the ladder (it did, once).

**A model's trunk must not depend on which aux tasks the config lists.** It did until 2026-08-18.
`build_model` seeded, built the trunk, built one head per aux task, and only then let
`AuxAlignModel` build the main head — so aux heads consumed RNG in between and the main head's init
moved with the length of the task list (checksum +0.110 at six tasks, +0.985 at eleven). The trunk
is trained by backprop through that head, so two configs listing different aux tasks trained
**different trunks** at the same `(endpoint, split, encoder, seed)`. Trunk *init* was always fine;
the trained trunk was not.

What it cost, both invisible until measured: the selection control ran ranks 1–3 and ranks 4–8 in
separate configs, so `base_mae` differed between the two arms by a mean of 0.029 (max 0.179) while
agreeing to 1e-7 *within* an arm — the paper called them "the same trained models". And the
multi-task arm pinned `head_tasks` to the Phase-3 *spec default* rather than the per-endpoint lists
that ran, so `probe_mae` equalled `base_mae` in **0 of 480 cells**.

`build_model` now builds the main head immediately after the trunk and before any aux head. The
invariant to preserve: **trunk and main head depend on `(encoder, capacity, seed)` and nothing
else** — `tests/test_init_independence.py` pins it, and any new module constructed in `build_model`
must go after them, never between. Phase 2 (30 heads), Phase 3 (6) and the joint arm (6) now build
bitwise-identical trunks **and main heads** at the same seed, which is what makes "rank on this
model, then adapt this model" one sentence rather than two.

**Under `regime="joint"` that is an INIT invariant, not a trained-trunk invariant, and the
difference bites.** `sun.py` builds aux heads in **alphabetical** order (`head_names = sorted(...)`),
so an aux head's initialization depends on which other tasks the config lists — and under `joint`
the trunk is trained *through* that head. Two configs at the same `(endpoint, split, encoder, seed)`
and the same objective therefore train **different trunks** whenever their task lists differ.
Measured 2026-11-08 on `clogp`, aqsoldb/random/seed0 at the Phase-3 frozen point: `base_mae`
0.853527 (`aux_tasks: [clogp, null_random]`, as `paper_main_full` lists them) against 0.886305 with
nine tasks listed, `best_epoch` 22 against 10 — and over the 124 overlapping cells of
`paper_descriptors`, a median 1.45% and **max 14.94%** gap in `base_mae`, which is larger than most
effects the paper reports. Both values are exactly reproducible; they are deterministically
different, and every provenance field (`featurizer`, `epochs`, `patience`, `instance_cap`,
`device_kind`, `n_trunk_params`, `n_branch_params`, `test_fold_sha`) matches. The trunk and main
head checksums are identical across the two lists; only the `clogp` head's differ.

So: **never pool or pair `joint` cells from two result files that build a different head prefix.**
The quantity is not the whole task list — that wording was stricter than the invariant, and the
difference is useful. Only the heads built *before* the objective's head consume RNG ahead of it;
heads built after it are inert, and the main head precedes all of them. What must match is

```
prefix(objective) = sorted(h for h in head_names if h <= objective)
```

Measured, with `val_mae`/`best_epoch` as the witness (they are cap-free, unlike `base_mae`):

| objective | file A | file B | prefix equal? | trunks |
|---|---|---|---|---|
| `clogp` | `[clogp, null_random]` | `[clogp, null_random, oracle_label]` | yes | **identical**, 0.0 over 63 cells |
| `clogp` | `[clogp, null_random]` | the nine of `paper_descriptors` | no | differ, `val_mae` to 6.4e-2 |
| `null_random` | `[clogp, null_random]` | — ditto — | no | differ |

So `sun_split_mlp`'s **three**-task list is usable beside the two-task runs, while
`paper_descriptors` is not. **It is now checked rather than remembered:**
`stats/record_gates.py::assert_joint_comparable`, called from
`scripts/paper_journal/build_artifacts.py::check_inputs`, so `make artifacts` fails if two pooled
files disagree. It still does not belong in `KEY_FIELDS` — the offending quantity is not the row's
own `aux` — but "cannot be guarded" was wrong about the build. A new run that needs a `clogp`
baseline re-runs `clogp` inside its own config rather than borrowing one (`experiments/configs/
paper_descriptors.yaml` does, and `docs/17` §3.1 is the full diagnosis); the cheapest way to
satisfy the prefix rule is to copy the `aux_tasks` of the file you will read beside
(`sun_aqsoldb_recipe_full.yaml` does exactly that). Under `probe` the question does not arise: the
trunk never sees an aux loss, so one trunk serves every task.

### `instance_cap` moves every MAE and does not move the model — and the paper reports whole folds

The sibling trap, and it reads identically in the numbers. `instance_cap` caps how many test
molecules each TTT cell scores. Over the 1,008 `joint` cells `paper_main_full` (cap `null`) and
`sun_aqsoldb_max` (cap 256) share at the same key:

- `val_mae` agrees to **exactly 0.0** and `best_epoch` in **1008/1008** — the same trained model;
- `base_mae` differs by a **median 3.04%, max 8.69%** — a different scored subset;
- `clearance_microsome` is the natural control: its 110-molecule fold is *under* the cap, so there
  `sun_split_mlp` and `paper_main_full` agree **bitwise**.

Two consequences. A capped row can never be rescaled into a whole-fold one, and a capped-vs-full
disagreement is **not** evidence of a trunk difference — which is exactly how it misleads, because
the first instinct on seeing an 8% `base_mae` gap is to go looking for a model bug. Diagnose with
`val_mae`, never `base_mae`.

**The paper reports whole-fold measurements only** (the user's decision, 2026-11-08). Capped:
`sun_aqsoldb_max`, `sun_aqsoldb_confirm`, `sun_split_mlp`. Uncapped: `paper_main_full`,
`paper_adme_full`, `paper_descriptors`, `paper_clogp_rawbits_full`, `sun_aqsoldb_recipe_full`.
`*_curves` and `split_stats` carry no test-fold quantity at all, so the cap cannot reach them. A
training-only read of a capped file must be *declared*, in `build_artifacts.TRAINING_ONLY`, with
its reason; it is echoed on every build. That dict is **empty since 2026-12-23**: its one entry
fed `tab:si:health`, which was dropped from the SI, so the builder now reads no capped screen.
`record_gates.assert_whole_fold` enforces the rest. When an artifact needs a cell that exists only
in a capped sweep, write a small uncapped config covering **just those cells** rather than
re-running the screen: `sun_aqsoldb_recipe_full` cost ~10 GPU-h for everything `fig:recipe` and
`fig:si:grid` display, against ~104 GPU-h to re-run both screens whole. The screens' *selection*
history (`docs/12`) stands as it is and does not need redoing.

**Settings outside the dedup key are recorded and guarded.** `featurizer`, `epochs`, `patience`,
`instance_cap` and the device kind change the numbers and are not key fields, so a resume would
silently interleave runs that differ on them — and the ordering fix above changes every trunk while
changing no key field, so resuming a pre-fix file would keep every stale row and report the sweep
complete. `harness/provenance.py` records them per row and refuses the mix; a row with no
provenance counts as a mismatch, which is the right answer for anything written before the fix.

### The main head is refit after training unless a config says otherwise — and the paper says otherwise

`TrainConfig.refit_main_head` defaults to `True`: after the best epoch is restored,
`train.fit_main_head` replaces the main head's output layer with its ridge solution on the frozen
trunk. It exists for the alignment rig (next paragraph). No driver ever switched it off, so **every
row written before 2026-11-15 was measured through a refit head**, including every `joint` number
the paper then quoted — and nothing on the row said so.

It is not a step of test-time training as published, so the paper drops it (the user's decision,
2026-11-15). `SunSpec.refit_main_head` is the switch; rows record `main_head_fit` (`"ridge"` |
`"sgd"`) as provenance, and `record_gates.assert_main_head_fit` makes `make artifacts` refuse a
ridge file. The six paper configs set `refit_main_head: false`; their ridge predecessors are in
`results/ridge_head/`, backfilled, as the other arm of the comparison.

What it costs, measured on 36 twin models at the frozen recipe: `base_mae` moves by ≤ ~2%, the
pooled TTT gain by < 1 point, single cells can flip sign. The twins are **the same trained trunk**
— `best_epoch`, `n_epochs`, `aux_loss_val` identical in 36/36 — because the refit runs after
training and touches only the main head. So, exactly as with `instance_cap`: a ridge-vs-sgd
`base_mae` gap is not evidence of a trunk difference, and `val_mae` on the row is post-refit, so
diagnose with `best_epoch`/`aux_loss_val`. The default stays `True` for phases 1–3, whose subject
is alignment; do not flip it there.

**An uncalibrated aux head reports ≈0 alignment for every task.** `∇_θ ŷ = w_main·J` and
`∇_θ ẑ = w_aux·J`, so with independent random heads the two are near-orthogonal however related the
targets are — `oracle_label` measures |h| = 0.12 at init and 1.00 with both heads least-squares fit.
Hence `aux_head_regime` and `refit_main_head`. Never read an alignment number without checking which
regime produced it.

**Alignment is strongly monotone in the head regularization — in BOTH heads, not just the aux one.**
Same trunk, same task: cosine +0.12 at head ridge 1e-8 and +0.94 at 1e4
(`docs/01_phase0_results.md` §5). As α grows the ridge solution tends to `Zᵀt` and the main head to
`Zᵀy`, which are parallel when the targets correlate.

That derivation needs *both* heads shrunk, and the shorthand "monotone in the aux head's ridge" hides
it. Sweeping the two jointly on caco2/scaffold (`notebooks/03_training_and_heads.py` §4a) gives a
surface, not a curve: with `λ_main = 1e-4`, sweeping `λ_aux` over twelve orders of magnitude only
reaches |h| ≈ 0.22, while with `λ_main ≥ 1` it reaches 0.98–1.00. Across the grid |h| for a *single*
task on a *single* trunk spans **0.001 to 0.999**. So a cell's alignment is only interpretable
against its own `(λ_main, λ_aux)`.

The ridge is therefore **selected on validation** and recorded per cell (`head_alpha`,
`n_train_per_feature`, `underdetermined`). Two consequences for anyone adding a gate or a claim:
never threshold on an absolute cosine magnitude (it is gating a nuisance parameter — use separation
from the `null_random` floor measured in the same run), and never compare an alignment number across
runs whose head regularization differs — *either* head's.

## Three flags that look similar and are not

| Flag | Question it answers | Getting it wrong |
|---|---|---|
| `scalar_mse` | Is the `h`-decomposition exact? | Reporting `h` for a BCE/CE task — a category error |
| `mse_head` | Does the head have a closed-form ridge optimum? | `clogp` fit by least squares and `delaney4` by SGD, so a "task difference" was a fitting-method difference (this happened; see §4) |
| `needs_trained_model` | Can the target be built before training? | The runner fit `oracle_residual` up front and crashed; it now gets a placeholder head, then `prepare()` |

`prepare(model, endpoint, encoder, device)` is the post-training hook. It is a no-op for every task
whose target is a function of the molecule alone, and the runner calls it on all of them uniformly
rather than special-casing by name.

`scalar_mse` on an `AuxTask` marks where the `h` split is exact. For non-scalar aux (BCE, CE,
contrastive) only `cos ≡ s_main·g` holds; `h` is `NaN` and `decomp_exact=False`. Never report `h` for
a task that did not declare `scalar_mse`.

## Architecture

Read in this order:

1. **`auxtasks/base.py`** — the ladder contract. An `AuxTask` declares `tier`, `modality`,
   `target_kind`, `scalar_mse`, `needs_head`, and owns target-building + head + loss + views + floor.
   `needs_head=False` is first-class (Tier D has no aux head at all).
2. **`measure/alignment.py` + `measure/decompose.py`** — the instrument. Per-sample cosine and its
   two exact decompositions. If you change anything here, tests 1 and 2 are the gate.
3. **`models/model.py`** — `AuxAlignModel`, the `forward_main / forward_aux / embed / trunk_params /
   named_trunk_params / head_params` contract every probe depends on. Ported from focalign so the
   probes port unchanged.
4. **`runner.py` + `sources.py`** — an experiment is a **YAML config, not a new script**.

### Three measurement levels — always report all three

| Level | What | Governs |
|---|---|---|
| (a) per-sample `cos_full`, `g`, `h`, `s_main`, `s_aux` | `measure/alignment.py::sample_alignment` | instance-TTT |
| (b) aggregate `cos(Σ∇L_main, Σ∇L_aux)` | `measure/alignment.py::batch_alignment` | batch-TTT — **not** the mean of (a) |
| (c) realized ΔMAE after K real TTT steps | `ttt/` | ground truth; (a) and (b) are only proxies |

This table said `measure/aggregate.py` for level (b) until 2026-10-05. **There is no such file and
never was** — level (b) is `batch_alignment` in the same module, whose docstring has always said so.
A reader who checked the pointer concluded the level was unimplemented; one who did not went looking
for a file that does not exist. Cite the function, not a guessed filename.

**The two paper runs record (a) and (c), not (b)**, because their arm is `instance` throughout — the
quantity (b) governs is batch-TTT, which is an appendix arm. That is a scope statement, not a gap,
and the paper should say it rather than leave the "always report all three" rule looking violated.

MolTTT measured Spearman(alignment, ΔMAE) ≈ −0.4. Alignment is a *proxy*, and reporting it without
(c) is how the earlier projects convinced themselves too early.

Two things about level (c) in `ttt/`:

- **`steps=0` is bitwise a no-op** (`delta_mae == 0.0` exactly). MolTTT could only assert ~1e-4
  because BatchTTT leaves the Performer omega buffers unpinned, so zero steps already perturbed
  every prediction. Our encoders have no such buffer, so the exact invariant is available — and it
  is what stops "the predictions changed, therefore adaptation happened" from being believed.
- **The tail asymmetry is always reported.** `frac_helped`, `benefit_tail`, `harm_tail`. A coin-flip
  direction with a heavier harm tail is a *worse* result than a clean null and looks identical in
  the mean; MolTTT found exactly that (49.5% improved, harm tail 1.3× heavier).

The main head never adapts. Letting it move would fit the aux objective by shifting the output
directly, which is not test-time training.

**What TTT adapts is `ttt_adapt`, a swept axis, not a constant.** `TTTConfig.adapt_aux_head` shipped
with `ttt/adapt.py` and no driver ever set it, so every row written before 2026-09-04 adapted
`model.trunk_params` and nothing else — which is what makes
`auxalign backfill --field ttt_adapt --value trunk` truthful rather than a guess (92,208 rows
migrated). `SunSpec.ttt_adapt` takes `trunk` and `trunk+aux_head`; `phase3` pins the default. The
two values are **not comparable in size** across the architecture grid — at `(2,0)` the aux head is
one `nn.Linear` (513 params), at `(1,3)` it is three blocks (~787k) — so read them against
`n_branch_params`, which is on every row.

**Dropout is already off during TTT and must stay off.** `TTTConfig.disable_dropout` defaults to
`True` and all three arms wrap the inner loop in `dropout_disabled`; the model runs in `train()`
mode but there is no BatchNorm anywhere (the graph encoders use `LayerNorm` precisely so a
single-molecule gradient cannot depend on batch contents), so that is numerically eval. The MLP is
the only encoder whose default dropout is nonzero (0.25), and
`test_ttt_is_dropout_free_by_default` pins that two identical runs agree **bitwise**.

## Conventions

- **Copy-port, never cross-repo imports.** Every ported file opens with
  `# Ported from <path in the sibling project> @ <date>. Divergences: ...`, the convention the
  sibling projects share.
- **Measurement never mutates state.** Gradients are read with `torch.autograd.grad`, never
  `.backward()`, so `.grad` buffers and optimizer state are untouched. The measurement RNG is a fixed
  `np.random.default_rng(12345)` so probing cannot perturb run-to-run behaviour. Test 2 enforces both.
- **An experiment is a config.** Add a YAML under `experiments/configs/`, not a new script.
- **Hand-written LaTeX stays inside 100 columns**, the limit ruff already holds Python to.
  `make -C paper_journal check-width` is the gate (in `verify`, in the local manuscript tree),
  `make fix-width` the fixer, and `scripts/tex_width.py` takes any tree. It refills only a paragraph that overruns, so lines under
  the limit keep the breaks their author chose, and it cannot change the typeset page: TeX reads an
  end-of-line as a space, so moving one is invisible -- verified by rebuilding both PDFs and
  diffing `pdftotext` (byte-identical). Anything line-sensitive -- a tabular row, a trailing `%`,
  a verbatim body, a `\newcommand` -- is reported and left alone, never quietly skipped. Note that
  `paper_journal/` is gitignored, so pre-commit's whitespace hooks never see these files; this is
  what catches the drift instead.
- **Records are append-only JSONL** via `harness.Checkpoint` with a `key_fields` dedup tuple. The
  on-disk record schema is an invariant — do not rename or reorder keys of an in-flight sweep.
  Different record shapes (per-bin, per-layer) go to **different files**, never one crammed builder.
- **Skips are recorded, never silent.** An incompatible (encoder, aux) cell writes a `skip_reason`. A
  hole in the ladder table must be visible.
- **Report a pooled effect size and an exclusion bound, not a count of significant cells.** The
  per-cell clustered CI half-width on a mean cosine is ~0.018, while the effects under study are
  0.001-0.05 — so a per-cell "CI excludes zero" is near the noise floor and counting such cells
  measures fold size. `stats/pooled.py` (`auxalign pooled`) pools across cells clustering by
  **trunk**, and every null must quote the bound it excludes: generic SSL is excluded above
  |cos| ~ 0.003 (AqSolDB) / 0.008 (lipophilicity). `bh_qvalues` exists and must be applied — six
  ladder tasks drop from 3-9 "significant" cells to **zero** under BH.
- **Cluster by Murcko scaffold for every significance test.** Per-molecule tests are anti-conservative
  here — MolTTT found 30 of 422 folds "significant" per-molecule and **zero** after clustering. The
  naive number is reported alongside only so the inflation stays visible.
- **A predictor built from a descriptor must not be scored against that descriptor.**
  `partial_corr_train` partials the *other* Tier-A descriptors out of a target before correlating it
  with the label. A task derived from one of them breaks it: `clogp_resid_y` is `clogp − (a·y + b)`,
  so residualizing on a basis still containing `clogp` leaves `−a·resid(y)` and a partial correlation
  of exactly ±1 **by construction**. Unguarded it topped the design-law ranking and inflated the
  Phase-2 fit from +0.31 to +0.54. `AuxTask.basis_exclude` names the parent descriptors to drop; set
  it on any new derived task.
- **Report the aux floor.** Every record carries `aux_loss`, `aux_floor`,
  `aux_informative = (aux_loss < 0.9·aux_floor)`. Alignment measured on a task sitting at its
  trivial-predictor floor is uninterpretable and is excluded from headline tables. BindTTT's denoising
  aux started *at* its floor, which is why its null was ambiguous.
- **A descending *train* aux loss is not evidence the aux task was learned.** A 1.3M-parameter
  trunk drives `train_loss_aux` from 0.99 to 0.09 for `null_random` exactly as readily as for
  `clogp`. The per-epoch curve therefore carries `val_loss_main` and `val_loss_aux` alongside the
  two train columns, in the **same** units (`val_mae` is in raw units and cannot be read against
  `train_loss_main`), and `aux_floor_val` sits on the same row so the memorization check is a
  single comparison. Measured on aqsoldb: `clogp` under joint falls 0.46 → 0.18 on the val fold
  against a floor of 0.95, while `null_random` falls on train and **does not fall on val at all**.
  `scripts/training_health.py` is that gate; run it before reading any TTT number off new trunks.
  Under `probe` there is no aux training curve *by construction* — the aux head never enters the
  trunk optimizer — so the evidence there is `head_sgd_loss_first`/`_last` (the branch's own fit
  stage, present only at `branch_depth > 0`) plus `aux_informative_val`.
- **`trained_with_aux` is an explicit axis, never implicit.** Headline results are at `False` — the
  transplant-relevant condition, since MolTTT/BindTTT adapt an already-trained model.
- ≥3 seeds to screen, 5 for anything headline.

## Common pitfalls

1. **"Predictions changed, so adaptation happened."** False. Verify `K=0 ⇒ ΔMAE == 0.0` exactly
   (test 12). MolTTT could only assert ~1e-4 because of Performer omega noise; our encoders have no
   such buffer, so exactness is a real invariant.
2. **Reading the mean of per-sample cosines as the batch cosine.** They are different measurements
   (test 10). Summing first lets coherent directions reinforce; averaging cosines washes that out.
3. **Comparing cosines across trunk widths without correcting.** Two gradients in a million dimensions
   are near-orthogonal by default. Always report `n_trunk_params` and the
   `random_projection_cosine(dim=256)` alongside the raw number.
4. **Trusting a small-batch cosine.** Minibatch noise biases cosines toward zero (focalign §5a: GNN
   0.040 at batch 64 → 0.114 at batch 512).
5. **Using `rdkit2d` features with a Tier-A descriptor target.** The target is literally an input
   column. `forbidden_featurizers` guards this and test 9 pins it.
6. **Assuming a grouped split gave you the fold sizes you asked for.** `_grouped_assign` now fills
   whichever fold is furthest short of its quota. The sequential form it replaced (fill train, then
   val, then dump the rest in test) overshoots each quota by up to one group and piles every
   overshoot onto the last fold — invisible with thousands of singleton scaffolds, fatal with 11
   UMAP clusters of ~1000, where it produced a **4-molecule test fold**. Always read `n_test` off
   `Endpoint.summary()` before trusting a split.
7. **Assuming UMAP returns finite coordinates.** Molecules with a single Morgan bit set land in a
   disconnected k-NN component under Jaccard and come back NaN; `AgglomerativeClustering` then
   rejects the whole matrix. They get their own cluster — not imputed (that puts structurally unique
   molecules in the middle of chemical space) and not dropped (that shrinks the dataset silently).

8. **`rdMolStandardize` never tells you it failed — it hands back a plausible molecule.**
   `ChargeParent` turns `[Cr].[F].[F].[F]` into `[Cr]`, `O.[K].[Li].[Ti]` into **water**, cisplatin
   into **ammonia** and ferrocene into **cyclopentadiene**, each keeping the label measured on the
   original compound. Nothing raises. `data/curate.py` therefore audits fragments *before* any
   standardizer runs, and the order has two traps, both of which produced wrong answers during
   implementation: an element whitelist applied to the **whole** molecule rejects sodium acetate
   along with 515 other legitimate AqSolDB carboxylates, and a **bond-based** metal check misses
   bare metal cations (ferrocene's `[Fe+2]` has no bonds at all). The rule that works is: require an
   organic parent fragment, then require every *discarded* fragment to be an acceptable counterion.
   `tests/test_curation.py` names each wrong answer explicitly.

### When a split changes, results computed on the old one are dead — and when the molecules change, so are the splits

Fold *sizes* matching is not the same as fold *membership* matching. The `_grouped_assign` fix left
AqSolDB's scaffold split at 7984/998/998 — identical sizes, different molecules — so the 145 cells
already computed on it had to be discarded and re-run, while the 144 `random`-split cells were
unaffected (`random_split` does not use grouped assignment). Filter the JSONL by `split` and let the
checkpoint refill; do not mix.

Structure curation is one level further upstream: it changes *which molecules exist*, so it
invalidates every split, scaler, scaffold and result at once. It is a recorded axis — `curation`,
`"raw" | "v1"`, default `v1` — living in **six** key-field sets (`KEY_FIELDS`,
`PHASE2_KEY_FIELDS`, `TTT_KEY_FIELDS`, `JOINT_KEY_FIELDS`, `SUN_KEY_FIELDS`, and
`stats.pooled.TRUNK_KEYS`; `SUN_BIN_KEY_FIELDS` and `SUN_CURVE_KEY_FIELDS` derive). Adding a
field to `KEY_FIELDS` makes `Checkpoint._key` raise `KeyError` on every legacy row, which is correct
and must not be softened to `.get()`: that would key a legacy row `(..., None, ...)` and a new one
`(..., "raw", ...)`, so a re-run would duplicate every historical row instead of resuming.
`auxalign backfill <path>` migrates a file instead. `TRUNK_KEYS` is the easy one to miss — it reads
with `record.get`, so leaving `curation` out fails silently by merging two arms into one bootstrap
cluster. Curation counts, costs and the leakage it fixed are in `docs/08_curation.md`.

`TRUNK_KEYS` has a second trap of the same shape, and it is **not** expressible in the flat tuple:
under `regime="joint"` the trunk is trained through ONE aux task's head, so `run_sun` and `joint.py`
build one trunk per objective and two joint rows differing only in `aux` are different models —
while under `probe` one trunk serves every aux task, and splitting those would claim an
independence the design deliberately does not have. `_trunk_key` therefore appends `aux` **only**
when `regime == "joint"`. Inert on every phase1/2/3 record (all `probe` or no regime at all), so no
headline outside the sun/joint arms moves.

`synthetic` is pinned to `curation="raw"` and must stay that way: its generator composes
`head + chain + tail`, so it emits both `"OC"` and `"CO"` — one molecule, two rows — and curating it
collapses 240 → 235 while rewriting 125 of 240 SMILES, moving every fast-test fixture.
