# Reproducing the paper

There are two routes. **Route A** rebuilds every figure, table and quoted number from the deposited
measurement records, on a CPU, in about six minutes. **Route B** re-runs the measurements themselves
and needs GPUs.

Both start the same way:

```bash
git clone https://github.com/HFooladi/auxalign && cd auxalign
uv sync                        # Python 3.12 environment from uv.lock
uv run pytest tests/ -q        # ~40 s
uv run auxalign smoke          # offline end-to-end check on synthetic data
uv run auxalign fetch-data     # verify the vendored raw datasets against their checksums
```

The raw datasets are in `data/raw/` and are part of the repository; nothing is downloaded.

## Route A: from the deposited records

1. Download the data deposit (the DOI is in the paper's *Availability of data and materials*) and
   unpack it somewhere outside the repository.
2. Check it, and copy the record files into `results/`:

   ```bash
   cd <unpacked deposit> && sha256sum -c MANIFEST.sha256
   mkdir -p <repo>/results
   cp *.jsonl *.json *.npz <repo>/results/
   ```

3. Build:

   ```bash
   make artifacts        # writes artifacts/figures, artifacts/tables, artifacts/tables/numbers.tex
   make check-numbers    # fails if numbers.tex does not match what the records produce
   ```

`artifacts/` is committed, so `git status artifacts/` after a build shows whether you obtained the
paper's numbers and figures. Only the `%% Built ...` line of `numbers.tex` should differ: the
tables are plain text, and the figures carry no timestamp. (A different matplotlib or font set can
change a figure's bytes without changing what it shows; the tables and `numbers.tex` are the
check that matters.)

Before computing anything the builder checks its inputs and refuses a file that scored a capped
test fold, a file whose main head was refit after training, or a pair of files whose jointly
trained models are not comparable (`src/auxalign/stats/record_gates.py`). `make artifacts
ONLY=tab_headline` rebuilds a single table in seconds.

### What reads what

| record file | figures and tables built from it |
|---|---|
| `paper_main_full.jsonl`, `paper_adme_full.jsonl` | `tab_headline`, `fig_headline_compare`, `fig_alignment`, `fig_split_breakdown`, `fig_confound`, `fig_loeo`, `fig_si_splitpoint`, `fig_si_recipe_endpoints`, `tab_si_breakdown`, `tab_si_modes`, `tab_si_divergence`, `tab_si_probe`, `tab_si_loeo`, `tab_si_hyperparameters`, and most macros in `numbers.tex` |
| their `_curves.jsonl` | `fig_health`, `fig_si_health_nine`, `tab_si_health_nine` |
| their `_bins.jsonl` | `fig_shift_response` |
| `paper_clogp_rawbits_full.jsonl` | `tab_baselines`, and the baseline columns of the tables above |
| `sun_aqsoldb_recipe_full.jsonl` | `fig_recipe`, `fig_si_grid`, `tab_si_modes` |
| `sun_aqsoldb_freshseeds_full.jsonl` | the held-out-seed replication quoted in the text |
| `sun_aqsoldb_val_grid.jsonl`, `sun_aqsoldb_val_recipe.jsonl` | `tab_si_valsel`, `tab_si_valsel_nine` |
| `sun_aqsoldb_max.jsonl` and its `_curves.jsonl` | `tab_si_health` (training and validation fields only) |
| `paper_descriptors.jsonl`, `paper_descriptors_numbers.json`, `descriptor_dominance.json` | `fig_descriptor_choice`, `tab_descriptor_rescue` |
| `paper_steps.jsonl` | `fig_si_steps` |
| `split_stats.jsonl`, `fig_split_space.npz` | `fig_split_separation`, `tab_si_splits` |
| `invariance_folds.json` | `fig_si_clogp_folds`, `tab_si_invariance` |
| `dependence_axis.json` | `tab_si_dependence` |
| the raw datasets, through the loaders | `tab_endpoints`, `tab_si_curation`, `fig_si_distributions` |
| no records: the split definitions in the code | `tab_splits` |

The authoritative list of inputs is `INPUTS` in `scripts/paper_journal/build_artifacts.py`, where
each entry carries a comment saying what it is for. The fields of a record are described in
[`docs/record_schema.md`](docs/record_schema.md).

## Route B: re-running the measurements

### What will and will not reproduce exactly

- **Data, curation and folds reproduce exactly.** Curation and the random and scaffold splits are
  functions of the checksummed raw files and the seed. The UMAP-cluster split depends on the
  embedding library's numerics, so its cluster labels are vendored (`data/umap_labels/`) and the
  resulting folds are pinned by content. Check all 135 folds with
  `uv run pytest tests/test_paper_folds.py -m slow`.
- **The fingerprint MLP is bitwise deterministic on one GPU model, not across GPU models.** A cell
  re-trained on a different card stopped at a different epoch. Expect the same conclusions and
  small differences in individual numbers.
- **Graph encoders are not deterministic under CUDA** (`index_add_`). They appear only in the
  exploratory studies, not in the paper's results.

### The runs

Every run is `auxalign sun <config>`. The launchers shard a config across GPUs in a detached tmux
session; each takes `--status` (progress by row count) and `--merge` (fold the shards into
`results/<name>.jsonl` when complete). `GPUS="0 1"` selects the cards. A run is resumable: starting
it again does only the cells that are missing.

GPU-hours below are the adaptation time recorded in the deposited files, summed over cells, on the
hardware the paper used; training the models adds a little on top.

| result file | command | GPU-h |
|---|---|---|
| `paper_main_full` | `./scripts/run_paper_full.sh paper_main_full` | 136 |
| `paper_adme_full` | `./scripts/run_paper_full.sh paper_adme_full` | 88 |
| `paper_clogp_rawbits_full` | `./scripts/run_paper_full.sh paper_clogp_rawbits_full` | 1 |
| `paper_descriptors` | `./scripts/run_paper_descriptors.sh` | 19 |
| `paper_steps` | `./scripts/run_paper_steps.sh` | 4 |
| `sun_aqsoldb_recipe_full` | `./scripts/run_recipe_full.sh` | 59 |
| `sun_aqsoldb_freshseeds_full` | `./scripts/run_freshseeds_full.sh` | 2 |
| `sun_aqsoldb_val_grid`, `sun_aqsoldb_val_recipe` | `./scripts/run_val_selection.sh` | 30 |
| `sun_aqsoldb_max` | `./scripts/run_sun_aqsoldb_max.sh` | 8 |

`run_paper_full.sh` normally refuses to start without a passing `--preflight`, which proves the
host reproduces the authors' archived run bitwise. That check needs their hardware and files that
are not in the deposit, so on your own machine start the run with `PREFLIGHT=skip`:

```bash
PREFLIGHT=skip GPUS="0 1" ./scripts/run_paper_full.sh paper_main_full
```

A slice of a run, without tmux:

```bash
uv run auxalign sun experiments/configs/paper_main_full.yaml \
    --endpoints caco2_wang --splits scaffold --seeds 0 --results-dir /tmp/slice
```

Restrict a run by endpoint, split or seed only. Under joint training a model depends on which
auxiliary tasks the config lists (`CLAUDE.md`, "the identity everything rests on"), so narrowing
`--aux-tasks` trains different models from the deposited ones.

### After the runs

These derive the remaining inputs and run the gates that must pass before a number is read.

```bash
uv run python scripts/paper_full_checks.py          # every row scored its whole, pinned test fold
uv run python scripts/paper_head_fit_checks.py      # no row was measured through a refit head
uv run python scripts/training_health.py results/paper_main_full   # the models learned the auxiliary task
uv run auxalign split-stats                         # -> results/split_stats.jsonl
uv run python scripts/descriptor_axis.py            # -> results/descriptor_dominance.json
uv run python scripts/paper_descriptor_results.py   # -> results/paper_descriptors_numbers.json
uv run python scripts/invariance_axis.py            # -> results/invariance_folds.json   (~15 min)
uv run python scripts/dependence_axis.py            # -> results/dependence_axis.json    (~10 min)
make artifacts
```

## Where things are

| | |
|---|---|
| `experiments/configs/` | one YAML per experiment; [`README`](experiments/configs/README.md) lists them |
| `scripts/` | launchers, gates and post-processing for the paper's runs |
| `scripts/paper_journal/build_artifacts.py` | records to figures, tables and `numbers.tex` |
| `src/auxalign/` | the library: data, models, auxiliary tasks, training, test-time training, statistics |
| `artifacts/` | the built figures, tables and numbers |
| `docs/` | protocols written before each run, and what each run returned |
| `experiments/configs/exploratory/`, `scripts/exploratory/` | earlier studies that feed no number in the paper |
