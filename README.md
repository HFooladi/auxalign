# auxalign

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Managed with uv](https://img.shields.io/badge/managed%20with-uv-purple)](https://github.com/astral-sh/uv)

<p align="center">
  <img src="assets/banner/auxalign_banner.png" alt="Test-time training for molecular property prediction: joint training, per-molecule adaptation, and the gain against the relatedness of the auxiliary task" style="max-width:100%;">
</p>

Test-time training for molecular property prediction, and the measurements that say when it helps.

This repository is the code for the paper *Test-time training in molecular machine learning:
insights from molecular property prediction*. It contains the library, every experiment
configuration, the scripts that ran them, and the script that builds each figure, table and quoted
number from the measurement records.

## The method

A model with a shared encoder and two heads is trained jointly on the property of interest and on
an auxiliary task whose target can be computed for any molecule, such as the calculated
octanol-water partition coefficient (cLogP). At prediction time, before each test molecule is
scored, the encoder takes a few gradient steps on the auxiliary loss for that molecule alone. The
main head never moves and no test label is read.

Whether those steps help depends on whether the auxiliary gradient points somewhere the main loss
also decreases. The repository measures that directly (`src/auxalign/measure/`), measures the
realized change in error (`src/auxalign/ttt/`), and brackets every result between two controls: an
information-free random target, and an oracle whose target is the label.

## Quick start

```bash
uv sync                        # .venv with Python 3.12, from uv.lock
uv run pytest tests/ -q        # unit and integration tests, ~40 s
uv run auxalign smoke          # offline end-to-end check on synthetic data, no GPU
uv run auxalign list-tasks     # the auxiliary tasks and what each declares
```

The nine datasets are vendored in `data/raw/` with pinned checksums
(`uv run auxalign fetch-data` verifies them); [`DATASETS.md`](DATASETS.md) is the data card.

A slice of the headline run (one endpoint, one split, one seed) on one GPU:

```bash
uv run auxalign sun experiments/configs/paper_main_full.yaml \
    --endpoints caco2_wang --splits scaffold --seeds 0 --results-dir /tmp/slice
```

## Reproducing the paper

[`REPRODUCING.md`](REPRODUCING.md) has the full instructions. In short:

- **From the deposited records** (CPU, about six minutes): copy the record files from the data
  deposit into `results/`, then `make artifacts`. The output in `artifacts/` is committed, so
  `git diff` shows whether you obtained the same numbers.
- **From scratch** (GPUs): each result file has one launcher in `scripts/` and one configuration in
  `experiments/configs/`. The table in `REPRODUCING.md` lists them with their cost.

## How an experiment runs

An experiment is a YAML file, not a script. `auxalign sun <config>` trains the models the config
asks for, adapts each one at test time over the grid of settings, and appends one JSON line per
measured cell to `results/<name>.jsonl`. Records are append-only and keyed, so an interrupted run
resumes where it stopped and a finished one re-runs in zero work.
[`docs/record_schema.md`](docs/record_schema.md) describes the fields.
[`docs/extending.md`](docs/extending.md) shows how to add an auxiliary task, a control, an encoder
or an endpoint, and how to run an experiment of your own.

```
experiments/configs/     one YAML per experiment (README inside lists them)
scripts/                 launchers, gates and post-processing for the paper's runs
scripts/paper_journal/   build_artifacts.py: records -> figures, tables, numbers.tex
artifacts/               the built figures, tables and numbers
data/raw/                the raw datasets, checksummed
docs/                    protocols written before each run, and what each run returned
notebooks/               a guided tour (01) and a decision-by-decision audit (02-07)
tests/                   unit and integration tests; the slow marker holds the fold-pin checks
```

## The library

```
src/auxalign/
  data/       loaders, structure curation, featurizers, splits, the pinned paper folds
  models/     encoders (fingerprint MLP, D-MPNN, GINE) and the two-head model
  auxtasks/   the auxiliary tasks: one contract (base.py), a registry, and four tiers
  train.py    training under each regime (probe, joint; meta.py adds a third)
  ttt/        the test-time adaptation loop and what it reports
  measure/    per-sample gradient alignment and its exact decompositions
  stats/      scaffold-clustered bootstrap, pooling, the gates on what may be pooled,
              and the paper's headline statistics (paper_numbers.py)
  harness/    resumable append-only records, provenance checks
  figures/    one module per group of figures; rows and drawing kept separate
  sun.py      the experiment driver the paper uses
  cli.py      the `auxalign` command
```

`runner.py`, `phase2.py`, `phase3.py`, `joint.py`, `select.py` and `gates.py` drive the earlier
alignment studies; they are kept because the later code builds on them and because
[`docs/`](docs/README.md) reports their results.

### Auxiliary tasks

| Tier | Tasks | What the target is |
|---|---|---|
| **A** computable | `clogp` `tpsa` `mw` `hbd` `hba` `rotb` `fcsp3` `aromprop` `delaney4` `rdkit2d_pca8` | a descriptor computed from the structure |
| **B** structure | `ecfp1024` `ecfp2048` `autoencode` `atom_count` | the structure itself |
| **C** self-supervised | `mask_atom` `denoise_feat` `bit_mlm` `contrastive` | defined by injected noise |
| **D** output | `variance_min` `aug_consistency` `feat_stat_match` | no target at all |
| controls | `null_random` `oracle_label` `oracle_residual` | floor and ceilings |

The paper studies tier A against the `null_random` control. The other tiers were measured in the
exploratory phases.

## Development

```bash
make hooks        # once per clone: installs the pre-commit hooks (ruff, notebook stripping)
make lint         # ruff check and format check
make test-all     # everything, including the slow fold-pin checks
make notebooks    # execute the notebook series; committed notebooks carry no outputs
```

[`CLAUDE.md`](CLAUDE.md) records the invariants the code depends on and the mistakes that led to
each one. Read it before changing the training, measurement or record-keeping code.

## Citation

A citation entry for the paper will be added here and to `CITATION.cff` when it is available.
Until then, please cite this repository.

## License

Apache-2.0. The vendored datasets keep their own licenses, listed in [`DATASETS.md`](DATASETS.md).
