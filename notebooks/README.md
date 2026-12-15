# Notebooks

**Scope.** These notebooks belong to the alignment study that preceded the journal paper
(`docs/01` to `docs/12`). Where they say "the paper" they mean an earlier workshop manuscript, and
the numbers they quote are that study's. To reproduce the journal paper, use
[`REPRODUCING.md`](../REPRODUCING.md) instead.

Two different things live here.

**`01_how_auxalign_works.ipynb`** is a guided tour of the machinery for someone who has not read the
code — what the identity is, what each stage does, what a record looks like. Read it first if you are
new to the repo.

**`02`–`07` are a decision audit.** Each section is one choice the pipeline makes, the counterfactual
computed live, and the effect that choice has on a number in the paper. They exist so that nothing
goes into a submission that cannot be defended line by line.

| Notebook | Stage | The decision that matters most |
|---|---|---|
| [02](02_data_and_splits.ipynb) | data and splits | grouped assignment — the sequential alternative gives a **4-molecule test fold** |
| [03](03_training_and_heads.ipynb) | training, head calibration | the ridge surface — same trunk, same task, $\|h\|$ from **0.001 to 0.999** |
| [04](04_the_instrument.ipynb) | the measurement | `eval_mode` — with dropout live, $h$ misses its closed form by **0.28** |
| [05](05_test_time_training.ipynb) | test-time training | the $(\mathrm{lr}, K)$ grid — an information-free target costs **+97.7%** of baseline |
| [06](06_statistics.ipynb) | statistics | the divergence rule — 4 cells in 1200 move Caco-2's oracle by **20 points** |
| [07](07_results.ipynb) | results | the dependency map: which claims survive which decisions going the other way |

## Committed notebooks carry no outputs

`nbstripout` runs as a pre-commit hook, so every `.ipynb` in git is output-free — a few tens of KB
instead of a few hundred. **They will render blank on GitHub.** That is the deliberate trade: the
`.py` sibling is the reviewable source, and the outputs are one command away.

Before the hook was installed these seven notebooks were committed with their outputs: **2.4 MB of
base64 PNGs**, re-diffed in full every time a plot changed. After: 205 KB.

```bash
make hooks        # ONCE per clone — installs .git/hooks/pre-commit
make notebooks    # sync + execute all of them; figures appear locally
```

`make hooks` is not optional and not automatic. This repo shipped `.pre-commit-config.yaml` from the
first commit and the hook was never installed, which is invisible until you look at what got
committed.

## Running them

```bash
uv sync
make hooks
uv run jupyter lab notebooks/          # kernel: "auxalign (.venv)"
```

`02`–`04` train small models on CPU (1–3 minutes each). `05` trains one and then reads the sweep
files. `06` and `07` only read `results/*.jsonl` and finish in under a minute.

`results/` is not version controlled. The last section of `01`, and `05`, `06` and `07`, read
sweep files of the alignment study (`phase3_ttt_v2.jsonl`, `phase1_aqsoldb_ladder.jsonl`,
`joint_v2.jsonl`, `inner/`, `inner_attrib/`). **These are not in the paper's data deposit**, so in
a fresh clone those notebooks stop at the first such cell until the sweeps have been run — see the
`Reproduce` block at the end of each file in `docs/`. `01` up to section 8 and `02`–`04` need
nothing but the repository.

## Editing

Every `.ipynb` is paired with a `.py:percent` sibling, and jupytext keeps them in sync on commit.
**The `.py` is the source of truth** — it is what diffs and reviews cleanly.

```bash
make notebooks         # sync + execute everything
make notebooks-check   # do they all still run from their stripped state?
```

`notebooks-check` executes a scratch copy so the working tree stays clean. Use it before a release:
a notebook that "works" only because it is holding stale outputs is not working, and stripping means
you no longer have those stale outputs to hide behind.

Re-execute before committing. Several of these notebooks caught errors in the paper *because* they
are executed rather than written from memory, and a stale notebook cannot do that.

## Things these notebooks corrected

Kept as a record, because it is the argument for writing them:

- The paper's `|corr(cLogP, y)|` axis is a **whole-dataset** statistic; the prose said "on the
  training fold". The train-fold value is not a property of the endpoint at all — on Caco-2 it is
  0.419 under the MW split and 0.012 under the cLogP split (02 §2a).
- `CLAUDE.md` said alignment is monotone in *the auxiliary head's* ridge. It is monotone in **both**
  heads' ridges, and the effect needs both shrunk (03 §4a).
- The main-head freeze is justified in general terms in the codebase, but only `variance_min` and
  `aug_consistency` can reach the main head at all. For every task in a headline claim the gradient
  is exactly zero (05 §2).
- `\worstCaseNull` was quoted at 63.8% beside a figure whose own scope gives 97.7% (05 §4).
- Scaffold clustering is described as correcting a large inflation; on these folds it retains
  0.80–1.00 of the sample, and the appendix now says so (06 §2).
