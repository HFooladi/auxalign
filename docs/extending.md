# Extending the repository

How to add an auxiliary task, a control, an encoder or an endpoint, and how to run an experiment
of your own beside the paper's. Every example here was run before it was written down.

The short version: an experiment is a YAML file, an auxiliary task is a small class with a
decorator, and everything a run writes goes to `results/`, which is not tracked. The part that is
specific to the paper is the builder that turns records into the paper's figures and tables
(`scripts/paper_journal/build_artifacts.py`); a new experiment does not need it.

## 1. Run an experiment of your own

Copy the config closest to what you want, change the lists, and give it a new `name`:

```bash
cp experiments/configs/paper_descriptors.yaml experiments/configs/exploratory/my_run.yaml
# one small slice first, written to results/my_run_smoke.jsonl so it stays out of the real file
uv run auxalign sun experiments/configs/exploratory/my_run.yaml --smoke \
    --seeds 0 --splits scaffold --endpoints caco2_wang
uv run auxalign sun experiments/configs/exploratory/my_run.yaml           # the run
```

`--smoke` only redirects the output to `<name>_smoke.jsonl`; it is the overrides beside it that
make the slice small.

Every axis is a list in the YAML: `endpoints`, `splits`, `encoders`, `seeds`, `regimes`,
`aux_weights`, `aux_tasks`, `architectures` (the split points), `arms` (adaptation modes),
`steps`, `ttt_lrs`, `ttt_adapt`. The run writes one JSON line per measured cell to
`results/<name>.jsonl`; it resumes where it stopped, and a finished run re-runs in zero work.
`--seeds`, `--splits`, `--encoders`, `--endpoints`, `--aux-tasks`, `--regimes` and `--device`
override the config from the command line. `experiments/configs/sun_smoke.yaml` is the smallest
complete example and needs no data.

Read the result with `uv run auxalign pooled results/my_run.jsonl --by aux` (see `--help` for the
grouping and metric options), or load the JSONL directly;
[`record_schema.md`](record_schema.md) describes the fields.

Three settings to decide on purpose, because they change the numbers and the paper fixes them:

- `instance_cap: null` scores the whole test fold. A capped run is faster and cannot be compared
  with a whole-fold one.
- `refit_main_head: false` is what the paper uses. The library default is `true`.
- **Under `regimes: [joint]`, re-run cLogP inside your own config** rather than comparing with a
  cLogP row from another file. Auxiliary heads are built in alphabetical order, so the trained
  cLogP model depends on which task names sort before `clogp` in the same config. Two files are
  comparable when that prefix is equal; `stats/record_gates.py::assert_joint_comparable` checks
  it, and `CLAUDE.md` gives the measured size of the effect.

## 2. Add an auxiliary task

**Another RDKit descriptor** is one entry in `_SCALARS` in
`src/auxalign/auxtasks/tier_a_computable.py`: the registry name, the RDKit callable, and the
`rdkit2d` column it would duplicate (or `None`). Then use the name in a config.

**Any other single-number target** is a subclass of `ScalarRegressionTask` that supplies
`values`, with the `@register` decorator. There is no factory or dispatch table to edit:

```python
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from auxalign.auxtasks.base import ScalarRegressionTask
from auxalign.auxtasks.registry import register


@register
class RingCountTask(ScalarRegressionTask):
    name = "ringcount"

    def values(self, endpoint) -> np.ndarray:
        mols = (Chem.MolFromSmiles(s) for s in endpoint.smiles)
        return np.array([rdMolDescriptors.CalcNumRings(m) for m in mols], dtype=float)
```

Put the class in one of the modules under `src/auxalign/auxtasks/` so the `auxalign` command
finds it (the registry imports those modules). `uv run auxalign list-tasks` shows it once it is
registered. Targets are standardized on the training fold for you.

Declarations worth knowing, all in `auxtasks/base.py`:

| attribute | set it when |
|---|---|
| `forbidden_featurizers` | the target is also an input column under some featurizer |
| `basis_exclude` | the target is derived from another descriptor (names the parents) |
| `test_time_available = False` | the target needs a label; the name must then start with `oracle` or `probe` |
| `needs_trained_model = True` | the target depends on the trained model; `prepare()` builds it after training |
| `modality` | the task works only on the fingerprint (`"vector"`) or only on graphs (`"graph"`) |

A task that is not a single-number regression (classification, masking, contrastive, or one with
no head at all) subclasses `AuxTask` directly; `tier_c_ssl.py` and `tier_d_output.py` hold
worked examples of each. An incompatible (encoder, task) pair is written to the results as a row
with a `skip_reason`, not dropped.

## 3. Add a control

A control is a task with `tier = "control"`. `auxtasks/controls.py` holds the three the paper
uses (`null_random`, `oracle_label`, `oracle_residual`). A control with the marginal distribution
of cLogP but no relation to the molecule, for example:

```python
import hashlib

import numpy as np
from rdkit import Chem
from rdkit.Chem import Crippen

from auxalign.auxtasks.base import ScalarRegressionTask
from auxalign.auxtasks.registry import register


@register
class NullPermutedClogpTask(ScalarRegressionTask):
    name = "null_permuted_clogp"
    tier = "control"

    def values(self, endpoint) -> np.ndarray:
        v = np.array([Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in endpoint.smiles])
        order = np.argsort([hashlib.md5(s.encode()).hexdigest() for s in endpoint.smiles])
        out = np.empty_like(v)
        out[order] = v[np.sort(order)]
        return out
```

Derive anything random from a hash of the SMILES, as `null_random` does, so a molecule gets the
same target in every split, seed and process. List the control in `aux_tasks` next to the task it
is a control for. The paper's tables and figures name `null_random` as the floor; a different
control appears in the records and in `auxalign pooled`, and needs its own builder to appear in a
paper table.

## 4. Use or add an encoder

The fingerprint MLP (`mlp`), D-MPNN (`dmpnn`) and GINE (`gine`) all run through the same driver.
Switching is a config change:

```yaml
encoders: [dmpnn]
architectures:
  dmpnn: [[2, 2]]
hidden: {dmpnn: 300}
```

Graph encoders are not deterministic under CUDA, so compare them by effect size, not bitwise.

A new encoder type is a code change in `src/auxalign/models/trunks.py`:

1. Write the module. It maps a batch to one vector per molecule of width `hidden`.
2. Add its name to `ENCODERS` (and to `GRAPH_ENCODERS` if it consumes molecular graphs), its
   defaults to `DEFAULT_CAPACITY`, and a branch to `build_trunk`.
3. If it needs an input that is neither the fingerprint vector nor the existing graph batch, add
   that case to `make_batch` in `src/auxalign/batching.py`.

Use `LayerNorm`, not `BatchNorm`: adaptation runs on one molecule at a time. In `build_model`,
anything new must be constructed after the trunk and the main head, never between them
(`tests/test_init_independence.py` pins this).

## 5. Add an endpoint

1. Put the raw file under `data/raw/` and record its path, source and sha256 in
   `src/auxalign/data/manifest.py` (`uv run auxalign fetch-data` verifies it).
2. Write a loader in `src/auxalign/data/loaders.py` that reads SMILES and labels and returns
   `endpoint_from_arrays(name, smiles, y, **kw)`, and add it to `ENDPOINTS`. Curation, splits,
   scalers and featurization are applied for you.
3. Read `n_test` off `Endpoint.summary()` for each split before trusting it.

The nine endpoints of the paper have their folds pinned by content
(`src/auxalign/data/paper_folds.json`); a new endpoint is not pinned until you add it there.

## 6. Use the library directly

For exploration that does not fit the grid driver, the pieces compose in a few lines:

```python
from auxalign.auxtasks import registry
from auxalign.data.loaders import load_endpoint
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, train_model
from auxalign.ttt.adapt import TTTConfig, instance_ttt

ep = load_endpoint("synthetic", split="mw", seed=0, featurizer="morgan", curation="raw")
task = registry.get("clogp").fit(ep, "mlp")
model = build_model("mlp", [task], in_dim=ep.n_features, hidden=64, seed=0)
cfg = TrainConfig(device="cpu", seed=0, epochs=10, patience=5, refit_main_head=False,
                  aux_head_regime="joint", aux_weight=1.0)
train_model(ep, model, [task], encoder="mlp", cfg=cfg)
out = instance_ttt(model, task, ep, ep.test, "mlp", TTTConfig(steps=10, lr=1e-3, device="cpu"))
print(out["base_mae"], out["ttt_mae"], out["frac_helped"])
```

`measure/alignment.py::sample_alignment` gives the per-molecule gradient cosine and its
decomposition on the same model. `notebooks/01_how_auxalign_works.py` walks through all of it.

A task or control can also be registered from your own script and passed to
`auxalign.sun.run_sun(spec_from_dict({...}))`, without adding it to the package.

## 7. Where exploration goes

| place | tracked | use it for |
|---|---|---|
| `dev/` | no | one notebook per question, deleted once answered (`dev/README.md`) |
| `experiments/configs/exploratory/` | yes | configs of studies that are not the paper's |
| `results/` | no | every record file; safe to fill and to delete |
| `docs/NN_*.md` | yes | a finding that survived, written up |

Nothing in these places reaches the paper. `make artifacts` reads only the record files it lists
by name, and fails rather than silently pooling a file that does not match the paper's settings.

## 8. Putting a new result into the paper

Only needed when a result should become a table, a figure or a quoted number:

1. Add a builder to `scripts/paper_journal/build_artifacts.py` and register it there
   (`TABLE_BUILDERS` for a table).
2. Add the record file to `scripts/prepare_deposit.py`;
   `tests/test_deposit_covers_inputs.py` fails until every file the builder reads is shipped.
3. `make artifacts`, then `make check-numbers`.
