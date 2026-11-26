"""Sun et al.'s TTT setting, made measurable: joint training, the split point, and the aux weight.

Phase 3 runs half of Sun et al. (2020): a monolithic trunk with linear heads, `regime: probe` in all
31 of its configs, and `aux_weight` never anything but 1.0. Their setting is the other half —

* a **Y-architecture**, shared bottom `theta_e = (theta_1 .. theta_kappa)` with two branches of
  identical architecture, split at the end of ResNet group 2;
* **joint training**, `min L_main + L_aux` over all parameters, before any adaptation;
* TTT then fine-tunes `theta_e` alone, both branches frozen.

This module adds `depth` / `branch_depth`, `regime` as a list, and `aux_weight` as sweepable axes,
plus per-epoch training curves so "are the main task and the aux task BOTH being learned?" is
answerable from the records rather than by assertion.

**Why a separate module rather than three fields on `Phase3Spec`.** `depth`/`branch_depth`/
`aux_weight` cannot join `TTT_KEY_FIELDS`: that is ~1.19M rows across 23 files to backfill, and
`auxalign backfill --value` writes ONE value for all rows while the correct legacy `depth` is
per-encoder (mlp 2, dmpnn 3, gine 3) — there is no single value to write. Carrying two key schemas
behind one default filename is worse: `Checkpoint` takes exactly one `key_fields` list, so a config
that forgets a flag writes under the old 12-tuple while the new axes silently vary, which is the
"0 cells pending, writes nothing, reads like a completed resume" trap the `optimizer` comment in
`phase3.py` was written about. `joint.py` is the precedent for the split, and its docstring records
that putting a training-time measurement on the TTT record produced zero rows.

**`phase3.py` is imported, not copied.** `_measure_ttt`, `_dist_bin_rows` and `_clean` are pure
functions of the model and the spec's `device`/`ttt_optimizer`/`n_boot`, so `SunSpec` duck-types in
and phase3 keeps a zero-line diff. The copy-port rule in CLAUDE.md is about cross-repo copies;
`runner.py` already imports `train._aux_loss_report` the same way.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from .auxtasks import registry
from .data.loaders import load_endpoint
from .harness import Checkpoint
from .harness.paths import results_path
from .harness.records import TRUNK_SEES_AUX
from .measure.alignment import sample_alignment
from .measure.design import build_context, target_stats
from .measure.grads import eval_mode
from .meta import MetaConfig
from .models.model import build_model
from .models.trunks import DEFAULT_CAPACITY, GRAPH_ENCODERS
from .phase3 import (
    BIN_MEASURE_FIELDS,
    TTT_MEASURE_FIELDS,
    _clean,
    _measure_ttt,
)
from .train import AUX_HEAD_REGIMES, TrainConfig, finalize_aux_tasks, train_model

CURATION_DEFAULT = "v1"

# The cell key. Keeps phase3's prefix so the eye maps across, with the architecture pair next to
# `hidden` (all three are capacity) and `aux_weight` next to `regime` (it is only meaningful at one
# of regime's values).
SUN_KEY_FIELDS = [
    "endpoint",
    "curation",
    "split",
    "encoder",
    "hidden",
    "depth",
    "branch_depth",
    "aux",
    "regime",
    "aux_weight",
    "seed",
    "arm",
    "steps",
    "lr",
    "optimizer",
    # WHAT the inner loop adapts. `TTTConfig.adapt_aux_head` shipped with `ttt/adapt.py` and no
    # driver ever set it, so every row written before this field existed adapted `trunk_params`
    # alone -- which is what makes `auxalign backfill --field ttt_adapt --value trunk` truthful
    # rather than a guess. Off the key, "trunk" and "trunk+aux_head" dedup as one cell and the
    # second value silently never runs: the `optimizer` trap in `phase3.py`, one axis later.
    "ttt_adapt",
]

SUN_BIN_KEY_FIELDS = SUN_KEY_FIELDS + ["dist_bin"]

# A training curve is a property of the TRUNK, so `arm`/`steps`/`lr`/`optimizer` are deliberately
# absent: one trunk serves every TTT cell measured on it, and including them would write 6-30
# bitwise-identical copies of every curve. `aux` here means the training OBJECTIVE, not the head
# set — under probe/random the trunk never sees an aux loss, so it is "" and `aux_weight` is 0.0.
SUN_CURVE_KEY_FIELDS = [
    "endpoint",
    "curation",
    "split",
    "encoder",
    "hidden",
    "depth",
    "branch_depth",
    "aux",
    "regime",
    "aux_weight",
    "seed",
    "epoch",
]

# The `ttt_adapt` values, and the single place the name is turned into a flag. A dict rather than a
# bare `== "trunk+aux_head"` so an unrecognised value cannot quietly mean "trunk".
TTT_ADAPT_SETS = {"trunk": False, "trunk+aux_head": True}

# `main_head_fit` is LAST so every older row is a prefix of the new shape. It says how the main
# head's output layer reached its final weights: "ridge" (refit in closed form on the frozen trunk
# after training, `train.fit_main_head` -- what every row before 2026-11-15 did, because no driver
# ever switched it off) or "sgd" (left exactly as joint/main training put it, which is what the
# paper reports). It moves `base_mae`, `ttt_mae` and every alignment number and no key field, so it
# is provenance: recorded and guarded, never keyed.
SUN_PROVENANCE_FIELDS = ["featurizer", "epochs", "patience", "instance_cap", "device_kind"]
SUN_PROVENANCE_FIELDS += ["main_head_fit"]
MAIN_HEAD_FITS = {True: "ridge", False: "sgd"}
SUN_DIM_FIELDS = SUN_KEY_FIELDS + ["tier", "n_trunk_params", "n_branch_params"]
SUN_DIM_FIELDS += SUN_PROVENANCE_FIELDS

# From `_aux_loss_report`, carried onto the cell row. The per-epoch curve records the TRAIN-fold
# aux loss, which a 1.3M-parameter trunk drives to memorization for `null_random` just as readily as
# for `clogp` (0.99 -> 0.09 on both, measured). The val-fold loss against the val-fold floor is the
# measure that separates them, and without it on the row the curve cannot be read as learning.
# The trained model's own scores. `val_mae` is what Sun et al.'s split-point rule reads -- "maximise
# performance of the joint-training baseline on the original distribution" -- so without it on the
# row that rule can only be evaluated by joining the curve file on `is_best`.
SUN_MODEL_FIELDS = ["val_mae", "test_mae", "best_epoch", "n_epochs"]

# Which molecules a cell was scored on. `n_eval < n_test_fold` means the cell read a fixed
# subsample (`instance_cap`), which every per-molecule quantity on the row inherits -- base_mae,
# ttt_mae, the floor, the bins. `test_fold_sha` is `Endpoint.fold_sha("test")`, the same digest the
# deposited fold carries, so a row is tied to a fold by content rather than by a (split, seed) label.
SUN_FOLD_FIELDS = ["n_test_fold", "n_eval", "test_fold_sha"]

# Which fold adaptation was scored on. "test" is every row written before 2026-11-16 and every
# number the paper reports; "val" exists to ask what recipe a selection that never reads a test
# label would have picked (docs/12, `sun_aqsoldb_val_*`). The field is written ONLY on a val-fold
# row: a row without it was scored on the test fold, which is true of every legacy file and leaves
# their shape untouched. On a val-fold row `n_test_fold`, `n_eval` and `test_fold_sha` describe
# the VALIDATION fold -- the scored one -- and `eval_fold` is what says so. Not a key field and
# not in the provenance guard (that would demand a backfill of every existing file); `run_sun`
# refuses a resume across it instead.
EVAL_FOLDS = ("test", "val")

# The graph-level readout, handled exactly like `eval_fold` above and for the same reasons. It
# changes the model at IDENTICAL key fields -- pooling is parameter-free, so `hidden`, `depth`,
# `branch_depth` and `n_trunk_params` are all blind to it -- so two pooling choices must never
# share a file. It is written ONLY on a non-default row, leaving every legacy file's shape
# untouched; it is not a key field and not in the provenance guard (either would demand a backfill
# of every existing file, including the MLP ones, which pooling cannot reach); and `run_sun`
# refuses a resume across it instead. `mean` is the default and what every row before 2026-11-25
# used.
POOLS = ("mean", "sum", "norm")

SUN_AUX_FIT_FIELDS = [
    "aux_loss_train",
    "aux_loss_val",
    "aux_loss_test",
    "aux_floor",
    "aux_floor_val",
    "aux_informative_val",
    "head_alpha",
    "fit",
    # The head's own SGD stage. Under `probe` the aux head never enters the trunk optimizer, so
    # `train_loss_aux` on the curve is NaN by construction and these are the only evidence in the
    # record that the aux head was fitted at all -- which matters at `branch_depth > 0`, where the
    # fit is `sgd+least-squares` and the SGD half shapes the branch's hidden blocks. NaN where no
    # SGD stage ran (`fit == "least-squares"`), which is the truthful value there.
    "head_sgd_loss_first",
    "head_sgd_loss_last",
    "head_sgd_epochs",
]

CURVE_MEASURE_FIELDS = [
    "train_loss",
    "train_loss_main",
    "train_loss_aux",
    # The val-fold twins, in the SAME units as the two train columns above. `val_mae` and friends
    # are in raw units and cannot be read against them. `val_loss_aux` against the constant
    # `aux_floor_val` on the same row is the check that separates a learned aux task from a
    # memorized one -- a wide trunk drives the TRAIN aux loss down for `null_random` (0.99 -> 0.09)
    # exactly as readily as for `clogp`, so the train curve alone proves nothing.
    "val_loss_main",
    "val_loss_aux",
    "val_mae",
    "val_rmse",
    "val_r2",
    "is_best",
    "aux_floor_val",
]


# --------------------------------------------------------------------------- records --
def sun_record(dims: dict, measures: dict | None = None, *, skip_reason: str = "") -> dict:
    measures = measures or {}
    rec = {k: _clean(dims.get(k)) for k in SUN_DIM_FIELDS}
    for k in TTT_MEASURE_FIELDS:
        rec[k] = _clean(measures.get(k, float("nan")))
    for k in SUN_MODEL_FIELDS + SUN_AUX_FIT_FIELDS:
        rec[k] = _clean(measures.get(k, float("nan")))
    for k in SUN_FOLD_FIELDS:
        rec[k] = _clean(measures.get(k))
    rec["skip_reason"] = skip_reason
    if dims.get("eval_fold", "test") != "test":
        rec["eval_fold"] = dims["eval_fold"]
    if dims.get("pool", "mean") != "mean":
        rec["pool"] = dims["pool"]
    # Only on a meta row: see `SunSpec.meta_steps`. Absent everywhere else, so no legacy row shape
    # moves, and `_provenance_guard` refuses a resume that would mix two inner loops.
    if dims.get("regime") == "meta":
        rec["meta_steps"] = int(dims["meta_steps"])
        rec["meta_lr"] = float(dims["meta_lr"])
        rec["meta_first_order"] = bool(dims["meta_first_order"])
        # Both written only when non-default, like `eval_fold` and `pool`: a meta row from before
        # 2026-11-26 carries neither, and absent must keep reading as "single-stage, no refit".
        if dims.get("meta_warm_start"):
            rec["meta_warm_start"] = int(dims["meta_warm_start"])
        if dims.get("refit_aux_head"):
            rec["refit_aux_head"] = True
    return rec


def sun_bin_record(dims: dict, row: dict) -> dict:
    """One (cell, distance bin) row — the within-fold shift stratification."""
    rec = {k: _clean(dims.get(k)) for k in SUN_KEY_FIELDS}
    rec["dist_bin"] = int(row["dist_bin"])
    rec["tier"] = _clean(dims.get("tier"))
    for k in BIN_MEASURE_FIELDS:
        rec[k] = _clean(row.get(k, float("nan")))
    return rec


def curve_record(dims: dict, row: dict, *, best_epoch: int, aux_floor_val=float("nan")) -> dict:
    """One (trunk, epoch) row.

    `is_best` is load-bearing: early stopping fires on **main val MAE alone** with patience 12 and
    restores the whole state dict, so a 40-epoch curve whose kept epoch is 12 means the aux head was
    frozen at 12 however far it was still descending. Without this flag a reader cannot tell.
    """
    rec = {k: _clean(dims.get(k)) for k in SUN_CURVE_KEY_FIELDS if k != "epoch"}
    rec["epoch"] = int(row["epoch"])
    for k in CURVE_MEASURE_FIELDS:
        rec[k] = _clean(row.get(k, float("nan")))
    rec["is_best"] = bool(row["epoch"] == best_epoch)
    rec["aux_floor_val"] = _clean(aux_floor_val)
    # Only under `meta`, and only then: the INNER loop's own aux trajectory, averaged over the
    # epoch's batches. Conditional for the same reason `meta_steps` is conditional on the cell row
    # -- no non-meta curve record shape moves, so no legacy file needs a backfill.
    #
    # These are the only aux-training evidence that exists under `meta` at lambda = 0: there is no
    # pre-adaptation aux term there, so `train_loss_aux` above is NaN BY CONSTRUCTION and the aux
    # loss reaches the trunk solely through the inner loop. `train.py` has always computed them;
    # until 2026-11-26 this function dropped them on the floor, which is why `docs/21` section 7
    # had to argue the inner loop was working from indirect evidence (the eval-time
    # `aux_loss_first`/`_last`, which measure a DIFFERENT loop -- test time, not training time).
    for k in ("inner_aux_first", "inner_aux_last"):
        if row.get(k) is not None:
            rec[k] = _clean(row[k])
    return rec


def eval_rows(test, instance_cap: int | None) -> np.ndarray:
    """The test rows a cell is scored on: the whole fold, or a fixed subsample of `instance_cap`.

    One implementation, because anything compared against a cell's `base_mae` -- a train-mean
    predictor's MAE, say -- has to be computed on exactly these rows. `scripts/paper_results.py`
    once divided a capped `base_mae` by a full-fold trivial MAE.
    """
    rows = np.asarray(test, dtype=int)
    if instance_cap is not None and len(rows) > instance_cap:
        rows = np.sort(np.random.default_rng(12345).choice(rows, instance_cap, replace=False))
    return rows


# ----------------------------------------------------------------------------- spec --
@dataclass
class SunSpec:
    """A Sun-setting sweep."""

    name: str = "sun_ttt"
    endpoints: list[str] = field(default_factory=lambda: ["aqsoldb"])
    splits: list[str] = field(default_factory=lambda: ["random", "scaffold", "umap"])
    encoders: list[str] = field(default_factory=lambda: ["mlp"])
    aux_tasks: list[str] = field(default_factory=lambda: ["clogp", "null_random", "oracle_label"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    regimes: list[str] = field(default_factory=lambda: ["probe", "joint"])
    aux_weights: list[float] = field(default_factory=lambda: [1.0])

    # Per-encoder list of [depth, branch_depth] pairs, NOT two cross-producted lists. A D-MPNN
    # `depth` is a weight-tied message-passing iteration -- 205,800 trunk parameters at depth 1, 2
    # and 3 alike -- so shortening it changes the receptive field, not the capacity, and its grid is
    # a genuinely different object from the MLP's. A cross product would generate meaningless cells.
    # None -> today's production architecture for that encoder, which is exactly the per-encoder
    # value `auxalign backfill --value` cannot express.
    architectures: dict | None = None

    featurizer: str = "morgan"
    curation: str = CURATION_DEFAULT
    hidden: dict | None = None

    steps: list[int] = field(default_factory=lambda: [10])
    arms: list[str] = field(default_factory=lambda: ["instance"])
    # Which parameters the inner loop updates. `trunk` is Sun et al.'s recipe and this repo's only
    # measured condition; `trunk+aux_head` additionally opens theta_s, the branch the aux loss is
    # read through. The main head is frozen under both -- moving it would fit the aux objective by
    # shifting the output directly. Note the two are not comparable in SIZE across the architecture
    # grid: at branch_depth 0 the aux head is one nn.Linear, at (1,3) it is three blocks. Read them
    # against `n_branch_params`, which is already on every row.
    ttt_adapt: list[str] = field(default_factory=lambda: ["trunk"])
    ttt_lr: float = 1e-3
    ttt_lrs: list[float] | None = None
    ttt_optimizer: str = "sgd"

    # ---- the `meta` regime's inner loop (docs/21). SWEEP-WIDE SCALARS, handled exactly like
    # `eval_fold` and `pool` and for the same reason: they change the trunk at IDENTICAL key
    # fields, so two values must never share a file -- but making them key fields would raise
    # KeyError on all ~800k rows already written (`Checkpoint._key` reads `r[f]`, deliberately) and
    # force a backfill of 97 files. So: one value per run, written only on a meta row, and a
    # dedicated resume guard. Sweeping K means several small configs, as `dmpnn_pool_{sum,norm}`
    # already do for the readout.
    #
    # `None` means "take the test-time value", so the default run is the MATCHED one. That is the
    # condition MolTTT's screen says to read: the same checkpoints scored -0.097 mean dMAE
    # evaluated with the inner loop they were trained for and +0.039 with a different one.
    meta_steps: int | None = None
    meta_lr: float | None = None
    meta_first_order: bool = False
    # Epochs of plain joint training before the meta objective takes over -- the two-stage recipe
    # that Point-TTA, Highlight-TTA and Drug-TTA all use (docs/22 item 2). Same scalar treatment,
    # same reason, same guard: it changes the trunk at identical key fields. Requires lambda > 0
    # (see `MetaConfig.__post_init__`): a warm start at lambda = 0 trains no auxiliary head at all.
    meta_warm_start: int = 0
    # Refit the AUX head by ridge on the frozen trunk after training (see
    # `TrainConfig.refit_aux_head`). The head-drift-vs-trunk-drift ablation of `docs/21` §7.
    refit_aux_head: bool = False

    # The most test molecules a cell is scored on; a larger fold is subsampled with a fixed RNG.
    # None scores the WHOLE test fold, which is what the paper reports (docs/13 §9): a cap is a
    # cost control, and a headline measured on 256 of 924 molecules invites the question of why.
    instance_cap: int | None = 256
    epochs: int = 60
    patience: int = 12
    # Refit the main head's output layer by ridge regression on the frozen trunk after training.
    # It exists for the ALIGNMENT rig (docs/01 §2: `h` reads the main head's weights, so a head
    # short of its optimum drags every alignment number down). It is not part of Sun et al.'s
    # recipe, and at the frozen point it moves `base_mae` by <= ~2% and the TTT gain by < 1 point
    # (36 twin models, 2026-11-15) -- so the paper configs set it False. Default True keeps every
    # file written before the switch existed reproducible. Recorded as `main_head_fit`.
    refit_main_head: bool = True
    # The fold adaptation is scored on (see EVAL_FOLDS). "val" is for recipe selection only.
    eval_fold: str = "test"

    # Graph-level readout; graph encoders only (see POOLS).
    pool: str = "mean"
    device: str = "cpu"
    n_boot: int = 2000
    record_curves: bool = True
    results_dir: str | None = None
    smoke: bool = False

    def __post_init__(self):
        # `regimes: probe` (plural key, scalar value) passes `spec_from_yaml`'s name check and then
        # iterates as ['p','r','o','b','e']. Five lines against a whole class of copy-paste bug.
        for name in ("endpoints", "splits", "encoders", "aux_tasks", "regimes", "ttt_adapt"):
            v = getattr(self, name)
            if isinstance(v, str):
                raise TypeError(f"{name} must be a list, got the string {v!r} — wrap it in []")
        bad = sorted(set(self.regimes) - set(AUX_HEAD_REGIMES))
        if bad:
            raise ValueError(f"unknown regimes {bad}; valid are {', '.join(AUX_HEAD_REGIMES)}")
        if "meta" in self.regimes:
            # Refused rather than silently routed to the slow reference loop: vmap over the
            # message-passing index_add_ with a variable atom count per molecule is unsolved here.
            bad_enc = [e for e in self.encoders if e in GRAPH_ENCODERS]
            if bad_enc:
                raise ValueError(
                    f"regimes includes 'meta', which does not support the graph encoders yet, but "
                    f"this config lists {bad_enc}. See docs/21; use encoders: [mlp]."
                )
            if self.meta_first_order and 0.0 in [float(w) for w in self.aux_weights]:
                raise ValueError(
                    "meta_first_order with aux_weight 0.0 leaves the auxiliary head with no "
                    "gradient at all, so it never trains. Drop 0.0 from aux_weights or set "
                    "meta_first_order: false (the default)."
                )
            if self.meta_steps is not None and int(self.meta_steps) < 0:
                raise ValueError(f"meta_steps must be >= 0, got {self.meta_steps}")
            if int(self.meta_warm_start) < 0:
                raise ValueError(f"meta_warm_start must be >= 0, got {self.meta_warm_start}")
            if self.meta_warm_start and 0.0 in [float(w) for w in self.aux_weights]:
                raise ValueError(
                    "meta_warm_start > 0 with aux_weight 0.0 is incoherent: the warm start IS "
                    "joint training, and at lambda = 0 there is no auxiliary term in it, so the "
                    "phase meant to hand the meta objective a TRAINED auxiliary head would leave "
                    "it at its random init. Drop 0.0 from aux_weights, or set meta_warm_start: 0."
                )
            if self.meta_warm_start >= self.epochs:
                raise ValueError(
                    f"meta_warm_start={self.meta_warm_start} leaves no epochs for the meta "
                    f"objective at epochs={self.epochs}: the arm would be labelled `meta` and be "
                    f"pure joint training. Lower it, or raise `epochs`."
                )
        if self.eval_fold not in EVAL_FOLDS:
            raise ValueError(f"unknown eval_fold {self.eval_fold!r}; valid are {EVAL_FOLDS}")
        if self.pool not in POOLS:
            raise ValueError(f"unknown pool {self.pool!r}; valid are {POOLS}")
        if self.pool != "mean" and any(e not in GRAPH_ENCODERS for e in self.encoders):
            raise ValueError(
                f"pool={self.pool!r} applies to the graph encoders only, but this config lists "
                f"{self.encoders}; the mlp has no readout to change"
            )
        bad = sorted(set(self.ttt_adapt) - set(TTT_ADAPT_SETS))
        if bad:
            raise ValueError(f"unknown ttt_adapt {bad}; valid are {sorted(TTT_ADAPT_SETS)}")

    def resolved_lrs(self) -> list[float]:
        return list(self.ttt_lrs) if self.ttt_lrs else [self.ttt_lr]

    def hidden_for(self, encoder: str) -> int:
        if self.hidden and encoder in self.hidden:
            return int(self.hidden[encoder])
        return int(DEFAULT_CAPACITY[encoder]["hidden"])

    def architectures_for(self, encoder: str) -> list[tuple[int, int]]:
        if self.architectures and encoder in self.architectures:
            return [(int(d), int(b)) for d, b in self.architectures[encoder]]
        return [(int(DEFAULT_CAPACITY[encoder]["depth"]), 0)]

    def weights_for(self, regime: str) -> list[float]:
        """Under probe/random the trunk never sees the aux loss, so the axis has ONE point.

        Under `meta` it is a real axis, as under `joint`: lambda weights the auxiliary loss at the
        UN-adapted encoder (`meta.MetaConfig.aux_weight`), and lambda = 0 is the pure MTTT
        objective. Hence `TRUNK_SEES_AUX` rather than `== "joint"` -- the old test would have
        collapsed meta's lambda axis to a single point and written one row where three belong.

        Without this, `regimes: [probe, joint]` x `aux_weights: [0.1, 1, 10]` trains the probe trunk
        three times and writes three rows differing only in a field that did not affect them — and
        no reader can tell those apart from three real observations, so every pooled mean
        triple-counts them. 0.0 rather than None because `L_main + 0.0*L_aux` is literally what
        probe trains, so the axis stays continuous with probe at its origin; None is the shape a
        softened `Checkpoint._key` would produce and must never appear in a key.
        """
        return [float(w) for w in self.aux_weights] if regime in TRUNK_SEES_AUX else [0.0]

    def resolved_meta_steps(self) -> int:
        """The inner-loop budget. `None` follows the test-time `steps`, so the default is matched.

        Requires a single `steps` value when it is left to follow, because "the matched condition"
        is not defined against a swept test-time K.
        """
        if self.meta_steps is not None:
            return int(self.meta_steps)
        if len(self.steps) != 1:
            raise ValueError(
                f"meta_steps is unset, so it follows the test-time `steps` -- but this config "
                f"sweeps steps={self.steps}, so there is no single matched budget. Set meta_steps "
                f"explicitly."
            )
        return int(self.steps[0])

    def resolved_meta_lr(self) -> float:
        """The inner-loop rate. `None` follows the test-time rate, for the same reason."""
        if self.meta_lr is not None:
            return float(self.meta_lr)
        lrs = self.resolved_lrs()
        if len(lrs) != 1:
            raise ValueError(
                f"meta_lr is unset, so it follows the test-time rate -- but this config sweeps "
                f"{lrs}. Set meta_lr explicitly."
            )
        return float(lrs[0])

    def meta_config(self, aux_weight: float) -> MetaConfig:
        """The inner loop this run trains with, at one point of the lambda axis."""
        return MetaConfig(
            steps=self.resolved_meta_steps(),
            lr=self.resolved_meta_lr(),
            first_order=bool(self.meta_first_order),
            aux_weight=float(aux_weight),
            warm_start_epochs=int(self.meta_warm_start),
        )

    def checkpoint_path(self) -> str:
        fname = f"{self.name}{'_smoke' if self.smoke else ''}.jsonl"
        if self.results_dir:
            os.makedirs(self.results_dir, exist_ok=True)
            return os.path.join(self.results_dir, fname)
        return results_path(fname)

    def _sibling(self, suffix: str) -> str:
        base = self.checkpoint_path()
        return os.path.join(
            os.path.dirname(base), os.path.basename(base).replace(".jsonl", f"_{suffix}.jsonl")
        )

    def bins_checkpoint_path(self) -> str:
        return self._sibling("bins")

    def curves_checkpoint_path(self) -> str:
        return self._sibling("curves")


def spec_from_dict(cfg: dict) -> SunSpec:
    known = {f.name for f in SunSpec.__dataclass_fields__.values()}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; valid are {sorted(known)}")
    return SunSpec(**cfg)


def spec_from_yaml(path: str) -> SunSpec:
    import yaml

    with open(path) as f:
        return spec_from_dict(yaml.safe_load(f) or {})


def _provenance(spec) -> dict:
    from .harness.provenance import device_kind

    return {
        "featurizer": spec.featurizer,
        "epochs": spec.epochs,
        "patience": spec.patience,
        "instance_cap": spec.instance_cap,
        "device_kind": device_kind(spec.device),
        "main_head_fit": MAIN_HEAD_FITS[bool(spec.refit_main_head)],
    }


def _provenance_guard(ckpt, spec, *, log=print) -> None:
    from .harness.provenance import guard

    guard(
        ckpt.records,
        _provenance(spec),
        path=spec.checkpoint_path(),
        fields=SUN_PROVENANCE_FIELDS,
    )
    # Not in SUN_PROVENANCE_FIELDS (see EVAL_FOLDS): a row without the field was scored on test.
    other = {r.get("eval_fold", "test") for r in ckpt.records if not r.get("skip_reason")}
    if other - {spec.eval_fold}:
        raise ValueError(
            f"{spec.checkpoint_path()} holds rows scored on the {sorted(other)} fold(s); this run "
            f"scores eval_fold={spec.eval_fold!r}. Write to a fresh results directory."
        )
    # Not in SUN_PROVENANCE_FIELDS either (see POOLS): a row without the field was mean-pooled.
    pools = {r.get("pool", "mean") for r in ckpt.records if not r.get("skip_reason")}
    if pools - {spec.pool}:
        raise ValueError(
            f"{spec.checkpoint_path()} holds rows pooled with {sorted(pools)}; this run uses "
            f"pool={spec.pool!r}. Pooling changes the model at identical key fields, so the two "
            f"cannot share a file. Write to a fresh results directory."
        )
    # The meta inner loop, same pattern and same reason (see `SunSpec.meta_steps`). Only meta rows
    # carry these, so the comparison is made over meta rows alone -- a file holding probe and joint
    # rows beside them is not a mix.
    if "meta" in spec.regimes:
        want = (
            spec.resolved_meta_steps(),
            spec.resolved_meta_lr(),
            bool(spec.meta_first_order),
            int(spec.meta_warm_start),
            bool(spec.refit_aux_head),
        )
        have = {
            (
                r.get("meta_steps"),
                r.get("meta_lr"),
                r.get("meta_first_order"),
                # Absent means the default, which is what a pre-2026-11-26 meta row means.
                int(r.get("meta_warm_start", 0)),
                bool(r.get("refit_aux_head", False)),
            )
            for r in ckpt.records
            if r.get("regime") == "meta" and not r.get("skip_reason")
        }
        if have - {want}:
            raise ValueError(
                f"{spec.checkpoint_path()} holds meta rows trained with "
                f"(steps, lr, first_order, warm_start, refit_aux_head) in {sorted(have)}; this "
                f"run uses {want}. Each of those changes the trunk (or, for refit_aux_head, the "
                f"auxiliary head the inner loop descends) at identical key fields, so the two "
                f"Write to a fresh results directory."
            )


# ------------------------------------------------------------------------------ run --
def run_sun(spec: SunSpec, *, log=print) -> list[dict]:
    ckpt = Checkpoint(spec.checkpoint_path(), SUN_KEY_FIELDS)
    bins = Checkpoint(spec.bins_checkpoint_path(), SUN_BIN_KEY_FIELDS)
    curves = (
        Checkpoint(spec.curves_checkpoint_path(), SUN_CURVE_KEY_FIELDS)
        if spec.record_curves
        else None
    )
    _provenance_guard(ckpt, spec, log=log)
    log(f"sun: {spec.name} -> {spec.checkpoint_path()} ({len(ckpt.records)} rows present)")

    for ep_name in spec.endpoints:
        for split in spec.splits:
            for seed in spec.seeds:
                ep = None
                for encoder in spec.encoders:
                    hidden = spec.hidden_for(encoder)
                    # The full compatible head set, SORTED and constant across every architecture,
                    # regime and weight below. Head creation consumes RNG before the main head is
                    # built, so a varying head set gives a different main-head init and therefore a
                    # different trunk -- the bug `joint.py`'s module docstring is about. Sorted
                    # rather than config-ordered so two configs naming the same tasks in a different
                    # order train the same model.
                    compat = {
                        a: registry.compatible(a, encoder, spec.featurizer) for a in spec.aux_tasks
                    }
                    head_names = sorted(a for a, (ok, _) in compat.items() if ok)

                    for depth, bd in spec.architectures_for(encoder):
                        for regime in spec.regimes:
                            for w in spec.weights_for(regime):
                                base = dict(
                                    endpoint=ep_name,
                                    curation=spec.curation,
                                    split=split,
                                    encoder=encoder,
                                    hidden=hidden,
                                    depth=depth,
                                    branch_depth=bd,
                                    regime=regime,
                                    aux_weight=w,
                                    seed=seed,
                                    optimizer=spec.ttt_optimizer,
                                    eval_fold=spec.eval_fold,
                                    meta_steps=(
                                        spec.resolved_meta_steps()
                                        if "meta" in spec.regimes
                                        else None
                                    ),
                                    meta_lr=(
                                        spec.resolved_meta_lr() if "meta" in spec.regimes else None
                                    ),
                                    meta_first_order=bool(spec.meta_first_order),
                                    meta_warm_start=int(spec.meta_warm_start),
                                    refit_aux_head=bool(spec.refit_aux_head),
                                    pool=spec.pool,
                                    **_provenance(spec),
                                )
                                # Incompatible cells, and joint cells for tasks that cannot be a
                                # joint objective, are recorded once here rather than inside the
                                # trunk loop -- a skip is a property of the task, not of the trunk.
                                for aux, (ok, why) in sorted(compat.items()):
                                    reason = why if not ok else _joint_skip(aux, regime)
                                    if not reason:
                                        continue
                                    for arm, k, lr, adapt in _ttt_cells(spec):
                                        d = {
                                            **base,
                                            "aux": aux,
                                            "arm": arm,
                                            "steps": k,
                                            "lr": lr,
                                            "ttt_adapt": adapt,
                                            "tier": None,
                                        }
                                        if not ckpt.has(*_key(d)):
                                            ckpt.append(sun_record(d, skip_reason=reason))

                                groups = groups_for(spec, regime, head_names)
                                for objective in groups:
                                    if not objective:
                                        continue
                                    pending = [
                                        (a, arm, k, lr, adapt)
                                        for a in objective
                                        for arm, k, lr, adapt in _ttt_cells(spec)
                                        if not ckpt.has(
                                            *_key(
                                                {
                                                    **base,
                                                    "aux": a,
                                                    "arm": arm,
                                                    "steps": k,
                                                    "lr": lr,
                                                    "ttt_adapt": adapt,
                                                }
                                            )
                                        )
                                    ]
                                    if not pending:
                                        continue
                                    if ep is None:
                                        ep = load_endpoint(
                                            ep_name,
                                            split=split,
                                            seed=seed,
                                            featurizer=spec.featurizer,
                                            curation=spec.curation,
                                        )
                                        log(
                                            f"  {ep_name}/{split}/seed{seed}: "
                                            f"{len(ep.test)} test molecules"
                                        )
                                    _run_trunk(
                                        spec,
                                        ep,
                                        base,
                                        head_names,
                                        objective,
                                        pending,
                                        ckpt,
                                        bins,
                                        curves,
                                        log,
                                    )
    return ckpt.records


def _key(d: dict) -> tuple:
    return tuple(d[k] for k in SUN_KEY_FIELDS)


def _ttt_cells(spec) -> list[tuple]:
    """Every (arm, K, lr, ttt_adapt) measured on one trunk, in ONE place.

    The skip loop and the `pending` list have to agree exactly on this product; when they were two
    separate comprehensions, adding an axis to one and not the other would have written a skip row
    under a key the runner then treated as pending.
    """
    return [
        (arm, k, lr, adapt)
        for arm in spec.arms
        for k in spec.steps
        for lr in spec.resolved_lrs()
        for adapt in spec.ttt_adapt
    ]


def groups_for(spec, regime: str, head_names: list[str]) -> list[list[str]]:
    """The objective groups one trunk is trained for, per regime.

    Under a regime where the aux loss shapes the trunk (`joint`, `meta`) there is one trunk per
    objective; under `probe`/`random` one trunk serves them all, and that sharing is what makes the
    ladder a comparison rather than a set of unrelated runs. Mirrors `runner.py`'s `groups`.

    Extracted from `_run_cells` so the regime-dependence is testable on its own: this is one of the
    three places where `== "joint"` was the positive test, and a new regime landing on the probe
    branch here would make two `meta` rows literally the same model.
    """
    runnable = [a for a in head_names if not _joint_skip(a, regime)]
    return [[a] for a in runnable] if regime in TRUNK_SEES_AUX else [runnable]


def _joint_skip(aux: str, regime: str) -> str:
    """`oracle_residual` is incoherent as a joint objective, and silence would hide that.

    Its target is a zero placeholder until `prepare()` runs after training (`needs_trained_model`),
    so a jointly-trained trunk would be shaped by an aux loss against zeros and the head then
    ridge-refit to the real residual — neither the probe arm nor the joint arm. `oracle_label` is
    the ceiling control that IS coherent here.
    """
    if regime in TRUNK_SEES_AUX and getattr(registry.spec(aux), "needs_trained_model", False):
        return "needs_trained_model: target is a placeholder during training, so it cannot be a joint objective"
    return ""


def _run_trunk(spec, ep, base, head_names, objective, pending, ckpt, bins, curves, log) -> None:
    encoder, seed = base["encoder"], base["seed"]
    regime, weight = base["regime"], base["aux_weight"]
    tasks = [registry.get(a).fit(ep, encoder) for a in head_names]
    # What `train_model` receives is the OBJECTIVE list, and under probe it must still be the full
    # task list: `joint=False` means no aux loss reaches the trunk, but the list is also what
    # `fit_aux_heads` iterates, so passing [] leaves every aux head at its random init. An
    # uncalibrated head reports ~0 alignment for every task (docs/01 §2) -- measured here as
    # clogp -0.0030 against null_random -0.0071, indistinguishable -- which would silently turn the
    # probe arm into a null and inflate every joint-vs-probe comparison. `joint.py` passes [] on
    # purpose because it only needs the MAE; this driver needs the heads.
    obj = [t for t in tasks if t.name in set(objective)] if regime in TRUNK_SEES_AUX else tasks

    t0 = time.time()
    model = build_model(
        encoder,
        tasks,
        in_dim=ep.n_features,
        hidden=base["hidden"],
        depth=base["depth"],
        branch_depth=base["branch_depth"],
        seed=seed,
        pool=base["pool"],
    )
    cfg = TrainConfig(
        device=spec.device,
        seed=seed,
        aux_head_regime=regime,
        aux_weight=weight,
        epochs=spec.epochs,
        patience=spec.patience,
        refit_main_head=bool(spec.refit_main_head),
        refit_aux_head=bool(spec.refit_aux_head),
        meta=spec.meta_config(weight) if regime == "meta" else None,
    )
    res = train_model(ep, model, obj, encoder=encoder, cfg=cfg)
    res.aux_fit.update(finalize_aux_tasks(model, tasks, ep, cfg, encoder))
    train_secs = time.time() - t0
    log(
        f"    {encoder} d{base['depth']}b{base['branch_depth']} {regime} w{weight} "
        f"[{','.join(objective)}]: test MAE {res.test['mae']:.4f} "
        f"(ep {res.best_epoch}/{len(res.history)}, {train_secs:.0f}s)"
    )

    scores = {
        "val_mae": res.val["mae"],
        "test_mae": res.test["mae"],
        "best_epoch": res.best_epoch,
        "n_epochs": len(res.history),
    }
    geom = {
        "n_trunk_params": model.n_trunk_params,
        "n_branch_params": sum(p.numel() for p in model.head_params(None)),
    }

    # Curves BEFORE the measurement loop, so a trunk whose every TTT cell errors still leaves its
    # training record. Guarded on epoch 0 because a resume needing one more (arm, K) retrains this
    # same trunk, and re-appending would duplicate the whole curve.
    if curves is not None and res.history:
        cdims = {**base, "aux": objective[0] if regime in TRUNK_SEES_AUX else ""}
        floor_val = float("nan")
        if regime in TRUNK_SEES_AUX and obj:
            floor_val = obj[0].trivial_floor(ep, "val").value
        if not curves.has(*(tuple(cdims[k] for k in SUN_CURVE_KEY_FIELDS[:-1]) + (0,))):
            for row in res.history:
                curves.append(
                    curve_record(cdims, row, best_epoch=res.best_epoch, aux_floor_val=floor_val)
                )

    ctx = build_context(model, ep, encoder, spec.device)
    summary = ep.summary()
    fold_sim = {
        "test_mean_sim": summary.get("test_mean_sim"),
        "val_mean_sim": summary.get("val_mean_sim"),
    }

    scored = ep.idx(spec.eval_fold)
    rows = eval_rows(scored, spec.instance_cap)
    fold = {
        "n_test_fold": len(scored),
        "n_eval": len(rows),
        "test_fold_sha": ep.fold_sha(spec.eval_fold),
    }
    if spec.instance_cap is None and fold["n_eval"] != fold["n_test_fold"]:
        raise AssertionError(f"uncapped run scored {fold['n_eval']} of {fold['n_test_fold']}")

    # A joint trunk speaks ONLY for its own objective: the other heads never entered the objective,
    # so measuring them here would report alignment against an uncalibrated head, which docs/01 §2
    # shows reads ~0 for every task regardless of the task.
    speaks_for = set(objective)
    for task in tasks:
        if task.name not in speaks_for:
            continue
        todo = [(arm, k, lr, adapt) for a, arm, k, lr, adapt in pending if a == task.name]
        if not todo:
            continue
        fit = res.aux_fit.get(task.name, {})
        by_row = {}
        with eval_mode(model):
            for i in rows:
                rec = sample_alignment(model, task, ep, int(i), encoder, spec.device)
                rec["row"] = int(i)
                by_row[int(i)] = rec

        ts = target_stats(task, ep, ctx)
        shift = {
            "target_shift": ts.get("target_shift"),
            "target_shift_abs": ts.get("target_shift_abs"),
            **fold_sim,
        }
        cls = registry.spec(task.name)
        for arm, k, lr, adapt in todo:
            d = {
                **base,
                **geom,
                "aux": task.name,
                "arm": arm,
                "steps": k,
                "lr": lr,
                "ttt_adapt": adapt,
                "tier": cls.tier,
            }
            t1 = time.time()
            try:
                m = _measure_ttt(
                    model,
                    task,
                    ep,
                    rows,
                    encoder,
                    arm,
                    k,
                    lr,
                    spec,
                    by_row,
                    fit,
                    shift,
                    adapt_aux_head=TTT_ADAPT_SETS[adapt],
                )
            except Exception as exc:
                log(f"      {task.name} {arm} K={k} {adapt}: {type(exc).__name__}: {exc}")
                ckpt.append(sun_record(d, skip_reason=f"error: {type(exc).__name__}: {exc}"))
                continue
            m["secs"] = time.time() - t1
            # The training-time aux fit belongs on the row: `aux_informative_val` is what says the
            # aux task generalized rather than being memorized on the train fold.
            m.update(scores)
            m.update(fold)
            m.update({k: fit[k] for k in SUN_AUX_FIT_FIELDS if k in fit})
            ckpt.append(sun_record(d, m))
            for row in m.get("_bins") or []:
                if bins is not None:
                    bins.append(sun_bin_record(d, row))
