"""The multi-task control: is test-time adaptation doing anything joint training does not?

The objection every TTT result faces. If descending a cLogP loss at test time lowers error, the
cheap alternative is to put that loss in the training objective and pay nothing at inference. The
project could not answer it — every record was `regime=probe` — and answering it needs its own file.

**Why not a column on the Phase-3 records.** It was tried. `joint_mae` was added to the TTT record
and produced zero rows: the cells it would have filled already existed under the same dedup key, so
the checkpoint correctly skipped them and the baseline never ran. Forcing it would have meant
invalidating and recomputing 6696 TTT cells — including the CUDA-nondeterministic graph-encoder ones,
which would have silently shifted numbers already reported. This is a *training-time* measurement,
not a TTT cell, and the repo's rule is that differently-shaped records go to different files.

**What makes the comparison paired**, and a trap that broke it on the first attempt. All three
numbers are scored on the same molecules: `capped_rows` reproduces Phase 3's subsample exactly, so
`probe_mae` here must equal `base_mae` there.

It did not — 0 of 240 cells matched — because `build_model` created the aux heads **before**
`AuxAlignModel.__init__` created `main_head`, and creating a head consumes RNG. The main head's
initialization therefore depended on *which aux tasks were in the list*, the trunk is trained
jointly with that head, and a "main-task-only" model was not reproducible across task lists.

**Fixed 2026-08-18 in `build_model`**, which now builds the main head immediately after the trunk
and before any auxiliary head. Trunk, main head and test MAE are now bitwise identical across the
Phase-2 (30 heads), Phase-3 (6) and joint (6) task lists at the same seed, so `probe_mae` here
equals `base_mae` there by construction rather than by arrangement.

The workaround below predates that fix and is now inert: holding `head_tasks` constant no longer
affects anything, because nothing downstream depends on the head set. It is kept because varying
only the **objective** is the clearer way to express the contrast — every model is built with the
same heads, and what separates probe from joint is which tasks reach `train_model`, none for probe
and exactly one for joint.

Note what the unfixed version cost: `head_tasks` below defaults to the Phase-3 *spec* default, not
the per-endpoint lists the v1 sweep actually ran, so the arrangement did not in fact hold — across
480 v1 cells `probe_mae` matched `base_mae` exactly 0 times, differing by a mean of 0.019 and a max
of 0.167. Any claim of a shared baseline needs the re-run, not this workaround.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from .auxtasks import registry
from .data.curate import CURATION_DEFAULT
from .data.loaders import load_endpoint
from .harness import Checkpoint, results_path
from .models.model import build_model
from .models.trunks import DEFAULT_CAPACITY
from .train import TrainConfig, predict, train_model

JOINT_KEY_FIELDS = [
    "endpoint",
    "curation",
    "split",
    "encoder",
    "hidden",
    "aux",
    "seed",
    "aux_weight",
]

JOINT_MEASURE_FIELDS = [
    "n",
    "probe_mae",  # trunk trained on the main task alone — must equal Phase 3's base_mae
    "joint_mae",  # trunk trained on L_main + w*L_aux
    "joint_delta_mae",  # joint - probe; negative = multi-task training helped
    "probe_test_mae_full",  # on the whole test fold, for context
    "joint_test_mae_full",
    "secs",
]

# Phase 3's subsample, reproduced exactly. Same constant, same call, same order.
MEASURE_SEED = 12345


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (np.floating, np.integer)):
        return _clean(v.item())
    return v


JOINT_PROVENANCE_FIELDS = ["epochs", "patience", "instance_cap", "device_kind"]


def _joint_provenance(spec) -> dict:
    """Settings that change the numbers without being key fields. See `harness/provenance.py`."""
    from .harness.provenance import device_kind

    return {
        "epochs": spec.epochs,
        "patience": spec.patience,
        "instance_cap": spec.instance_cap,
        "device_kind": device_kind(spec.device),
    }


def _joint_provenance_guard(ckpt, spec) -> None:
    from .harness.provenance import guard

    guard(
        ckpt.records,
        _joint_provenance(spec),
        path=spec.checkpoint_path(),
        fields=JOINT_PROVENANCE_FIELDS,
    )


def joint_record(dims: dict, measures: dict | None = None, *, skip_reason: str = "") -> dict:
    measures = measures or {}
    rec = {k: _clean(dims.get(k)) for k in JOINT_KEY_FIELDS}
    for k in JOINT_PROVENANCE_FIELDS:
        rec[k] = _clean(dims.get(k))
    for k in JOINT_MEASURE_FIELDS:
        rec[k] = _clean(measures.get(k, float("nan")))
    rec["skip_reason"] = skip_reason
    return rec


@dataclass
class JointSpec:
    name: str = "joint_baseline"
    endpoints: list[str] = field(default_factory=lambda: ["aqsoldb"])
    splits: list[str] = field(default_factory=lambda: ["scaffold", "umap", "mw", "logp"])
    encoders: list[str] = field(default_factory=lambda: ["mlp", "dmpnn"])
    aux_tasks: list[str] = field(default_factory=lambda: ["clogp", "atom_count"])
    # The head set every model is built with — NOT the training objective. Must match the Phase-3
    # sweep's `aux_tasks` or `probe_mae` will not equal its `base_mae`: head creation consumes RNG
    # before the main head is built, so a different list gives a different main-head init and a
    # different trunk. See the module docstring.
    head_tasks: list[str] = field(
        default_factory=lambda: [
            "clogp",
            "atom_count",
            "denoise_feat",
            "feat_stat_match",
            "null_random",
            "oracle_residual",
        ]
    )
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    featurizer: str = "morgan"
    curation: str = CURATION_DEFAULT
    hidden: dict | None = None
    aux_weights: list[float] = field(default_factory=lambda: [1.0])
    instance_cap: int = 256
    epochs: int = 60
    patience: int = 12
    device: str = "cpu"
    results_dir: str | None = None
    smoke: bool = False

    def hidden_for(self, encoder: str) -> int:
        if self.hidden and encoder in self.hidden:
            return int(self.hidden[encoder])
        return int(DEFAULT_CAPACITY[encoder]["hidden"])

    def checkpoint_path(self) -> str:
        fname = f"{self.name}{'_smoke' if self.smoke else ''}.jsonl"
        if self.results_dir:
            import os

            os.makedirs(self.results_dir, exist_ok=True)
            return os.path.join(self.results_dir, fname)
        return results_path(fname)


def spec_from_yaml(path: str) -> JointSpec:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    known = {f.name for f in JointSpec.__dataclass_fields__.values()}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; valid are {sorted(known)}")
    return JointSpec(**cfg)


def capped_rows(endpoint, instance_cap: int) -> np.ndarray:
    """The molecules Phase 3 adapted, reproduced bit-for-bit.

    Copied deliberately rather than imported: if Phase 3's subsampling ever changes, this must fail
    the consistency check loudly rather than follow it silently into a different molecule set.
    """
    rows = np.asarray(endpoint.test, dtype=int)
    if len(rows) > instance_cap:
        rows = np.sort(
            np.random.default_rng(MEASURE_SEED).choice(rows, instance_cap, replace=False)
        )
    return rows


def _mae_on_rows(model, ep, encoder: str, device: str, rows) -> tuple[float, float]:
    """(MAE on `rows`, MAE on the whole test fold), both in the endpoint's raw units."""
    pred = ep.inverse_y(predict(model, ep, "test", encoder, device))
    true = ep.inverse_y(ep.y[ep.test])
    pos = {int(r): i for i, r in enumerate(np.asarray(ep.test, dtype=int))}
    sel = [pos[int(r)] for r in rows]
    return float(np.abs(pred[sel] - true[sel]).mean()), float(np.abs(pred - true).mean())


def _head_set(spec, ep, encoder: str):
    """Freshly-fitted instances of every head the model should carry, in a fixed order.

    Order and membership both matter: head creation consumes RNG before `main_head` is built, so a
    different list — or a different order — gives a different main-head init and a different trunk.
    Incompatible tasks are dropped here exactly as the Phase-3 sweep drops them, so the two runs
    build the same heads on the same encoder.
    """
    return [
        registry.get(t).fit(ep, encoder)
        for t in spec.head_tasks
        if registry.compatible(t, encoder, spec.featurizer)[0]
    ]


def _train(ep, encoder, hidden, seed, head_tasks, objective_tasks, regime, weight, spec):
    """Build with `head_tasks`, train against `objective_tasks`.

    The two lists are deliberately separate. Holding the head set constant keeps the main-head
    initialization — and therefore the trunk trajectory — identical between the probe and joint arms
    and identical to Phase 3's, so the three MAEs are comparable. Passing `[]` as the objective under
    `joint` adds no aux loss, which is exactly main-task-only training.
    """
    model = build_model(encoder, head_tasks, in_dim=ep.n_features, hidden=hidden, seed=seed)
    cfg = TrainConfig(
        device=spec.device,
        seed=seed,
        aux_head_regime=regime,
        aux_weight=weight,
        epochs=spec.epochs,
        patience=spec.patience,
    )
    train_model(ep, model, objective_tasks, encoder=encoder, cfg=cfg)
    return model


def run_joint(spec: JointSpec, *, log=print) -> list[dict]:
    if spec.smoke:
        spec.endpoints, spec.splits, spec.seeds = ["synthetic"], ["mw"], [0]
        spec.encoders, spec.aux_tasks = ["mlp"], ["clogp"]
        spec.epochs, spec.patience, spec.instance_cap = 4, 4, 16

    ckpt = Checkpoint(spec.checkpoint_path(), JOINT_KEY_FIELDS)
    _joint_provenance_guard(ckpt, spec)
    log(f"[{spec.name}] {spec.checkpoint_path()}")
    log(f"  {len(ckpt.records)} cells already done")

    for ep_name in spec.endpoints:
        for split in spec.splits:
            for seed in spec.seeds:
                ep = None
                for encoder in spec.encoders:
                    hidden = spec.hidden_for(encoder)
                    for aux in spec.aux_tasks:
                        for w in spec.aux_weights:
                            key = (
                                ep_name,
                                spec.curation,
                                split,
                                encoder,
                                hidden,
                                aux,
                                seed,
                                w,
                            )
                            if ckpt.has(*key):
                                continue
                            ok, why = registry.compatible(aux, encoder, spec.featurizer)
                            dims = dict(zip(JOINT_KEY_FIELDS, key, strict=True))
                            dims.update(_joint_provenance(spec))
                            if not ok:
                                ckpt.append(joint_record(dims, skip_reason=why))
                                continue
                            if ep is None:
                                ep = load_endpoint(
                                    ep_name,
                                    split=split,
                                    seed=seed,
                                    featurizer=spec.featurizer,
                                    curation=spec.curation,
                                )
                            rows = capped_rows(ep, spec.instance_cap)
                            t0 = time.time()
                            try:
                                # Probe: the full head set, NO aux loss on the trunk objective.
                                # That is exactly Phase 3's `base_mae` model.
                                heads_p = _head_set(spec, ep, encoder)
                                probe = _train(
                                    ep, encoder, hidden, seed, heads_p, [], "probe", w, spec
                                )
                                p_rows, p_full = _mae_on_rows(probe, ep, encoder, spec.device, rows)

                                # Joint: the same head set, exactly one aux loss. Holding the heads
                                # fixed is what keeps the two trunks comparable — see the module
                                # docstring on build_model's RNG ordering.
                                heads_j = _head_set(spec, ep, encoder)
                                one = [t for t in heads_j if t.name == aux]
                                joint = _train(
                                    ep, encoder, hidden, seed, heads_j, one, "joint", w, spec
                                )
                                j_rows, j_full = _mae_on_rows(joint, ep, encoder, spec.device, rows)
                            except Exception as exc:
                                log(f"    {aux} ERROR {type(exc).__name__}: {exc}")
                                ckpt.append(
                                    joint_record(
                                        dims, skip_reason=f"error: {type(exc).__name__}: {exc}"
                                    )
                                )
                                continue
                            ckpt.append(
                                joint_record(
                                    dims,
                                    {
                                        "n": int(len(rows)),
                                        "probe_mae": p_rows,
                                        "joint_mae": j_rows,
                                        "joint_delta_mae": j_rows - p_rows,
                                        "probe_test_mae_full": p_full,
                                        "joint_test_mae_full": j_full,
                                        "secs": time.time() - t0,
                                    },
                                )
                            )
                            log(
                                f"    {ep_name}/{split}/{encoder}/s{seed} {aux:<12s} "
                                f"probe={p_rows:.4f} joint={j_rows:.4f} "
                                f"delta={j_rows - p_rows:+.4f}"
                            )
    return ckpt.records


def consistency_report(joint_records, ttt_records, *, atol: float = 1e-6) -> dict:
    """Does `probe_mae` here equal `base_mae` in the Phase-3 file, cell for cell?

    The precondition for comparing the two files at all. A mismatch means the molecule sets differ,
    and every joint-vs-TTT number computed across them would be comparing different test sets.

    Graph-encoder cells are reported separately: `index_select`/`index_add_` are CUDA-nondeterministic
    (`CLAUDE.md`), so their trunks are not reproducible from the seed and an exact match is not
    expected there. The MLP cells are the ones that must agree.
    """
    base = {}
    for r in ttt_records:
        if r.get("skip_reason") or r.get("base_mae") is None:
            continue
        base[(r["endpoint"], r["split"], r["encoder"], r["hidden"], r["aux"], r["seed"])] = r[
            "base_mae"
        ]
    out = {"matched": 0, "mismatched_mlp": [], "mismatched_graph": 0, "unmatched": 0}
    for r in joint_records:
        if r.get("skip_reason") or r.get("probe_mae") is None:
            continue
        k = (r["endpoint"], r["split"], r["encoder"], r["hidden"], r["aux"], r["seed"])
        if k not in base:
            out["unmatched"] += 1
            continue
        if abs(base[k] - r["probe_mae"]) <= atol:
            out["matched"] += 1
        elif r["encoder"] == "mlp":
            out["mismatched_mlp"].append((k, base[k], r["probe_mae"]))
        else:
            out["mismatched_graph"] += 1
    return out
