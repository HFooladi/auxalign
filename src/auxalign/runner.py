# Structure ported from ../focalign/focalign/runner.py @ 2026-08-02 (RunSpec + Checkpoint-driven
# loop + spec_from_yaml). Divergence: focalign's DataSource protocol is unnecessary here — the
# endpoint registry in data/loaders.py already plays that role — and the loop axis is
# (endpoint x split x encoder x hidden x featurizer x aux x regime x seed) rather than
# (unit x seed x k x method).
"""The sweep runner. **An experiment is a config, not a new script.**

One cell = train a model on the main task, bring its aux head to the configured regime, and measure
levels (a) and (b). Cells are independent and each is checkpointed on completion, so an interrupted
overnight sweep resumes exactly where it stopped and a completed one re-runs in zero work.

Two things the loop is careful about:

* **Model reuse across aux tasks.** For a fixed (endpoint, split, encoder, hidden, seed) the trunk
  is trained *once* and reused for every aux task, because the trunk must be identical across the
  ladder for the comparison to mean anything — retraining per aux task would let optimizer noise
  masquerade as a task-ranking difference. Only the `joint` regime, where the aux loss shapes the
  trunk, trains per task.
* **Skips are recorded.** An incompatible (encoder, aux) pair writes a row with `skip_reason`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .auxtasks import registry
from .data.loaders import load_endpoint
from .harness import Checkpoint, alignment_record, results_path
from .harness.records import KEY_FIELDS, TRUNK_SEES_AUX
from .measure.alignment import batch_alignment, probe_samples, summarize
from .measure.decompose import decompose_alignment
from .models.model import build_model
from .models.trunks import DEFAULT_CAPACITY
from .stats.clustered import fold_significance
from .train import TrainConfig, fit_aux_heads, train_model


@dataclass
class RunSpec:
    """A sweep, fully described. Serialized from YAML by :func:`spec_from_yaml`."""

    name: str = "sweep"
    endpoints: list[str] = field(default_factory=lambda: ["aqsoldb"])
    # A list, not a scalar, so a raw-vs-curated sensitivity sweep is one config rather than two.
    curations: list[str] = field(default_factory=lambda: ["v1"])
    splits: list[str] = field(default_factory=lambda: ["random", "scaffold", "umap", "mw"])
    encoders: list[str] = field(default_factory=lambda: ["mlp", "dmpnn"])
    aux_tasks: list[str] = field(default_factory=list)  # empty -> the whole registry
    regimes: list[str] = field(default_factory=lambda: ["probe"])
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    featurizer: str = "morgan"
    hidden: dict | None = None  # per-encoder override; None -> DEFAULT_CAPACITY

    epochs: int = 60
    patience: int = 12
    batch_size: int = 64
    lr: float = 1e-3
    device: str = "cpu"
    cap: int = 512  # per-sample probe cap
    batch_chunk: int = 128
    n_boot: int = 2000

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

    def resolved_aux(self) -> list[str]:
        return list(self.aux_tasks) if self.aux_tasks else registry.available()


def spec_from_dict(cfg: dict) -> RunSpec:
    known = {f.name for f in RunSpec.__dataclass_fields__.values()}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; valid keys are {sorted(known)}")
    return RunSpec(**cfg)


def spec_from_yaml(path: str) -> RunSpec:
    import yaml

    with open(path) as f:
        return spec_from_dict(yaml.safe_load(f) or {})


def _apply_smoke(spec: RunSpec) -> RunSpec:
    """Shrink a spec to a fast end-to-end check that writes to its own file.

    Always the first thing to run when touching a sweep (focalign's rule). It exercises every code
    path — both encoders, a scalar and a non-scalar aux, a skip — at negligible cost.
    """
    spec.endpoints = ["synthetic"]
    # `synthetic` is pinned to raw in the loader anyway; being explicit keeps the smoke path off the
    # RDKit standardizer entirely, so a smoke run stays bitwise stable across curation changes.
    spec.curations = ["raw"]
    spec.splits = ["mw"]
    spec.seeds = [0]
    spec.aux_tasks = spec.aux_tasks or ["clogp", "ecfp1024", "mask_atom", "null_random"]
    spec.epochs = 5
    spec.patience = 5
    spec.cap = 24
    spec.n_boot = 200
    return spec


def _measure_cell(model, task, endpoint, encoder: str, spec: RunSpec, aux_fit: dict) -> dict:
    """Levels (a) and (b) plus the clustered statistics, for one (model, aux task) pair."""
    recs = probe_samples(model, task, endpoint, encoder, spec.device, cap=spec.cap)
    s = summarize(recs)
    d = decompose_alignment(recs)
    clusters = [r["scaffold"] for r in recs]
    sig = fold_significance([r["cos_full"] for r in recs], clusters, n_boot=spec.n_boot)
    agg = batch_alignment(
        model,
        task,
        endpoint,
        np.array([r["row"] for r in recs]),
        encoder,
        spec.device,
        chunk=spec.batch_chunk,
    )

    return {
        **{
            k: s.get(k)
            for k in (
                "n",
                "mean_cosine",
                "median_cosine",
                "frac_positive",
                "mean_g",
                "mean_h",
                "rho_sign",
                "mean_gate",
                "frac_gate_positive",
            )
        },
        "n_scaffolds": len(set(clusters)),
        "cos_batch": agg["cos_batch"],
        "ci_lo": sig["ci_lo"],
        "ci_hi": sig["ci_hi"],
        "p_cluster": sig["p_cluster"],
        "p_naive": sig["p_naive"],
        "label": sig["label"],
        "icc": sig["icc"],
        "ess": sig["ess"],
        **{
            k: d.get(k)
            for k in (
                "bias_term",
                "instance_term",
                "sign_term",
                "geom_term",
                "recon_err",
                "recon_err_h",
                "decomp_exact",
                "frac_resid_unstable",
            )
        },
        "aux_loss_test": aux_fit.get("aux_loss_test"),
        "aux_floor": aux_fit.get("aux_floor"),
        "aux_informative": aux_fit.get("aux_informative"),
        "aux_fit": aux_fit.get("fit"),
        # `ridge_fit_selected` has always computed this and the record has always discarded it,
        # which is why the Phase-1 file cannot separate a cross-task spread in `h` from a
        # cross-task spread in the validation-selected ridge (Phase 0 §5). Additive, so rows
        # already on disk keep their schema and the checkpoint still dedups on KEY_FIELDS.
        "head_alpha": aux_fit.get("head_alpha"),
        "n_trunk_params": model.n_trunk_params,
    }


def run(spec: RunSpec, *, log=print) -> list[dict]:
    """Execute a sweep. Returns every record, including ones loaded from a previous run."""
    if spec.smoke:
        spec = _apply_smoke(spec)

    ckpt = Checkpoint(spec.checkpoint_path(), KEY_FIELDS)
    aux_names = spec.resolved_aux()
    log(f"[{spec.name}] {spec.checkpoint_path()}")
    log(
        f"  {len(spec.endpoints)} endpoints x {len(spec.splits)} splits x {len(spec.encoders)} "
        f"encoders x {len(aux_names)} aux x {len(spec.regimes)} regimes x {len(spec.seeds)} seeds"
    )
    log(f"  {len(ckpt.records)} cells already done")

    for curation in spec.curations:
        for endpoint_name in spec.endpoints:
            for split in spec.splits:
                for seed in spec.seeds:
                    # Lazy load, keyed on (curation, endpoint, split, seed): the molecule set
                    # differs between curations, so an Endpoint cannot be reused across them.
                    ep = None
                    for encoder in spec.encoders:
                        hidden = spec.hidden_for(encoder)
                        for regime in spec.regimes:
                            # Which aux tasks still need running for this trunk?
                            todo, skipped = [], []
                            for aux in aux_names:
                                key = (
                                    endpoint_name,
                                    curation,
                                    split,
                                    encoder,
                                    hidden,
                                    spec.featurizer,
                                    aux,
                                    regime,
                                    seed,
                                )
                                if ckpt.has(*key):
                                    continue
                                ok, why = registry.compatible(aux, encoder, spec.featurizer)
                                (todo if ok else skipped).append((aux, why))

                            for aux, why in skipped:
                                cls = registry.spec(aux)
                                ckpt.append(
                                    alignment_record(
                                        {
                                            "endpoint": endpoint_name,
                                            "curation": curation,
                                            "split": split,
                                            "encoder": encoder,
                                            "hidden": hidden,
                                            "featurizer": spec.featurizer,
                                            "aux": aux,
                                            "regime": regime,
                                            "seed": seed,
                                            "tier": cls.tier,
                                            "modality": cls.modality,
                                            "target_kind": cls.target_kind,
                                            "scalar_mse": cls.scalar_mse,
                                            "needs_head": cls.needs_head,
                                        },
                                        skip_reason=why,
                                    )
                                )
                            if not todo:
                                continue

                            if ep is None:
                                ep = load_endpoint(
                                    endpoint_name,
                                    split=split,
                                    seed=seed,
                                    featurizer=spec.featurizer,
                                    curation=curation,
                                )
                                s = ep.summary()
                                log(
                                    f"  {endpoint_name}[{curation}]/{split}/seed{seed}: "
                                    f"{s['n_test']} test mols, sim {s['test_mean_sim']:.3f}"
                                )

                            _run_trunk(spec, ep, encoder, hidden, regime, seed, todo, ckpt, log)

    return ckpt.records


def _run_trunk(spec, ep, encoder, hidden, regime, seed, todo, ckpt, log) -> None:
    """Train one trunk and measure every pending aux task against it.

    Under `random`/`probe` the trunk is main-task-only, so all aux tasks share it — that shared trunk
    is what makes the ladder a comparison rather than a set of unrelated runs. Under `joint` the aux
    loss shapes the trunk, so each task needs its own.
    """
    aux_names = [a for a, _ in todo]
    tasks = [registry.get(a).fit(ep, encoder) for a in aux_names]

    def _cfg(s=seed):
        return TrainConfig(
            device=spec.device,
            seed=s,
            aux_head_regime=regime,
            epochs=spec.epochs,
            patience=spec.patience,
            batch_size=spec.batch_size,
            lr=spec.lr,
        )

    # One trunk per objective where the aux loss shapes the trunk, one shared trunk otherwise.
    # `sun.groups_for` is the same decision for the sun driver; see `TRUNK_SEES_AUX`.
    if regime in TRUNK_SEES_AUX:
        groups = [([t], [n]) for t, n in zip(tasks, aux_names, strict=True)]
    else:
        groups = [(tasks, aux_names)]

    for group_tasks, group_names in groups:
        t0 = time.time()
        model = build_model(encoder, group_tasks, in_dim=ep.n_features, hidden=hidden, seed=seed)
        res = train_model(ep, model, group_tasks, encoder=encoder, cfg=_cfg())
        train_secs = time.time() - t0

        # Post-training hooks. Two kinds of task need the trained model before they can be
        # measured: `oracle_residual` (its target IS the model's error) and `feat_stat_match` (its
        # reference is the train-fold embedding distribution). Both are handled through the same
        # `prepare` hook rather than by name.
        for t in group_tasks:
            t.prepare(model, ep, encoder, spec.device)
            if hasattr(t, "capture_reference"):
                t.capture_reference(model, ep, spec.device)

        if regime == "random":
            # Aux heads stay at initialization, but the *fit report* is still needed so the floor
            # and aux_informative columns are populated for this arm too.
            from .train import _aux_loss_report

            res.aux_fit = {
                t.name: {"fit": "random", **_aux_loss_report(model, t, ep, _cfg(), encoder)}
                for t in group_tasks
            }
        elif regime == "probe":
            res.aux_fit = fit_aux_heads(model, group_tasks, ep, _cfg(), encoder)

        for task, aux in zip(group_tasks, group_names, strict=True):
            t1 = time.time()
            cls = registry.spec(aux)
            dims = {
                "endpoint": ep.name,
                "curation": ep.curation,
                "split": ep.split,
                "encoder": encoder,
                "hidden": hidden,
                "featurizer": ep.featurizer,
                "aux": aux,
                "regime": regime,
                "seed": seed,
                "tier": cls.tier,
                "modality": cls.modality,
                "target_kind": cls.target_kind,
                "scalar_mse": cls.scalar_mse,
                "needs_head": cls.needs_head,
            }
            try:
                m = _measure_cell(model, task, ep, encoder, spec, res.aux_fit.get(aux, {}))
            except Exception as exc:  # a broken cell must not kill an overnight sweep
                log(f"    {aux:<16s} ERROR {type(exc).__name__}: {exc}")
                ckpt.append(
                    alignment_record(dims, skip_reason=f"error: {type(exc).__name__}: {exc}")
                )
                continue
            m.update(
                test_mae=res.test["mae"],
                test_rae=res.test["rae"],
                test_mean_sim=ep.summary().get("test_mean_sim"),
                secs=train_secs / len(group_names) + (time.time() - t1),
            )
            ckpt.append(alignment_record(dims, m))
            log(
                f"    {aux:<16s} cos={m['mean_cosine']:+.4f} h={m['mean_h']:+.4f} "
                f"rho={m['rho_sign']:+.4f} batch={m['cos_batch']:+.4f} "
                f"[{m['label']}] info={m['aux_informative']}"
            )
