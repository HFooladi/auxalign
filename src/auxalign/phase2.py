"""Phase 2 — the design law: can an aux task be ranked *before* it is run?

Phase 1 measured the ladder; this measures the ladder **and every a-priori predictor of it on the
same cell**, so `Spearman(score, |cos|)` is a paired comparison rather than two runs joined by hand.

Three things distinguish these records from Phase 1's, and each is why this is a new file rather
than new columns on the old one:

* **The predictors.** `h_euclid`, `h_rep`, `h_closed`, `corr_train_*`, `partial_corr_train`,
  `target_shift` — see `measure/design.py`.
* **`head_alpha` and `head_alpha_mode`.** Phase 0 §5 measured alignment as strongly monotone in the
  aux head's ridge, and α is validation-selected per cell, so a cross-task `h` spread could be a
  ridge artifact. `train.py` has always computed `head_alpha`; the Phase-1 runner dropped it before
  writing. Here it is recorded, and `head_alpha_mode="fixed"` re-measures every scalar task at one
  shared α so target geometry can be separated from the nuisance.
* **Per-similarity-bin alignment.** The within-split H3 test named as a gap at the end of
  `docs/02_phase1_results.md` — fold-level means over four splits are four points, not evidence.

`results/phase1_aqsoldb_ladder.jsonl` is deliberately left untouched: it is the published Phase-1
result, the repo's rule is that an in-flight record schema is an invariant, and differently-shaped
records go to different files.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .auxtasks import registry
from .data.curate import CURATION_DEFAULT
from .data.loaders import load_endpoint
from .harness import Checkpoint, results_path
from .harness.records import _clean
from .measure.alignment import batch_alignment, probe_samples, summarize
from .measure.decompose import decompose_alignment
from .measure.design import build_context, design_predictors, h_closed
from .models.model import build_model
from .models.trunks import DEFAULT_CAPACITY
from .stats.clustered import fold_significance
from .train import RIDGE_GRID, TrainConfig, finalize_aux_tasks, fit_aux_heads, train_model

# `head_alpha_mode` joins the dedup key: the α-matched arm is a genuinely different measurement of
# the same cell, not a re-run of it.
PHASE2_KEY_FIELDS = [
    "endpoint",
    "curation",
    "split",
    "encoder",
    "hidden",
    "featurizer",
    "aux",
    "regime",
    "head_alpha_mode",
    # Which fold the alignment was probed on. A `val` row and a `test` row are different
    # measurements of the same trunk, not a re-run of one, so this joins the dedup key rather than
    # sitting in the measurements — without it the val arm would resume as "already done".
    #
    # It exists because selecting an aux task on the test fold and then running TTT on that same
    # fold uses it twice. Measuring on `val` makes the selection blind to the fold the outcome is
    # scored on, which is what lets the deployable claim be "pickable without test labels".
    #
    # Adding it makes `Checkpoint._key` raise KeyError on every pre-existing row. That is correct
    # and must not be softened to `.get()`: a legacy row keyed (..., None) and a new one
    # (..., "test") would duplicate the whole file on the next resume. Migrate instead —
    # `auxalign backfill results/phase2_design.jsonl --field probe_which --value test`.
    "probe_which",
    "seed",
]

PHASE2_DIM_FIELDS = (
    PHASE2_KEY_FIELDS
    + ["tier", "target_kind", "scalar_mse", "test_time_available"]
    # Recorded so `_phase2_provenance_guard` can tell a resume from a re-run under new settings.
    + ["epochs", "patience", "batch_size", "lr", "cap", "device_kind"]
)

PHASE2_MEASURE_FIELDS = [
    # measured
    "n",
    "n_scaffolds",
    "mean_cosine",
    "frac_positive",
    "mean_h",
    "rho_sign",
    "mean_gate",
    # Level (b), `cos(Σ∇L_main, Σ∇L_aux)` over the probed fold — the quantity that governs
    # batch-TTT, and NOT the mean of the per-sample cosines. Phase 1 recorded it and Phase 2 did
    # not, which left the batch arm of any downstream selection being ranked by a per-sample
    # statistic. Legacy rows carry null; the val arm is where it is actually read.
    "cos_batch",
    "norm_main_batch",
    "norm_aux_batch",
    "ci_lo",
    "ci_hi",
    "p_cluster",
    "label",
    "recon_err_h",
    "decomp_exact",
    # predicted — the design law's candidate terms
    "h_closed",
    "h_euclid",
    "h_rep",
    "w_cos_norm_ratio",
    "corr_train_pearson",
    "corr_train_spearman",
    "partial_corr_train",
    "target_shift",
    "target_shift_abs",
    # the ridge nuisance, finally recorded
    "head_alpha",
    "head_val_mse",
    "n_train_per_feature",
    "underdetermined",
    # validity + context
    "aux_loss_test",
    "aux_floor",
    "aux_informative",
    # The test-blind twin, and the only one an aux-task selection may filter on — see
    # `train._aux_loss_report`. Legacy rows carry null.
    "aux_loss_val",
    "aux_floor_val",
    "aux_informative_val",
    "test_mae",
    "test_mean_sim",
    # Recorded beside it, not instead of it: a val-probed row needs its OWN distance from train to
    # be interpretable, and a reader comparing the two arms needs both on both.
    "val_mean_sim",
    "n_trunk_params",
    "identity_err",
    "secs",
]

# Fixed ridge for the α-matched arm. 1.0 sits mid-grid and was the validation-selected value in the
# Phase-0 sweep table, so the matched arm is not measured at an extreme of the geometry/α curve.
FIXED_ALPHA = 1.0

# `h_closed` costs 4 backward passes per molecule (measure/design.metric_apply), so it is measured on
# a subsample rather than the whole fold. It is a rig check on an identity, not an estimate whose
# error bar matters.
IDENTITY_ROWS = 16


def phase2_record(dims: dict, measures: dict | None = None, *, skip_reason: str = "") -> dict:
    measures = measures or {}
    rec: dict = {k: _clean(dims.get(k)) for k in PHASE2_DIM_FIELDS}
    for k in PHASE2_MEASURE_FIELDS:
        rec[k] = _clean(measures.get(k, float("nan")))
    rec["skip_reason"] = skip_reason
    return rec


@dataclass
class Phase2Spec:
    name: str = "phase2_design"
    endpoints: list[str] = field(default_factory=lambda: ["aqsoldb"])
    splits: list[str] = field(default_factory=lambda: ["random", "scaffold", "umap", "mw", "logp"])
    encoders: list[str] = field(default_factory=lambda: ["mlp", "dmpnn"])
    aux_tasks: list[str] = field(default_factory=list)
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    featurizer: str = "morgan"
    curation: str = CURATION_DEFAULT
    regime: str = "probe"
    alpha_modes: list[str] = field(default_factory=lambda: ["val", "fixed"])
    # "test" is the headline condition; "val" is the blind arm a downstream aux-task selection reads,
    # so that picking a task and then scoring TTT on the test fold does not use that fold twice.
    probe_which: str = "test"
    hidden: dict | None = None

    epochs: int = 60
    patience: int = 12
    batch_size: int = 64
    lr: float = 1e-3
    device: str = "cpu"
    cap: int = 512
    n_boot: int = 2000
    identity_rows: int = IDENTITY_ROWS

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


def spec_from_yaml(path: str) -> Phase2Spec:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    known = {f.name for f in Phase2Spec.__dataclass_fields__.values()}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; valid keys are {sorted(known)}")
    return Phase2Spec(**cfg)


def _apply_smoke(spec: Phase2Spec) -> Phase2Spec:
    spec.endpoints = ["synthetic"]
    spec.splits = ["mw"]
    spec.seeds = [0]
    spec.encoders = ["mlp"]
    spec.aux_tasks = spec.aux_tasks or [
        "clogp",
        "clogp_resid_y",
        "probe_embed_orth",
        "null_random",
        "mask_atom",
    ]
    spec.epochs = 5
    spec.patience = 5
    spec.cap = 24
    spec.n_boot = 200
    spec.identity_rows = 3
    return spec


def _measure_cell(model, task, ep, encoder, spec, aux_fit, ctx=None) -> dict:
    """Measured alignment, every a-priori predictor, and the identity check, on one cell."""
    recs = probe_samples(
        model, task, ep, encoder, spec.device, which=spec.probe_which, cap=spec.cap
    )
    s = summarize(recs)
    d = decompose_alignment(recs)
    clusters = [r["scaffold"] for r in recs]
    sig = fold_significance([r["cos_full"] for r in recs], clusters, n_boot=spec.n_boot)

    preds = design_predictors(model, task, ep, encoder, spec.device, ctx=ctx)

    # Gate 2a. `h_closed` is an identity, not a prediction: `h = cos_M(w_main, w_aux)` with
    # `M = J Jᵀ` follows from `∇_θ ŷ = Jᵀ w_main`. Measured per molecule and compared against the
    # same molecules' measured `h`, so a mismatch indicts the code rather than the aux task.
    identity_err = float("nan")
    if task.scalar_mse and np.isfinite(preds.get("h_euclid", np.nan)):
        sel = recs[: spec.identity_rows]
        # Per-row, and the recorded `h_closed` is the mean of the same values rather than a second
        # pass over the pooled metric — the pooled figure would double the cost to restate an
        # identity that the per-row check has already verified.
        per_row = [h_closed(model, task, ep, [r["row"]], encoder, spec.device) for r in sel]
        errs = [
            abs(g - r["h"])
            for g, r in zip(per_row, sel, strict=True)
            if np.isfinite(g) and np.isfinite(r["h"])
        ]
        if errs:
            identity_err = float(max(errs))
            preds["h_closed"] = float(np.mean([g for g in per_row if np.isfinite(g)]))

    # Level (b) on the SAME fold the per-sample records came from — the two must describe one set of
    # molecules or `Spearman(cos_batch, cos)` compares different populations. Computed on the whole
    # fold rather than the capped subsample: `batch_alignment` accumulates chunk-sums, so the cost is
    # two backward passes per chunk regardless of fold size, and the batch-TTT arm adapts on
    # everything rather than on a sample.
    agg = batch_alignment(model, task, ep, ep.idx(spec.probe_which), encoder, spec.device)

    return {
        **{
            k: s.get(k)
            for k in ("n", "mean_cosine", "frac_positive", "mean_h", "rho_sign", "mean_gate")
        },
        "cos_batch": agg["cos_batch"],
        "norm_main_batch": agg["norm_main_batch"],
        "norm_aux_batch": agg["norm_aux_batch"],
        "n_scaffolds": len(set(clusters)),
        "ci_lo": sig["ci_lo"],
        "ci_hi": sig["ci_hi"],
        "p_cluster": sig["p_cluster"],
        "label": sig["label"],
        "recon_err_h": d.get("recon_err_h"),
        "decomp_exact": d.get("decomp_exact"),
        **preds,
        "identity_err": identity_err,
        "head_alpha": aux_fit.get("head_alpha"),
        "head_val_mse": aux_fit.get("head_val_mse"),
        "n_train_per_feature": aux_fit.get("n_train_per_feature"),
        "underdetermined": aux_fit.get("underdetermined"),
        "aux_loss_test": aux_fit.get("aux_loss_test"),
        "aux_floor": aux_fit.get("aux_floor"),
        "aux_informative": aux_fit.get("aux_informative"),
        "aux_loss_val": aux_fit.get("aux_loss_val"),
        "aux_floor_val": aux_fit.get("aux_floor_val"),
        "aux_informative_val": aux_fit.get("aux_informative_val"),
        "n_trunk_params": model.n_trunk_params,
    }


PHASE2_PROVENANCE_FIELDS = ["epochs", "patience", "batch_size", "lr", "cap", "device_kind"]


def _phase2_provenance(spec) -> dict:
    from .harness.provenance import device_kind

    return {
        "epochs": spec.epochs,
        "patience": spec.patience,
        "batch_size": spec.batch_size,
        "lr": spec.lr,
        "cap": spec.cap,
        "device_kind": device_kind(spec.device),
    }


def _phase2_provenance_guard(ckpt, spec) -> None:
    """Same protection as Phase 3. `featurizer` is already a key field here, so it is not repeated."""
    from .harness.provenance import guard

    guard(
        ckpt.records,
        _phase2_provenance(spec),
        path=spec.checkpoint_path(),
        fields=PHASE2_PROVENANCE_FIELDS,
    )


def run_phase2(spec: Phase2Spec, *, log=print) -> list[dict]:
    if spec.smoke:
        spec = _apply_smoke(spec)

    ckpt = Checkpoint(spec.checkpoint_path(), PHASE2_KEY_FIELDS)
    _phase2_provenance_guard(ckpt, spec)
    aux_names = spec.resolved_aux()
    log(f"[{spec.name}] {spec.checkpoint_path()}")
    log(
        f"  {len(spec.endpoints)} endpoints x {len(spec.splits)} splits x {len(spec.encoders)} "
        f"encoders x {len(aux_names)} aux x {len(spec.alpha_modes)} alpha-modes x "
        f"{len(spec.seeds)} seeds"
    )
    log(f"  {len(ckpt.records)} cells already done")

    for endpoint_name in spec.endpoints:
        for split in spec.splits:
            for seed in spec.seeds:
                ep = None
                for encoder in spec.encoders:
                    hidden = spec.hidden_for(encoder)
                    # Both α arms must share ONE trunk. Training per arm would double the sweep and,
                    # worse, put the α-matched comparison on two separately-trained trunks — which
                    # for the graph encoders are not even reproducible from the seed, since
                    # index_select/index_add_ are CUDA-nondeterministic. Gate 2c is a within-trunk
                    # contrast; it has to actually be one.
                    todo_by_mode: dict[str, list] = {}
                    for mode in spec.alpha_modes:
                        todo, skipped = [], []
                        for aux in aux_names:
                            key = (
                                endpoint_name,
                                spec.curation,
                                split,
                                encoder,
                                hidden,
                                spec.featurizer,
                                aux,
                                spec.regime,
                                mode,
                                spec.probe_which,
                                seed,
                            )
                            if ckpt.has(*key):
                                continue
                            ok, why = registry.compatible(aux, encoder, spec.featurizer)
                            cls = registry.spec(aux)
                            # The α-matched arm only exists where a closed-form ridge is what set
                            # the head: an SGD-fit or headless task has no α to match.
                            if ok and mode == "fixed" and not cls.mse_head:
                                ok, why = False, "no closed-form ridge; alpha-matching undefined"
                            (todo if ok else skipped).append((aux, why))

                        for aux, why in skipped:
                            cls = registry.spec(aux)
                            ckpt.append(
                                phase2_record(
                                    {
                                        "endpoint": endpoint_name,
                                        "curation": spec.curation,
                                        "split": split,
                                        "encoder": encoder,
                                        "hidden": hidden,
                                        "featurizer": spec.featurizer,
                                        "aux": aux,
                                        "regime": spec.regime,
                                        "head_alpha_mode": mode,
                                        "probe_which": spec.probe_which,
                                        "seed": seed,
                                        "tier": cls.tier,
                                        **_phase2_provenance(spec),
                                        "target_kind": cls.target_kind,
                                        "scalar_mse": cls.scalar_mse,
                                        "test_time_available": cls.test_time_available,
                                    },
                                    skip_reason=why,
                                )
                            )
                        if todo:
                            todo_by_mode[mode] = todo

                    if todo_by_mode:
                        if ep is None:
                            ep = load_endpoint(
                                endpoint_name,
                                split=split,
                                seed=seed,
                                featurizer=spec.featurizer,
                                curation=spec.curation,
                            )
                            ep.annotate_shift()
                            # Names the probed fold rather than always saying "test": a val arm
                            # whose log claims test-fold sizes is a run you cannot audit afterwards.
                            s = ep.summary()
                            w = spec.probe_which
                            log(
                                f"  {endpoint_name}/{split}/seed{seed}: "
                                f"{len(ep.idx(w))} {w} mols, "
                                f"sim {s[f'{w}_mean_sim']:.3f} "
                                f"(test {s['test_mean_sim']:.3f}, val {s['val_mean_sim']:.3f})"
                            )

                        _run_trunk(spec, ep, encoder, hidden, todo_by_mode, seed, ckpt, log)

    return ckpt.records


def _run_trunk(spec, ep, encoder, hidden, todo_by_mode, seed, ckpt, log) -> None:
    """Train one trunk, then measure every pending aux task under each `head_alpha_mode`.

    The union of the modes' to-do lists is instantiated once so the trunk carries every head it will
    need; each mode then re-fits the heads it cares about and measures only its own tasks.
    """
    aux_names = sorted({a for todo in todo_by_mode.values() for a, _ in todo})
    tasks = {a: registry.get(a).fit(ep, encoder) for a in aux_names}
    cfg = TrainConfig(
        device=spec.device,
        seed=seed,
        aux_head_regime=spec.regime,
        epochs=spec.epochs,
        patience=spec.patience,
        batch_size=spec.batch_size,
        lr=spec.lr,
    )

    t0 = time.time()
    task_list = list(tasks.values())
    model = build_model(encoder, task_list, in_dim=ep.n_features, hidden=hidden, seed=seed)
    res = train_model(ep, model, task_list, encoder=encoder, cfg=cfg)

    # Post-training hooks, then the refit that `oracle_residual` and `probe_embed_orth` need: both
    # are shaped against a zero placeholder so the head exists before training, and a head
    # least-squares fit against that placeholder comes back exactly zero (∇ẑ = 0, so the task
    # silently measures nothing — the Phase-3 bug).
    for t in task_list:
        if hasattr(t, "capture_reference"):
            t.capture_reference(model, ep, spec.device)
    res.aux_fit.update(finalize_aux_tasks(model, task_list, ep, cfg, encoder))

    # Built once: the train embeddings and the RDKit descriptor basis are functions of the trunk and
    # the endpoint, not of the aux task, and recomputing them per task dominated the sweep.
    ctx = build_context(model, ep, encoder, spec.device)
    train_secs = time.time() - t0

    # `val` first: the `fixed` arm overwrites the heads, and the validation-selected fit is the
    # headline condition. Ordering `alpha_modes` the other way in a config would silently measure
    # `val` on heads already pinned to FIXED_ALPHA, so it is fixed here rather than left to the YAML.
    for mode in sorted(todo_by_mode, key=lambda m: m != "val"):
        todo = todo_by_mode[mode]
        mode_tasks = [tasks[a] for a, _ in todo]
        if mode == "fixed":
            # Re-fit every closed-form head at one shared ridge. This is the control that separates
            # "this target's geometry differs" from "this cell selected a different α" — the
            # confound Phase 0 §5 established and the Phase-1 records cannot rule out, because they
            # did not persist α at all.
            res.aux_fit.update(
                fit_aux_heads(model, mode_tasks, ep, cfg, encoder, alpha_grid=(FIXED_ALPHA,))
            )
        # Trunk time is attributed across every cell it serves, so summing `secs` over the file
        # gives the real cost rather than counting one training run once per arm.
        _measure_mode(
            spec,
            ep,
            model,
            res,
            encoder,
            hidden,
            mode,
            seed,
            todo,
            tasks,
            ckpt,
            log,
            train_secs / len(todo_by_mode),
            ctx,
        )


def _measure_mode(
    spec, ep, model, res, encoder, hidden, mode, seed, todo, tasks, ckpt, log, train_secs, ctx
) -> None:
    aux_names = [a for a, _ in todo]
    for aux in aux_names:
        task = tasks[aux]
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
            "regime": spec.regime,
            "head_alpha_mode": mode,
            "probe_which": spec.probe_which,
            "seed": seed,
            "tier": cls.tier,
            **_phase2_provenance(spec),
            "target_kind": cls.target_kind,
            "scalar_mse": cls.scalar_mse,
            "test_time_available": cls.test_time_available,
        }
        try:
            m = _measure_cell(model, task, ep, encoder, spec, res.aux_fit.get(aux, {}), ctx)
        except Exception as exc:  # a broken cell must not kill an overnight sweep
            log(f"    {aux:<20s} ERROR {type(exc).__name__}: {exc}")
            ckpt.append(phase2_record(dims, skip_reason=f"error: {type(exc).__name__}: {exc}"))
            continue
        m.update(
            test_mae=res.test["mae"],
            test_mean_sim=ep.summary().get("test_mean_sim"),
            val_mean_sim=ep.summary().get("val_mean_sim"),
            secs=train_secs / len(aux_names) + (time.time() - t1),
        )
        ckpt.append(phase2_record(dims, m))
        log(
            f"    {aux:<20s}[{mode:<5s}] cos={m['mean_cosine']:+.4f} h={m['mean_h']:+.4f} "
            f"rho={m['rho_sign']:+.4f} h_eu={m['h_euclid']:+.4f} h_rep={m['h_rep']:+.4f} "
            f"a={m['head_alpha']} idErr={m['identity_err']:.1e}"
        )


__all__ = [
    "FIXED_ALPHA",
    "PHASE2_KEY_FIELDS",
    "Phase2Spec",
    "RIDGE_GRID",
    "phase2_record",
    "run_phase2",
    "spec_from_yaml",
]
