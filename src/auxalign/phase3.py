"""Phase 3 — realized ΔMAE. The measurement everything else has been a proxy for.

Phases 0–1 measured whether the aux gradient *points* somewhere useful. This one takes the actual
TTT steps and asks whether the main error goes down. MolTTT measured only Spearman ≈ −0.4 between
the two, so a positive alignment result is a hypothesis about this number, not a substitute for it.

Each cell trains one trunk, calibrates the aux head, then for each (arm, K) runs adaptation and
records:

* **the outcome** — ΔMAE, and the benefit/harm tail split, because a coin-flip direction with a
  heavier harm tail is worse than a clean null and reads identically in the mean;
* **the proxy** — the per-molecule cosine and the label-free gate on the *same* molecules, so
  `Spearman(gate, ΔMAE)` is a paired comparison rather than two separate runs;
* **the deployable verdict** — τ fit on one set of scaffolds and evaluated on the disjoint rest.

Records go to their own JSONL. The shape differs from Phase 1's (an `arm` and `steps` axis, no
decomposition terms), and this repo keeps differently-shaped records in separate files rather than
padding one schema to cover both.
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
from .measure.alignment import sample_alignment
from .measure.decompose import corr_pair
from .measure.deployable import evaluate_gate, split_by_cluster
from .measure.design import build_context, target_stats
from .measure.grads import eval_mode
from .models.model import build_model
from .models.trunks import DEFAULT_CAPACITY
from .stats.clustered import fold_significance
from .train import TrainConfig, finalize_aux_tasks, train_model
from .ttt.adapt import TTTConfig, batch_ttt, instance_ttt

TTT_KEY_FIELDS = [
    "endpoint",
    "curation",
    "split",
    "encoder",
    "hidden",
    "aux",
    "regime",
    "seed",
    "arm",
    "steps",
    "lr",
    # A latent dedup trap until 2026-08-16: `optimizer` was a DIM field only, so an adam run would
    # have been skipped as already-done against the sgd row at the same (aux, arm, K, lr) — the
    # sweep would report "0 cells pending" and write nothing, which reads exactly like a completed
    # resume. Nothing was wrong in the recorded data because every run so far is sgd; migrate with
    # `auxalign backfill results/phase3_ttt.jsonl --field optimizer --value sgd`.
    "optimizer",
]

# Settings that change the numbers but are NOT part of the dedup key, and so were previously
# invisible: a row carried no record of the featurizer, training budget or molecule cap that
# produced it. Two configs differing on any of these produce different results under identical
# keys, so a resume or a merge would silently interleave them. They are recorded as dimensions
# rather than promoted into the key because the key is what makes a sweep resumable -- adding to it
# invalidates every historical row -- while `_provenance_guard` gets the same protection by
# refusing the mix outright.
TTT_PROVENANCE_FIELDS = ["featurizer", "epochs", "patience", "instance_cap", "device_kind"]

TTT_DIM_FIELDS = TTT_KEY_FIELDS + ["tier"] + TTT_PROVENANCE_FIELDS

# A SECOND record shape, in its own file: one row per (cell, distance bin) rather than per cell.
# `docs/09` measures whether a *fold* further from train benefits more, over 25 fold means with the
# fold's mean distance as the x-coordinate. That coordinate is a poor summary -- `app:shiftcdf`
# measures fold spreads from 0.09 to 0.51 -- and the comparison confounds distance with how the
# split was built, since the most distant fold is also the only cluster holdout.
#
# These rows ask the same question *inside* one fold, where trunk, split, seed, auxiliary task and
# step budget are all held fixed and the only thing that varies is where the molecule sits.
#
# Bins are **within-fold septiles of distance, not fixed global edges**. A UMAP fold spans 0.09 in
# distance while a random fold spans 0.51, so global edges would put an entire UMAP fold in one or
# two bins and destroy the resolution exactly where the shift is most severe. A rank position is
# comparable across folds in a way an absolute distance is not.
BIN_KEY_FIELDS = TTT_KEY_FIELDS + ["dist_bin"]
N_DIST_BINS = 7

TTT_MEASURE_FIELDS = [
    "n",
    "n_scaffolds",
    "base_mae",
    "ttt_mae",
    "delta_mae",
    "frac_helped",
    "benefit_tail",
    "harm_tail",
    "mean_abs_pred_shift",
    "aux_loss_first",
    "aux_loss_last",
    "ci_lo",
    "ci_hi",
    "p_cluster",
    "label",
    "icc",
    "ess",
    "mean_cosine",
    "mean_gate",
    "spearman_gate_delta",
    "spearman_cos_delta",
    "pearson_gate_delta",
    # The inner-product proxy, recorded beside the cosine so the two are always compared on
    # identical molecules rather than across runs.
    "mean_inner",
    "mean_norm_yhat",
    "mean_norm_aux",
    "spearman_inner_delta",
    "pearson_inner_delta",
    "spearman_absinner_delta",
    # Which discarded factor carries the inner product's advantage.
    "spearman_absrmain_delta",
    "spearman_magnitude_delta",
    "spearman_normaux_delta",
    "gate_tau",
    "gate_auc",
    "gate_always",
    "gate_gated",
    "gate_frac_on",
    "gate_beats_both",
    "aux_informative",
    # The shift covariates, recorded here rather than joined in from the Phase-2 file.
    #
    # "does TTT help more where the shift is larger" needs shift and ΔMAE on one row. Joining the two
    # files on (endpoint, curation, split, encoder, seed) does work today, but it silently depends on
    # both sweeps having been run at the same `hidden`, `featurizer` and `regime` — none of which are
    # in that join key — and a mismatch produces a merged table rather than an error.
    #
    # `target_shift` is the aux target's own mean shift from train to test in train-fold SDs, which
    # is the direction-aware quantity §9 found beats shift *magnitude*; `test_mean_sim`/`val_mean_sim`
    # are the fold-level Tanimoto distances from train.
    "target_shift",
    "target_shift_abs",
    "test_mean_sim",
    "val_mean_sim",
    "secs",
]


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if isinstance(v, (np.floating, np.integer)):
        return _clean(v.item())
    return v


BIN_MEASURE_FIELDS = [
    "n_bin",
    "mean_dist",
    "mean_delta",
    "median_delta",
    "frac_helped_bin",
    "spearman_dist_delta",
]


def bin_record(dims: dict, row: dict) -> dict:
    """One (cell, distance bin) row. `dist_bin` is a key field, so bins dedup like cells do."""
    rec = {k: _clean(dims.get(k)) for k in TTT_KEY_FIELDS}
    rec["dist_bin"] = int(row["dist_bin"])
    rec["tier"] = _clean(dims.get("tier"))
    for k in BIN_MEASURE_FIELDS:
        rec[k] = _clean(row.get(k, float("nan")))
    return rec


def ttt_record(dims: dict, measures: dict | None = None, *, skip_reason: str = "") -> dict:
    measures = measures or {}
    rec = {k: _clean(dims.get(k)) for k in TTT_DIM_FIELDS}
    for k in TTT_MEASURE_FIELDS:
        rec[k] = _clean(measures.get(k, float("nan")))
    rec["skip_reason"] = skip_reason
    return rec


@dataclass
class Phase3Spec:
    """A Phase-3 sweep."""

    name: str = "phase3_ttt"
    endpoints: list[str] = field(default_factory=lambda: ["aqsoldb"])
    splits: list[str] = field(default_factory=lambda: ["random", "scaffold", "umap", "mw"])
    encoders: list[str] = field(default_factory=lambda: ["mlp", "dmpnn"])
    # Phase-1 survivors + the controls that make the numbers readable. `feat_stat_match` is in
    # because Phase 1 measured it at −0.071: a reliably NEGATIVE alignment predicts reliable harm,
    # which is a falsifiable prediction and the only one this ladder makes with a definite sign.
    aux_tasks: list[str] = field(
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
    regime: str = "probe"
    featurizer: str = "morgan"
    curation: str = CURATION_DEFAULT
    hidden: dict | None = None

    steps: list[int] = field(default_factory=lambda: [1, 3, 10])
    arms: list[str] = field(default_factory=lambda: ["instance", "batch"])
    ttt_lr: float = 1e-3
    # A null measured at one step size is a weak null. `lr` is already in TTT_KEY_FIELDS, so each
    # value writes its own rows and the existing 2160 cells at 1e-3 stay valid and comparable.
    ttt_lrs: list[float] | None = None
    ttt_optimizer: str = "sgd"

    # Instance TTT adapts one molecule at a time, so it costs n_molecules x K forward/backward
    # passes per cell. Capped, with the cap recorded — a silently truncated evaluation reads as a
    # full one.
    instance_cap: int = 256

    epochs: int = 60
    patience: int = 12
    device: str = "cpu"
    n_boot: int = 2000
    results_dir: str | None = None
    smoke: bool = False

    def resolved_lrs(self) -> list[float]:
        return [float(x) for x in (self.ttt_lrs or [self.ttt_lr])]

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

    def bins_checkpoint_path(self) -> str:
        """Where the per-distance-bin rows go — a different shape, so a different file."""
        import os

        base = self.checkpoint_path()
        return os.path.join(
            os.path.dirname(base), os.path.basename(base).replace(".jsonl", "_bins.jsonl")
        )


def spec_from_yaml(path: str) -> Phase3Spec:
    import yaml

    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    known = {f.name for f in Phase3Spec.__dataclass_fields__.values()}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"unknown config keys {sorted(unknown)}; valid are {sorted(known)}")
    return Phase3Spec(**cfg)


def _provenance(spec) -> dict:
    """The settings a row must carry to be comparable with another row at the same key.

    `device_kind` rather than `device`: "cuda:2" and "cuda:3" are the same numerics, while cpu and
    cuda are not -- `CLAUDE.md` records the same code and seeds giving `null_random` cosines of
    0.085 on CPU against 0.037 on GPU.
    """
    return {
        "featurizer": spec.featurizer,
        "epochs": spec.epochs,
        "patience": spec.patience,
        "instance_cap": spec.instance_cap,
        "device_kind": "cuda" if str(spec.device).startswith("cuda") else str(spec.device),
    }


def _provenance_guard(ckpt, spec, *, log) -> None:
    """Refuse to resume a checkpoint whose rows were produced under different settings.

    The trap this closes is specific and was live: the main-head ordering fix (`build_model`)
    changes every trained trunk, but changes no KEY field. Resuming into a file written before it
    would therefore keep every stale row and report the run as complete -- reading exactly like a
    successful resume. Legacy rows carry no provenance at all and count as a mismatch, which is the
    correct answer for them: they predate the fix.
    """
    want = _provenance(spec)
    bad = {}
    for r in ckpt.records:
        if r.get("skip_reason"):
            continue
        got = tuple((k, r.get(k)) for k in TTT_PROVENANCE_FIELDS)
        if dict(got) != want:
            bad[got] = bad.get(got, 0) + 1
    if not bad:
        return
    lines = [f"    {n} row(s): " + ", ".join(f"{k}={v!r}" for k, v in g) for g, n in bad.items()]
    raise ValueError(
        f"{ckpt.path if hasattr(ckpt, 'path') else 'checkpoint'} holds rows produced under "
        f"different settings from this run, at keys this run would treat as already done:\n"
        + "\n".join(lines)
        + "\n    this run: "
        + ", ".join(f"{k}={v!r}" for k, v in want.items())
        + "\n  Rows with no provenance predate the main-head ordering fix and are not comparable "
        "with rows written after it.\n  Write to a fresh --results-dir, or `auxalign backfill` the "
        "old file if you are certain the settings match."
    )


def _measure_ttt(
    model, task, ep, rows, encoder, arm, steps, lr, spec, align_by_row, aux_fit, shift=None
) -> dict:
    """One (arm, K, lr) cell: adapt, score, and tie the outcome to the label-free gate."""
    cfg = TTTConfig(steps=steps, lr=lr, optimizer=spec.ttt_optimizer, device=spec.device)
    fn = instance_ttt if arm == "instance" else batch_ttt
    res = fn(model, task, ep, rows, encoder, cfg)

    delta = np.asarray(res["per_molecule_delta"], dtype=np.float64)
    used = np.asarray(res["rows"], dtype=int)
    scaffolds = [ep.scaffolds[i] for i in used]

    # Distance from train for exactly the molecules that were adapted. Free: `annotate_shift` has
    # already computed it and `instance_ttt` has already produced a per-molecule delta, so tying the
    # two together costs no forward or backward pass.
    dist = (
        1.0 - np.asarray(ep.sim_to_train[used], dtype=np.float64)
        if ep.sim_to_train is not None
        else np.full(len(used), np.nan)
    )
    d_d = corr_pair(dist, delta)

    # The proxy, on exactly the molecules that were adapted — a paired comparison.
    cos = np.array([align_by_row[i]["cos_full"] for i in used], dtype=np.float64)
    gate = np.array(
        [
            align_by_row[i]["s_aux"] * align_by_row[i]["h"]
            if np.isfinite(align_by_row[i].get("h", np.nan))
            else np.nan
            for i in used
        ],
        dtype=np.float64,
    )

    # The gradient INNER PRODUCT, not merely its sign. To first order the adaptation step changes
    # the main loss by `ΔL_main ≈ -η·⟨∇L_main, ∇L_aux⟩`, so the inner product is the predicted
    # *magnitude* of the improvement while the cosine is only its direction. Sun et al. (2020,
    # Fig. 4) correlate TTT improvement with this quantity rather than with the cosine, and the
    # comparison was never made here.
    #
    # No extra backward pass: `sample_alignment` already computes every factor and then discards
    # the norms. Since the main loss is MSE, ‖∇L_main‖ = 2·|r_main|·‖∇ŷ‖, hence
    #
    #     ⟨∇L_main, ∇L_aux⟩ = ‖∇L_main‖·‖∇L_aux‖·cos = 2·|r_main|·norm_yhat·norm_aux·cos_full
    #
    # which holds for ANY aux loss, not only the scalar-MSE ones — it never touches `h`.
    # `test_inner_product_identity` pins it against a directly computed inner product.
    def _col(key):
        return np.array([align_by_row[i].get(key, np.nan) for i in used], dtype=np.float64)

    abs_r_main = np.abs(_col("r_main"))
    magnitude = 2.0 * abs_r_main * _col("norm_yhat") * _col("norm_aux")
    inner = magnitude * cos

    # Attribution. Where the inner product beats the cosine, *which* discarded factor is doing the
    # work? `magnitude` is the whole scale term with the direction divided out, and `abs_r_main` is
    # the model's own error magnitude — the factor that is strictly less available at test time
    # than sign(r_main), which the gate already showed is the unavailable ingredient. Recording
    # them separately is what makes "the inner product wins by using the label more" checkable
    # rather than asserted.
    sig = fold_significance(delta, scaffolds, n_boot=spec.n_boot)
    g_d = corr_pair(gate, delta)
    c_d = corr_pair(cos, delta)
    i_d = corr_pair(inner, delta)
    ai_d = corr_pair(np.abs(inner), delta)
    rm_d = corr_pair(abs_r_main, delta)
    mag_d = corr_pair(magnitude, delta)
    na_d = corr_pair(_col("norm_aux"), delta)

    # Fit tau on one set of scaffolds, evaluate on the disjoint rest. A molecule-level split would
    # put congeneric near-copies on both sides.
    fit_idx, ev_idx = split_by_cluster(scaffolds, frac=0.5, seed=0)
    gv = evaluate_gate(gate[fit_idx], delta[fit_idx], gate[ev_idx], delta[ev_idx])

    return {
        **{
            k: res[k]
            for k in (
                "n",
                "base_mae",
                "ttt_mae",
                "delta_mae",
                "frac_helped",
                "benefit_tail",
                "harm_tail",
                "mean_abs_pred_shift",
                "aux_loss_first",
                "aux_loss_last",
            )
        },
        "n_scaffolds": len(set(scaffolds)),
        "ci_lo": sig["ci_lo"],
        "ci_hi": sig["ci_hi"],
        "p_cluster": sig["p_cluster"],
        "label": sig["label"],
        "icc": sig["icc"],
        "ess": sig["ess"],
        "mean_cosine": float(np.nanmean(cos)),
        "mean_gate": float(np.nanmean(gate)) if np.isfinite(gate).any() else float("nan"),
        "spearman_gate_delta": g_d["spearman"],
        "pearson_gate_delta": g_d["pearson"],
        "spearman_cos_delta": c_d["spearman"],
        "mean_inner": float(np.nanmean(inner)),
        "mean_norm_yhat": float(np.nanmean(_col("norm_yhat"))),
        "mean_norm_aux": float(np.nanmean(_col("norm_aux"))),
        "spearman_inner_delta": i_d["spearman"],
        "pearson_inner_delta": i_d["pearson"],
        "spearman_absinner_delta": ai_d["spearman"],
        "spearman_absrmain_delta": rm_d["spearman"],
        "spearman_magnitude_delta": mag_d["spearman"],
        "spearman_normaux_delta": na_d["spearman"],
        "gate_tau": gv["tau"],
        "gate_auc": gv["auc"],
        "gate_always": gv["eval_always"],
        "gate_gated": gv["eval_gated"],
        "gate_frac_on": gv.get("eval_frac_gated_on"),
        "gate_beats_both": gv["beats_both"],
        "aux_informative": aux_fit.get("aux_informative"),
        # Positive means the molecules further from train were helped LESS: `delta` is negative when
        # adaptation helped, so a positive rank correlation with distance is a *negative* result for
        # "adapt the out-of-distribution compounds".
        "spearman_dist_delta": d_d["spearman"],
        "pearson_dist_delta": d_d["pearson"],
        "_bins": _dist_bin_rows(dist, delta, d_d["spearman"]),
        **(shift or {}),
    }


def _dist_bin_rows(dist, delta, rho) -> list[dict]:
    """Per-molecule outcome grouped into within-fold distance septiles.

    Equal-count bins rather than equal-width: the point is to compare the near seventh of a fold
    against its far seventh, and a fold whose molecules are all far apart in absolute terms should
    still be split into seven populated groups.
    """
    out = []
    if not np.isfinite(dist).any():
        return out
    order = np.argsort(dist, kind="stable")
    for b, part in enumerate(np.array_split(order, N_DIST_BINS)):
        if not len(part):
            continue
        d, m = dist[part], delta[part]
        out.append(
            {
                "dist_bin": b,
                "n_bin": int(len(part)),
                "mean_dist": float(np.mean(d)),
                "mean_delta": float(np.mean(m)),
                "median_delta": float(np.median(m)),
                "frac_helped_bin": float(np.mean(m < 0)),
                "spearman_dist_delta": rho,
            }
        )
    return out


def run_phase3(spec: Phase3Spec, *, log=print) -> list[dict]:
    if spec.smoke:
        spec.endpoints, spec.splits, spec.seeds = ["synthetic"], ["mw"], [0]
        # `synthetic` is pinned to raw (its generator emits both "OC" and "CO", so curating it
        # collapses 240 molecules to 235 and rewrites 125 SMILES, moving every fast-test fixture).
        # The loader's own pin is a `setdefault`, which an explicit `curation=` from the spec
        # overrides -- so a smoke run inherited the sweep default and wrote `curation="v1"` rows for
        # an endpoint that has no v1 arm. Harmless in the results (smoke files are throwaway) and
        # confusing in exactly the way the curation axis is designed to prevent.
        spec.curation = "raw"
        spec.aux_tasks = ["clogp", "null_random"]
        spec.steps, spec.epochs, spec.patience = [1, 3], 5, 5
        spec.instance_cap, spec.n_boot = 16, 200

    ckpt = Checkpoint(spec.checkpoint_path(), TTT_KEY_FIELDS)
    bins = Checkpoint(spec.bins_checkpoint_path(), BIN_KEY_FIELDS)
    _provenance_guard(ckpt, spec, log=log)
    log(f"[{spec.name}] {spec.checkpoint_path()}")
    log(f"  {len(ckpt.records)} cells already done")
    log(f"  {len(bins.records)} distance-bin rows already done -> {spec.bins_checkpoint_path()}")

    for ep_name in spec.endpoints:
        for split in spec.splits:
            for seed in spec.seeds:
                ep = None
                for encoder in spec.encoders:
                    hidden = spec.hidden_for(encoder)
                    pending = []
                    for aux in spec.aux_tasks:
                        ok, why = registry.compatible(aux, encoder, spec.featurizer)
                        for arm in spec.arms:
                            for k in spec.steps:
                                for lr in spec.resolved_lrs():
                                    key = (
                                        ep_name,
                                        spec.curation,
                                        split,
                                        encoder,
                                        hidden,
                                        aux,
                                        spec.regime,
                                        seed,
                                        arm,
                                        k,
                                        lr,
                                        spec.ttt_optimizer,
                                    )
                                    if ckpt.has(*key):
                                        continue
                                    pending.append((aux, arm, k, lr, ok, why))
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
                        log(f"  {ep_name}/{split}/seed{seed}: {len(ep.test)} test molecules")
                    _run_trunk(spec, ep, encoder, hidden, seed, pending, ckpt, log, bins)
    return ckpt.records


def _run_trunk(spec, ep, encoder, hidden, seed, pending, ckpt, log, bins=None) -> None:
    cls_of = {a: registry.spec(a) for a, *_ in pending}

    def dims(aux, arm, k, lr):
        return {
            "endpoint": ep.name,
            "curation": ep.curation,
            "split": ep.split,
            "encoder": encoder,
            "hidden": hidden,
            "aux": aux,
            "regime": spec.regime,
            "seed": seed,
            "arm": arm,
            "steps": k,
            "lr": lr,
            "tier": cls_of[aux].tier,
            "optimizer": spec.ttt_optimizer,
            **_provenance(spec),
        }

    for aux, arm, k, lr, _ok, why in [p for p in pending if not p[4]]:
        ckpt.append(ttt_record(dims(aux, arm, k, lr), skip_reason=why))

    runnable = sorted({a for a, _, _, _, ok, _ in pending if ok})
    if not runnable:
        return

    tasks = [registry.get(a).fit(ep, encoder) for a in runnable]
    t0 = time.time()
    model = build_model(encoder, tasks, in_dim=ep.n_features, hidden=hidden, seed=seed)
    cfg = TrainConfig(
        device=spec.device,
        seed=seed,
        aux_head_regime=spec.regime,
        epochs=spec.epochs,
        patience=spec.patience,
    )
    res = train_model(ep, model, tasks, encoder=encoder, cfg=cfg)
    # prepare() + refit the heads whose targets it changed. Without the refit, `oracle_residual`
    # keeps the zero head it was given against its placeholder target and adapts nothing.
    res.aux_fit.update(finalize_aux_tasks(model, tasks, ep, cfg, encoder))
    train_secs = time.time() - t0
    log(
        f"    trained {encoder} h{hidden} seed{seed}: test MAE {res.test['mae']:.4f} "
        f"({train_secs:.0f}s)"
    )

    # Built once per trunk: `target_stats` needs the train embeddings and the RDKit descriptor basis,
    # and both are functions of the trunk and endpoint rather than of the aux task.
    ctx = build_context(model, ep, encoder, spec.device)
    summary = ep.summary()
    fold_sim = {
        "test_mean_sim": summary.get("test_mean_sim"),
        "val_mean_sim": summary.get("val_mean_sim"),
    }

    # One capped molecule set, shared by every (aux, arm, K) on this trunk, so the arms and step
    # counts are compared on identical molecules rather than on independent subsamples.
    rows = np.asarray(ep.test, dtype=int)
    if len(rows) > spec.instance_cap:
        rows = np.sort(np.random.default_rng(12345).choice(rows, spec.instance_cap, replace=False))

    for task in tasks:
        # The proxy, measured once per aux task on exactly the molecules TTT will adapt — not on the
        # full test fold. Probing all 998 when only 256 are adapted is 4x the work for rows that are
        # then discarded, and it would also silently allow a mismatch between the two sets.
        by_row = {}
        with eval_mode(model):
            for i in rows:
                rec = sample_alignment(model, task, ep, int(i), encoder, spec.device)
                rec["row"] = int(i)
                by_row[int(i)] = rec
        todo = [(arm, k, lr) for aux, arm, k, lr, ok, _ in pending if ok and aux == task.name]

        # Per aux task: its target's own shift along its own axis. Headless and non-scalar tasks
        # have no target to be shifted, and `target_stats` returns NaN for them rather than raising.
        ts = target_stats(task, ep, ctx)
        shift = {
            "target_shift": ts.get("target_shift"),
            "target_shift_abs": ts.get("target_shift_abs"),
            **fold_sim,
        }

        for arm, k, lr in todo:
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
                    res.aux_fit.get(task.name, {}),
                    shift,
                )
            except Exception as exc:
                log(f"      {task.name:<16s} {arm:<8s} K={k:<2d} ERROR {type(exc).__name__}: {exc}")
                ckpt.append(
                    ttt_record(
                        dims(task.name, arm, k, lr),
                        skip_reason=f"error: {type(exc).__name__}: {exc}",
                    )
                )
                continue
            m["secs"] = time.time() - t1
            d = dims(task.name, arm, k, lr)
            ckpt.append(ttt_record(d, m))
            for row in m.get("_bins") or []:
                if bins is not None:
                    bins.append(bin_record(d, row))
            log(
                f"      {task.name:<16s} {arm:<8s} K={k:<2d} lr={lr:g} "
                f"dMAE={m['delta_mae']:+.4f} "
                f"[{m['label']}] helped={m['frac_helped']:.2f} "
                f"rho(gate,d)={m['spearman_gate_delta']:+.3f} shift={m['mean_abs_pred_shift']:.2e}"
            )
