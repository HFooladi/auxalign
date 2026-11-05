"""How far the test fold sits from the training fold, per (endpoint, split, seed).

Two metric families, reported side by side because they answer different questions and only one of
them is new:

**Similarity to train**, Morgan radius 2 (`featurize.FP_RADIUS`, i.e. *the model's own input
space*): the mean top-5 Tanimoto from each test molecule to the training fold, and the fraction of
test molecules with a nearest neighbour at or above `NN_CLOSE_T`. This is the axis the repo already
reports alignment on (`endpoint.annotate_shift`, `SIM_EDGES`).

**Spatial statistics**, Morgan radius 3 on a 101-point grid (`data.spatial`): ΣF′, ΣG and ΣS′, the
quantities the benchmark literature characterises splits with, and the only ones with published
reference values. **These are recorded but deliberately not reported in the paper** (`docs/16` §4a
has the decision and the counts): ΣF′ is the same measurement as the similarity above (Spearman
+0.972 over the 135 folds), and ΣG, while independent of it (−0.246), measures how clumped the test
fold is *internally* — which cannot affect a per-molecule TTT result that resets parameters between
molecules. They are kept because they answer "how do your splits compare to a simulated time
split?" on demand: SIMPD asks for ΣG−ΣF′ in [10, 30] and ΣG ≥ 70, and of the 135 folds 16 fall in
the window, 1 clears the floor and 0 meet both. See `simpd_counts`.

These are properties of the **data**, not of any sweep: no model is trained and no result file is
read. They still go to an append-only JSONL through `harness.Checkpoint` rather than an npz, because
`results/shift_distances.npz` is the counter-example — it holds 5 endpoints and the `mw`/`logp`
splits, predates the four Biogen endpoints, and has nowhere to say so, so `figures.shift_distances`
serves it back as if complete. A row can carry its own provenance; a bare array cannot.

Three guards, because the dedup key cannot see the failure that matters:

1. `Checkpoint` keys on `(endpoint, curation, split, seed)` — resume and append-only.
2. `provenance.guard` on the run-constants (fingerprint radii, grid size, bootstrap, k, threshold).
3. `guard_fold_identity` on each row's `sha_train/val/test`. Fold *membership* is not in the key
   tuple and cannot be: the `_grouped_assign` fix left AqSolDB's scaffold split at identical sizes
   with different molecules, so a re-run against stale rows would find every key present, append
   zero lines and report success. A sha mismatch is an error, never a silent recompute — the same
   rule `splits._load_umap_labels` applies one level down.
"""

from __future__ import annotations

import os
import time

import numpy as np

from ..harness import provenance
from ..harness.checkpoint import Checkpoint
from .loaders import _REPO
from .paper_folds import (
    PAPER_CURATION,
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    load_pins,
)
from .similarity import mean_topk_tanimoto, morgan_bits, tanimoto_matrix
from .spatial import SPATIAL_FP, SPATIAL_GRID, spatial_fingerprints, spatial_statistics

#: Anchored at the repo root, not relative to the cwd. `make -C paper_journal artifacts` runs the
#: builder from `paper_journal/`, where a relative "results/..." resolves to a directory that does
#: not exist -- and the symptom is "no rows", i.e. indistinguishable from a cache nobody has built.
SPLIT_STATS_PATH = os.path.join(_REPO, "results/split_stats.jsonl")
SPLIT_STATS_KEY_FIELDS = ["endpoint", "curation", "split", "seed"]

#: k for the mean top-k Tanimoto. Matches `endpoint.annotate_shift`'s default, so `sim_topk` here
#: and `test_mean_sim` on every result row are the same quantity.
SIM_K = 5

#: "Inside the applicability domain" threshold on the nearest-neighbour Tanimoto. 0.4 is the
#: conventional cut for Morgan/Tanimoto; it is a reporting threshold only and nothing is selected
#: or excluded on it.
NN_CLOSE_T = 0.4

#: SIMPD's time-split targets (`SplitProblem_DescriptorAndFGDeltas` defaults in the reference
#: implementation): a split looks like a real medicinal-chemistry time split when ΣG−ΣF′ is in this
#: window AND ΣG clears the floor. Tuned on >130 Novartis lead-optimisation bioactivity projects,
#: so for public ADME/physchem regression sets these are a point of reference and never a criterion.
SIMPD_GF_WINDOW = (10.0, 30.0)
SIMPD_SUM_G_MIN = 70.0


def run_provenance() -> dict:
    """Settings that change the numbers but are not part of the dedup key."""
    from rdkit import rdBase

    return {
        "rdkit_version": rdBase.rdkitVersion,
        "fp_radius_sim": 2,
        "fp_radius_spatial": SPATIAL_FP["radius"],
        "fp_bits": SPATIAL_FP["n_bits"],
        "include_chirality": SPATIAL_FP["include_chirality"],
        "grid_points": len(SPATIAL_GRID),
        "bootstrap": False,
        "topk": SIM_K,
        "nn_close_t": NN_CLOSE_T,
    }


def fold_stats(ep, *, k: int = SIM_K, close_t: float = NN_CLOSE_T, fps_sim=None, fps_spatial=None):
    """Both metric families for one `(endpoint, split, seed)`, as a flat dict of measures.

    Reads the endpoint and writes nothing back to it: `CLAUDE.md`'s "measurement never mutates
    state" applies here as much as to the gradient probes.

    Args:
        ep: An `Endpoint`. `annotate=False` is fine and preferred — nothing here uses
            `ep.sim_to_train`, and annotating costs a radius-2 similarity pass per load.
        k: Top-k for the similarity family.
        close_t: Nearest-neighbour similarity at or above which a test molecule counts as close.
        fps_sim, fps_spatial: Precomputed radius-2 and radius-3 bit matrices for **all** of
            `ep.smiles`, in order. Passing them is what makes a 135-fold sweep cheap: the molecule
            list is identical across splits and seeds (`loaders.endpoint_from_arrays` curates and
            featurizes before splitting), so the caller fingerprints once per endpoint instead of
            once per fold. The caller must assert that identity rather than assume it.
    """
    smiles = list(ep.smiles)
    f2 = morgan_bits(smiles, radius=2) if fps_sim is None else fps_sim
    f3 = spatial_fingerprints(smiles) if fps_spatial is None else fps_spatial
    for name, fps in (("fps_sim", f2), ("fps_spatial", f3)):
        if len(fps) != len(smiles):
            raise ValueError(f"{name} has {len(fps)} rows for {len(smiles)} molecules")

    tr, va, te = ep.train, ep.val, ep.test
    out: dict = {
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
    }

    # Family 1, radius 2: what the model sees.
    topk = mean_topk_tanimoto(f2[te], f2[tr], k=k)
    nn = tanimoto_matrix(f2[te], f2[tr]).max(axis=1)
    out["sim_topk"] = float(topk.mean())
    out["sim_topk_sd"] = float(topk.std())
    out["sim_nn"] = float(nn.mean())
    out["frac_nn_close"] = float((nn >= close_t).mean())
    # The same quantity on the validation fold, so a reader can check that model selection was not
    # done on an easier distribution than the one reported.
    out["sim_topk_val"] = float(mean_topk_tanimoto(f2[va], f2[tr], k=k).mean())

    # Family 2, radius 3: what the literature reports. Only `sum_s_prime` is stored; ΣG−ΣF′ is
    # printed as its negation, because two stored columns that are each other's negative are a sign
    # error one typo away.
    sp = spatial_statistics(f3[te], f3[tr])
    out["sum_f_prime"] = sp["sum_f_prime"]
    out["sum_g"] = sp["sum_g"]
    out["sum_s_prime"] = sp["sum_s_prime"]
    return out


def split_stats_record(ep, measures: dict, *, secs: float, skip_reason: str = "") -> dict:
    """One JSONL row: identity, the fold shas it was measured on, provenance, measures."""
    rec = {
        "endpoint": ep.name,
        "curation": ep.curation,
        "split": ep.split,
        "seed": int(ep.seed),
        "sha_train": ep.fold_sha("train"),
        "sha_val": ep.fold_sha("val"),
        "sha_test": ep.fold_sha("test"),
        "skip_reason": skip_reason,
        "secs": round(float(secs), 3),
    }
    rec.update(run_provenance())
    rec.update(measures)
    return rec


def guard_fold_identity(records, pins=None, *, path: str = SPLIT_STATS_PATH) -> None:
    """Raise if any row was measured on folds other than the pinned ones.

    `provenance.guard` compares every row against one `want` dict and so cannot do this: the
    expected shas differ per row. Without it a changed splitter is invisible — the keys still match,
    the run appends nothing and reports success over stale numbers.
    """
    pins = load_pins() if pins is None else pins
    bad = []
    for r in records:
        pin = pins.get(fold_id(r["endpoint"], r["split"], int(r["seed"])))
        if pin is None:
            bad.append(
                f"    {fold_id(r['endpoint'], r['split'], int(r['seed']))}: not a pinned fold"
            )
            continue
        for which in ("train", "val", "test"):
            got, want = r.get(f"sha_{which}"), pin[f"sha_{which}"]
            if got != want:
                bad.append(
                    f"    {fold_id(r['endpoint'], r['split'], int(r['seed']))} ({which}): "
                    f"row has {str(got)[:12]}…, pin has {want[:12]}…"
                )
    if bad:
        raise ValueError(
            f"{path} holds rows measured on folds that are not the pinned ones:\n"
            + "\n".join(bad[:20])
            + (f"\n    … and {len(bad) - 20} more" if len(bad) > 20 else "")
            + "\n  The split changed under these rows, so their numbers describe folds that no "
            "longer exist. Fold membership is not part of the dedup key, so a resume would keep "
            "them and report the run complete.\n  Drop them with `auxalign invalidate` or write to "
            "a fresh path with --rebuild."
        )


def load_split_stats(path: str = SPLIT_STATS_PATH, *, check_pins: bool = True) -> list[dict]:
    """Read the rows, refusing any that are stale in provenance or in fold membership."""
    ck = Checkpoint(path, SPLIT_STATS_KEY_FIELDS)
    if not ck.records:
        raise FileNotFoundError(
            f"{path} has no rows. Build it with `auxalign split-stats --out {path}`."
        )
    want = run_provenance()
    provenance.guard(ck.records, want, path=path, fields=list(want))
    if check_pins:
        guard_fold_identity(ck.records, path=path)
    return list(ck.records)


def build_split_stats(
    path: str = SPLIT_STATS_PATH,
    *,
    endpoints=None,
    splits=None,
    seeds=None,
    curation: str = PAPER_CURATION,
    k: int = SIM_K,
    close_t: float = NN_CLOSE_T,
    check_pins: bool = True,
    verbose: bool = True,
) -> Checkpoint:
    """Measure every (endpoint, split, seed) cell not already recorded, and append it.

    Both guards run over the already-recorded rows **before** the first cell is skipped as done, so
    a stale file is an error rather than a silent no-op.
    """
    from .loaders import load_endpoint

    endpoints = list(PAPER_ENDPOINTS if endpoints is None else endpoints)
    splits = list(PAPER_SPLITS if splits is None else splits)
    seeds = [int(s) for s in (PAPER_SEEDS if seeds is None else seeds)]

    ck = Checkpoint(path, SPLIT_STATS_KEY_FIELDS)
    want = run_provenance()
    provenance.guard(ck.records, want, path=path, fields=list(want))
    if check_pins and ck.records:
        guard_fold_identity(ck.records, path=path)

    pins = load_pins() if check_pins else None
    for name in endpoints:
        base = None
        f2 = f3 = None
        for split in splits:
            for seed in seeds:
                if ck.has(name, curation, split, seed):
                    continue
                t0 = time.time()
                ep = load_endpoint(name, split=split, seed=seed, curation=curation, annotate=False)
                smiles = list(ep.smiles)
                if base is None:
                    base = smiles
                    f2, f3 = morgan_bits(smiles, radius=2), spatial_fingerprints(smiles)
                elif smiles != base:
                    # The whole cost saving rests on this being true; assert rather than assume.
                    raise AssertionError(
                        f"{name}/{split}/seed{seed}: the molecule list differs from the first fold "
                        "of this endpoint, so the cached fingerprints do not apply to it"
                    )
                if pins is not None:
                    pin = pins[fold_id(name, split, seed)]
                    for which in ("train", "val", "test"):
                        if ep.fold_sha(which) != pin[f"sha_{which}"]:
                            raise ValueError(
                                f"{fold_id(name, split, seed)} ({which}) does not match its pin in "
                                "paper_folds.json; the split has changed, so nothing measured here "
                                "would describe the folds the paper reports."
                            )
                skip = "sum_g_undefined" if len(ep.test) < 2 else ""
                measures = fold_stats(ep, k=k, close_t=close_t, fps_sim=f2, fps_spatial=f3)
                ck.append(split_stats_record(ep, measures, secs=time.time() - t0, skip_reason=skip))
                if verbose:
                    print(
                        f"  {name:22s} {split:9s} s{seed}  topk {measures['sim_topk']:.3f}  "
                        f"close {measures['frac_nn_close']:.2f}  "
                        f"sumF' {measures['sum_f_prime']:5.1f}  sumG {measures['sum_g']:5.1f}  "
                        f"G-F' {-measures['sum_s_prime']:+6.1f}" + (f"  [{skip}]" if skip else "")
                    )
    return ck


def aggregate_by_split(rows) -> dict:
    """Mean and SD over seeds for each (endpoint, split).

    Returns `{(endpoint, split): {..._mean, ..._sd, "n_seeds", "sizes"}}`. Sizes are kept as the
    sorted set over seeds so a caller can print a bare integer where every seed agrees and a range
    where they do not, which is the convention `tab:endpoints` already uses for the UMAP column.
    """
    keys = (
        "sim_topk",
        "sim_nn",
        "frac_nn_close",
        "sim_topk_val",
        "sum_f_prime",
        "sum_g",
        "sum_s_prime",
    )
    by: dict = {}
    for r in rows:
        by.setdefault((r["endpoint"], r["split"]), []).append(r)
    out: dict = {}
    for cell, rs in by.items():
        agg: dict = {"n_seeds": len(rs)}
        for key in keys:
            v = np.array([r[key] for r in rs], dtype=np.float64)
            agg[f"{key}_mean"] = float(np.nanmean(v))
            agg[f"{key}_sd"] = float(np.nanstd(v))
        for which in ("train", "val", "test"):
            agg[f"n_{which}"] = sorted({int(r[f"n_{which}"]) for r in rs})
        out[cell] = agg
    return out


def simpd_counts(rows) -> dict:
    """How many folds meet SIMPD's time-split criteria, each alone and both together.

    Reported as counts rather than a verdict column: the targets come from lead-optimisation
    bioactivity projects, so on public ADME sets they orient the reader and decide nothing.
    """
    lo, hi = SIMPD_GF_WINDOW
    in_window = [r for r in rows if lo <= -r["sum_s_prime"] <= hi]
    clears_g = [r for r in rows if r["sum_g"] >= SIMPD_SUM_G_MIN]
    both = [r for r in in_window if r in clears_g]
    return {
        "n_folds": len(rows),
        "n_window": len(in_window),
        "n_sum_g": len(clears_g),
        "n_both": len(both),
        "window_splits": sorted({r["split"] for r in in_window}),
    }
