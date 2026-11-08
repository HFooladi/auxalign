#!/usr/bin/env python3
"""The two correlation axes for the descriptor-choice experiment (`docs/17`).

**Why two.** `figures.CLOGP_DOMINANCE` is a *descriptive* axis: `|r(cLogP, y)|` over every molecule
in the endpoint, used only to order and label the nine endpoints, never to fit, select or gate. That
licence is exactly why it may read test labels. The moment an auxiliary task is *chosen* by its
correlation -- which is the whole point of `docs/17` -- the quantity doing the choosing must be
computable in the deployment condition. So:

- `dominance`: `|r(descriptor, y)|` over the whole curated dataset, one number per
  (endpoint, descriptor). Split-invariant, descriptive, the x-axis of the figure's endpoint ordering.
- `folds`: `measure.design.target_stats` per (endpoint, descriptor, split, seed) -- train labels
  only, nothing from `y[test]`. This is what the blind rule of `docs/17` §5 reads.

Both are written to `results/descriptor_dominance.json` rather than pasted into a module, because a
hand-typed table is a second number waiting to disagree (`CLOGP_DOMINANCE` is pinned in source and
held to the data by a slow test; this one is generated on demand and read by the analysis script).

Nothing here loads a model or a result file: it is a property of the data and the folds alone, so it
can run before the sweep it describes.

Run: `uv run python scripts/descriptor_axis.py` (add `--quick` for one seed while iterating).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from auxalign.auxtasks import registry  # noqa: E402
from auxalign.data.loaders import load_endpoint  # noqa: E402
from auxalign.data.paper_folds import (  # noqa: E402
    PAPER_CURATION,
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    sha_of_smiles,
)
from auxalign.measure.design import DesignContext, target_stats  # noqa: E402

OUT = REPO / "results/descriptor_dominance.json"

# The candidate set, FROZEN in docs/17 §2: the registered Tier-A scalars of
# `auxtasks/tier_a_computable.py::_SCALARS`, in the order that module defines them. It is the set
# the repo already had, not one chosen after looking at any correlation -- which is what keeps the
# candidate list out of the selection.
CANDIDATES = ["clogp", "tpsa", "mw", "hbd", "hba", "rotb", "fcsp3", "aromprop"]


def descriptor_context(ep) -> DesignContext:
    """A `DesignContext` carrying ONLY the RDKit descriptor basis, cached per endpoint.

    `target_stats(task, ep)` with no context rebuilds that basis once per candidate task, which is
    8 x 8 x N RDKit parses per fold -- the exact cost `DesignContext`'s own docstring was written
    about ("it dominated the sweep"). The basis is a function of the molecules alone, and the
    molecule set is identical across every split and seed of one endpoint (a split is an index
    assignment), so one build per endpoint serves all fifteen folds. Measured here: ~25 minutes for
    one seed without this, well under a minute per endpoint with it.

    `Zc_train` is deliberately an empty array: it is a per-TRUNK quantity that `target_stats` never
    reads, and this script loads no model. Anything else that reads `Zc_train` off this object
    would be a bug, so it is left obviously empty rather than plausibly wrong.
    """
    from auxalign.auxtasks.tier_a_computable import _SCALARS, _per_molecule

    names = list(_SCALARS)
    cols = [_per_molecule(ep.smiles, _SCALARS[n][0]) for n in names]
    return DesignContext(
        Zc_train=np.zeros((0, 0)), descriptors=np.stack(cols, axis=1), descriptor_names=names
    )


def dominance_row(ep, name: str) -> float:
    """`|r(descriptor, y)|` over EVERY molecule in the endpoint -- the descriptive axis.

    Read off the task's own standardized targets rather than a second RDKit call, so the figure and
    the aux objective cannot disagree about what the descriptor is: standardization is affine and a
    correlation is affine-invariant, so it changes nothing here.
    """
    task = registry.get(name).fit(ep)
    t = np.asarray(task.targets, dtype=np.float64).ravel()
    y = np.asarray(ep.y, dtype=np.float64).ravel()
    ok = np.isfinite(t) & np.isfinite(y)
    if ok.sum() < 3 or t[ok].std() == 0:
        return float("nan")
    return abs(float(np.corrcoef(t[ok], y[ok])[0, 1]))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="seed 0 only, for iterating")
    p.add_argument("--out", default=str(OUT))
    a = p.parse_args()
    seeds = [0] if a.quick else PAPER_SEEDS

    dominance: dict[str, dict[str, float]] = {}
    folds: dict[str, dict[str, dict]] = {}
    # Per endpoint: the cached descriptor basis and the digest of the molecule set it was built
    # from. The digest is checked on every later fold of that endpoint, because reusing a basis
    # across a DIFFERENT molecule set would silently correlate one endpoint's descriptors with
    # another's labels -- and curation changes which molecules exist (CLAUDE.md).
    ctx_cache: dict[str, tuple[DesignContext, str]] = {}

    for endpoint in PAPER_ENDPOINTS:
        for split in PAPER_SPLITS:
            for seed in seeds:
                ep = load_endpoint(
                    endpoint, split=split, seed=seed, curation=PAPER_CURATION, annotate=False
                )
                digest = sha_of_smiles(ep.smiles)
                if endpoint not in ctx_cache:
                    ctx_cache[endpoint] = (descriptor_context(ep), digest)
                ctx, want = ctx_cache[endpoint]
                if want != digest:
                    raise AssertionError(
                        f"{endpoint} {split} seed{seed}: molecule set differs from the fold the "
                        "descriptor basis was built on; the cache would be wrong"
                    )
                if endpoint not in dominance:
                    # Split-invariant, so computed once per endpoint on whichever fold loads first.
                    dominance[endpoint] = {n: dominance_row(ep, n) for n in CANDIDATES}
                    print(
                        f"  {endpoint:22s} n={len(ep.y):5d}  "
                        + " ".join(f"{n}={dominance[endpoint][n]:.3f}" for n in CANDIDATES),
                        flush=True,
                    )
                key = fold_id(endpoint, split, seed)
                folds[key] = {"endpoint": endpoint, "split": split, "seed": seed, "aux": {}}
                for name in CANDIDATES:
                    task = registry.get(name).fit(ep)
                    ts = target_stats(task, ep, ctx)
                    folds[key]["aux"][name] = {
                        k: (None if not np.isfinite(v) else round(float(v), 6))
                        for k, v in ts.items()
                    }

    # The blind rule of docs/17 section 5, evaluated on train-fold labels alone.
    for _key, rec in folds.items():
        ranked = sorted(
            (
                (abs(v["corr_train_pearson"]), n)
                for n, v in rec["aux"].items()
                if v["corr_train_pearson"] is not None
            ),
            reverse=True,
        )
        rec["blind_pick"] = ranked[0][1] if ranked else None
        rec["blind_pick_corr"] = round(ranked[0][0], 6) if ranked else None
        rec["ranking"] = [n for _, n in ranked]

    picks: dict[str, dict[str, int]] = {}
    for rec in folds.values():
        picks.setdefault(rec["endpoint"], {}).setdefault(rec["blind_pick"], 0)
        picks[rec["endpoint"]][rec["blind_pick"]] += 1

    out = {
        "candidates": CANDIDATES,
        "curation": PAPER_CURATION,
        "splits": PAPER_SPLITS,
        "seeds": seeds,
        "dominance": dominance,
        "folds": folds,
        "blind_picks_by_endpoint": picks,
        "provenance": {
            "dominance": "|r(descriptor, y)| over the whole curated dataset; descriptive only",
            "folds": "measure.design.target_stats -- train-fold labels only, deployment-legal",
        },
    }
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"\nwrote {a.out}  ({len(folds)} folds, {len(CANDIDATES)} candidates)")
    print("\nblind rule picks, per endpoint (train-fold argmax |r|):")
    for e in PAPER_ENDPOINTS:
        got = ", ".join(
            f"{k} x{v}" for k, v in sorted(picks.get(e, {}).items(), key=lambda kv: -kv[1])
        )
        print(f"  {e:22s} {got}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
