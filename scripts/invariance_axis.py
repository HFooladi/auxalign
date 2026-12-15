#!/usr/bin/env python3
"""Is the auxiliary--label relation invariant across groupings of the data? (`docs/23`)

`fig:si:clogp_folds` shows `r(cLogP, label)` inside every fold of every split, and
`sections/04-discussion.tex` reads an invariance claim off it: that the descriptors are "equally
informative for the random, scaffold, and UMAP splits ... regardless of the splitting method". This
file measures that claim instead of asserting it, for all eight Tier-A descriptors.

**The licence, stated up front: this file READS `y[test]`.** That is legal here for exactly the
reason `figures.CLOGP_DOMINANCE` may (figures/common.py: "descriptive ... used only to order and label the
nine endpoints, never to fit, select or gate"). Every quantity written here describes the folds
after the fact; none of it may ever choose an auxiliary, set a threshold or gate a result. The
deployment-legal sibling -- train-fold labels only -- is `scripts/descriptor_axis.py`'s `folds`
block, and that is the one a selection rule reads.

**Why a precompute and not part of the figure build.** The nulls and the clustered bootstrap are
~15 minutes; `make artifacts` is a six-minute build. Same arrangement as
`results/descriptor_dominance.json`, and the same consequence: once
`results/invariance_folds.json` is in `build_artifacts.INPUTS`, `make -C paper_journal artifacts`
fails until this script has been run.

**What the nulls are, and why the obvious one is wrong.** See `auxalign.stats.invariance`'s module
docstring. In short: a textbook `1/sqrt(n-3)` standard error assumes independent molecules drawn
from a superpopulation, and neither holds -- the folds partition one fixed dataset, and whole
scaffold or UMAP groups move together. Using it made AqSolDB's scaffold drift read as 11.5x its
noise floor when the honest figure is near 2x. The null here instead rebuilds the split from the
*same group structure* at the *same fold sizes*, assigning groups in random order rather than
`splits._grouped_assign`'s largest-first order -- so it holds everything fixed except the one
ingredient that turns a partition into a shift.

Run: `.venv/bin/python scripts/invariance_axis.py` (`--quick` for seed 0 and small draw counts).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from auxalign.data.featurize import featurize, murcko_scaffolds  # noqa: E402
from auxalign.data.loaders import load_endpoint  # noqa: E402
from auxalign.data.paper_folds import (  # noqa: E402
    FOLDS,
    PAPER_CURATION,
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    fold_pin,
    load_pins,
    sha_of_smiles,
)
from auxalign.data.splits import umap_labels  # noqa: E402
from auxalign.stats.invariance import (  # noqa: E402
    cluster_corr_ci_multi,
    correlation,
    excess_ratio,
    fisher_z,
    group_codes,
    naive_se_z,
    null_drift_multi,
    null_test_z,
    spread_ratio,
)

OUT = REPO / "results/invariance_folds.json"

# The same eight the docs/17 substitution test uses -- the registered Tier-A scalars, in the order
# `auxtasks/tier_a_computable.py::_SCALARS` defines them. Pinned to that module rather than retyped,
# so the two analyses cannot come to describe different sets under one word ("eight descriptors").
CANDIDATES = ["clogp", "tpsa", "mw", "hbd", "hba", "rotb", "fcsp3", "aromprop"]


def descriptor_matrix(ep) -> np.ndarray:
    """The eight Tier-A descriptor columns for one endpoint, `(n_molecules, 8)`.

    Read through the registry's own per-molecule functions rather than a second set of RDKit calls,
    so the figure and the aux objectives cannot disagree about what a descriptor is.
    """
    from auxalign.auxtasks.tier_a_computable import _SCALARS, _per_molecule

    return np.stack([_per_molecule(ep.smiles, _SCALARS[n][0]) for n in CANDIDATES], axis=1)


def scheme_groups(endpoint_cache: dict, split: str, seed: int) -> list[np.ndarray]:
    """The group structure the named split holds together -- what the null re-randomizes.

    `random` splits molecules, so its groups are singletons and the null is a plain random
    partition: for that scheme the null IS the split's own construction, which is what makes the
    random column the analysis's floor (it must come back at ratio ~1).
    """
    n = endpoint_cache["n"]
    if split == "random":
        return [np.array([i]) for i in range(n)]
    if split == "scaffold":
        return endpoint_cache["scaffold_groups"]
    return endpoint_cache["umap_groups"][seed]


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="seed 0, small draw counts, for iterating")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--n-draw", type=int, default=1000, help="re-randomization draws per scheme")
    p.add_argument("--n-boot", type=int, default=1000, help="clustered bootstrap draws per fold")
    p.add_argument("--endpoints", default="", help="comma-separated subset, for iterating")
    a = p.parse_args()
    seeds = [0] if a.quick else PAPER_SEEDS
    n_draw = 40 if a.quick else a.n_draw
    n_boot = 100 if a.quick else a.n_boot
    endpoints = [e.strip() for e in a.endpoints.split(",") if e.strip()] or PAPER_ENDPOINTS

    pins = load_pins()
    folds_out: dict[str, dict] = {}
    whole: dict[str, dict[str, float]] = {}
    nulls: dict[str, dict] = {}
    excess: dict[str, dict] = {}

    for endpoint in endpoints:
        cache: dict = {}
        obs_drift: dict[str, list] = {s: [] for s in PAPER_SPLITS}
        obs_test_z: dict[str, list] = {s: [] for s in PAPER_SPLITS}
        quotas: dict[tuple[str, int], tuple[int, int, int]] = {}

        for split in PAPER_SPLITS:
            for seed in seeds:
                ep = load_endpoint(
                    endpoint, split=split, seed=seed, curation=PAPER_CURATION, annotate=False
                )
                fid = fold_id(endpoint, split, seed)
                # The figure may only describe the folds every result was scored on. Same guard
                # build_fig_si_clogp_folds has had since it was written.
                assert fold_pin(ep) == pins[fid], f"{fid}: fold differs from paper_folds.json"
                digest = sha_of_smiles(ep.smiles)
                if not cache:
                    X, _ = featurize(endpoint, list(ep.smiles), "morgan")[:2]
                    cache = {
                        "digest": digest,
                        "n": len(ep.y_label),
                        "y": np.asarray(ep.y_label, dtype=float),
                        "D": descriptor_matrix(ep),
                        "scaffolds": np.asarray(murcko_scaffolds(list(ep.smiles)), dtype=object),
                        "scaffold_groups": None,
                        "umap_groups": {},
                        "X": X,
                    }
                    cache["scaffold_groups"] = group_codes(cache["scaffolds"])
                # A descriptor basis reused across a DIFFERENT molecule set would silently
                # correlate one endpoint's descriptors with another's labels, and curation changes
                # which molecules exist (CLAUDE.md).
                if cache["digest"] != digest:
                    raise AssertionError(
                        f"{fid}: molecule set differs; the endpoint cache is wrong"
                    )
                if split == "umap" and seed not in cache["umap_groups"]:
                    cache["umap_groups"][seed] = group_codes(
                        umap_labels(cache["X"], list(ep.smiles), seed=seed)
                    )

                D, y = cache["D"], cache["y"]
                if endpoint not in whole:
                    whole[endpoint] = {
                        n: round(correlation(D[:, j], y), 6) for j, n in enumerate(CANDIDATES)
                    }

                rec: dict = {
                    "endpoint": endpoint,
                    "split": split,
                    "seed": seed,
                    "r": {},
                    "ci": {},
                    "se_naive": {},
                    "n_scaffolds": {},
                    "delta_r": {},
                }
                rec.update(fold_pin(ep))
                idx = {f: ep.idx(f) for f in FOLDS}
                quotas[(split, seed)] = tuple(len(idx[f]) for f in FOLDS)
                for f in FOLDS:
                    i = idx[f]
                    cis = cluster_corr_ci_multi(
                        D[i], y[i], cache["scaffolds"][i], n_boot=n_boot, seed=42
                    )
                    rec["n_scaffolds"][f] = int(len(np.unique(cache["scaffolds"][i])))
                    for j, name in enumerate(CANDIDATES):
                        r = correlation(D[i, j], y[i])
                        rec["r"].setdefault(name, {})[f] = round(r, 6)
                        rec["ci"].setdefault(name, {})[f] = [
                            round(cis[j]["ci_lo"], 6),
                            round(cis[j]["ci_hi"], 6),
                        ]
                        rec["se_naive"].setdefault(name, {})[f] = round(naive_se_z(len(i)), 6)
                for name in CANDIDATES:
                    rt, re_ = rec["r"][name]["train"], rec["r"][name]["test"]
                    rec["delta_r"][name] = round(re_ - rt, 6)
                obs_drift[split].append(
                    [
                        abs(fisher_z(rec["r"][n]["test"]) - fisher_z(rec["r"][n]["train"]))
                        for n in CANDIDATES
                    ]
                )
                obs_test_z[split].append([fisher_z(rec["r"][n]["test"]) for n in CANDIDATES])
                folds_out[fid] = rec
                print(f"  {fid:34s} n_scaf(test)={rec['n_scaffolds']['test']:5d}", flush=True)

        # The matched null, one per scheme: same group structure, same fold sizes, random order.
        nulls[endpoint] = {}
        excess[endpoint] = {}
        for split in PAPER_SPLITS:
            per_seed = max(1, n_draw // len(seeds))
            dr, tz = [], []
            for si, seed in enumerate(seeds):
                g = scheme_groups(cache, split, seed)
                q = quotas[(split, seed)]
                dr.append(
                    null_drift_multi(
                        cache["D"], cache["y"], g, q, n_draw=per_seed, seed=1000 + 97 * si
                    )
                )
                tz.append(
                    null_test_z(cache["D"], cache["y"], g, q, n_draw=per_seed, seed=2000 + 97 * si)
                )
            dr = np.concatenate(dr, axis=0)
            tz = np.concatenate(tz, axis=0)
            obs = np.asarray(obs_drift[split])
            obs_z = np.asarray(obs_test_z[split])
            nulls[endpoint][split] = {
                n: {
                    "mean_abs_dz": round(float(np.nanmean(dr[:, j])), 6),
                    "p95_abs_dz": round(float(np.nanpercentile(dr[:, j], 95)), 6),
                    "sd_test_z": round(float(np.nanstd(dr[:, j], ddof=1)), 6),
                    "n_draw": int(np.isfinite(dr[:, j]).sum()),
                }
                for j, n in enumerate(CANDIDATES)
            }
            excess[endpoint][split] = {}
            for j, name in enumerate(CANDIDATES):
                e = excess_ratio(obs[:, j], dr[:, j])
                s = spread_ratio(obs_z[:, j], tz[:, j])
                excess[endpoint][split][name] = {
                    k: (None if not np.isfinite(v) else round(float(v), 6))
                    for k, v in {
                        **e,
                        "spread_obs_sd": s["obs_sd"],
                        "spread_null_sd": s["null_sd"],
                        "spread_ratio": s["ratio"],
                        "spread_p": s["p"],
                    }.items()
                }
            r = excess[endpoint][split]["clogp"]
            print(
                f"  {endpoint:22s} {split:9s} clogp obs={r['obs_mean']:.4f} "
                f"null={r['null_mean']:.4f} ratio={r['ratio']:.2f} p={r['p']:.4f}",
                flush=True,
            )

    out = {
        "schema": 1,
        "candidates": CANDIDATES,
        "curation": PAPER_CURATION,
        "splits": PAPER_SPLITS,
        "seeds": seeds,
        "partitions": list(FOLDS),
        "n_draw": n_draw,
        "n_boot": n_boot,
        "whole": whole,
        "folds": folds_out,
        "null": nulls,
        "excess": excess,
        "provenance": {
            "whole": "signed Pearson r(descriptor, Endpoint.y_label) over every curated molecule; "
            "DESCRIPTIVE only, the licence figures.CLOGP_DOMINANCE has -- never selects or gates",
            "r": "the same quantity inside each pinned fold partition; READS y[test] by design",
            "ci": "stats.invariance.cluster_corr_ci_multi, Murcko-scaffold clusters, one shared "
            "resampling plan across the eight descriptors",
            "se_naive": "1/sqrt(n-3), the independence-assuming comparator; reported only so the "
            "inflation over the clustered interval stays visible",
            "null": "stats.invariance.null_drift_multi -- the SAME group structure and fold sizes, "
            "groups assigned in random order instead of splits._grouped_assign's largest-first",
            "excess": "observed mean |dz| over the real seeds against that null; p compares the "
            "observed mean of m against the null distribution of a mean of m draws",
        },
    }
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"\nwrote {a.out}  ({len(folds_out)} folds, {len(CANDIDATES)} descriptors)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
