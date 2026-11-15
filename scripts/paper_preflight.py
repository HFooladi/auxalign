#!/usr/bin/env python3
"""Prove this host reproduces the paper run on disk before spending ~150 GPU-h on its successor.

The 2026-11-15 re-run changes ONE thing: the main head's output layer is no longer refit by ridge
regression after training (`refit_main_head: false`, recorded as `main_head_fit: "sgd"`). That is
only a clean statement if everything else is bitwise the run on disk -- and it is not
automatically: the MLP path is deterministic on one host but NOT across GPU models (2026-10-15:
caco2/scaffold/seed 0 re-trained on an RTX 4090 stopped at epoch 17 against the recorded 24, test
MAE 0.358 vs 0.362). So this script re-trains reference cells and refuses unless they match.

Three checks, all must pass:

1. **Ridge reproduction.** Reference cells re-run WITH the refit, on the whole fold, must reproduce
   `test_mae`, `val_mae`, `best_epoch`, `base_mae` and `ttt_mae` bitwise against the archived
   whole-fold files (`results/ridge_head/paper_main_full.jsonl` / `paper_adme_full.jsonl`). This is
   what makes the old and new results differ by the head fit and nothing else.
2. **The switch touches only the head.** The same cells WITHOUT the refit must keep `best_epoch`,
   `n_epochs`, `aux_loss_val` and `aux_loss_train` bitwise (the trunk and the aux head never see
   the refit), record `main_head_fit == "sgd"`, and score every test molecule.
3. **Folds.** With `--folds`, every one of the 135 paper folds is loaded and checked against its
   committed pin (`auxalign/data/paper_folds.json`): sizes, content digest, and no structure in two
   folds. ~15 min, which is why it is a flag; the launcher always passes it.

On success it writes `results/paper_preflight.ok` naming the commit and host; the launcher refuses
to start without a stamp for the current HEAD.

Until 2026-11-15 this script proved the capped -> whole-fold step instead (reference rows in
`paper_main.jsonl` / `paper_adme.jsonl`, checks "capped reproduction" and "the cap touches only
scoring"); `git log -p` has that form.

    uv run python scripts/paper_preflight.py --folds
"""

from __future__ import annotations

import argparse
import json
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

STAMP = REPO / "results" / "paper_preflight.ok"

# (record file, endpoint, split, seed). One cheap fold (caco2: 82 test molecules), the largest
# fold, which also exercises the UMAP cache (aqsoldb umap seed 1: 924), and one Biogen fold, so
# both record files are covered. The files are the ARCHIVED ridge-refit whole-fold runs.
REFERENCE = [
    ("results/ridge_head/paper_main_full.jsonl", "caco2_wang", "scaffold", 0),
    ("results/ridge_head/paper_main_full.jsonl", "aqsoldb", "umap", 1),
    ("results/ridge_head/paper_adme_full.jsonl", "hlm_fang", "scaffold", 0),
]
# The frozen point of docs/13, plus its null.
FROZEN = dict(depth=2, branch_depth=2, regime="joint", aux_weight=1.0, steps=30, lr=0.001)
MATCH = ["endpoint", "split", "seed", "depth", "branch_depth", "regime", "aux_weight", "aux"]
MATCH += ["arm", "steps", "lr", "ttt_adapt"]
MODEL_FIELDS = ["test_mae", "val_mae", "best_epoch"]
SCORE_FIELDS = ["base_mae", "ttt_mae", "n"]
# What the refit cannot reach: it runs after the best epoch is restored and replaces only the main
# head's output layer, so the stopping point and both aux losses are the trunk's own.
TRUNK_FIELDS = ["best_epoch", "n_epochs", "aux_loss_val", "aux_loss_train"]


def _cfg(endpoint, split, seed, refit) -> dict:
    return {
        "name": "preflight",
        "endpoints": [endpoint],
        "curation": "v1",
        "splits": [split],
        "encoders": ["mlp"],
        "seeds": [seed],
        "featurizer": "morgan",
        "regimes": ["joint"],
        "aux_weights": [FROZEN["aux_weight"]],
        "aux_tasks": ["clogp", "null_random"],
        "architectures": {"mlp": [[FROZEN["depth"], FROZEN["branch_depth"]]]},
        "hidden": {"mlp": 512},
        "arms": ["instance"],
        "steps": [FROZEN["steps"]],
        "ttt_lrs": [FROZEN["lr"]],
        "ttt_adapt": ["trunk"],
        "ttt_optimizer": "sgd",
        "epochs": 60,
        "patience": 12,
        "device": "cuda",
        "instance_cap": None,
        "refit_main_head": refit,
        "record_curves": False,
    }


def _recorded(path: str, endpoint: str, split: str, seed: int) -> list[dict]:
    want = {"endpoint": endpoint, "split": split, "seed": seed, **FROZEN, "arm": "instance"}
    out = []
    with open(REPO / path) as fh:
        for line in fh:
            r = json.loads(line)
            if not r.get("skip_reason") and all(r.get(k) == v for k, v in want.items()):
                out.append(r)
    return out


def _run(cfg: dict, tmp: Path) -> list[dict]:
    from auxalign.sun import run_sun, spec_from_dict

    spec = spec_from_dict({**cfg, "results_dir": str(tmp)})
    return [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]


def check_cells() -> list[str]:
    failures = []
    for path, ep, split, seed in REFERENCE:
        n0 = len(failures)
        old = {r["aux"]: r for r in _recorded(path, ep, split, seed)}
        if set(old) != {"clogp", "null_random"}:
            failures.append(f"{ep}/{split}/{seed}: reference rows missing in {path}")
            continue
        with tempfile.TemporaryDirectory() as t:
            ridge = _run(_cfg(ep, split, seed, True), Path(t) / "ridge")
            sgd = _run(_cfg(ep, split, seed, False), Path(t) / "sgd")
        for new in ridge:
            o = old[new["aux"]]
            for k in MODEL_FIELDS + SCORE_FIELDS:
                if new[k] != o[k]:
                    failures.append(
                        f"ridge {ep}/{split}/{seed}/{new['aux']}: {k} {new[k]!r} != recorded "
                        f"{o[k]!r}"
                    )
        same_host = {r["aux"]: r for r in ridge}
        for new in sgd:
            c = same_host[new["aux"]]
            for k in TRUNK_FIELDS:
                if new[k] != c[k]:
                    failures.append(
                        f"sgd {ep}/{split}/{seed}/{new['aux']}: {k} moved with the head fit"
                    )
            if new["main_head_fit"] != "sgd":
                failures.append(f"sgd {ep}/{split}/{seed}: recorded {new['main_head_fit']!r}")
            if not new["n_eval"] == new["n_test_fold"] == new["n"]:
                failures.append(
                    f"sgd {ep}/{split}/{seed}: scored {new['n_eval']} of {new['n_test_fold']}"
                )
        print(f"  {ep}/{split}/seed{seed}: {'ok' if len(failures) == n0 else 'FAIL'}")
    return failures


def check_folds() -> list[str]:
    from auxalign.data.loaders import load_endpoint
    from auxalign.data.paper_folds import (
        FOLDS,
        PAPER_ENDPOINTS,
        PAPER_SEEDS,
        PAPER_SPLITS,
        fold_id,
        fold_pin,
        load_pins,
    )

    pins, failures = load_pins(), []
    for e in PAPER_ENDPOINTS:
        for s in PAPER_SPLITS:
            for sd in PAPER_SEEDS:
                ep = load_endpoint(e, split=s, seed=sd, curation="v1")
                fid = fold_id(e, s, sd)
                if fold_pin(ep) != pins[fid]:
                    failures.append(f"{fid}: does not match its pin")
                sets = [{ep.smiles[int(i)] for i in ep.idx(w)} for w in FOLDS]
                if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
                    failures.append(f"{fid}: a structure is in two folds")
        print(f"  folds {e}: {'ok' if not failures else 'FAIL'}")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folds", action="store_true", help="also check all 135 paper folds")
    args = ap.parse_args()

    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
    print(f"preflight at {head[:10]} on {socket.gethostname()}")
    failures = check_cells()
    if args.folds:
        failures += check_folds()
    if failures:
        STAMP.unlink(missing_ok=True)
        print("\nPREFLIGHT FAILED -- this host does not reproduce the run on disk:")
        print("\n".join(f"  {f}" for f in failures))
        return 1
    STAMP.write_text(
        json.dumps({"head": head, "host": socket.gethostname(), "folds": args.folds}) + "\n"
    )
    print(f"\npreflight passed -> {STAMP.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
