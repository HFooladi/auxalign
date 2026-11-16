#!/usr/bin/env python3
"""The gate between the no-refit re-run finishing and any number from it being read.

docs/13 §10 / docs/14 §14 / docs/17 §11 state what the 2026-11-15 re-run may change: how the main
head's output layer was fitted (`main_head_fit`: "ridge" -> "sgd"), and nothing else. This script
checks that claim row by row against the archived ridge run in `results/ridge_head/`, and checks
every row against the committed fold pins. It reads no headline number.

Per (ridge, sgd) pair of record files:

  rows          the same cell keys and the same skip rows in both
  head          every live new row says `main_head_fit == "sgd"`, every archived one "ridge"
  scored        every live new row: `instance_cap` null, `n_eval == n_test_fold == n`
  fold          `test_fold_sha` equals the pin of its (endpoint, split, seed); unpinned seeds
                (the fresh seeds 5-9) are held to the archived row instead
  trunk         `best_epoch`, `n_epochs`, `aux_loss_val`, `aux_loss_train` bitwise equal to the
                ridge row: the refit runs after training and touches only the main head, so the
                trunk and the aux head must be the same model
  curves        the per-epoch training curves are bitwise identical (they are written before the
                refit)

`scripts/paper_full_checks.py` is the same gate for the earlier capped -> whole-fold step and is
kept as it is; its `training` check compares `val_mae`/`test_mae`, which are read through the main
head and therefore DO move here, by design.

    uv run python scripts/paper_head_fit_checks.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from auxalign.data.paper_folds import fold_id, load_pins  # noqa: E402
from auxalign.sun import SUN_CURVE_KEY_FIELDS, SUN_KEY_FIELDS  # noqa: E402

NAMES = [
    "paper_main_full",
    "paper_adme_full",
    "paper_clogp_rawbits_full",
    "sun_aqsoldb_freshseeds_full",
    "sun_aqsoldb_recipe_full",
    "paper_descriptors",
]
TRUNK = ["best_epoch", "n_epochs", "aux_loss_val", "aux_loss_train"]
HEAD = ["base_mae", "ttt_mae"]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def check(name: str, pins: dict) -> list[str]:
    old_p, new_p = REPO / f"results/ridge_head/{name}.jsonl", REPO / f"results/{name}.jsonl"
    if not new_p.exists():
        return [f"{new_p.name}: missing -- merge its shards first"]
    key = lambda r: tuple(r[k] for k in SUN_KEY_FIELDS)  # noqa: E731
    old, new = {key(r): r for r in load(old_p)}, {key(r): r for r in load(new_p)}
    bad: list[str] = []
    if set(old) != set(new):
        bad.append(
            f"{name}: {len(set(old) - set(new))} cells missing, {len(set(new) - set(old))} extra"
        )
    n_live = n_moved = 0
    for k, f in new.items():
        o = old.get(k)
        if o is None:
            continue
        if bool(f["skip_reason"]) != bool(o["skip_reason"]):
            bad.append(f"{k}: skip differs: {o['skip_reason']!r} vs {f['skip_reason']!r}")
            continue
        if f["skip_reason"]:
            continue
        n_live += 1
        if f.get("main_head_fit") != "sgd" or o.get("main_head_fit") != "ridge":
            bad.append(
                f"{k}: main_head_fit {o.get('main_head_fit')!r} -> {f.get('main_head_fit')!r}"
            )
        if f["instance_cap"] is not None or not f["n_eval"] == f["n_test_fold"] == f["n"]:
            bad.append(f"{k}: scored {f['n_eval']} of {f['n_test_fold']} (cap {f['instance_cap']})")
        # The pins cover seeds 0-4. The fresh seeds (5-9) have none, so there the fold is held to
        # the archived row's instead -- the same claim, "the same molecules were scored".
        pin = pins.get(fold_id(f["endpoint"], f["split"], f["seed"]))
        want = (pin["sha_test"], pin["n_test"]) if pin else (o["test_fold_sha"], o["n_test_fold"])
        if (f["test_fold_sha"], f["n_test_fold"]) != want:
            bad.append(f"{k}: test fold does not match its {'pin' if pin else 'ridge row'}")
        for field in TRUNK:
            if f[field] != o[field]:
                bad.append(f"{k}: {field} {o[field]!r} -> {f[field]!r}: the trunk moved")
        n_moved += any(f[h] != o[h] for h in HEAD)

    oc, nc = REPO / f"results/ridge_head/{name}_curves.jsonl", REPO / f"results/{name}_curves.jsonl"
    if oc.exists() and nc.exists():
        ck = lambda r: tuple(r[k] for k in SUN_CURVE_KEY_FIELDS)  # noqa: E731
        a, b = {ck(r): r for r in load(oc)}, {ck(r): r for r in load(nc)}
        if a != b:
            diff = sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))
            bad.append(f"{name}: {diff} training-curve rows differ from the ridge run")
    elif oc.exists():
        bad.append(f"{nc.name}: missing")

    status = "ok" if not bad else f"{len(bad)} FAILURES"
    print(f"  {name}: {n_live} live rows, {n_moved} with a moved base/ttt MAE -- {status}")
    for line in bad[:20]:
        print(f"      {line}")
    if len(bad) > 20:
        print(f"      ... and {len(bad) - 20} more")
    return bad


def main() -> int:
    pins = load_pins()
    print("=== no-refit (sgd) run vs archived ridge run ===")
    failures = [b for n in NAMES for b in check(n, pins)]
    if failures:
        print(f"\nGATE FAILED: {len(failures)} problem(s). Read no number off the re-run.")
        return 1
    print("\ngate passed: the re-run differs from the ridge run only in how the main head's")
    print("output layer was fitted. Next: scripts/paper_results.py, then make artifacts.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
