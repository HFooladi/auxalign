#!/usr/bin/env python3
"""The gate between the full-test-fold runs finishing and any number from them being read.

docs/13 §9 / docs/14 §11 state what the full-fold re-run may change: which test molecules each cell
is scored on, and nothing else. This script checks that claim row by row against the capped run,
and checks every row against the committed fold pins. It reads no headline number.

Per (capped, full) pair of record files:

  rows          the same cell keys and the same skip rows in both
  scored        every live full row: `instance_cap` null, `n_eval == n_test_fold == n`
  fold          `test_fold_sha` equals the pin of its (endpoint, split, seed) -- the row was scored
                on the deposited fold
  training      `test_mae`, `val_mae`, `best_epoch`, `n_epochs` bitwise equal to the capped row:
                the trained model never sees the cap
  uncapped      where the capped row already scored the whole fold, every TTT measurement is
                bitwise equal too (base/ttt/delta MAE)
  curves        the per-epoch training curves are bitwise identical

then runs `scripts/training_health.py` on each full run (docs/13 §6) for the record.

    uv run python scripts/paper_full_checks.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from auxalign.data.paper_folds import fold_id, load_pins  # noqa: E402
from auxalign.sun import SUN_CURVE_KEY_FIELDS, SUN_KEY_FIELDS  # noqa: E402

PAIRS = [
    ("paper_main", "paper_main_full"),
    ("paper_adme", "paper_adme_full"),
    ("paper_clogp_feature", "paper_clogp_feature_full"),
]
# Full-fold runs with no capped source (docs/14 §12): nothing to compare training against, so
# they get the fold checks only -- whole fold scored, test fold matches its pin, nothing missing.
UNPAIRED = [("paper_clogp_feature_adme_full", 60), ("paper_clogp_rawbits_full", 135)]
TRAINING = ["test_mae", "val_mae", "best_epoch", "n_epochs"]
SCORING = ["n", "base_mae", "ttt_mae", "delta_mae"]


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path) if line.strip()]


def check_pair(capped_name: str, full_name: str, pins: dict) -> list[str]:
    cp, fp = REPO / f"results/{capped_name}.jsonl", REPO / f"results/{full_name}.jsonl"
    if not fp.exists():
        return [f"{fp.name}: missing -- run ./scripts/run_paper_full.sh {full_name} --merge"]
    key = lambda r: tuple(r[k] for k in SUN_KEY_FIELDS)  # noqa: E731
    capped = {key(r): r for r in load(cp)}
    full = {key(r): r for r in load(fp)}
    bad: list[str] = []

    if set(capped) != set(full):
        bad.append(
            f"{full_name}: {len(set(capped) - set(full))} cells missing, "
            f"{len(set(full) - set(capped))} extra"
        )
    n_live = n_uncapped = 0
    for k, f in full.items():
        c = capped.get(k)
        if c is None:
            continue
        if bool(f["skip_reason"]) != bool(c["skip_reason"]):
            # An error row in one run only is a real difference, reported rather than skipped.
            bad.append(f"{k}: skip differs: {c['skip_reason']!r} vs {f['skip_reason']!r}")
            continue
        if f["skip_reason"]:
            continue
        n_live += 1
        if f["instance_cap"] is not None or not f["n_eval"] == f["n_test_fold"] == f["n"]:
            bad.append(f"{k}: scored {f['n_eval']} of {f['n_test_fold']} (cap {f['instance_cap']})")
        pin = pins[fold_id(f["endpoint"], f["split"], f["seed"])]
        if f["test_fold_sha"] != pin["sha_test"] or f["n_test_fold"] != pin["n_test"]:
            bad.append(f"{k}: test fold does not match its pin")
        for field in TRAINING:
            if f[field] != c[field]:
                bad.append(f"{k}: {field} {c[field]!r} -> {f[field]!r}: training moved")
        if c["n"] == f["n_test_fold"]:
            n_uncapped += 1
            for field in SCORING:
                if f[field] != c[field]:
                    bad.append(f"{k}: {field} differs on a fold the cap never touched")

    cc, fc = (REPO / f"results/{n}_curves.jsonl" for n in (capped_name, full_name))
    if cc.exists() and fc.exists():
        ck = lambda r: tuple(r[k] for k in SUN_CURVE_KEY_FIELDS)  # noqa: E731
        a, b = {ck(r): r for r in load(cc)}, {ck(r): r for r in load(fc)}
        if a != b:
            diff = sum(1 for k in set(a) | set(b) if a.get(k) != b.get(k))
            bad.append(f"{full_name}: {diff} training-curve rows differ from the capped run")

    status = "ok" if not bad else f"{len(bad)} FAILURES"
    print(f"  {full_name}: {n_live} live rows, {n_uncapped} on never-capped folds -- {status}")
    for line in bad[:20]:
        print(f"      {line}")
    if len(bad) > 20:
        print(f"      ... and {len(bad) - 20} more")
    return bad


def check_unpaired(name: str, n_live_expected: int, pins: dict) -> list[str]:
    fp = REPO / f"results/{name}.jsonl"
    if not fp.exists():
        return [f"{fp.name}: missing -- run ./scripts/run_paper_full.sh {name} --merge"]
    live = [r for r in load(fp) if not r["skip_reason"]]
    bad: list[str] = []
    if len(live) != n_live_expected:
        bad.append(f"{name}: {len(live)} live rows, expected {n_live_expected}")
    for f in live:
        k = tuple(f[x] for x in SUN_KEY_FIELDS)
        if f["instance_cap"] is not None or not f["n_eval"] == f["n_test_fold"] == f["n"]:
            bad.append(f"{k}: scored {f['n_eval']} of {f['n_test_fold']} (cap {f['instance_cap']})")
        pin = pins[fold_id(f["endpoint"], f["split"], f["seed"])]
        if f["test_fold_sha"] != pin["sha_test"] or f["n_test_fold"] != pin["n_test"]:
            bad.append(f"{k}: test fold does not match its pin")
    status = "ok" if not bad else f"{len(bad)} FAILURES"
    print(f"  {name}: {len(live)} live rows, no capped source (fold checks only) -- {status}")
    for line in bad[:20]:
        print(f"      {line}")
    return bad


def main() -> int:
    pins = load_pins()
    print("=== full-fold run vs capped run ===")
    failures = [b for c, f in PAIRS for b in check_pair(c, f, pins)]
    failures += [b for n, k in UNPAIRED for b in check_unpaired(n, k, pins)]
    for _, full in PAIRS[:2]:
        stem = REPO / f"results/{full}"
        if Path(f"{stem}_curves.jsonl").exists():
            print(f"\n=== training health: {full} ===")
            subprocess.run([sys.executable, str(REPO / "scripts/training_health.py"), str(stem)])
    if failures:
        print(f"\nGATE FAILED: {len(failures)} problem(s). Read no number off the full runs.")
        return 1
    print("\ngate passed: the full runs differ from the capped runs only in which molecules were")
    print("scored. Next: scripts/paper_results.py --main results/paper_main_full.jsonl ...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
