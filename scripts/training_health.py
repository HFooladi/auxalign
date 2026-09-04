"""Are BOTH tasks actually being learned, at every split point and every aux weight?

The gate that has to pass before any TTT number off these trunks means anything. Everything
downstream of a badly-trained trunk is a measurement of the bad training, and until `val_loss_aux`
landed the records could not tell the two apart: the per-epoch curve carried the TRAIN aux loss,
and a 1.3M-parameter trunk drives that from 0.99 to 0.09 for `null_random` exactly as readily as
for `clogp`. The val-fold loss read against `aux_floor_val` is the measure that separates them.

Six checks per (architecture, regime, lambda, aux), each of which has a distinct remedy:

  main_train_falls    the main task descended on the train fold at all
  main_val_falls      it descended on the VAL fold too, and is not rising at the kept epoch
  aux_train_falls     the aux objective descended -- under `joint` from the curve, under `probe`
                      from the head's own SGD stage (`head_sgd_loss_first/last`), which is the only
                      aux trajectory that exists there because the aux head never enters the trunk
                      optimizer
  aux_val_falls       the aux VAL loss descended (joint only; NaN under probe by construction)
  aux_generalizes     `aux_loss_val < 0.9 * aux_floor_val` -- the memorization check
  ridge_interior      the selected head ridge is not at either end of RIDGE_GRID, which would mean
                      the search hit a wall rather than found an optimum

plus `truncation`: early stopping fires on MAIN val MAE alone with patience 12 and restores the
whole state dict, so a joint run can be cut off while the aux head is still descending and nothing
else in the record would say so. `results/sun_weights_report.txt` already measured the kept epoch at
15 of 27.9 run with the aux loss 60% above its final value. `pct_aux_left` reports how much of the
aux descent was thrown away, per setting.

    uv run python scripts/training_health.py results/sun_aqsoldb_max

Failures are printed, never dropped: `max_gain.py` carries the flag as a column so a hole in the
grid stays visible.

**`null_random` is SUPPOSED to fail `aux_generalizes` and `ridge_interior`.** Its target carries no
information, so a head that generalized on it would mean the rig was leaking, and the ridge being
pinned at the top of the grid is the correct response to a noise target (`test_head_fitting.py::
test_noise_target_is_shrunk_hard`). The floor failing those two is the floor working. Read the
verdict column for `clogp` rows; read the `null_random` rows as a control on the checks themselves.
"""

import json
import sys
from collections import defaultdict

import numpy as np

from auxalign.train import RIDGE_GRID

STEM = sys.argv[1] if len(sys.argv) > 1 else "results/sun_aqsoldb_max"
STEM = STEM[: -len(".jsonl")] if STEM.endswith(".jsonl") else STEM
CURVES, CELLS = f"{STEM}_curves.jsonl", f"{STEM}.jsonl"

# The curve's trunk identity. Deliberately NOT the cell key: one trunk serves every (arm, K, lr,
# ttt_adapt) measured on it, so joining on those would multiply every curve by 24.
TRUNK = (
    "endpoint",
    "curation",
    "split",
    "encoder",
    "hidden",
    "depth",
    "branch_depth",
    "aux",
    "regime",
    "aux_weight",
    "seed",
)
# What a row is reported under. Seeds and splits are averaged over; the axes the user chooses
# between are not.
SETTING = ("depth", "branch_depth", "regime", "aux_weight", "aux")


def _rows(path):
    try:
        with open(path) as f:
            return [json.loads(line) for line in f if line.strip()]
    except FileNotFoundError:
        sys.exit(f"no such file: {path}\n(pass the sweep STEM, e.g. results/sun_aqsoldb_max)")


def _fell(series):
    """Did it descend from the first epoch to the kept one? NaN-safe, and NaN if unmeasurable."""
    s = [v for v in series if v is not None and np.isfinite(v)]
    if len(s) < 2:
        return np.nan
    return float(s[-1] < s[0])


def main() -> int:
    curves, cells = _rows(CURVES), _rows(CELLS)
    live = [c for c in cells if not c.get("skip_reason")]
    print(f"{len(curves)} curve rows, {len(cells)} cells ({len(live)} live) from {STEM}*.jsonl\n")

    # One trunk's curve, in epoch order. Keyed WITHOUT the real aux name: under probe the curve
    # writer records `aux: ""` because the trunk never saw an aux loss, and one such trunk serves
    # every aux task. Joining on the cell's own `aux` therefore misses every probe curve -- which
    # silently reported the entire probe half of the grid as unmeasurable.
    by_trunk = defaultdict(list)
    for r in curves:
        by_trunk[tuple(r.get(k) for k in TRUNK)].append(r)
    for rows in by_trunk.values():
        rows.sort(key=lambda r: r["epoch"])

    def curve_key(cell):
        d = {k: cell.get(k) for k in TRUNK}
        if cell.get("regime") != "joint":
            d["aux"] = ""  # the shared trunk's curve
        return tuple(d[k] for k in TRUNK)

    # One entry per (trunk, aux) -- a cell's TTT axes (arm/K/lr/ttt_adapt) do not change any of
    # this, and the fit fields are bitwise identical across them, so the first cell wins.
    seen = {}
    for c in live:
        seen.setdefault(tuple(c.get(k) for k in TRUNK), c)

    per_setting = defaultdict(lambda: defaultdict(list))
    n_no_curve = 0
    for key, cell in seen.items():
        rows = by_trunk.get(curve_key(cell), [])
        if not rows:
            n_no_curve += 1
        best = next(
            (r["epoch"] for r in rows if r.get("is_best")), rows[-1]["epoch"] if rows else 0
        )
        kept = [r for r in rows if r["epoch"] <= best]
        setting = tuple(dict(zip(TRUNK, key, strict=True))[k] for k in SETTING)
        joint = cell.get("regime") == "joint"
        acc = per_setting[setting]

        acc["main_train_falls"].append(_fell([r["train_loss_main"] for r in kept]))
        acc["main_val_falls"].append(_fell([r["val_loss_main"] for r in kept]))
        if joint:
            acc["aux_train_falls"].append(_fell([r["train_loss_aux"] for r in kept]))
            acc["aux_val_falls"].append(_fell([r["val_loss_aux"] for r in kept]))
        else:
            # No aux term ever reached the trunk, so there is no aux curve by construction; the
            # head's own SGD stage is the only aux trajectory that exists here, and it only exists
            # at branch_depth > 0 (at 0 the readout is solved in closed form).
            f, la = cell.get("head_sgd_loss_first"), cell.get("head_sgd_loss_last")
            acc["aux_train_falls"].append(
                float(la < f) if f is not None and la is not None else np.nan
            )
            acc["aux_val_falls"].append(np.nan)

        floor, loss = cell.get("aux_floor_val"), cell.get("aux_loss_val")
        acc["aux_generalizes"].append(
            float(loss < 0.9 * floor) if floor and loss is not None else np.nan
        )
        alpha = cell.get("head_alpha")
        acc["ridge_interior"].append(
            float(alpha not in (RIDGE_GRID[0], RIDGE_GRID[-1])) if alpha is not None else np.nan
        )

        acc["best_epoch"].append(best)
        acc["n_epochs"].append(len(rows))
        # How much of the aux descent early stopping threw away: (kept - final) / (first - final).
        if joint and rows:
            aux = [r["val_loss_aux"] if r["val_loss_aux"] is not None else np.nan for r in rows]
            if np.isfinite(aux).sum() >= 2:
                a0, a_keep, a_end = aux[0], aux[min(best, len(aux) - 1)], aux[-1]
                span = a0 - a_end
                acc["pct_aux_left"].append(100.0 * (a_keep - a_end) / span if span > 1e-12 else 0.0)
    if n_no_curve:
        print(f"WARNING: {n_no_curve} (trunk, aux) pairs had no curve rows to read\n")

    def m(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if len(v) else np.nan

    checks = (
        "main_train_falls",
        "main_val_falls",
        "aux_train_falls",
        "aux_val_falls",
        "aux_generalizes",
        "ridge_interior",
    )
    hdr = ("arch", "regime", "lam", "aux", "n", *[c[:11] for c in checks], "ep/run", "auxleft%")
    print(
        f"{hdr[0]:>5s} {hdr[1]:>6s} {hdr[2]:>5s} {hdr[3]:>12s} {hdr[4]:>3s} "
        + " ".join(f"{h:>11s}" for h in hdr[5:11])
        + f" {'ep/run':>9s} {'auxleft%':>8s}  verdict"
    )
    n_fail = 0
    for setting in sorted(per_setting, key=lambda s: (s[4], s[2], s[3], -s[0])):
        d, bd, regime, lam, aux = setting
        acc = per_setting[setting]
        vals = {c: m(acc[c]) for c in checks}
        # A check is FAILED only when it was measurable and did not hold in every trunk. NaN means
        # "not defined in this regime", which is not a failure -- and must not read as one.
        bad = [c for c, v in vals.items() if np.isfinite(v) and v < 1.0]
        n_fail += bool(bad)
        left = m(acc["pct_aux_left"]) if acc["pct_aux_left"] else np.nan
        cells_txt = " ".join(
            ("     -     " if not np.isfinite(v) else f"{100 * v:10.0f}%") for v in vals.values()
        )
        print(
            f"{d},{bd:<3d} {regime:>6s} {lam:>5g} {aux:>12s} {len(acc['best_epoch']):>3d} "
            f"{cells_txt} {m(acc['best_epoch']):>4.0f}/{m(acc['n_epochs']):<4.0f} "
            f"{left:>8.0f}  " + ("FAIL: " + ",".join(bad) if bad else "pass")
        )
    real = [s for s in per_setting if s[4] != "null_random"]
    n_fail_real = sum(
        bool(
            [c for c in checks if np.isfinite(m(per_setting[s][c])) and m(per_setting[s][c]) < 1.0]
        )
        for s in real
    )
    print(f"\n{n_fail} of {len(per_setting)} settings failed at least one measurable check")
    print(f"{n_fail_real} of {len(real)} excluding `null_random`, which is MEANT to fail")
    print(
        "  aux_generalizes and ridge_interior -- a noise target that generalized would be a leak."
    )
    print("(- = the check is undefined in that regime, not a failure)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
