"""Aggregation and the ladder table.

Aggregation over seeds is mean ± std, with the seed count reported: `../xrm-molecules/CLAUDE.md`'s
rule is at least three seeds before drawing a conclusion, so a table that hides how many seeds it
averaged is unreadable.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from .records import KEY_FIELDS

TIER_ORDER = ("A_computable", "B_structure", "C_ssl", "D_output", "control")


def aggregate(records, group_keys, metrics) -> dict[tuple, dict[str, list]]:
    """Group by `tuple(r[k] for k in group_keys)`, collecting each metric over the group."""
    agg: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        key = tuple(r[k] for k in group_keys)
        for m in metrics:
            v = r.get(m)
            if v is not None:
                agg[key][m].append(v)
    return agg


def _mean_std(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return float("nan"), float("nan"), 0
    return float(v.mean()), float(v.std()), int(v.size)


def ladder_table(
    records, *, group=("endpoint", "split", "encoder", "aux"), metric: str = "mean_cosine"
) -> list[dict]:
    """One row per (group) cell: metric mean ± std over seeds, plus the significance verdict.

    `n_significant` counts seeds whose scaffold-clustered CI excluded zero on the positive side.
    That, not the mean, is what Gate 1 reads — a mean can be dragged positive by one seed.
    """
    ran = [r for r in records if not r.get("skip_reason")]
    keys = list(group)
    agg = aggregate(
        ran,
        keys,
        [metric, "mean_h", "rho_sign", "ci_lo", "ci_hi", "aux_informative", "test_mae", "n"],
    )
    tiers = {r["aux"]: r.get("tier", "") for r in ran}

    rows = []
    for key, vals in agg.items():
        m, s, n_seeds = _mean_std(vals.get(metric, []))
        h_m, _, _ = _mean_std(vals.get("mean_h", []))
        rho_m, _, _ = _mean_std(vals.get("rho_sign", []))
        ci_lo = vals.get("ci_lo", [])
        rows.append(
            {
                **dict(zip(keys, key, strict=True)),
                "tier": tiers.get(dict(zip(keys, key, strict=True)).get("aux", ""), ""),
                metric: m,
                f"{metric}_std": s,
                "mean_h": h_m,
                "rho_sign": rho_m,
                "n_seeds": n_seeds,
                "n_significant": int(
                    sum(1 for x in ci_lo if x is not None and np.isfinite(x) and x > 0)
                ),
                "all_informative": bool(all(vals.get("aux_informative", [False]))),
                "test_mae": _mean_std(vals.get("test_mae", []))[0],
            }
        )
    rows.sort(
        key=lambda r: (
            TIER_ORDER.index(r["tier"]) if r["tier"] in TIER_ORDER else 99,
            -abs(r[metric]) if np.isfinite(r[metric]) else 0,
        )
    )
    return rows


def format_ladder(rows, metric: str = "mean_cosine") -> str:
    """Render the ladder table for a terminal."""
    if not rows:
        return "(no records)"
    keys = [k for k in ("endpoint", "split", "encoder", "aux") if k in rows[0]]
    head = "  ".join(f"{k:<14s}" for k in keys)
    out = [
        f"{head}  {'tier':<14s} {metric:>12s} {'+/-':>7s} {'h':>7s} {'rho':>7s} "
        f"{'sig/n':>7s} {'info':>5s} {'MAE':>7s}",
        "-" * (len(head) + 70),
    ]
    for r in rows:
        cells = "  ".join(f"{str(r[k]):<14s}" for k in keys)
        out.append(
            f"{cells}  {r['tier']:<14s} {r[metric]:>+12.4f} {r[f'{metric}_std']:>7.4f} "
            f"{r['mean_h']:>+7.3f} {r['rho_sign']:>+7.3f} "
            f"{str(r['n_significant']) + '/' + str(r['n_seeds']):>7s} "
            f"{'yes' if r['all_informative'] else 'no':>5s} {r['test_mae']:>7.4f}"
        )
    return "\n".join(out)


def skipped_summary(records) -> str:
    """Every skipped cell and why. Never let a hole in the table pass unremarked."""
    skipped = [r for r in records if r.get("skip_reason")]
    if not skipped:
        return "no cells skipped"
    by_reason: dict[str, list[str]] = defaultdict(list)
    for r in skipped:
        by_reason[r["skip_reason"]].append(f"{r['encoder']}/{r['aux']}")
    lines = [f"{len(skipped)} cells skipped:"]
    for reason, cells in sorted(by_reason.items()):
        uniq = sorted(set(cells))
        lines.append(
            f"  {reason}: {len(cells)} cells ({', '.join(uniq[:6])}"
            f"{', ...' if len(uniq) > 6 else ''})"
        )
    return "\n".join(lines)


__all__ = [
    "KEY_FIELDS",
    "aggregate",
    "ladder_table",
    "format_ladder",
    "skipped_summary",
    "tier_summary",
    "format_tier_summary",
]


def tier_summary(
    records,
    *,
    id_split: str = "random",
    shifted=("scaffold", "umap", "mw", "logp"),
    metric: str = "mean_cosine",
) -> list[dict]:
    """Per-tier alignment, in-distribution vs under shift. The direct H1 / H2 readout.

    H1 predicts an ordering across tiers by how much the target says about the label; H2 predicts
    Tier C sits at ~0. Both are statements about *tiers*, not individual tasks, so they are read
    here rather than off the per-task ladder.

    `oracle_*` controls are excluded from their tier's aggregate and reported separately: they need
    labels at test time, so folding them into a tier mean would put an undeployable number inside a
    row that otherwise describes deployable tasks.
    """
    ran = [r for r in records if not r.get("skip_reason")]
    by_tier: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in ran:
        tier = r.get("tier", "")
        if str(r.get("aux", "")).startswith("oracle"):
            tier = "oracle (not deployable)"
        bucket = "id" if r["split"] == id_split else ("shift" if r["split"] in shifted else None)
        if bucket is None:
            continue
        v = r.get(metric)
        if v is not None and np.isfinite(v):
            by_tier[tier][bucket].append(v)
            by_tier[tier][f"{bucket}_abs"].append(abs(v))
        if bucket == "shift":
            lo = r.get("ci_lo")
            by_tier[tier]["sig"].append(bool(lo is not None and np.isfinite(lo) and lo > 0))

    order = list(TIER_ORDER) + ["oracle (not deployable)"]
    rows = []
    for tier, vals in by_tier.items():
        id_m, _, n_id = _mean_std(vals.get("id", []))
        sh_m, sh_s, n_sh = _mean_std(vals.get("shift", []))
        sig = vals.get("sig", [])
        rows.append(
            {
                "tier": tier,
                "n_cells_id": n_id,
                "n_cells_shift": n_sh,
                "id_cos": id_m,
                "shift_cos": sh_m,
                "shift_std": sh_s,
                "shift_ratio": sh_m / max(abs(id_m), 1e-3) if np.isfinite(id_m) else float("nan"),
                "frac_significant": float(np.mean(sig)) if sig else float("nan"),
            }
        )
    rows.sort(key=lambda r: order.index(r["tier"]) if r["tier"] in order else 99)
    return rows


def format_tier_summary(rows, metric: str = "mean_cosine") -> str:
    out = [
        f"{'tier':<24s} {'cells':>6s} {'ID ' + metric:>14s} {'shift ' + metric:>16s} "
        f"{'+/-':>7s} {'ratio':>6s} {'frac sig':>9s}",
        "-" * 88,
    ]
    for r in rows:
        out.append(
            f"{r['tier']:<24s} {r['n_cells_shift']:>6d} {r['id_cos']:>+14.4f} "
            f"{r['shift_cos']:>+16.4f} {r['shift_std']:>7.4f} {r['shift_ratio']:>6.1f} "
            f"{r['frac_significant']:>9.2f}"
        )
    return "\n".join(out)
