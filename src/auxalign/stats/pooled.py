"""Pooling a sweep: exclusion bounds, multiplicity control, and the rig's resolution limit.

Three problems this exists to fix, all of which make the current tables read stronger than the data
support.

**1. A negative result has to name the effect size it excludes.** `CLAUDE.md` requires it and no
phase has done it. "Tier C ≈ 0" is not a finding until it is "SSL alignment is excluded above
|cos| = X"; without X, a null that merely lacked power is indistinguishable from a null that ruled
something out. :func:`exclusion_bound` is that number.

**2. Per-cell significance is near the noise floor.** The median clustered CI half-width on a fold's
mean cosine is ~0.015, while Tier C sits at 0.001-0.003 and `clogp` on lipophilicity at 0.022. So a
per-cell "CI excludes zero" resolves almost nothing, and counting such cells (21-42% of them clear,
*including* in Tier C) measures fold size more than it measures alignment. :func:`resolution` states
the floor so a table can be read against it.

**3. Nothing corrects for multiplicity.** `bh_qvalues` has been in this module's sibling since the
start and no gate calls it. A 1368-cell sweep with per-cell CIs and no FDR control produces exactly
the significance rates observed. :func:`bh_annotate` applies it, and the raw count is reported
alongside so the inflation stays visible — the same convention the per-molecule/clustered comparison
already follows.

**Pooling clusters by trunk, not by cell.** Cells sharing a (endpoint, split, encoder, seed) share a
trained trunk, so their errors are not independent — the same reason molecules are clustered by
scaffold one level down. Resampling trunks rather than cells is what keeps a pooled interval honest.
"""

from __future__ import annotations

import numpy as np

from ..harness.records import TRUNK_SEES_AUX
from .clustered import bh_qvalues, cluster_bootstrap_ci

# A cell's identifying trunk. Every aux task measured on one of these shares its Jacobian, its main
# head and its optimizer noise.
# `curation` belongs here for a reason that does not announce itself: `_trunk_key` uses
# `record.get`, so omitting it would not crash — a raw trunk and a v1 trunk on the same
# (endpoint, split, encoder, seed) would silently merge into one bootstrap cluster and the pooled
# interval would come out wrong.
# The Sun-setting axes belong here for the same silent-failure reason `curation` does. Under
# `regime="joint"` the trunk is trained through ONE aux task's head at ONE aux_weight, so two joint
# rows differing only in `aux` are different trunks -- and `depth`/`branch_depth` change the trunk
# outright. `_trunk_key` reads with `.get`, so omitting them would not crash; it would merge
# distinct trunks into one bootstrap cluster and shrink every interval. Additive and backward
# compatible: rows written before these axes existed carry `None` uniformly, so their clustering is
# unchanged.
TRUNK_KEYS = (
    "endpoint",
    "curation",
    "split",
    "encoder",
    "seed",
    "regime",
    "depth",
    "branch_depth",
    "aux_weight",
)


def _finite(records, key):
    return [r for r in records if r.get(key) is not None and np.isfinite(r[key])]


def _trunk_key(record) -> str:
    """The cluster label. `aux` joins it under the regimes that train the trunk through a head.

    `TRUNK_KEYS`' comment above states the rule and the tuple could not express it: under
    `regime="joint"` the trunk is trained through ONE aux task's head, so `run_sun` and `joint.py`
    build one trunk per objective and two joint rows differing only in `aux` are different models.
    Under `probe` the opposite holds -- one trunk serves every aux task, and that sharing is what
    makes the ladder a comparison rather than a set of unrelated runs, so splitting those would
    claim an independence the design does not have.

    `meta` answers this the same way as `joint` and for the same reason -- its inner loop descends
    ONE objective's head -- so the test is `TRUNK_SEES_AUX` rather than `== "joint"`. Left as the
    latter, two meta rows differing only in `aux` would land in one bootstrap cluster and shrink
    every interval, which is a failure with no symptom.

    Inert on every legacy row: `regime` is absent or `"probe"` in every phase1/2/3 record, so no
    pooled interval outside the sun/joint arms moves.
    """
    key = "|".join(str(record.get(k)) for k in TRUNK_KEYS)
    if record.get("regime") in TRUNK_SEES_AUX:
        key += "|" + str(record.get("aux"))
    return key


def resolution(records, *, lo_key: str = "ci_lo", hi_key: str = "ci_hi") -> dict:
    """The rig's per-cell resolution: how large an effect a single cell can actually see.

    Reported as the median half-width of the clustered CI. An effect below this is not resolvable
    from one cell however many stars its p-value earns.
    """
    w = [
        (r[hi_key] - r[lo_key]) / 2.0
        for r in records
        if r.get(lo_key) is not None
        and r.get(hi_key) is not None
        and np.isfinite(r[lo_key])
        and np.isfinite(r[hi_key])
    ]
    if not w:
        return {"n": 0, "median_half_width": float("nan"), "p90_half_width": float("nan")}
    return {
        "n": len(w),
        "median_half_width": float(np.median(w)),
        "p90_half_width": float(np.percentile(w, 90)),
    }


def pool(records, *, value_key: str = "mean_cosine", n_boot: int = 5000, seed: int = 42) -> dict:
    """Pooled mean of a per-cell statistic, with a CI that resamples **trunks**.

    Cells are the observations; trunks are the clusters. Returns NaN bounds when fewer than two
    trunks contribute, for the same reason `cluster_bootstrap_ci` does: one cluster resampled is
    itself, and a zero-width interval would read as certainty.
    """
    rows = _finite(records, value_key)
    if not rows:
        return {
            "n_cells": 0,
            "n_trunks": 0,
            "mean": float("nan"),
            "ci_lo": float("nan"),
            "ci_hi": float("nan"),
        }
    vals = np.array([r[value_key] for r in rows], dtype=float)
    # A single string rather than a tuple: `_cluster_codes` sorts the labels, and a mixed
    # (str, str, str, int) tuple lands in an object array that numpy refuses to order.
    trunks = [_trunk_key(r) for r in rows]
    lo, hi = cluster_bootstrap_ci(vals, trunks, n_boot=n_boot, seed=seed)
    return {
        "n_cells": len(rows),
        "n_trunks": len(set(trunks)),
        "mean": float(vals.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
    }


def exclusion_bound(records, *, value_key: str = "mean_cosine", **kw) -> dict:
    """The effect size a null result actually excludes.

    ``bound = max(|ci_lo|, |ci_hi|)`` on the pooled mean: effects larger than this in magnitude are
    inconsistent with the data at the interval's level. This is the number a negative result must
    quote — "no alignment" is unfalsifiable, "alignment excluded above |cos| = 0.004" is not.

    `excludes_zero` is reported next to it because the two answer different questions: whether the
    effect is distinguishable from zero, and how big an effect the data could still hide.
    """
    p = pool(records, value_key=value_key, **kw)
    lo, hi = p["ci_lo"], p["ci_hi"]
    bound = float(max(abs(lo), abs(hi))) if np.isfinite(lo) and np.isfinite(hi) else float("nan")
    return {
        **p,
        "exclusion_bound": bound,
        "excludes_zero": bool(np.isfinite(lo) and np.isfinite(hi) and (lo > 0 or hi < 0)),
    }


def bh_annotate(records, *, p_key: str = "p_cluster", q_key: str = "q_cluster") -> list[dict]:
    """Attach BH q-values to a family of cells, in place-ish (returns the same dicts).

    The family is whatever `records` is — choosing it is a modelling decision the caller owns, so
    this function does not silently pick one.
    """
    q = bh_qvalues([r.get(p_key, np.nan) for r in records])
    for r, qv in zip(records, q, strict=True):
        r[q_key] = None if not np.isfinite(qv) else float(qv)
    return records


def significance_counts(records, *, alpha: float = 0.05) -> dict:
    """Raw vs FDR-controlled significant-cell counts, side by side.

    Both are reported for the reason the naive/clustered pair already is: the gap between them is
    the inflation, and hiding either one hides the diagnosis.
    """
    n = len(records)
    raw = sum(
        1
        for r in records
        if r.get("ci_lo") is not None
        and r.get("ci_hi") is not None
        and np.isfinite(r.get("ci_lo", np.nan))
        and (r["ci_lo"] > 0 or r["ci_hi"] < 0)
    )
    annotated = bh_annotate(list(records))
    q_sig = sum(1 for r in annotated if r.get("q_cluster") is not None and r["q_cluster"] < alpha)
    p_sig = sum(
        1
        for r in records
        if r.get("p_cluster") is not None
        and np.isfinite(r.get("p_cluster", np.nan))
        and r["p_cluster"] < alpha
    )
    return {
        "n_cells": n,
        "ci_excludes_zero": raw,
        "p_cluster_sig": p_sig,
        "bh_q_sig": q_sig,
        "frac_ci": raw / n if n else float("nan"),
        "frac_q": q_sig / n if n else float("nan"),
    }


def divergent(record, *, base_key: str = "base_mae", delta_key: str = "delta_mae") -> bool:
    """Did adaptation diverge in this cell, rather than adapt?

    Criterion: ``delta_mae > base_mae`` — the adapted model is more than twice as wrong as the
    unadapted one. That is a solver failure, not a measurement of the aux task, and it is the same
    phenomenon the lr/K sweep documents deliberately at aggressive step sizes (`null_random` costs
    +1.40 MAE at lr 1e-2, K=30).

    **Stated as a rule and applied uniformly because it is not neutral.** At the headline
    configuration (5 seeds) it removes **4 cells out of 1200** — all `dmpnn`, three of them
    `oracle_residual`, the largest being `caco2_wang`/`mw`/seed 3 with ΔMAE +4.46 against a baseline
    of 0.77. Those four move three of the five oracle numbers substantially: Caco-2 from −7.5% to
    +12.4% of baseline, clearance from +2.3% to +8.5%, LD50 from +4.1% to +9.4%. One diverged cell
    dominates a 40-cell mean because divergence is unbounded above while the effects are a few
    percent. A filter that changes a headline must be a criterion decided in advance, reported with
    its count, and shown both ways; it must never be a judgement made per endpoint.
    `divergence_report` produces the count and names the cells.

    (An earlier version of this docstring said "one cell out of 720" with a different set of
    downstream numbers. That was measured at 3 seeds and was never updated when the headline moved
    to 5; the figures above are recomputed from the current records.)
    """
    b, d = record.get(base_key), record.get(delta_key)
    if b is None or d is None or not np.isfinite(b) or not np.isfinite(d):
        return False
    return bool(d > b)


def divergence_report(records, **kw) -> dict:
    """How many cells diverged, and which — so an exclusion is never silent."""
    div = [r for r in records if divergent(r, **kw)]
    return {
        "n_total": len(records),
        "n_divergent": len(div),
        "cells": [
            {
                k: r.get(k)
                for k in ("endpoint", "split", "encoder", "seed", "aux", "base_mae", "delta_mae")
            }
            for r in div
        ],
    }


def by_group(records, group_key: str, *, value_key: str = "mean_cosine", **kw) -> list[dict]:
    """Pooled effect, exclusion bound and multiplicity-controlled counts, per group.

    The table a results doc should print instead of a column of per-cell significance counts.
    """
    groups: dict = {}
    for r in records:
        groups.setdefault(r.get(group_key), []).append(r)
    out = []
    for g, rows in groups.items():
        out.append(
            {
                group_key: g,
                **exclusion_bound(rows, value_key=value_key, **kw),
                **significance_counts(rows),
            }
        )
    return sorted(out, key=lambda d: -abs(d["mean"]) if np.isfinite(d["mean"]) else 0.0)


def format_pooled(rows: list[dict], group_key: str) -> str:
    head = (
        f"{group_key:<16s}{'mean':>9s}{'ci_lo':>9s}{'ci_hi':>9s}{'excl.bound':>12s}"
        f"{'cells':>7s}{'trunks':>8s}{'CI sig':>8s}{'BH sig':>8s}"
    )
    lines = [head, "-" * len(head)]
    for r in rows:
        lines.append(
            f"{str(r[group_key]):<16s}{r['mean']:+9.4f}{r['ci_lo']:+9.4f}{r['ci_hi']:+9.4f}"
            f"{r['exclusion_bound']:12.4f}{r['n_cells']:7d}{r['n_trunks']:8d}"
            f"{r['ci_excludes_zero']:8d}{r['bh_q_sig']:8d}"
        )
    return "\n".join(lines)
