"""Pick the aux tasks to run TTT on, per endpoint, without reading the test fold.

The Phase-3 sweeps so far ran one hand-written list of six aux tasks on every endpoint. That was
right while the question was "does TTT do anything at all", and it is wrong now: `docs/05` showed the
task that helps is the one matching *that endpoint's* dominant descriptor, and §12 measured Caco-2's
top two as `tpsa`/`hbd` with `clogp` dead last. A per-endpoint selection is the whole point.

**Selection reads `probe_which="val"` rows only.** Ranking on the test fold and then scoring TTT on
that same fold uses it twice, and the winner is then partly whichever task suited those particular
molecules. Every filter here is val-side too — `aux_informative_val`, not `aux_informative`, because
the test-fold flag would put the scored fold back into the choice by the side door.

Four filters, and the first two are not adjustable knobs:

* **deployable** (`test_time_available`) — TTT cannot descend a loss that needs the label.
* **informative on val** — a task sitting at its trivial-predictor floor has an uninterpretable
  alignment. On the v1 test arm `feat_stat_match` is the top-ranked deployable task on *both* small
  endpoints at 0% informative; without this filter clearance's top-3 is two controls.
* **not a probe or control** — `clogp_resid_y` is built from the label and `probe_embed_orth` is
  built to have no geometry. They belong in the field being selected from, not in a recommendation.
* **non-scalar tasks stay in.** `ecfp2048` and `rdkit2d_pca8` top the ld50 ladder and TTT runs on
  them fine. They are flagged `scalar_mse=False`: `h` is NaN, so they cannot appear in the
  h/rho_sign decomposition or carry a label-free gate, and a table mixing them with scalar tasks
  has to say which is which.

**The floor is reported beside every ranking and is not optional.** §12.4 measured `null_random`
pooled at +0.0257 on Caco-2 and +0.0097 on clearance — where it ranks *first of eleven*. A top-3 that
does not clear its own endpoint's information-free control is noise being ranked, and
:func:`select_aux` marks it `clears_floor=False` rather than quietly returning three names.

Signed means are pooled and the magnitude taken afterwards, never the reverse. Pooling `|cos|` would
reward a task whose sign flips across cells — which is the signature of noise — as though it were a
strong effect.
"""

from __future__ import annotations

import numpy as np

from .auxtasks import registry
from .stats.pooled import pool

SHIFTED_SPLITS = ("scaffold", "umap", "mw", "logp")

# Tiers whose tasks exist to probe or bracket the instrument, not to be deployed.
EXCLUDED_TIERS = frozenset({"probe", "control"})

# The floor control itself — measured and reported, never a candidate.
FLOOR_TASK = "null_random"


# The informativeness flag matches the fold being probed, and that is the whole rule: a val-probed
# ranking filters on the val-fold flag and so never reads test, while a test-probed ranking — the
# INFORMED comparator that `rank_agreement` scores the blind one against — filters on the test flag.
#
# Not cosmetic. The 14,400 test rows predate `aux_informative_val` and carry it as null, so keying
# both arms off the val flag rejected every task on the test arm and made the rank agreement `n/a`
# over 0 tasks on all five endpoints — the one number that decides whether "pickable without test
# labels" is a claim or a hope, silently unmeasurable.
INFORMATIVE_KEY = {"val": "aux_informative_val", "test": "aux_informative"}


def _eligible(rows, *, min_informative_frac: float, probe_which: str) -> tuple[bool, str]:
    """Is this (endpoint, aux) group a deployable, informative, non-probe candidate?"""
    r0 = rows[0]
    aux = r0["aux"]
    try:
        spec = registry.spec(aux)
        tier, deployable = spec.tier, bool(spec.test_time_available)
    except Exception:  # noqa: BLE001 - a record may name a task no longer registered
        tier, deployable = r0.get("tier", ""), bool(r0.get("test_time_available"))

    if not deployable:
        return False, "needs the label at test time"
    if tier in EXCLUDED_TIERS:
        return False, f"tier {tier} is an instrument probe, not a recommendation"

    key = INFORMATIVE_KEY.get(probe_which, "aux_informative_val")
    flags = [r.get(key) for r in rows]
    flags = [bool(f) for f in flags if f is not None]
    if not flags:
        return False, f"no {key} recorded (run the {probe_which} arm, or backfill)"
    frac = float(np.mean(flags))
    if frac < min_informative_frac:
        return False, f"informative on only {frac:.0%} of {probe_which} cells"
    return True, ""


def select_aux(
    records,
    *,
    curation: str,
    probe_which: str = "val",
    top_n: int = 3,
    value_key: str = "mean_cosine",
    min_informative_frac: float = 0.5,
    always_include: tuple[str, ...] = ("clogp",),
    n_boot: int = 5000,
) -> dict:
    """Rank deployable aux tasks per endpoint and take the top `top_n`.

    `value_key` picks which alignment governs the choice: `mean_cosine` is level (a) and governs
    instance-TTT; `cos_batch` is level (b) and governs batch-TTT. They are different measurements,
    not two estimates of one — see `measure/alignment.batch_alignment`.

    `always_include` names tasks appended regardless of rank, so every endpoint carries a common
    reference column. `clogp` is there because three sibling projects treated it as the default and
    the paper's claim is that the *endpoint's own* descriptor beats it — a claim that needs `clogp`
    measured everywhere to be visible.
    """
    rows = [
        r
        for r in records
        if r.get("curation") == curation
        and r.get("probe_which") == probe_which
        and r.get("head_alpha_mode") == "val"
        and r.get("split") in SHIFTED_SPLITS
        and not r.get("skip_reason")
    ]
    if not rows:
        raise ValueError(
            f"no rows with curation={curation!r}, probe_which={probe_which!r} on a shifted split. "
            "The val arm may not have been run, or the file may need `auxalign backfill`."
        )

    by_endpoint: dict[str, dict[str, list]] = {}
    for r in rows:
        by_endpoint.setdefault(r["endpoint"], {}).setdefault(r["aux"], []).append(r)

    out = {}
    for endpoint, by_aux in sorted(by_endpoint.items()):
        floor = pool(by_aux.get(FLOOR_TASK, []), value_key=value_key, n_boot=n_boot)
        # The bound the floor could still hide, not its point estimate: a task is only readable if
        # it clears the interval, not merely the mean.
        floor_bound = (
            float(max(abs(floor["ci_lo"]), abs(floor["ci_hi"])))
            if np.isfinite(floor["ci_lo"]) and np.isfinite(floor["ci_hi"])
            else float("nan")
        )

        ranked, rejected = [], []
        for aux, group in by_aux.items():
            ok, why = _eligible(
                group, min_informative_frac=min_informative_frac, probe_which=probe_which
            )
            if not ok:
                rejected.append({"aux": aux, "reason": why})
                continue
            p = pool(group, value_key=value_key, n_boot=n_boot)
            if not np.isfinite(p["mean"]):
                rejected.append({"aux": aux, "reason": f"no finite {value_key}"})
                continue
            spec = registry.spec(aux)
            ranked.append(
                {
                    "aux": aux,
                    "tier": spec.tier,
                    "scalar_mse": bool(spec.scalar_mse),
                    "mean": p["mean"],
                    "abs_mean": abs(p["mean"]),
                    "ci_lo": p["ci_lo"],
                    "ci_hi": p["ci_hi"],
                    "n_cells": p["n_cells"],
                    "n_trunks": p["n_trunks"],
                    "clears_floor": bool(np.isfinite(floor_bound) and abs(p["mean"]) > floor_bound),
                }
            )

        ranked.sort(key=lambda d: -d["abs_mean"])
        for i, d in enumerate(ranked, 1):
            d["rank"] = i

        chosen = [d["aux"] for d in ranked[:top_n]]
        extra = [a for a in always_include if a not in chosen and a in by_aux]

        # The gap between the last task selected and the first not selected. A near-tie is a
        # coin flip that the ranking presents as a decision, so it is reported rather than left
        # for a reader to compute from the table.
        margin = float("nan")
        if len(ranked) > top_n:
            margin = ranked[top_n - 1]["abs_mean"] - ranked[top_n]["abs_mean"]

        out[endpoint] = {
            "endpoint": endpoint,
            "value_key": value_key,
            "selected": chosen,
            "always_included": extra,
            "aux_tasks": chosen + extra,
            "selection_margin": margin,
            "n_clearing_floor": sum(1 for d in ranked[:top_n] if d["clears_floor"]),
            "floor": {
                "aux": FLOOR_TASK,
                "mean": floor["mean"],
                "ci_lo": floor["ci_lo"],
                "ci_hi": floor["ci_hi"],
                "bound": floor_bound,
                "n_trunks": floor["n_trunks"],
            },
            "ranking": ranked,
            "rejected": sorted(rejected, key=lambda d: d["aux"]),
        }
    return {
        "curation": curation,
        "probe_which": probe_which,
        "value_key": value_key,
        "top_n": top_n,
        "min_informative_frac": min_informative_frac,
        "always_include": list(always_include),
        "endpoints": out,
    }


def rank_agreement(records, *, curation: str, value_key: str = "mean_cosine", **kw) -> dict:
    """Spearman(val-fold ranking, test-fold ranking) per endpoint — the protocol's own check.

    This is the number that decides whether "the aux task is pickable without test labels" is a
    claim or a hope. It is computed over the *eligible* pool on each arm, so it asks whether the
    blind ranking reproduces the informed one among the tasks a selection would actually consider.

    A low value is not a bug to be tuned away. `property_split` sorts and cuts, so on `mw`/`logp` the
    val fold is shifted in the same direction as test but less far, and a task whose alignment only
    switches on at extreme shift will rank lower on val by construction. If that costs the protocol
    its ranking, the honest report is that val-fold selection does not transfer on property splits.
    """
    from scipy import stats

    def _ranking(probe_which: str) -> dict[str, dict[str, float]]:
        try:
            sel = select_aux(records, curation=curation, probe_which=probe_which, **kw)
        except ValueError:
            return {}
        return {
            ep: {d["aux"]: d["abs_mean"] for d in r["ranking"]}
            for ep, r in sel["endpoints"].items()
        }

    val, test = _ranking("val"), _ranking("test")
    out = {}
    for ep in sorted(set(val) & set(test)):
        shared = sorted(set(val[ep]) & set(test[ep]))
        if len(shared) < 4:
            out[ep] = {"spearman": float("nan"), "n_tasks": len(shared)}
            continue
        rho = stats.spearmanr([val[ep][k] for k in shared], [test[ep][k] for k in shared]).statistic
        out[ep] = {"spearman": float(rho), "n_tasks": len(shared)}
    return out


def format_selection(result: dict) -> str:
    """The table that goes into the pre-registration doc."""
    lines = [
        f"aux-task selection — curation={result['curation']}, "
        f"probe_which={result['probe_which']}, statistic={result['value_key']}, "
        f"top {result['top_n']} + {result['always_include']}",
        "",
    ]
    for ep, r in result["endpoints"].items():
        f = r["floor"]
        lines.append(f"=== {ep} ===")
        lines.append(
            f"  floor ({f['aux']}): {f['mean']:+.4f} [{f['ci_lo']:+.4f}, {f['ci_hi']:+.4f}] "
            f"over {f['n_trunks']} trunks -> anything under |{f['bound']:.4f}| is unreadable"
        )
        lines.append(f"  {'':>2s} {'aux':<18s}{'cos':>9s}{'[CI]':>21s}{'scalar':>8s}{'floor?':>8s}")
        for d in r["ranking"][: max(result["top_n"] + 3, 6)]:
            mark = "*" if d["rank"] <= result["top_n"] else " "
            lines.append(
                f"  {mark}{d['rank']:>2d} {d['aux']:<18s}{d['mean']:+9.4f}"
                f"  [{d['ci_lo']:+.4f},{d['ci_hi']:+.4f}]"
                f"{str(d['scalar_mse']):>8s}{'yes' if d['clears_floor'] else 'NO':>8s}"
            )
        lines.append(
            f"  -> {r['aux_tasks']}  (margin rank{result['top_n']}-to-"
            f"rank{result['top_n'] + 1} = {r['selection_margin']:+.4f}, "
            f"{r['n_clearing_floor']}/{result['top_n']} clear the floor)"
        )
        if r["n_clearing_floor"] == 0:
            lines.append(
                "  !! NOTHING clears this endpoint's own information-free control. The ranking "
                "is noise; report an exclusion bound, not a top-3."
            )
        lines.append("")
    return "\n".join(lines)


__all__ = ["format_selection", "rank_agreement", "select_aux"]
