"""The label-free gate: can we tell, *without labels*, when a TTT step will help?

This is the transplant deliverable. An aux task with positive mean alignment is not yet useful —
MolTTT's panel had a coin-flip direction with a heavier harm tail, so "always adapt" lost. What
would make TTT deployable is a per-molecule signal, computable on an unlabeled test molecule, that
predicts the *sign* of the outcome.

The candidate is ``gate = sign(r_aux) · h``:

* ``h = cos(∇ŷ, ∇ẑ)`` is pure Jacobian geometry — no labels, no targets.
* ``sign(r_aux)`` is observable because the aux target is computable from the molecule.

Their product is exactly the label-free half of ``cos = sign(r_main)·sign(r_aux)·h``. The only
missing factor is ``sign(r_main)``, which needs the label. So the gate is right precisely when the
main residual's sign is predictable from the aux residual's — which is the `rho_sign` mechanism.

**The bar to beat is not zero.** MolTTT's best label-free gate reached AUC 0.526 and lost to never
adapting. A gate is only a result if it beats *both* trivial policies out of sample.
"""

from __future__ import annotations

import numpy as np


def gate_values(align_records) -> np.ndarray:
    """``sign(r_aux) · h`` per molecule. NaN for any task where the decomposition does not hold."""
    return np.array(
        [r["s_aux"] * r["h"] if np.isfinite(r.get("h", np.nan)) else np.nan for r in align_records],
        dtype=np.float64,
    )


def auc(scores, labels) -> float:
    """ROC AUC via the rank-sum identity, NaN-tolerant, no sklearn import.

    `labels` is boolean: True = the outcome we want the score to be high for.
    """
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=bool)
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    from scipy.stats import rankdata

    ranks = rankdata(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_threshold(scores, deltas) -> dict:
    """Choose the gate threshold that minimizes total ΔMAE on a fit set.

    The policy is "adapt when ``gate > tau``". `tau` is swept over the observed score values rather
    than a fixed grid, so the search covers every distinct decision boundary the data admits and no
    more. The objective is realized ΔMAE, not accuracy: a gate that gets many small cases right and
    a few large ones wrong is worse than useless, and accuracy cannot see that.
    """
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    ok = np.isfinite(s) & np.isfinite(d)
    s, d = s[ok], d[ok]
    if s.size == 0:
        return {"tau": float("nan"), "fit_delta": float("nan"), "n": 0}

    candidates = np.unique(np.concatenate([[-np.inf], s, [np.inf]]))
    best_tau, best = float("nan"), np.inf
    for tau in candidates:
        # Adapting only where the gate fires; the rest keep the baseline, contributing 0.
        total = float(d[s > tau].sum())
        if total < best:
            best, best_tau = total, float(tau)
    return {"tau": best_tau, "fit_delta": best / max(s.size, 1), "n": int(s.size)}


def policy_deltas(scores, deltas, tau: float) -> dict:
    """Mean ΔMAE under always-adapt, never-adapt, and the gated policy.

    All three on the same molecules, so they are directly comparable. `never` is identically 0 by
    construction — it is listed anyway because it is the policy to beat, and a table that omits it
    invites reading a negative `gated` value as success when `always` was already more negative.
    """
    s = np.asarray(scores, dtype=np.float64)
    d = np.asarray(deltas, dtype=np.float64)
    ok = np.isfinite(s) & np.isfinite(d)
    s, d = s[ok], d[ok]
    if s.size == 0:
        return {"always": float("nan"), "never": 0.0, "gated": float("nan"), "n": 0}

    fires = s > tau
    return {
        "always": float(d.mean()),
        "never": 0.0,
        "gated": float(d[fires].sum() / s.size),
        "frac_gated_on": float(fires.mean()),
        "n": int(s.size),
    }


# A gate must beat chance, not merely beat zero. MolTTT's best label-free gate reached 0.526.
MIN_AUC = 0.65
# ...and it must actually fire. A gate that adapts 1% of molecules is "never adapt" with extra steps.
MIN_FIRING_FRACTION = 0.05


def evaluate_gate(
    fit_scores,
    fit_deltas,
    eval_scores,
    eval_deltas,
    *,
    min_auc: float = MIN_AUC,
    min_firing: float = MIN_FIRING_FRACTION,
) -> dict:
    """Fit tau on one fold, evaluate on another. The only honest way to report a gate.

    Fitting and evaluating on the same molecules makes any gate look good — the threshold sweep has
    enough freedom to carve out the helped cases exactly. Held-out evaluation is what distinguishes
    a rule from a memorization.

    ``beats_both`` requires **four** things, not two, and the extra two are not pedantry:

    * ``gated < always`` and ``gated < 0`` — better than both trivial policies.
    * ``auc >= min_auc`` — the score genuinely ranks helped above harmed.
    * ``frac_gated_on >= min_firing`` — the gate actually adapts something.

    Without the last two, pure noise passes. Measured: on random scores against random outcomes, the
    threshold sweep chose tau = 2.12, which fired on 1.5% of held-out molecules (6 of 400) whose
    summed delta happened to land at −5e-4 — reported as beating both policies while AUC was 0.47.
    That is "never adapt" plus luck, and it is exactly the result this machinery exists to refuse.

    ``criteria`` is returned alongside so a near-miss is auditable rather than a bare False.
    """
    fit = fit_threshold(fit_scores, fit_deltas)
    pol = policy_deltas(eval_scores, eval_deltas, fit["tau"])
    helped = np.asarray(eval_deltas, dtype=np.float64) < 0
    a = auc(eval_scores, helped)

    criteria = {
        "beats_always": bool(np.isfinite(pol["gated"]) and pol["gated"] < pol["always"]),
        "beats_never": bool(np.isfinite(pol["gated"]) and pol["gated"] < 0.0),
        "auc_above_chance": bool(np.isfinite(a) and a >= min_auc),
        "fires_enough": bool(pol.get("frac_gated_on", 0.0) >= min_firing),
    }
    return {
        **fit,
        **{f"eval_{k}": v for k, v in pol.items()},
        "auc": a,
        "criteria": criteria,
        "beats_both": all(criteria.values()),
    }


def split_by_cluster(clusters, frac: float = 0.5, seed: int = 0):
    """Split molecule indices into fit/eval by **scaffold**, never by molecule.

    A molecule-level split would put members of the same congeneric series on both sides, so the
    threshold would be fit on near-copies of what it is then tested on — the same dependence that
    makes a per-molecule significance test anti-conservative, relocated into the gate evaluation.
    """
    clusters = np.asarray(clusters, dtype=object)
    uniq = np.unique(clusters)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(uniq)
    n_fit = max(1, int(frac * len(uniq)))
    fit_set = set(shuffled[:n_fit].tolist())
    is_fit = np.array([c in fit_set for c in clusters])
    return np.flatnonzero(is_fit), np.flatnonzero(~is_fit)
