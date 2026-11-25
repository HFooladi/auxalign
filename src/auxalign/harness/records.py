"""The canonical alignment record — the one schema-bearing writer.

Two rules this exists to enforce:

**Dimensions first, in a fixed order.** JSON preserves insertion order, so a record's identifying
coordinates come first and the measurements after. That makes a raw `.jsonl` readable, and it makes
the dedup key (`KEY_FIELDS`) a literal prefix of every row.

**A skipped cell is still a row.** An incompatible (encoder, aux) pair — `mask_atom` under an MLP,
`clogp` under `rdkit2d` — writes a record with `skip_reason` set and every measurement NaN. A hole
in the ladder table has to be visible; a task that never ran must not read as a task that showed
nothing.
"""

from __future__ import annotations

import math

#: Every value the `regime` column may take. It lives here rather than in `train` so that
#: `cli.py` can offer it as an argparse choice without importing torch -- the CLI defers every
#: heavy import on purpose. `train.AUX_HEAD_REGIMES` re-exports it for the behavioural modules.
#:
#:   random -- aux heads stay at initialisation; the floor for "is this head calibrated at all"
#:   probe  -- the encoder sees only the main loss; the aux head is fitted afterwards
#:   joint  -- one optimiser on L_main + lambda * L_aux
#:   meta   -- the outer loss is L_main measured AFTER K inner steps on L_aux (docs/21)
AUX_HEAD_REGIMES = ("random", "probe", "joint", "meta")

#: The regimes in which the auxiliary loss reaches the ENCODER during training, so the trunk is
#: trained through ONE objective's head and two rows differing only in `aux` are different models.
#: It lives here, beside the key fields, because it is a fact about what the `regime` column means
#: rather than about any one driver -- and because `stats.pooled` needs it without importing
#: `train`. `train.AUX_HEAD_REGIMES` is the full value set.
#:
#: Every `regime == "joint"` test in this repo was asking this question. Three of them were
#: POSITIVE tests whose wrong answer is silent, so a new regime landing on the probe branch would
#: not crash: `stats.pooled._trunk_key` merges two trunks into one bootstrap cluster and shrinks
#: every interval, `sun.groups_for` builds one shared trunk where there should be one per
#: objective, and `sun._run_trunk` passes the whole task list as the objective.
TRUNK_SEES_AUX = frozenset({"joint", "meta"})

# The dedup tuple. Changing this orphans every row already written by an in-flight sweep.
KEY_FIELDS = [
    "endpoint",
    # `curation` qualifies WHICH dataset the endpoint name refers to, so it sits next to it. The
    # raw and v1 molecule sets differ, so a cell measured under one is not a re-run of the other.
    "curation",
    "split",
    "encoder",
    "hidden",
    "featurizer",
    "aux",
    "regime",
    "seed",
]

DIM_FIELDS = KEY_FIELDS + ["tier", "modality", "target_kind", "scalar_mse", "needs_head"]

# Measurements, in report order. Every one is present on every row (NaN when not applicable), so a
# DataFrame built from a partial sweep still has a stable column set.
MEASURE_FIELDS = [
    "n",
    "n_scaffolds",
    "mean_cosine",
    "median_cosine",
    "frac_positive",
    "mean_g",
    "mean_h",
    "rho_sign",
    "mean_gate",
    "frac_gate_positive",
    "cos_batch",
    "ci_lo",
    "ci_hi",
    "p_cluster",
    "p_naive",
    "label",
    "icc",
    "ess",
    "bias_term",
    "instance_term",
    "sign_term",
    "geom_term",
    "recon_err",
    "recon_err_h",
    "decomp_exact",
    "frac_resid_unstable",
    "aux_loss_test",
    "aux_floor",
    "aux_informative",
    "aux_fit",
    "head_alpha",
    "test_mae",
    "test_rae",
    "test_mean_sim",
    "n_trunk_params",
    "secs",
]

NAN = float("nan")


def _clean(v):
    """JSON has no NaN/Infinity literal; emit null so the file stays valid JSON."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def alignment_record(dims: dict, measures: dict | None = None, *, skip_reason: str = "") -> dict:
    """Build one row: dimensions in fixed order, then measurements, then `skip_reason`.

    Missing measurements become `None` rather than being omitted, so `pandas.DataFrame(records)`
    has the same columns whether the sweep finished or was killed halfway.
    """
    measures = measures or {}
    rec: dict = {}
    for k in DIM_FIELDS:
        rec[k] = _clean(dims.get(k))
    for k in MEASURE_FIELDS:
        rec[k] = _clean(measures.get(k, NAN))
    rec["skip_reason"] = skip_reason
    return rec
