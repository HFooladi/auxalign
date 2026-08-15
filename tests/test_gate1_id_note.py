"""Gate 1's in-distribution note, and which tasks it is allowed to name.

Alignment on the `random` split used to be reported as a violation of H3 for every task that showed
it — including `oracle_label`, whose cosine is +1 identically by construction. Five label-dependent
cells per encoder in that list taught the reader to skim it, and the one entry that would signal a
real defect was buried among them: `null_random` is information-free but *label-free*, so alignment
on it is the measurement manufacturing signal rather than a property of the data.
"""

from __future__ import annotations

import pytest

from auxalign.gates import format_gate1, gate_1

pytestmark = pytest.mark.unit

SHIFTED = ("scaffold", "umap", "mw")


def _rec(aux, split, encoder="mlp", seed=0, ci_lo=0.01, cos=0.05):
    """One alignment record with an interval excluding zero on the positive side."""
    return {
        "endpoint": "aqsoldb",
        "curation": "v1",
        "split": split,
        "encoder": encoder,
        "hidden": 512,
        "featurizer": "morgan",
        "aux": aux,
        "regime": "probe",
        "seed": seed,
        "mean_cosine": cos,
        "rho_sign": -0.2,
        "ci_lo": ci_lo,
        "ci_hi": cos + 0.02,
        "aux_informative": True,
        "n": 400,
        "n_scaffolds": 200,
    }


def _records(aux_names):
    out = []
    for aux in aux_names:
        for enc in ("mlp", "dmpnn"):
            out.append(_rec(aux, "random", enc))
            for sp in SHIFTED:
                out.append(_rec(aux, sp, enc, cos=0.15))
    return out


def test_label_dependent_tasks_are_excluded_and_counted():
    """They align on every split by construction, so naming them is noise — but the exclusion is
    reported rather than silent, so it stays auditable."""
    res = gate_1(_records(["clogp", "oracle_label", "oracle_residual", "probe_label_snr1p0"]))
    named = " ".join(res["id_split_hits"])
    assert "clogp" in named
    for control in ("oracle_label", "oracle_residual", "probe_label_snr1p0"):
        assert control not in named, f"{control} aligns by construction and must not be named"
    # two encoders x three label-dependent tasks
    assert len(res["id_split_hits_label_dependent"]) == 6


def test_null_random_is_kept_and_escalated():
    """The one entry that indicates a defect rather than a property of the data.

    It is information-free but computable without the label, so it is NOT excluded by the
    label-dependence rule — and when it appears the note has to say what to do about it.
    """
    res = gate_1(_records(["clogp", "null_random"]))
    assert any("null_random" in h for h in res["id_split_hits"])
    text = format_gate1(res)
    assert "null_random" in text
    assert "check the head fit" in text


def test_no_escalation_when_the_floor_is_clean():
    res = gate_1(_records(["clogp", "mw"]))
    text = format_gate1(res)
    assert "alignment on the in-distribution" in text
    assert "check the head fit" not in text


def test_note_explains_the_mechanism_rather_than_claiming_a_violation():
    """A fitted model shrinks toward the mean, so sign(r_main) tracks the label — and therefore any
    label-correlated aux target — with no shift at all. Measured on curated AqSolDB: slope of
    yhat on y = 0.741, corr(r_main, cLogP) = +0.23 on the in-distribution fold."""
    text = format_gate1(gate_1(_records(["clogp"])))
    assert "shrinks toward the mean" in text
    assert "shift RATIO" in text
    assert "H3 predicts" not in text, "the old wording asserted a violation that does not hold"


def test_unregistered_task_is_treated_as_deployable():
    """A results file may name a task that has since left the registry; it must not crash, and the
    safe default is to keep reporting it rather than silently drop it."""
    res = gate_1(_records(["clogp", "a_task_that_no_longer_exists"]))
    assert any("a_task_that_no_longer_exists" in h for h in res["id_split_hits"])
