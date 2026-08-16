"""The aux-task selection: what it refuses to select, and why.

Every filter here corresponds to something that actually topped a measured ladder. On the v1 test
arm `feat_stat_match` — an output-space task with no target, sitting exactly at its floor — was the
highest-|cos| deployable task on both Caco-2 and clearance, and `null_random` itself ranked first of
eleven on clearance. A selector that only sorts by |cos| returns controls.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.select import select_aux

pytestmark = pytest.mark.unit

SHIFTED = ("scaffold", "umap", "mw", "logp")


def _rows(aux, *, cos, informative=True, endpoint="aqsoldb", probe_which="val", flip=False):
    """One (endpoint, aux) group: 4 shifted splits x 2 encoders x 3 seeds = 24 trunks."""
    out = []
    for i, split in enumerate(SHIFTED):
        for encoder in ("mlp", "dmpnn"):
            for seed in (0, 1, 2):
                # `flip` alternates the SIGN across cells while holding the magnitude — the
                # signature of noise, and the thing pooling |cos| would reward.
                sign = -1 if (flip and (i + seed) % 2 == 0) else 1
                out.append(
                    {
                        "endpoint": endpoint,
                        "curation": "v1",
                        "split": split,
                        "encoder": encoder,
                        "seed": seed,
                        "aux": aux,
                        "head_alpha_mode": "val",
                        "probe_which": probe_which,
                        "mean_cosine": sign * cos,
                        "cos_batch": sign * cos,
                        "aux_informative_val": informative,
                        "aux_informative": informative,
                        "skip_reason": "",
                    }
                )
    return out


def _corpus(**kw):
    """A realistic field: two real tasks, a floor-sitter, the control, and a label-reading probe."""
    return (
        _rows("clogp", cos=0.05, **kw)
        + _rows("tpsa", cos=0.09, **kw)
        + _rows("hbd", cos=0.07, **kw)
        + _rows("mw", cos=0.03, **kw)
        + _rows("feat_stat_match", cos=0.20, informative=False, **kw)
        + _rows("null_random", cos=0.01, informative=False, **kw)
        + _rows("oracle_residual", cos=0.90, **kw)
    )


def _sel(records, **kw):
    return select_aux(records, curation="v1", n_boot=200, **kw)["endpoints"]["aqsoldb"]


def test_a_task_at_its_floor_is_not_selected_however_high_its_cosine():
    """`feat_stat_match` has the largest |cos| in the corpus by 2x and must still be rejected."""
    r = _sel(_corpus())
    assert "feat_stat_match" not in r["aux_tasks"]
    why = {d["aux"]: d["reason"] for d in r["rejected"]}
    assert "informative" in why["feat_stat_match"]


def test_the_control_and_the_oracle_are_never_candidates():
    r = _sel(_corpus())
    assert "null_random" not in r["aux_tasks"], "the floor control cannot be a recommendation"
    assert "oracle_residual" not in r["aux_tasks"], "it needs the label at test time"


def test_the_top_n_are_the_eligible_tasks_in_magnitude_order():
    r = _sel(_corpus(), top_n=3)
    assert r["selected"] == ["tpsa", "hbd", "clogp"]


def test_clogp_is_appended_when_it_does_not_make_the_cut():
    """Every endpoint carries the same reference column, or the cross-endpoint claim is unreadable."""
    records = _corpus()
    r = _sel(records, top_n=2)
    assert r["selected"] == ["tpsa", "hbd"]
    assert r["always_included"] == ["clogp"]
    assert r["aux_tasks"] == ["tpsa", "hbd", "clogp"]


def test_clogp_is_not_duplicated_when_it_does_make_the_cut():
    r = _sel(_corpus(), top_n=3)
    assert r["aux_tasks"].count("clogp") == 1


def test_a_sign_flipping_task_does_not_outrank_a_consistent_weaker_one():
    """Pooling signed values then taking |mean| is the whole point.

    `noisy` has a larger per-cell magnitude than `mw` but its sign alternates across cells. Pooling
    |cos| would rank it above every real task; pooling signed values collapses it toward zero, which
    is the honest answer for a quantity whose direction does not replicate.
    """
    records = _corpus() + _rows("rotb", cos=0.15, flip=True)
    r = _sel(records, top_n=4)
    ranks = {d["aux"]: d["rank"] for d in r["ranking"]}
    assert ranks["rotb"] > ranks["mw"], "a sign-flipping task outranked a consistent one"
    assert "rotb" not in r["selected"]


def test_nothing_clearing_the_floor_is_reported_rather_than_returned_quietly():
    """Clearance's real shape: every task inside the information-free control's interval."""
    flat = (
        _rows("clogp", cos=0.002)
        + _rows("tpsa", cos=0.003)
        + _rows("hbd", cos=0.001)
        + _rows("null_random", cos=0.010, informative=False)
    )
    r = _sel(flat)
    assert r["n_clearing_floor"] == 0
    assert all(not d["clears_floor"] for d in r["ranking"])
    assert r["floor"]["bound"] > max(d["abs_mean"] for d in r["ranking"])


def test_the_selection_margin_exposes_a_near_tie():
    """tpsa 0.09 vs hbd 0.07 at top_n=1 is a 0.02 margin; a coin flip must not read as a decision."""
    r = _sel(_corpus(), top_n=1)
    assert r["selection_margin"] == pytest.approx(0.02, abs=5e-3)


def test_selecting_on_the_val_arm_cannot_silently_fall_back_to_test():
    """A file with only test-probed rows must raise, not return a test-fold selection."""
    with pytest.raises(ValueError, match="probe_which"):
        select_aux(_corpus(probe_which="test"), curation="v1", probe_which="val", n_boot=200)


def test_informativeness_is_read_from_the_val_flag_not_the_test_one():
    """The whole blindness argument rests on this one lookup."""
    rows = _rows("tpsa", cos=0.09) + _rows("clogp", cos=0.05) + _rows("hbd", cos=0.07)
    for r in rows:
        if r["aux"] == "tpsa":
            r["aux_informative_val"] = False  # blind flag says no
            r["aux_informative"] = True  # test flag says yes
    r = _sel(rows)
    assert "tpsa" not in r["aux_tasks"], "the selector read the test-fold informativeness flag"


def test_the_test_arm_filters_on_the_test_flag():
    """The informed comparator `rank_agreement` scores against.

    Every test-probed row written before 2026-08-16 carries `aux_informative_val` as null, so keying
    both arms off the val flag rejected the entire test arm and made the rank agreement `n/a` over
    0 tasks on all five endpoints — an unmeasurable protocol check that looked like a result.
    """
    rows = _rows("tpsa", cos=0.09, probe_which="test") + _rows(
        "clogp", cos=0.05, probe_which="test"
    )
    for r in rows:
        r["aux_informative_val"] = None  # as every legacy test row actually is
    r = select_aux(rows, curation="v1", probe_which="test", n_boot=200)["endpoints"]["aqsoldb"]
    assert r["selected"] == ["tpsa", "clogp"], "the test arm rejected everything"


def test_rank_agreement_is_measurable_when_both_arms_are_present():
    from auxalign.select import rank_agreement

    # Four tasks minimum: `rank_agreement` returns NaN below that rather than reporting a rank
    # correlation over three points, which would be noise wearing a number.
    records = []
    for aux, cos_val, cos_test in (
        ("tpsa", 0.09, 0.08),
        ("clogp", 0.05, 0.06),
        ("hbd", 0.07, 0.07),
        ("mw", 0.03, 0.02),
    ):
        records += _rows(aux, cos=cos_val, probe_which="val")
        test_rows = _rows(aux, cos=cos_test, probe_which="test")
        for r in test_rows:
            r["aux_informative_val"] = None
        records += test_rows
    out = rank_agreement(records, curation="v1", n_boot=200)
    assert np.isfinite(out["aqsoldb"]["spearman"])
    assert out["aqsoldb"]["n_tasks"] == 4


def test_cos_batch_is_selectable_and_can_disagree_with_the_per_sample_ranking():
    """Instance-TTT and batch-TTT are governed by different measurements, so the selection is too."""
    records = _rows("clogp", cos=0.05) + _rows("tpsa", cos=0.09)
    for r in records:  # reverse the batch-level ordering
        r["cos_batch"] = 0.09 if r["aux"] == "clogp" else 0.05
    per_sample = _sel(records, top_n=1, value_key="mean_cosine")["selected"]
    batch = _sel(records, top_n=1, value_key="cos_batch")["selected"]
    assert per_sample == ["tpsa"] and batch == ["clogp"]


def test_every_ranked_task_reports_its_trunk_count():
    """A pooled interval over one trunk is not an interval; the count has to travel with it."""
    r = _sel(_corpus())
    for d in r["ranking"]:
        assert d["n_trunks"] == 24
        assert np.isfinite(d["ci_lo"]) and np.isfinite(d["ci_hi"])
