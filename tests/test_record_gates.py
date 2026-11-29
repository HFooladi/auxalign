"""The two conditions on *which record files may be read together*.

Both were documented in CLAUDE.md as things to remember, because neither is expressible in a
`key_fields` tuple. They are checkable, and these tests pin the checks -- including the part that
is easy to get wrong in the strict direction: a *differing* aux task list is not by itself a
problem, only one that changes what is built BEFORE the objective's head.

The numbers quoted in the module under test come from the real records; here the records are
synthetic, so what is tested is the rule rather than the measurement.
"""

from __future__ import annotations

import json

import pytest

from auxalign.stats.record_gates import (
    assert_joint_comparable,
    assert_whole_fold,
    dedup_cells,
    joint_prefix,
    whole_fold_summary,
)

KEY = ("endpoint", "split", "seed", "aux", "regime", "steps")


def _write(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _cell(aux, **kw):
    base = {
        "endpoint": "aqsoldb",
        "encoder": "mlp",
        "split": "scaffold",
        "seed": 0,
        "aux": aux,
        "regime": "joint",
        "steps": 30,
        "base_mae": 0.85,
        "ttt_mae": 0.80,
        "delta_mae": -0.05,
        "instance_cap": None,
    }
    base.update(kw)
    return base


# --------------------------------------------------------------- the whole-fold gate --


def test_capped_measurement_is_refused(tmp_path):
    p = _write(tmp_path, "capped.jsonl", [_cell("clogp", instance_cap=256)])
    with pytest.raises(AssertionError, match="capped subsample"):
        assert_whole_fold([p])


def test_whole_fold_measurement_passes(tmp_path):
    p = _write(tmp_path, "full.jsonl", [_cell("clogp")])
    rep = assert_whole_fold([p])
    assert rep["full.jsonl"] == {"measured": True, "caps": {None: 1}}


def test_a_file_with_no_measurement_is_cap_irrelevant(tmp_path):
    """A curves record is measured on the train and validation folds, which `instance_cap` never
    touches -- so it is exempt by construction, not by exception, and must not need declaring."""
    rows = [{"endpoint": "aqsoldb", "epoch": 3, "train_loss_aux": 0.4, "val_loss_aux": 0.5}]
    p = _write(tmp_path, "x_curves.jsonl", rows)
    rep = assert_whole_fold([p])
    assert rep["x_curves.jsonl"]["measured"] is False
    assert "cap-irrelevant" in whole_fold_summary(rep)


def test_training_only_exempts_and_stays_visible(tmp_path):
    """The exemption is a declaration the build echoes, so a wrong one is visible, not silent."""
    p = _write(tmp_path, "screen.jsonl", [_cell("clogp", instance_cap=256)])
    rep = assert_whole_fold([p], training_only={"screen.jsonl": "fit fields only"})
    line = whole_fold_summary(rep)
    assert "EXEMPT" in line and "fit fields only" in line
    # ...and it exempts only the file named.
    q = _write(tmp_path, "other.jsonl", [_cell("clogp", instance_cap=256)])
    with pytest.raises(AssertionError, match="other.jsonl"):
        assert_whole_fold([p, q], training_only={"screen.jsonl": "fit fields only"})


# ------------------------------------------------------- the joint-comparability gate --


def test_joint_prefix_counts_only_what_precedes_the_objective():
    two = ["clogp", "null_random"]
    three = ["clogp", "null_random", "oracle_label"]
    nine = ["aromprop", "clogp", "fcsp3", "hba", "hbd", "mw", "null_random", "rotb", "tpsa"]
    # A task appended AFTER the objective cannot move its initialization.
    assert joint_prefix(two, "clogp") == joint_prefix(three, "clogp") == ["clogp"]
    # One inserted before it does.
    assert joint_prefix(nine, "clogp") == ["aromprop", "clogp"]
    # And the objective's own position is what matters, not the list length.
    assert joint_prefix(two, "null_random") == two
    assert joint_prefix(three, "null_random") == two


def test_a_longer_task_list_is_comparable_when_the_prefix_matches(tmp_path):
    """This is the case CLAUDE.md's conservative wording would have refused, wrongly: `clogp` sorts
    first in both lists, so its head is built first in both and the trunks are identical (measured
    at 0.0 over 63 overlapping cells of sun_split_mlp vs sun_aqsoldb_max)."""
    a = _write(tmp_path, "two.jsonl", [_cell("clogp"), _cell("null_random")])
    b = _write(
        tmp_path,
        "three.jsonl",
        [_cell("clogp"), _cell("null_random"), _cell("oracle_label")],
    )
    assert_joint_comparable([a, b], aux="clogp")  # must not raise


def test_a_task_sorting_before_the_objective_makes_it_incomparable(tmp_path):
    a = _write(tmp_path, "two.jsonl", [_cell("clogp"), _cell("null_random")])
    b = _write(tmp_path, "nine.jsonl", [_cell("aromprop"), _cell("clogp")])
    with pytest.raises(AssertionError, match="DIFFERENT trunks"):
        assert_joint_comparable([a, b], aux="clogp")
    # The same two files are still fine for an objective neither file precedes differently.
    assert_joint_comparable([a, b], aux="aromprop")


def test_incomparability_is_per_endpoint(tmp_path):
    """A file may list different tasks per endpoint (sun_split_mlp does), so the check is keyed by
    endpoint and must not pool one endpoint's head list into another's."""
    a = _write(tmp_path, "a.jsonl", [_cell("clogp"), _cell("null_random")])
    b = _write(
        tmp_path,
        "b.jsonl",
        [_cell("clogp"), _cell("null_random"), _cell("aromprop", endpoint="caco2_wang")],
    )
    assert_joint_comparable([a, b], aux="clogp")


# -------------------------------------------------------------------------- the pool --


def test_dedup_keeps_one_row_and_checks_the_overlap(tmp_path):
    rows = [_cell("clogp"), _cell("clogp"), _cell("clogp", split="umap")]
    out, n_shared = dedup_cells(rows, KEY)
    assert len(out) == 2 and n_shared == 1


def test_dedup_refuses_a_disagreeing_overlap():
    """Identical trunks measured on the identical whole fold must agree to float noise. A real
    disagreement means the two files do not hold the same models -- or one of them was capped."""
    rows = [_cell("clogp"), _cell("clogp", base_mae=0.826)]
    with pytest.raises(AssertionError, match="measured twice"):
        dedup_cells(rows, KEY)


def test_dedup_tolerates_float_noise():
    rows = [_cell("clogp"), _cell("clogp", base_mae=0.85 + 1e-12)]
    out, n_shared = dedup_cells(rows, KEY)
    assert len(out) == 1 and n_shared == 1


# ------------------------------------------------------------- the main-head-fit gate --


def test_a_ridge_refit_measurement_is_refused(tmp_path):
    from auxalign.stats.record_gates import assert_main_head_fit

    p = _write(tmp_path, "ridge.jsonl", [_cell("clogp", main_head_fit="ridge")])
    with pytest.raises(AssertionError, match="main_head_fit='sgd' only"):
        assert_main_head_fit([p])


def test_a_row_with_no_main_head_fit_reads_as_ridge(tmp_path):
    """Absence is not agreement: every row written before the field existed was ridge-refit."""
    from auxalign.stats.record_gates import assert_main_head_fit

    p = _write(tmp_path, "legacy.jsonl", [_cell("clogp")])
    with pytest.raises(AssertionError, match="ridge: 1 rows"):
        assert_main_head_fit([p])


def test_sgd_rows_pass_and_training_only_files_are_exempt(tmp_path):
    from auxalign.stats.record_gates import assert_main_head_fit

    ok = _write(tmp_path, "sgd.jsonl", [_cell("clogp", main_head_fit="sgd")])
    screen = _write(tmp_path, "screen.jsonl", [_cell("clogp", main_head_fit="ridge")])
    curves = _write(tmp_path, "curves.jsonl", [{"epoch": 0, "train_loss": 1.0}])
    rep = assert_main_head_fit([ok, screen, curves], training_only={"screen.jsonl": "fit fields"})
    assert rep == {"sgd.jsonl": {"sgd": 1}, "screen.jsonl": {"ridge": 1}}
