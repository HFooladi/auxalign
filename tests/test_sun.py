"""The Sun-setting driver: joint training, the split point, and the aux weight as real axes.

Three of these guard failure modes that are silent rather than loud, which is why they exist at all:
a joint trunk that trains against more than its own objective, a probe trunk trained once per
`aux_weight` and written as if those were independent observations, and a key set that lets a legacy
row in under a `None`.
"""

from __future__ import annotations

import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.harness import Checkpoint
from auxalign.sun import (
    SUN_BIN_KEY_FIELDS,
    SUN_CURVE_KEY_FIELDS,
    SUN_KEY_FIELDS,
    SunSpec,
    run_sun,
    spec_from_dict,
)

pytestmark = pytest.mark.unit


def _spec(tmp_path, **kw):
    return SunSpec(
        **{
            "name": "t",
            "endpoints": ["synthetic"],
            "curation": "raw",
            "splits": ["mw"],
            "encoders": ["mlp"],
            "seeds": [0],
            "aux_tasks": ["clogp", "null_random"],
            "architectures": {"mlp": [[2, 0]]},
            "hidden": {"mlp": 16},
            "arms": ["instance"],
            "steps": [2],
            "epochs": 2,
            "patience": 2,
            "device": "cpu",
            "instance_cap": 16,
            "results_dir": str(tmp_path),
            **kw,
        }
    )


# ------------------------------------------------------------------ the axes are keys --
def test_the_new_axes_are_all_key_fields():
    """Off the key, two architectures or two weights would dedup as one cell and the second would
    silently never run — the `optimizer` trap phase3 documents."""
    for f in ("depth", "branch_depth", "aux_weight", "regime"):
        assert f in SUN_KEY_FIELDS, f
    assert "curation" in SUN_KEY_FIELDS
    for s in (SUN_BIN_KEY_FIELDS, SUN_CURVE_KEY_FIELDS):
        assert "curation" in s and "depth" in s and "aux_weight" in s


def test_a_curve_is_keyed_by_trunk_not_by_ttt_cell():
    """One trunk serves every (arm, K, lr); keying curves on those writes N identical copies."""
    for f in ("arm", "steps", "lr", "optimizer"):
        assert f not in SUN_CURVE_KEY_FIELDS, f
    assert "epoch" in SUN_CURVE_KEY_FIELDS


def test_a_legacy_row_raises_rather_than_keying_as_none(tmp_path):
    path = tmp_path / "legacy.jsonl"
    path.write_text('{"endpoint": "aqsoldb", "curation": "v1"}\n')
    with pytest.raises(KeyError):
        Checkpoint(str(path), SUN_KEY_FIELDS)


# ----------------------------------------------------------------- the weight collapse --
def test_aux_weight_collapses_off_joint():
    spec = SunSpec(aux_weights=[0.1, 1.0, 10.0])
    assert spec.weights_for("joint") == [0.1, 1.0, 10.0]
    assert spec.weights_for("probe") == [0.0], "probe would be trained three times"
    assert spec.weights_for("random") == [0.0]


def test_probe_is_written_once_per_cell_however_many_weights(tmp_path):
    spec = _spec(tmp_path, regimes=["probe"], aux_weights=[0.1, 1.0, 10.0])
    rows = run_sun(spec, log=lambda *a: None)
    live = [r for r in rows if not r["skip_reason"]]
    assert len(live) == 2, f"expected one row per aux task, got {len(live)}"
    assert {r["aux_weight"] for r in live} == {0.0}


# ----------------------------------------------------------- one objective per trunk --
def test_a_joint_trunk_trains_against_exactly_its_own_objective(tmp_path):
    """The bug this driver exists to avoid: `spec.regime = "joint"` in phase3 would sum every aux
    loss into one trunk and then label each row with a single task name."""
    ep = synthetic(n=120, seed=0, split="mw")
    seen: list[set[str]] = []
    originals = {}
    for name in ("clogp", "null_random"):
        cls = registry.spec(name)
        originals[name] = cls.loss

        def wrapped(self, model, batch, _n=name, _o=cls.loss):
            seen[-1].add(_n) if seen else None
            return _o(self, model, batch)

        cls.loss = wrapped
    try:
        seen.append(set())
        spec = _spec(tmp_path, regimes=["joint"], aux_tasks=["clogp"], aux_weights=[1.0])
        run_sun(spec, log=lambda *a: None)
        assert seen[-1] == {"clogp"}, f"joint touched {seen[-1]}"
    finally:
        for name, orig in originals.items():
            registry.spec(name).loss = orig
    assert ep is not None


def test_joint_emits_rows_only_for_the_objective_task(tmp_path):
    """A joint trunk carries every head but only one was trained; the others would be measured
    against an uncalibrated head, which docs/01 shows reads ~0 for any task."""
    spec = _spec(tmp_path, regimes=["joint"], aux_weights=[1.0])
    rows = [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]
    # One trunk per aux task, one row each — never 2 tasks x 2 trunks.
    assert len(rows) == 2
    assert sorted(r["aux"] for r in rows) == ["clogp", "null_random"]


# ------------------------------------------------------------------------ skip rules --
def test_oracle_residual_is_refused_as_a_joint_objective(tmp_path):
    """Its target is a zero placeholder until prepare() runs, so a joint trunk would be shaped
    against zeros and the head then refit to the real residual — neither arm."""
    spec = _spec(tmp_path, regimes=["probe", "joint"], aux_tasks=["clogp", "oracle_residual"])
    rows = run_sun(spec, log=lambda *a: None)
    joint_oracle = [r for r in rows if r["regime"] == "joint" and r["aux"] == "oracle_residual"]
    assert joint_oracle and all("needs_trained_model" in r["skip_reason"] for r in joint_oracle)
    probe_oracle = [r for r in rows if r["regime"] == "probe" and r["aux"] == "oracle_residual"]
    assert probe_oracle and not any(r["skip_reason"] for r in probe_oracle), (
        "oracle_residual is fine under probe and must not be skipped there"
    )


# ------------------------------------------------------------------- config validation --
def test_a_scalar_where_a_list_belongs_fails_loudly():
    """`regimes: probe` passes the key-name check and then iterates as ['p','r','o','b','e']."""
    with pytest.raises(TypeError, match="must be a list"):
        spec_from_dict({"regimes": "probe"})
    with pytest.raises(TypeError, match="must be a list"):
        spec_from_dict({"endpoints": "aqsoldb"})


def test_unknown_regime_is_rejected():
    with pytest.raises(ValueError, match="unknown regimes"):
        spec_from_dict({"regimes": ["probe", "jonit"]})


def test_unknown_config_key_is_rejected():
    with pytest.raises(ValueError, match="unknown config keys"):
        spec_from_dict({"aux_weightz": [1.0]})


def test_default_architecture_is_todays_production_shape():
    """The per-encoder value `auxalign backfill --value` cannot express — the reason for this file."""
    spec = SunSpec()
    assert spec.architectures_for("mlp") == [(2, 0)]
    assert spec.architectures_for("dmpnn") == [(3, 0)]
    assert spec.architectures_for("gine") == [(3, 0)]


# ------------------------------------------------------------------------- resume --
def test_resume_appends_nothing_including_curves(tmp_path):
    spec = _spec(tmp_path, regimes=["probe", "joint"], aux_weights=[1.0])
    run_sun(spec, log=lambda *a: None)
    sizes = {p.name: len(p.read_text().splitlines()) for p in tmp_path.glob("*.jsonl")}
    assert sizes, "nothing was written"
    run_sun(_spec(tmp_path, regimes=["probe", "joint"], aux_weights=[1.0]), log=lambda *a: None)
    again = {p.name: len(p.read_text().splitlines()) for p in tmp_path.glob("*.jsonl")}
    assert again == sizes, f"resume duplicated rows: {sizes} -> {again}"


def test_probe_actually_fits_its_aux_heads(tmp_path):
    """The bug this catches turns the probe arm into a null without failing anything.

    `train_model`'s task list is both the joint objective AND what `fit_aux_heads` iterates, so
    passing `[]` under probe (which is what `joint.py` correctly does, because it only needs the
    MAE) leaves every aux head at random init. `docs/01` §2: an uncalibrated head reports ~0
    alignment for every task, so `clogp` and `null_random` become indistinguishable and every
    joint-vs-probe comparison is inflated.
    """
    spec = _spec(tmp_path, regimes=["probe"], aux_tasks=["clogp"])
    rows = [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]
    assert rows
    for r in rows:
        assert r["fit"] == "least-squares", f"probe aux head was not ridge-fit: {r['fit']!r}"
        assert r["head_alpha"] is not None, "no selected ridge recorded for the probe aux head"


def test_joint_records_the_val_side_aux_loss(tmp_path):
    """The train-fold curve memorizes; `aux_informative_val` is what says the task generalized."""
    spec = _spec(tmp_path, regimes=["joint"], aux_tasks=["clogp"], aux_weights=[1.0])
    rows = [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]
    assert rows
    for r in rows:
        assert r["aux_loss_val"] is not None and r["aux_floor_val"] is not None
        assert r["aux_informative_val"] in (True, False)


# --------------------------------------------------------- what TTT adapts, as an axis --
# `TTTConfig.adapt_aux_head` shipped with the module and no driver ever set it, so every row on
# disk adapted the trunk and nothing else. Off the key it would dedup as one cell and the second
# value would silently never run — exactly the `optimizer` trap above.


def test_ttt_adapt_is_a_key_field_but_not_a_curve_field():
    assert "ttt_adapt" in SUN_KEY_FIELDS
    assert "ttt_adapt" in SUN_BIN_KEY_FIELDS
    assert "ttt_adapt" not in SUN_CURVE_KEY_FIELDS, "a curve is a property of the trunk"


def test_ttt_adapt_defaults_to_trunk_only():
    """The legacy value. Every existing row was written under it, which is what makes the
    backfill of `results/sun_*.jsonl` truthful rather than a guess."""
    assert SunSpec().ttt_adapt == ["trunk"]


def test_unknown_ttt_adapt_is_rejected():
    with pytest.raises(ValueError, match="ttt_adapt"):
        SunSpec(ttt_adapt=["trunk", "everything"])


def test_a_scalar_ttt_adapt_fails_loudly():
    """`ttt_adapt: trunk` would otherwise iterate as ['t','r','u','n','k']."""
    with pytest.raises(TypeError, match="ttt_adapt"):
        SunSpec(ttt_adapt="trunk")


def test_both_ttt_adapt_values_write_their_own_row(tmp_path):
    spec = _spec(tmp_path, regimes=["probe"], ttt_adapt=["trunk", "trunk+aux_head"])
    rows = run_sun(spec, log=lambda *a: None)
    live = [r for r in rows if not r["skip_reason"]]
    assert len(live) == 4, f"2 aux x 2 adapt sets, got {len(live)}"
    assert {r["ttt_adapt"] for r in live} == {"trunk", "trunk+aux_head"}
    # Same trunk, so the curve file must NOT double.
    curves = [r for r in Checkpoint(spec.curves_checkpoint_path(), SUN_CURVE_KEY_FIELDS).records]
    assert len({(r["epoch"], r["regime"]) for r in curves}) == len(curves)


def test_the_two_adapt_sets_actually_measure_different_things(tmp_path):
    """The complement: an axis that is written but never reaches `TTTConfig` would pass the rest."""
    spec = _spec(
        tmp_path,
        regimes=["probe"],
        aux_tasks=["clogp"],
        architectures={"mlp": [[2, 2]]},
        steps=[5],
        ttt_lrs=[0.01],
        ttt_adapt=["trunk", "trunk+aux_head"],
    )
    live = [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]
    by = {r["ttt_adapt"]: r for r in live}
    assert by["trunk"]["ttt_mae"] != by["trunk+aux_head"]["ttt_mae"], (
        "the axis is recorded but never reaches the inner loop"
    )


# ------------------------------------------------------------- which molecules were scored --
def test_an_uncapped_run_scores_the_whole_test_fold(tmp_path):
    """`instance_cap: null` is what the paper reports (docs/13 §9); every row must say so."""
    from auxalign.data.loaders import load_endpoint

    spec = _spec(tmp_path, regimes=["probe"], aux_tasks=["clogp"], instance_cap=None)
    live = [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]
    ep = load_endpoint("synthetic", split="mw", seed=0, curation="raw")
    assert live
    for r in live:
        assert r["instance_cap"] is None
        assert r["n_eval"] == r["n_test_fold"] == len(ep.test)
        assert r["test_fold_sha"] == ep.fold_sha("test")


def test_a_capped_run_records_that_it_read_a_subsample(tmp_path):
    spec = _spec(tmp_path, regimes=["probe"], aux_tasks=["clogp"], instance_cap=8)
    live = [r for r in run_sun(spec, log=lambda *a: None) if not r["skip_reason"]]
    assert live and all(r["n_eval"] == 8 < r["n_test_fold"] for r in live)


def test_an_uncapped_run_refuses_a_file_of_capped_rows(tmp_path):
    """The cap changes every per-molecule number and is not a key field, so a resume across it
    would interleave two evaluation sets under one key -- the provenance guard's whole job."""
    run_sun(_spec(tmp_path, regimes=["probe"], aux_tasks=["clogp"]), log=lambda *a: None)
    with pytest.raises(ValueError, match="instance_cap"):
        run_sun(
            _spec(tmp_path, regimes=["probe"], aux_tasks=["clogp"], instance_cap=None),
            log=lambda *a: None,
        )


def test_a_row_missing_the_cap_is_not_read_as_uncapped():
    """`r.get("instance_cap")` is None for a row that never recorded it -- the same value an
    uncapped run writes. The guard must not mistake absence for agreement."""
    from auxalign.harness.provenance import guard

    with pytest.raises(ValueError):
        guard([{"skip_reason": ""}], {"instance_cap": None}, fields=["instance_cap"])


# ---------------------------------------------------------- how the main head was fitted --
def test_the_main_head_refit_is_recorded_and_defaults_to_ridge(tmp_path):
    """Every row written before the switch existed was ridge-refit, so that is what the default
    must keep saying -- it is what makes `backfill --field main_head_fit --value ridge` truthful."""
    live = [r for r in run_sun(_spec(tmp_path), log=lambda *a: None) if not r["skip_reason"]]
    assert live and {r["main_head_fit"] for r in live} == {"ridge"}


def test_switching_the_refit_off_reaches_training_and_changes_only_the_head(tmp_path, monkeypatch):
    """The flag must reach `TrainConfig`, and the trained TRUNK must not notice it: the refit runs
    after the best epoch is restored, so the twins share every training-side field and differ in
    what the main head predicts. That identity is what lets the ridge files be read beside the sgd
    ones as two arms of one comparison rather than two sets of models."""
    import auxalign.sun as sun

    seen = []
    real = sun.train_model

    def spy(ep, model, obj, *, encoder, cfg):
        seen.append(cfg.refit_main_head)
        return real(ep, model, obj, encoder=encoder, cfg=cfg)

    monkeypatch.setattr(sun, "train_model", spy)
    kw = dict(regimes=["joint"], aux_tasks=["clogp"], epochs=4, patience=4)
    on = run_sun(_spec(tmp_path / "on", **kw), log=lambda *a: None)
    off = run_sun(_spec(tmp_path / "off", refit_main_head=False, **kw), log=lambda *a: None)
    assert seen == [True, False]

    (a,), (b,) = ([r for r in rows if not r["skip_reason"]] for rows in (on, off))
    assert (a["main_head_fit"], b["main_head_fit"]) == ("ridge", "sgd")
    for f in ("best_epoch", "n_epochs", "aux_loss_val", "aux_loss_train", "test_fold_sha"):
        assert a[f] == b[f], f
    assert a["base_mae"] != b["base_mae"], "the refit was a no-op, so the switch tests nothing"


def test_a_resume_across_the_refit_switch_is_refused(tmp_path):
    """It moves `base_mae` and `ttt_mae` under an unchanged key -- the provenance guard's job."""
    kw = dict(regimes=["probe"], aux_tasks=["clogp"])
    run_sun(_spec(tmp_path, **kw), log=lambda *a: None)
    with pytest.raises(ValueError, match="main_head_fit"):
        run_sun(_spec(tmp_path, refit_main_head=False, **kw), log=lambda *a: None)


# ------------------------------------------------------- which fold adaptation is scored on --
def test_eval_fold_val_scores_the_validation_fold_of_the_same_model(tmp_path):
    """`eval_fold: val` must change WHICH molecules are scored and nothing about the model, and
    the default must leave the record shape exactly as it was (no `eval_fold` key on a test row)."""
    kw = dict(regimes=["joint"], aux_tasks=["clogp"], epochs=3, patience=3, instance_cap=None)
    (t,) = [
        r for r in run_sun(_spec(tmp_path / "t", **kw), log=lambda *a: None) if not r["skip_reason"]
    ]
    (v,) = [
        r
        for r in run_sun(_spec(tmp_path / "v", eval_fold="val", **kw), log=lambda *a: None)
        if not r["skip_reason"]
    ]
    assert "eval_fold" not in t and v["eval_fold"] == "val"
    for f in ("best_epoch", "n_epochs", "aux_loss_val", "aux_loss_train", "val_mae"):
        assert t[f] == v[f], f
    assert t["test_fold_sha"] != v["test_fold_sha"]
    assert v["n_eval"] == v["n_test_fold"]


def test_a_resume_across_eval_folds_is_refused(tmp_path):
    kw = dict(regimes=["probe"], aux_tasks=["clogp"])
    run_sun(_spec(tmp_path, **kw), log=lambda *a: None)
    with pytest.raises(ValueError, match="eval_fold"):
        run_sun(_spec(tmp_path, eval_fold="val", **kw), log=lambda *a: None)
