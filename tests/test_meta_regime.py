"""The `meta` regime: is the inner loop the published one, and does the outer gradient reach it?

Four things are pinned here, in descending order of how badly their failure would mislead.

1. **`steps = 0` collapses to the existing regimes, bitwise.** MTTT says it in words -- *"when the
   inner loop is trivial, i.e. runs for 0 iteration, learning to learn collapses to regular
   (non-meta) learning"* -- and for us it is the cheapest available proof that the whole objective
   is wired into the same optimizer, batch order and early stopping as `joint` and `probe`. A meta
   implementation that quietly trains something else would still produce a plausible curve.

2. **The vmapped path equals the reference per-molecule loop.** `_outer_vmapped` is ~12x faster and
   is what every sweep will run; `_outer_reference` is a plain Python loop anyone can read. If they
   ever disagree, the fast one is wrong and the slow one is the specification.

3. **Second order reaches the auxiliary head and first order does not.** This is MolTTT's recorded
   bug (`test_fomaml_ssl_head_gradient_only_through_hybrid`) reproduced in our setting, where it
   matters more: the auxiliary *target* is fixed by the paper's design, so the head is the only
   thing the outer loop can shape. Under first order its gradient is not small, it is `None`.

4. **The three silent `== "joint"` traps.** `regime == "joint"` is the positive test in
   `stats.pooled._trunk_key`, `sun`'s objective grouping and `sun`'s objective-vs-head-list choice.
   A new regime inherits *probe* semantics there, and each wrong answer is quiet: merged bootstrap
   clusters that shrink every interval, one shared trunk where there should be one per objective,
   and the whole task list treated as the objective.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.harness.records import TRUNK_SEES_AUX
from auxalign.meta import MetaConfig, meta_outer_loss
from auxalign.models.model import build_model
from auxalign.stats.pooled import _trunk_key
from auxalign.sun import SunSpec
from auxalign.train import AUX_HEAD_REGIMES, TrainConfig, train_model

pytestmark = pytest.mark.unit


#: Every exactness claim here is made at dropout 0. Not to make the tests pass: dropout is live in
#: the OUTER forward by design (meta.py divergence 2), and the meta path consumes the dropout RNG
#: in a different ORDER from a plain batched forward -- per molecule under `vmap(randomness=...)`
#: rather than once for the batch. That difference is real and is not what any test below is about,
#: so it is held at zero and the objective is compared on its own.
NO_DROPOUT = 0.0


def _fixture(hidden: int = 16, branch_depth: int = 0, dtype=None, dropout=NO_DROPOUT):
    ep = synthetic(n=96, seed=0, split="mw")
    tasks = [registry.get(n).fit(ep, "mlp") for n in ("clogp", "null_random")]
    model = build_model(
        "mlp",
        tasks,
        in_dim=ep.n_features,
        hidden=hidden,
        depth=2,
        branch_depth=branch_depth,
        dropout=dropout,
        seed=0,
    )
    if dtype is not None:
        model = model.to(dtype)
    return ep, tasks, model


def _run(regime, *, weight=1.0, meta=None, epochs=3, branch_depth=0, dropout=NO_DROPOUT):
    ep, tasks, model = _fixture(branch_depth=branch_depth, dropout=dropout)
    objective = [tasks[0]] if regime in TRUNK_SEES_AUX else tasks
    return train_model(
        ep,
        model,
        objective,
        encoder="mlp",
        cfg=TrainConfig(
            device="cpu",
            seed=0,
            epochs=epochs,
            patience=epochs,
            aux_head_regime=regime,
            aux_weight=weight,
            meta=meta,
        ),
    )


def _checksum(res) -> float:
    return float(sum(float(p.detach().sum()) for p in res.model.parameters()))


# --------------------------------------------------------------------- 1. K = 0 collapses --


@pytest.mark.parametrize("path", ["reference", "vmap"])
@pytest.mark.parametrize("weight", [0.0, 1.0])
def test_zero_inner_steps_is_exactly_the_existing_objective(path, weight):
    """MTTT's own degenerate case, and the most load-bearing test in this file.

    *"When the inner loop is trivial, i.e. runs for 0 iteration, learning to learn collapses to
    regular (non-meta) learning"* (Sun et al. 2023). So at K = 0 the meta objective must BE the
    joint objective at the same lambda -- `L_main + lambda * L_aux` -- and at lambda = 0 the probe
    objective. Checked as the loss AND the full outer gradient on one batch in float64, which is
    where the claim is exact.

    Why not compare two *trainings* bitwise: the meta path evaluates the trunk per molecule by
    construction, and a one-row GEMM is not bitwise a 64-row GEMM. That difference is float
    arithmetic, not semantics, and over epochs it amplifies. The single-batch gradient is the
    precise form of the claim; `test_zero_inner_steps_trains_to_the_same_place` covers the rest.
    """
    ep, tasks, model = _fixture(dtype=torch.float64)
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(24), "mlp", "cpu", dtype=torch.float64)
    task = tasks[0]

    model.zero_grad(set_to_none=True)
    want = ((model.forward_main(batch.inp) - batch.y) ** 2).mean()
    if weight:
        want = want + weight * task.loss(model, batch).loss
    want.backward()
    want_loss = float(want.detach())
    want_grad = torch.cat(
        [
            p.grad.flatten()
            for p in model.trunk_params + model.head_params(None)
            if p.grad is not None
        ]
    ).clone()

    model.zero_grad(set_to_none=True)
    cfg = MetaConfig(steps=0, aux_weight=weight, first_order=bool(weight), path=path)
    got, _ = meta_outer_loss(model, task, batch, cfg, encoder="mlp")
    got.backward()
    got_grad = torch.cat(
        [
            p.grad.flatten()
            for p in model.trunk_params + model.head_params(None)
            if p.grad is not None
        ]
    ).clone()

    assert float(got.detach()) == pytest.approx(want_loss, rel=1e-10)
    torch.testing.assert_close(got_grad, want_grad, rtol=1e-9, atol=1e-12)


def test_zero_inner_steps_trains_to_the_same_place():
    """The end-to-end companion: same stopping epoch, and a validation MAE that agrees closely.

    Not bitwise, for the float reason in the test above -- but the stopping epoch is an integer and
    would move immediately if the objective, the batch order or the early-stopping rule differed.
    """
    a = _run("joint", weight=1.0)
    b = _run("meta", meta=MetaConfig(steps=0, aux_weight=1.0, first_order=True))
    assert a.best_epoch == b.best_epoch
    assert len(a.history) == len(b.history)
    assert b.val["mae"] == pytest.approx(a.val["mae"], rel=1e-4)


def test_a_nonzero_inner_loop_actually_changes_the_model():
    """The complement of the two above: if K > 0 made no difference they would be vacuous."""
    a = _run("meta", meta=MetaConfig(steps=0, aux_weight=1.0, first_order=True))
    b = _run("meta", meta=MetaConfig(steps=3, lr=1e-2, aux_weight=1.0))
    assert _checksum(a) != _checksum(b)


# ------------------------------------------------------- 2. the fast path equals the oracle --


@pytest.mark.parametrize("steps", [1, 4])
@pytest.mark.parametrize("first_order", [False, True])
def test_vmap_matches_the_reference_loop(steps, first_order):
    """Both the loss and the full outer gradient, in float64 so the comparison is meaningful."""
    ep, tasks, model = _fixture(dtype=torch.float64)
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(12), "mlp", "cpu", dtype=torch.float64)
    weight = 0.5 if first_order else 0.0
    got = {}
    for path in ("reference", "vmap"):
        model.zero_grad(set_to_none=True)
        cfg = MetaConfig(
            steps=steps, lr=1e-2, first_order=first_order, aux_weight=weight, path=path
        )
        loss, diag = meta_outer_loss(model, tasks[0], batch, cfg, encoder="mlp")
        loss.backward()
        got[path] = (
            float(loss.detach()),
            torch.cat([p.grad.flatten() for p in model.trunk_params]).clone(),
            diag,
        )
    assert got["vmap"][0] == pytest.approx(got["reference"][0], rel=1e-9, abs=1e-12)
    torch.testing.assert_close(got["vmap"][1], got["reference"][1], rtol=1e-8, atol=1e-10)
    for key in ("inner_aux_first", "inner_aux_last"):
        assert got["vmap"][2][key] == pytest.approx(got["reference"][2][key], rel=1e-9)


def test_the_inner_loop_reduces_the_auxiliary_loss_it_descends():
    """Sanity on the diagnostics: K steps downhill on L_aux must lower L_aux."""
    ep, tasks, model = _fixture(dtype=torch.float64)
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(16), "mlp", "cpu", dtype=torch.float64)
    _, diag = meta_outer_loss(model, tasks[0], batch, MetaConfig(steps=5, lr=1e-2), encoder="mlp")
    assert diag["inner_aux_last"] < diag["inner_aux_first"]


# ------------------------------------------------- 3. where the outer gradient actually goes --


@pytest.mark.parametrize("path", ["reference", "vmap"])
def test_second_order_reaches_the_aux_head(path):
    ep, tasks, model = _fixture(dtype=torch.float64)
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(8), "mlp", "cpu", dtype=torch.float64)
    model.zero_grad(set_to_none=True)
    loss, _ = meta_outer_loss(
        model, tasks[0], batch, MetaConfig(steps=2, lr=1e-2, path=path), encoder="mlp"
    )
    loss.backward()
    grads = [p.grad for p in model.head_params(tasks[0].name)]
    assert all(g is not None for g in grads)
    assert float(torch.cat([g.flatten() for g in grads]).norm()) > 0.0


@pytest.mark.parametrize("path", ["reference", "vmap"])
def test_first_order_starves_the_aux_head(path):
    """MolTTT's bug, reproduced. Not a small gradient -- `None`, so the head never trains.

    This is why `MetaConfig` refuses `first_order=True` at `aux_weight == 0`, and why second order
    is the default here rather than the option it is in MolTTT.
    """
    ep, tasks, model = _fixture(dtype=torch.float64)
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(8), "mlp", "cpu", dtype=torch.float64)
    model.zero_grad(set_to_none=True)
    cfg = MetaConfig.__new__(MetaConfig)  # bypass __post_init__ to measure what it forbids
    object.__setattr__(cfg, "steps", 2)
    object.__setattr__(cfg, "lr", 1e-2)
    object.__setattr__(cfg, "first_order", True)
    object.__setattr__(cfg, "aux_weight", 0.0)
    object.__setattr__(cfg, "path", path)
    loss, _ = meta_outer_loss(model, tasks[0], batch, cfg, encoder="mlp")
    loss.backward()
    assert all(p.grad is None for p in model.head_params(tasks[0].name))
    # ... while the trunk is still updated, which is what makes the failure quiet.
    assert float(torch.cat([p.grad.flatten() for p in model.trunk_params]).norm()) > 0.0


def test_first_order_without_a_lambda_term_is_refused():
    with pytest.raises(ValueError, match="NO gradient at all"):
        MetaConfig(steps=4, first_order=True, aux_weight=0.0)
    MetaConfig(steps=4, first_order=True, aux_weight=0.1)  # allowed with the stabiliser


# ------------------------------------------------------------------- 4. the three silent traps --


def test_meta_is_a_trunk_seeing_regime_everywhere_it_must_be():
    assert "meta" in AUX_HEAD_REGIMES
    assert TRUNK_SEES_AUX == frozenset({"joint", "meta"})


def test_two_meta_rows_differing_only_in_aux_are_different_trunks():
    """`stats.pooled._trunk_key`. Left on the probe branch this merges bootstrap clusters."""
    base = {"endpoint": "aqsoldb", "curation": "v1", "split": "umap", "encoder": "mlp", "seed": 0}
    a = {**base, "regime": "meta", "aux": "clogp"}
    b = {**base, "regime": "meta", "aux": "null_random"}
    assert _trunk_key(a) != _trunk_key(b)
    # probe is unchanged: one trunk serves every task there, and splitting them would claim an
    # independence the design does not have.
    p = {**base, "regime": "probe", "aux": "clogp"}
    q = {**base, "regime": "probe", "aux": "null_random"}
    assert _trunk_key(p) == _trunk_key(q)


def test_meta_sweeps_the_aux_weight_axis_rather_than_collapsing_it():
    """`SunSpec.weights_for`. Under probe lambda is a placeholder; under meta it is real."""
    spec = SunSpec(name="t", endpoints=["aqsoldb"], encoders=["mlp"], aux_weights=[0.0, 0.1, 1.0])
    assert spec.weights_for("meta") == [0.0, 0.1, 1.0]
    assert spec.weights_for("joint") == [0.0, 0.1, 1.0]
    assert spec.weights_for("probe") == [0.0]


def test_meta_trains_one_trunk_per_objective():
    """`sun`'s grouping. One shared trunk would make two meta rows the same model."""
    spec = SunSpec(
        name="t",
        endpoints=["aqsoldb"],
        encoders=["mlp"],
        regimes=["meta"],
        aux_tasks=["clogp", "null_random"],
    )
    from auxalign.sun import groups_for

    assert groups_for(spec, "meta", ["clogp", "null_random"]) == [["clogp"], ["null_random"]]
    assert groups_for(spec, "probe", ["clogp", "null_random"]) == [["clogp", "null_random"]]


# ------------------------------------------------------------------------------- refusals --


def test_a_graph_encoder_is_refused_with_a_reason():
    ep, tasks, _ = _fixture()
    model = build_model("dmpnn", tasks, hidden=16, depth=2, seed=0)
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(4), "dmpnn", "cpu")
    with pytest.raises(NotImplementedError, match="does not support the graph encoders"):
        meta_outer_loss(model, tasks[0], batch, MetaConfig(steps=1), encoder="dmpnn")


def test_a_non_scalar_task_is_refused():
    """The inner loop assembles the aux loss itself, so it needs a scalar-MSE head task.

    A task that draws fresh noise inside `loss()` would give the K inner steps K different
    targets, which is the hazard MolTTT's omega pinning exists to prevent.
    """
    ep, tasks, model = _fixture()
    from auxalign.batching import make_batch

    batch = make_batch(ep, np.arange(4), "mlp", "cpu")

    class _NotScalar:
        name = "clogp"
        scalar_mse = False
        needs_head = True

    with pytest.raises(ValueError, match="needs a scalar-MSE aux task"):
        meta_outer_loss(model, _NotScalar(), batch, MetaConfig(steps=1), encoder="mlp")


def test_the_regime_needs_exactly_one_objective():
    ep, tasks, model = _fixture()
    with pytest.raises(ValueError, match="exactly one task"):
        train_model(
            ep,
            model,
            tasks,  # two
            encoder="mlp",
            cfg=TrainConfig(
                device="cpu", epochs=1, aux_head_regime="meta", meta=MetaConfig(steps=1)
            ),
        )


def test_meta_without_a_config_is_refused_rather_than_defaulted():
    ep, tasks, model = _fixture()
    with pytest.raises(ValueError, match="needs cfg.meta"):
        train_model(
            ep,
            model,
            [tasks[0]],
            encoder="mlp",
            cfg=TrainConfig(device="cpu", epochs=1, aux_head_regime="meta"),
        )


def test_an_unknown_regime_is_refused_before_it_is_treated_as_non_joint():
    """The old order derived `joint` on the line above the membership check."""
    ep, tasks, model = _fixture()
    with pytest.raises(ValueError, match="unknown aux_head_regime"):
        train_model(
            ep,
            model,
            [tasks[0]],
            encoder="mlp",
            cfg=TrainConfig(device="cpu", epochs=1, aux_head_regime="met"),
        )


# ---------------------------------------------------------------------------- the curve --


def test_the_training_history_carries_the_inner_loop_trajectory():
    """In MEMORY. Reaching the file is a separate claim -- see the `run_sun` test below.

    This test was named `test_the_curve_records_...` and asserted only on `res.history`, which is
    how `sun.curve_record` came to drop both fields on the floor without a single test failing:
    "the curve" is the on-disk record, and nothing checked it. The selection stage of `docs/21`
    ran without them because of that.
    """
    res = _run("meta", meta=MetaConfig(steps=3, lr=1e-2), epochs=2)
    for row in res.history:
        assert np.isfinite(row["inner_aux_first"])
        assert np.isfinite(row["inner_aux_last"])
        assert np.isfinite(row["val_loss_aux"]), "meta must report the val-side aux loss"


def test_probe_and_joint_curves_carry_no_inner_trajectory():
    for regime in ("probe", "joint"):
        for row in _run(regime, epochs=2).history:
            assert "inner_aux_first" not in row


# ------------------------------------------------------------------- end to end, via run_sun --


def _sun_spec(tmp_path, **kw):
    """The `test_sun._spec` shape, so this exercises the real driver and not a stand-in."""
    from auxalign.sun import SunSpec as _S

    return _S(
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


def _rows(tmp_path, name="t"):
    import json

    with open(f"{tmp_path}/{name}.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_run_sun_writes_meta_rows_with_their_inner_loop_recorded(tmp_path):
    from auxalign.sun import run_sun

    run_sun(_sun_spec(tmp_path, regimes=["meta"], meta_steps=2), log=lambda *a: None)
    rows = [r for r in _rows(tmp_path) if not r.get("skip_reason")]
    assert rows, "no meta rows written"
    for r in rows:
        assert r["regime"] == "meta"
        assert r["meta_steps"] == 2
        assert r["meta_first_order"] is False
        assert r["meta_lr"] == pytest.approx(1e-3)
        # One trunk per objective, so the row names its own objective rather than the task list.
        assert r["aux"] in {"clogp", "null_random"}
    # Both objectives trained their own trunk: `val_mae` would be identical if they shared one.
    by_aux = {r["aux"]: r["val_mae"] for r in rows}
    assert by_aux["clogp"] != by_aux["null_random"]


def test_the_written_curve_file_carries_the_inner_loop_trajectory(tmp_path):
    """The on-disk claim, which the in-memory test above does NOT make.

    At `aux_weight = 0` there is no pre-adaptation aux term, so `train_loss_aux` on the curve is
    NaN by construction: the inner loop's own trajectory is then the ONLY aux-training evidence in
    the record, which is exactly why it has to survive the trip to disk.
    """
    import json

    from auxalign.sun import run_sun

    run_sun(
        _sun_spec(tmp_path, regimes=["meta"], meta_steps=2, aux_weights=[0.0]),
        log=lambda *a: None,
    )
    with open(f"{tmp_path}/t_curves.jsonl") as f:
        curves = [json.loads(line) for line in f if line.strip()]
    assert curves, "no curve rows written"
    for r in curves:
        assert np.isfinite(r["inner_aux_first"]), "the inner trajectory never reached the file"
        assert np.isfinite(r["inner_aux_last"])
        # `_clean` writes NaN as JSON null, so "no value" arrives as None here.
        assert r["train_loss_aux"] is None, (
            "at lambda = 0 there is no pre-adaptation aux term, so this must stay NaN rather "
            "than quietly reporting the inner loop's value in a column that means something else"
        )


def test_probe_and_joint_curve_files_carry_no_inner_trajectory(tmp_path):
    """Conditional, like `meta_steps`: no non-meta record shape moves, so no backfill is owed."""
    import json

    from auxalign.sun import run_sun

    for regime in ("probe", "joint"):
        d = tmp_path / regime
        d.mkdir()
        run_sun(_sun_spec(d, regimes=[regime]), log=lambda *a: None)
        with open(f"{d}/t_curves.jsonl") as f:
            for line in f:
                if line.strip():
                    assert "inner_aux_first" not in json.loads(line)


def test_the_gate_reads_the_inner_trajectory_when_there_is_no_aux_term(tmp_path):
    """`scripts/training_health.py` must not report `aux_train_falls` as unmeasurable at lambda=0.

    The gate is what CLAUDE.md requires before any TTT number off a new trunk is read, so a column
    that reads `-` for the whole meta arm makes it unable to do its job there.
    """
    import sys

    from auxalign.sun import run_sun

    run_sun(
        _sun_spec(tmp_path, regimes=["meta"], meta_steps=2, aux_weights=[0.0]),
        log=lambda *a: None,
    )
    sys.path.insert(0, "scripts")
    try:
        from training_health import gate_rows
    finally:
        sys.path.pop(0)
    g = gate_rows(f"{tmp_path}/t")
    assert g["rows"], "the gate found no settings"
    assert g["n_no_curve"] == 0, "the gate could not join the curves to the cells"
    for r in g["rows"]:
        assert np.isfinite(r["checks"]["aux_train_falls"]), (
            "aux_train_falls is unmeasurable for the meta arm, so the gate cannot judge it"
        )


def test_probe_rows_carry_no_meta_fields(tmp_path):
    """The `pool`/`eval_fold` convention: absent unless non-default, so legacy shapes do not move."""
    from auxalign.sun import run_sun

    run_sun(_sun_spec(tmp_path, regimes=["probe"]), log=lambda *a: None)
    for r in _rows(tmp_path):
        assert "meta_steps" not in r
        assert "meta_lr" not in r


def test_a_resume_across_meta_inner_loops_is_refused(tmp_path):
    """The guard that keeps two inner loops out of one file. A guard that never fires is the
    failure mode, so this asserts it positively."""
    from auxalign.sun import run_sun

    kw = dict(regimes=["meta"], aux_tasks=["clogp"])
    run_sun(_sun_spec(tmp_path, meta_steps=2, **kw), log=lambda *a: None)
    with pytest.raises(ValueError, match="meta rows trained with"):
        run_sun(_sun_spec(tmp_path, meta_steps=4, **kw), log=lambda *a: None)


def test_a_resume_at_the_same_inner_loop_appends_nothing(tmp_path):
    from auxalign.sun import run_sun

    kw = dict(regimes=["meta"], meta_steps=2, aux_tasks=["clogp"])
    run_sun(_sun_spec(tmp_path, **kw), log=lambda *a: None)
    before = len(_rows(tmp_path))
    run_sun(_sun_spec(tmp_path, **kw), log=lambda *a: None)
    assert len(_rows(tmp_path)) == before


def test_a_graph_encoder_is_refused_by_the_spec(tmp_path):
    with pytest.raises(ValueError, match="does not support the graph encoders"):
        _sun_spec(tmp_path, regimes=["meta"], encoders=["dmpnn"])


def test_first_order_at_zero_lambda_is_refused_by_the_spec(tmp_path):
    with pytest.raises(ValueError, match="no gradient at all"):
        _sun_spec(tmp_path, regimes=["meta"], meta_first_order=True, aux_weights=[0.0, 1.0])


def test_an_unset_inner_loop_follows_the_test_time_one(tmp_path):
    """The matched condition is the default, which is the one MolTTT's screen says to read."""
    spec = _sun_spec(tmp_path, regimes=["meta"], steps=[7], ttt_lrs=[3e-4])
    assert spec.resolved_meta_steps() == 7
    assert spec.resolved_meta_lr() == pytest.approx(3e-4)


def test_an_unset_inner_loop_refuses_a_swept_test_time_budget(tmp_path):
    """ "Matched" is undefined against a swept K, so it raises rather than picking one."""
    spec = _sun_spec(tmp_path, regimes=["meta"], steps=[2, 10])
    with pytest.raises(ValueError, match="no single matched budget"):
        spec.resolved_meta_steps()


# ----------------------------------------- 5. the two-stage warm start (docs/22 recipe item 2) --
#
# Point-TTA, Highlight-TTA and Drug-TTA all initialize meta-training from a jointly-trained model
# rather than from scratch. `warm_start_epochs` is that, inside one `train_model` call so no
# checkpoint I/O is needed. The failure mode these tests exist for is NOT a crash: it is an arm
# labelled `meta` that silently returns the joint model it warm-started from.


def test_a_warm_start_epoch_is_exactly_a_joint_epoch():
    """The warm start must descend the SAME objective `joint` does at that lambda.

    Compared on the training curve rather than the final weights: one warm epoch then meta epochs
    diverges from pure joint immediately after the switch, so only the shared prefix can match.
    """
    w = _run(
        "meta",
        weight=1.0,
        meta=MetaConfig(steps=2, lr=1e-2, aux_weight=1.0, warm_start_epochs=2),
        epochs=4,
    )
    j = _run("joint", weight=1.0, epochs=4)
    for k in ("train_loss", "train_loss_main", "train_loss_aux", "val_loss_main", "val_mae"):
        assert w.history[0][k] == pytest.approx(j.history[0][k], rel=1e-12), (
            f"the first warm-start epoch differs from a joint epoch in {k}"
        )
    # And the warm-start epochs are self-identifying: no inner loop ran, so no inner diagnostics.
    assert "inner_aux_first" not in w.history[0]
    assert "inner_aux_first" not in w.history[1]
    assert np.isfinite(w.history[2]["inner_aux_first"]), "the meta objective never took over"


def test_the_kept_epoch_is_never_a_warm_start_epoch():
    """The arm must not return the joint model it started from. The whole point of the reset."""
    res = _run(
        "meta",
        weight=1.0,
        meta=MetaConfig(steps=2, lr=1e-2, aux_weight=1.0, warm_start_epochs=3),
        epochs=6,
    )
    assert res.best_epoch >= 3, (
        f"kept epoch {res.best_epoch} is inside the warm start, so this `meta` result is the "
        f"joint model it was initialized from"
    )


def test_early_stopping_cannot_fire_inside_the_warm_start():
    """Patience shorter than the warm start must not end the run before meta ever trains."""
    res = _run(
        "meta",
        weight=1.0,
        meta=MetaConfig(steps=1, lr=1e-2, aux_weight=1.0, warm_start_epochs=4),
        epochs=6,
    )
    # patience == epochs in `_run`, so force the tight case explicitly below instead.
    ep, tasks, model = _fixture()
    tight = train_model(
        ep,
        model,
        [tasks[0]],
        encoder="mlp",
        cfg=TrainConfig(
            device="cpu",
            seed=0,
            epochs=6,
            patience=1,
            aux_head_regime="meta",
            aux_weight=1.0,
            meta=MetaConfig(steps=1, lr=1e-2, aux_weight=1.0, warm_start_epochs=4),
        ),
    )
    assert len(tight.history) > 4, (
        f"ran {len(tight.history)} epochs with a 4-epoch warm start and patience 1: early "
        f"stopping fired inside the warm start, so the meta objective never trained"
    )
    assert np.isfinite(tight.history[4]["inner_aux_first"])
    assert res.best_epoch >= 4


def test_a_warm_start_changes_the_model():
    """Complement: if the warm start did nothing the tests above would be vacuous."""
    a = _run("meta", weight=1.0, meta=MetaConfig(steps=2, lr=1e-2, aux_weight=1.0), epochs=5)
    b = _run(
        "meta",
        weight=1.0,
        meta=MetaConfig(steps=2, lr=1e-2, aux_weight=1.0, warm_start_epochs=2),
        epochs=5,
    )
    assert _checksum(a) != _checksum(b)


def test_a_warm_start_at_zero_lambda_is_refused():
    """At lambda = 0 the 'joint' phase has no aux term, so it trains no aux head at all."""
    with pytest.raises(ValueError, match="incoherent"):
        MetaConfig(steps=4, aux_weight=0.0, warm_start_epochs=5)
    with pytest.raises(ValueError, match="must be >= 0"):
        MetaConfig(steps=4, aux_weight=0.1, warm_start_epochs=-1)


def test_a_warm_start_that_consumes_every_epoch_is_refused():
    """It would return a joint model under `aux_head_regime='meta'` with nothing recording that."""
    ep, tasks, model = _fixture()
    with pytest.raises(ValueError, match="no epoch for the meta objective"):
        train_model(
            ep,
            model,
            [tasks[0]],
            encoder="mlp",
            cfg=TrainConfig(
                device="cpu",
                seed=0,
                epochs=3,
                patience=3,
                aux_head_regime="meta",
                aux_weight=1.0,
                meta=MetaConfig(steps=1, aux_weight=1.0, warm_start_epochs=3),
            ),
        )


def test_run_sun_records_the_warm_start_and_guards_a_resume(tmp_path):
    from auxalign.sun import run_sun

    run_sun(
        _sun_spec(tmp_path, regimes=["meta"], meta_steps=1, aux_weights=[1.0], meta_warm_start=1),
        log=lambda *a: None,
    )
    rows = [r for r in _rows(tmp_path) if not r.get("skip_reason")]
    assert rows and all(r["meta_warm_start"] == 1 for r in rows)
    n = len(open(f"{tmp_path}/t.jsonl").readlines())

    # A resume at the SAME warm start appends nothing.
    run_sun(
        _sun_spec(tmp_path, regimes=["meta"], meta_steps=1, aux_weights=[1.0], meta_warm_start=1),
        log=lambda *a: None,
    )
    assert len(open(f"{tmp_path}/t.jsonl").readlines()) == n

    # A resume at a DIFFERENT one is refused: same key fields, different trunk.
    with pytest.raises(ValueError, match="warm_start"):
        run_sun(
            _sun_spec(
                tmp_path, regimes=["meta"], meta_steps=1, aux_weights=[1.0], meta_warm_start=2
            ),
            log=lambda *a: None,
        )


def test_a_meta_row_without_a_warm_start_omits_the_field(tmp_path):
    """`eval_fold`/`pool` convention: absent means the default, so no legacy row shape moves."""
    from auxalign.sun import run_sun

    run_sun(_sun_spec(tmp_path, regimes=["meta"], meta_steps=1), log=lambda *a: None)
    for r in _rows(tmp_path):
        assert "meta_warm_start" not in r
        assert "refit_aux_head" not in r


# ------------------------------------- 6. refit_aux_head: the head-vs-trunk drift ablation --


def test_refit_aux_head_refits_the_head_on_the_frozen_trunk(tmp_path):
    """The row must say so, via `fit`, and the auxiliary loss must change."""
    from auxalign.sun import run_sun

    run_sun(
        _sun_spec(tmp_path, regimes=["meta"], meta_steps=1, refit_aux_head=True),
        log=lambda *a: None,
    )
    rows = [r for r in _rows(tmp_path) if not r.get("skip_reason")]
    assert rows
    for r in rows:
        assert r["refit_aux_head"] is True
        # `fit_aux_heads` names the method it used; the regime name would mean no refit happened.
        assert r["fit"] != "meta", "the aux head was not refit"


def test_refit_aux_head_leaves_probe_rows_alone(tmp_path):
    """Under probe the heads are ALREADY ridge-fit, so the flag must be a no-op there."""
    from auxalign.sun import run_sun

    a, b = tmp_path / "off", tmp_path / "on"
    a.mkdir()
    b.mkdir()
    run_sun(_sun_spec(a, regimes=["probe"]), log=lambda *a_: None)
    run_sun(_sun_spec(b, regimes=["probe"], refit_aux_head=True), log=lambda *a_: None)
    fa = {(r["aux"], r["fit"], r["aux_loss_train"]) for r in _rows(a) if not r.get("skip_reason")}
    fb = {(r["aux"], r["fit"], r["aux_loss_train"]) for r in _rows(b) if not r.get("skip_reason")}
    assert fa == fb
