"""Regression tests for head fitting — the stage that silently corrupted the floor control once.

A fixed tiny ridge is a numerical epsilon, not a regularizer. With `n_train < trunk_width` the
normal equations are rank-deficient, the solution explodes along the null space, and — the part that
matters here — the main and aux heads both get dominated by the *same* blown-up directions. The
`null_random` floor control then reports a cosine of +0.90 while measuring nothing but shared
degeneracy.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.measure.alignment import probe_samples, summarize
from auxalign.models.model import build_model
from auxalign.train import RIDGE_GRID, TrainConfig, train_model

pytestmark = pytest.mark.unit


def _run(hidden: int, aux: str = "null_random", refit: bool = True):
    ep = synthetic(n=160, seed=0, split="mw")
    task = registry.get(aux).fit(ep, "mlp")
    model = build_model("mlp", [task], in_dim=ep.n_features, hidden=hidden, seed=0)
    res = train_model(
        ep,
        model,
        [task],
        encoder="mlp",
        cfg=TrainConfig(device="cpu", epochs=5, patience=5, refit_main_head=refit),
    )
    return ep, task, model, res


@pytest.mark.parametrize("hidden", [64, 512, 2048])
def test_refit_never_makes_the_model_worse(hidden):
    """Putting the head at its (validation-selected) optimum must not degrade test error.

    At hidden=512 on a 128-molecule fold, the old fixed 1e-6 ridge turned a test MAE of 0.51 into
    2.49. Any regression that reintroduces a hardcoded ridge fails here.
    """
    _, _, _, plain = _run(hidden, refit=False)
    _, _, _, refit = _run(hidden, refit=True)
    assert refit.test["mae"] <= plain.test["mae"] * 1.25, (
        f"hidden={hidden}: refitting the head made test MAE worse "
        f"({plain.test['mae']:.4f} -> {refit.test['mae']:.4f})"
    )


@pytest.mark.parametrize("hidden", [64, 512, 2048])
def test_null_random_stays_at_the_floor_at_every_width(hidden):
    """The floor control must read ~0 regardless of trunk width.

    This is the assertion that would have caught the bug: an information-free target measured
    +0.90 at hidden=512 purely because both heads shared the same null-space blow-up.
    """
    ep, task, model, _ = _run(hidden)
    recs = probe_samples(model, task, ep, "mlp", "cpu", cap=64)
    assert abs(summarize(recs)["mean_cosine"]) < 0.35


def test_underdetermined_fit_is_recorded():
    """A cell with fewer training molecules than trunk features must say so in its record."""
    _, _, _, res = _run(2048)
    info = res.aux_fit["null_random"]
    assert info["underdetermined"] is True
    assert info["n_train_per_feature"] < 1.0
    assert "head_alpha" in info


def test_selected_ridge_is_not_at_the_grid_boundary():
    """A boundary-hit selection is not a selection — the grid must bracket the optimum.

    Checked on `clogp`, a *learnable* target, so the optimum is genuinely interior. `null_random`
    would be the wrong probe: its target is pure noise, so shrinking all the way to the mean is the
    correct answer and the top of the grid is a legitimate choice rather than a clipped one.
    """
    _, _, _, res = _run(512, aux="clogp")
    alpha = res.aux_fit["clogp"]["head_alpha"]
    assert alpha < max(RIDGE_GRID), f"ridge selection clipped at the grid maximum ({alpha})"


def test_noise_target_is_shrunk_hard():
    """An unlearnable target should be shrunk far harder than a learnable one.

    The behavioural statement that matters: validation selection distinguishes signal from noise.
    (Note the selected alpha is *not* monotone in trunk width — it is relative to the feature scale,
    which already normalizes for width — so width monotonicity is not a property to assert.)
    """
    _, _, _, noise = _run(512, aux="null_random")
    _, _, _, signal = _run(512, aux="clogp")
    assert noise.aux_fit["null_random"]["head_alpha"] > signal.aux_fit["clogp"]["head_alpha"]


def test_aux_and_main_heads_are_not_collinear_by_construction(endpoint):
    """Two heads fit to unrelated targets on the same trunk must not come out parallel.

    The direct statement of what went wrong: |h| near 1 for `null_random` means the heads are
    collinear, which can only come from a degenerate solve, never from the targets.
    """
    ep, task, model, _ = _run(512)
    recs = probe_samples(model, task, ep, "mlp", "cpu", cap=64)
    assert abs(float(np.mean([r["h"] for r in recs]))) < 0.7


def test_headless_tasks_are_defined_at_batch_size_one():
    """Every batch-shaped objective must produce a finite, NON-ZERO gradient on a single molecule.

    The per-sample probe (level (a)) runs at batch size 1. `feat_stat_match` used an unbiased
    std there, which has zero degrees of freedom and returns NaN — so its entire level-(a) column
    came back NaN and the task silently measured nothing. Caught only by reading the sweep output.
    """
    import torch

    from auxalign.batching import make_batch
    from auxalign.measure.grads import flat_grad, temporarily_require_grad

    ep = synthetic(n=64, seed=0, split="mw")
    # `contrastive` is here too: NT-Xent has no negatives at batch size 1, and its previous
    # degenerate branch returned a zero loss with a zero gradient — reporting cosine 0.0000 in every
    # cell, which reads as a confirmation of H2 rather than as a non-measurement.
    for name in ("variance_min", "aug_consistency", "feat_stat_match", "contrastive"):
        task = registry.get(name).fit(ep, "mlp")
        model = build_model("mlp", [task], in_dim=ep.n_features, hidden=16, seed=0)
        model.eval()
        task.prepare(model, ep, "mlp", "cpu")

        batch = make_batch(ep, [int(ep.test[0])], "mlp", "cpu")
        with temporarily_require_grad(model.trunk_params):
            out = task.loss(model, batch)
            assert np.isfinite(float(out.loss.detach())), (
                f"{name}: loss is not finite at batch size 1"
            )
            g = flat_grad(out.loss, model.trunk_params)
        assert torch.isfinite(g).all(), f"{name}: gradient is not finite at batch size 1"
        assert float(g.abs().sum()) > 0, f"{name}: zero gradient, so it cannot drive a TTT step"


# ------------------------------------------------- the two-stage branch fit --
# `fit_aux_heads` used to dispatch on `isinstance(head, nn.Linear)`, so the moment a head gained a
# hidden layer it fell from closed-form ridge to a 15-epoch Adam fit. Moving the split point would
# then have changed the fitting method at the same time as the architecture, and the reported
# difference would have been neither — the `delaney4` retraction (docs/01 §4) repeated with a new
# knob. These pin that the protocol is one protocol.


def _fit_at(branch_depth: int, aux: str = "clogp"):
    ep = synthetic(n=160, seed=0, split="mw")
    task = registry.get(aux).fit(ep, "mlp")
    model = build_model(
        "mlp",
        [task],
        in_dim=ep.n_features,
        hidden=16,
        depth=2,
        branch_depth=branch_depth,
        seed=0,
    )
    res = train_model(
        ep,
        model,
        [task],
        encoder="mlp",
        cfg=TrainConfig(device="cpu", seed=0, epochs=3, patience=3),
    )
    return res, model


def test_a_branched_aux_head_still_ends_at_a_ridge_optimum():
    """Not "sgd". The readout is solved, the branch blocks are shaped — every split point."""
    for bd, expected in ((0, "least-squares"), (1, "sgd+least-squares"), (2, "sgd+least-squares")):
        res, _ = _fit_at(bd)
        fit = res.aux_fit["clogp"]
        assert fit["fit"] == expected, f"branch_depth={bd} took the {fit['fit']!r} path"
        assert fit["head_alpha"] in RIDGE_GRID, f"branch_depth={bd} recorded no selected ridge"


def test_the_main_head_ridge_is_recorded():
    """lambda_main was computed and thrown away; alignment is monotone in BOTH ridges."""
    for bd in (0, 2):
        res, _ = _fit_at(bd)
        assert res.main_fit["head_alpha"] in RIDGE_GRID
        assert "n_train_per_feature" in res.main_fit


def test_a_task_with_its_own_head_refuses_a_branch():
    """Loud, not silently stacked on top of the layer the task already chose."""
    ep = synthetic(n=64, seed=0, split="mw")
    task = registry.get("rdkit2d_pca8").fit(ep, "mlp")
    assert task.create_head(16, branch_depth=0) is not None
    with pytest.raises(NotImplementedError, match="branch_depth"):
        task.create_head(16, branch_depth=1)


def test_task_supplied_heads_keep_their_old_fitting_path():
    """Dispatching on "is a Sequential" would have switched these from SGD to ridge."""
    ep = synthetic(n=160, seed=0, split="mw")
    task = registry.get("rdkit2d_pca8").fit(ep, "mlp")
    model = build_model("mlp", [task], in_dim=ep.n_features, hidden=16, seed=0)
    res = train_model(
        ep,
        model,
        [task],
        encoder="mlp",
        cfg=TrainConfig(device="cpu", seed=0, epochs=2, patience=2),
    )
    assert res.aux_fit["rdkit2d_pca8"]["fit"] == "sgd"


# ------------------------------------------------ the SGD stage, made visible --
# Under `probe` there is no aux training curve at all: the aux head is never in the trunk
# optimizer, it is fit afterwards. At `branch_depth > 0` that fit has its own SGD stage, and the
# question "was the aux head actually fitted?" was unanswerable from the record because
# `_sgd_fit_head` threw its loss trajectory away and returned the bare string "sgd".


def test_the_head_sgd_stage_records_its_trajectory():
    for bd in (1, 2):
        res, _ = _fit_at(bd)
        fit = res.aux_fit["clogp"]
        for key in ("head_sgd_loss_first", "head_sgd_loss_last", "head_sgd_epochs"):
            assert key in fit, f"branch_depth={bd} recorded no {key}"
        assert fit["head_sgd_epochs"] >= 1
        assert fit["head_sgd_loss_last"] < fit["head_sgd_loss_first"], (
            f"branch_depth={bd} head SGD did not descend: {fit}"
        )


def test_no_sgd_trajectory_where_no_sgd_stage_ran():
    """At branch_depth 0 the readout is solved in closed form; a recorded "loss" would be a lie."""
    res, _ = _fit_at(0)
    assert res.aux_fit["clogp"]["fit"] == "least-squares"
    assert "head_sgd_loss_first" not in res.aux_fit["clogp"]


def test_a_task_supplied_head_records_its_trajectory_too():
    """The `else` branch — SGD is the whole fit there, so the trajectory is the only evidence."""
    ep = synthetic(n=160, seed=0, split="mw")
    task = registry.get("rdkit2d_pca8").fit(ep, "mlp")
    model = build_model("mlp", [task], in_dim=ep.n_features, hidden=16, seed=0)
    res = train_model(
        ep,
        model,
        [task],
        encoder="mlp",
        cfg=TrainConfig(device="cpu", seed=0, epochs=2, patience=2),
    )
    fit = res.aux_fit["rdkit2d_pca8"]
    assert fit["fit"] == "sgd"
    assert fit["head_sgd_loss_last"] < fit["head_sgd_loss_first"], fit
