"""The dissociation probes — do they actually move the factor they were aimed at?

A probe that fails to move its factor is worse than no probe: it reads as a null and gets quoted as
one. `probe_embed_orth` in particular was built once against the embedding covariance instead of the
trunk metric and measured |h| = 0.33 — mid-ladder, above `clogp`'s 0.27 — so it forced nothing while
looking like it had. These tests pin the construction, not the finding.

`probe_embed_orth` and `null_random` bracket the two-factor claim from opposite sides: one has
`h ≈ 0` with `rho_sign` free, the other a large `|h|` with no information. Both must land at the
alignment floor, and for different reasons.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.auxtasks import registry
from auxalign.data.loaders import synthetic
from auxalign.measure.alignment import probe_samples, summarize
from auxalign.models.model import build_model
from auxalign.train import TrainConfig, finalize_aux_tasks, fit_aux_heads, train_model

pytestmark = pytest.mark.unit

PROBES = ("clogp_resid_y", "clogp_monotone", "probe_embed_orth")


def _fit(aux, hidden=64, n=240):
    ep = synthetic(n=n, seed=0, split="mw")
    tasks = [registry.get(a).fit(ep, "mlp") for a in aux]
    model = build_model("mlp", tasks, in_dim=ep.n_features, hidden=hidden, seed=0)
    cfg = TrainConfig(device="cpu", seed=0, epochs=20, patience=8)
    train_model(ep, model, tasks, encoder="mlp", cfg=cfg)
    finalize_aux_tasks(model, tasks, ep, cfg, "mlp")
    fit_aux_heads(model, tasks, ep, cfg, "mlp")
    return ep, model, tasks


def _summary(model, task, ep):
    return summarize(probe_samples(model, task, ep, "mlp", "cpu", cap=96))


def test_all_probes_registered_and_declared():
    names = registry.available()
    for p in PROBES + ("probe_label_snr0p25", "probe_label_snr1p0", "probe_label_snr4p0"):
        assert p in names, p
        assert registry.spec(p).scalar_mse, f"{p} must declare scalar_mse for the h split"


def test_non_deployable_probes_say_so_in_their_name():
    """The registry's naming rule: a task barred from test time must be visible as such.

    `clogp_resid_y` fits its coefficients on the train fold and then applies a fixed linear rule, so
    it *is* computable for an unlabeled test molecule and deliberately carries no prefix.
    """
    for name in registry.available():
        if not registry.spec(name).test_time_available:
            assert name.startswith(("oracle", "probe")), name
    assert registry.spec("clogp_resid_y").test_time_available
    assert not registry.spec("probe_label_snr1p0").test_time_available


def test_embed_orth_forces_h_to_zero():
    """The whole value of this probe is that `h ≈ 0` holds *by construction*."""
    ep, model, tasks = _fit(("clogp", "probe_embed_orth"))
    ref, orth = (_summary(model, t, ep) for t in tasks)
    assert abs(orth["mean_h"]) < 0.05, orth["mean_h"]
    assert abs(orth["mean_h"]) < abs(ref["mean_h"]) / 3
    assert abs(orth["mean_cosine"]) < abs(ref["mean_cosine"]) / 3


def test_embed_orth_target_is_not_the_zero_placeholder():
    """`prepare()` must replace the placeholder, or the head fits to W = 0 and ∇ẑ vanishes.

    The `oracle_residual` bug from Phase 3, which made the cheating upper bound report that no
    benefit was available — precisely backwards. This probe is shaped the same way and inherits it.
    """
    ep, model, tasks = _fit(("probe_embed_orth",))
    task = tasks[0]
    assert task.ready, "prepare() did not run"
    assert np.std(task.targets) > 1e-6
    w = model.aux_heads[task.name].weight.detach().numpy()
    assert np.linalg.norm(w) > 1e-8, "zero head: the aux gradient would vanish"


def test_resid_y_strips_label_information():
    """`clogp_resid_y` is `clogp` with its linear dependence on the train label removed."""
    ep = synthetic(n=240, seed=0, split="mw")
    base = registry.get("clogp").fit(ep, "mlp")
    resid = registry.get("clogp_resid_y").fit(ep, "mlp")
    tr = ep.train
    c_base = abs(np.corrcoef(base.targets[tr, 0], ep.y[tr])[0, 1])
    c_resid = abs(np.corrcoef(resid.targets[tr, 0], ep.y[tr])[0, 1])
    assert c_resid < 1e-6, f"residual still correlates with y at {c_resid}"
    assert c_base > c_resid


def test_derived_probes_drop_their_parent_from_the_partial_basis():
    """A task built from a basis descriptor must not be scored against that descriptor.

    `clogp_resid_y` is `clogp - (a*y + b)`. Residualized on a basis that still contains `clogp`, it
    leaves `-a*resid(y)`, whose correlation with `resid(y)` is exactly +-1 **by construction** — a
    property of the arithmetic, not of the molecule. Unguarded it topped the design-law ranking and
    inflated the Phase-2 fit from +0.31 to +0.54.
    """
    from auxalign.measure.design import target_stats

    ep = synthetic(n=240, seed=0, split="mw")
    for name in ("clogp_resid_y", "clogp_monotone"):
        assert "clogp" in registry.spec(name).basis_exclude, name
        task = registry.get(name).fit(ep, "mlp")
        pc = target_stats(task, ep)["partial_corr_train"]
        assert np.isfinite(pc)
        assert abs(pc) < 0.999, f"{name} partial correlation is degenerate at {pc}"

    # A plain descriptor excludes only itself, and must stay well-defined.
    pc = target_stats(registry.get("clogp").fit(ep, "mlp"), ep)["partial_corr_train"]
    assert np.isfinite(pc) and abs(pc) < 0.999


def test_monotone_preserves_ordering_exactly():
    """The rank-gauss map is monotone in `clogp`, so the molecule ordering must be untouched.

    Stated as "strictly increasing in `clogp`, equal on ties" rather than as an argsort comparison:
    equal `clogp` values must map to equal targets, or the target is not a function of the molecule.
    """
    ep = synthetic(n=240, seed=0, split="mw")
    # Compare against the RAW clogp, not the stored targets: those are standardized and cast to
    # float32, which manufactures ties between values that are distinct in float64 and would make
    # this test fail on a rounding artifact rather than on the map.
    base = np.asarray(registry.get("clogp").values(ep), dtype=np.float64)
    mono = np.asarray(registry.get("clogp_monotone").values(ep), dtype=np.float64)
    order = np.argsort(base, kind="stable")
    b, m = base[order], mono[order]
    assert np.all(np.diff(m) >= -1e-6), "not monotone in clogp"
    # Exact equality, matching `rankdata`'s tie semantics — a tolerance here would call values
    # "tied" that the map legitimately separates.
    ties = np.diff(b) == 0.0
    assert np.allclose(np.diff(m)[ties], 0.0, atol=1e-6), "tied clogp values got different targets"


def test_snr_ladder_is_monotone_in_noise():
    """The SNR probes must interpolate `oracle_label` -> `null_random`, not jump around.

    This is the calibration curve that says what a given design score is worth in alignment units,
    so a non-monotone ladder would make the units meaningless.
    """
    names = ("oracle_label", "probe_label_snr0p25", "probe_label_snr4p0", "null_random")
    ep, model, tasks = _fit(names)
    cos = [abs(_summary(model, t, ep)["mean_cosine"]) for t in tasks]
    assert cos[0] > cos[1] > cos[2], cos
    assert cos[0] == pytest.approx(1.0, abs=1e-6), "oracle_label must still pin the ceiling"


def test_snr_targets_are_deterministic_across_instantiations():
    """Hashed noise, as `null_random` uses: a target that changes under re-measurement would make
    'no alignment' indistinguishable from 'unstable target'."""
    ep = synthetic(n=120, seed=0, split="mw")
    a = registry.get("probe_label_snr1p0").fit(ep, "mlp").targets
    b = registry.get("probe_label_snr1p0").fit(ep, "mlp").targets
    assert np.array_equal(a, b)
