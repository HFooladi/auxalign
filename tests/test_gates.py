"""Test 18 — the Phase-0 gate as an executable assertion.

"The instrument is calibrated" should be a claim CI can check, not something remembered from a
terminal session three weeks ago. Marked `slow` (a few minutes on CPU), so it is excluded from the
default run and included by `pytest -m ""` or `make test-all`.
"""

from __future__ import annotations

import pytest

from auxalign.gates import gate_0a, gate_0b

pytestmark = pytest.mark.slow


def test_gate_0a_positive_control_is_exactly_linear():
    """The oracle endpoint must be exactly linear in the four descriptors the aux tasks predict."""
    a = gate_0a()
    assert a["passed"], f"esol_delaney_exact regressed at R2={a['r2']:.6f}"
    assert a["r2"] > 0.999
    # The dataset's own predicted column is NOT the oracle — it uses a different cLogP
    # implementation. Pinned so a future change that quietly swaps the endpoints gets caught.
    assert 0.90 < a["published_column_r2"] < 0.99


def test_gate_0b_controls_bracket_and_clogp_aligns():
    """Ceiling, floor, and the known-positive case — at the **real** gate settings.

    Deliberately not a cheaper variant. An earlier version ran hidden=256 / cap=192 / 2 seeds and
    asserted the same thresholds; it failed on `null_random is the floor` while the actual gate
    passed at 0.037, because a 192-molecule probe over 2 seeds estimates the floor far too noisily
    for a 0.05 bound. A test that claims the gate passes has to run the gate — otherwise it reports
    on a configuration nobody uses and its failures are uninformative.

    Slow-marked, so it stays out of the default run.
    """
    b = gate_0b(device="cpu")
    failed = [c["check"] for c in b["checks"] if not c["passed"]]
    assert b["passed"], f"Phase-0 checks failed: {failed}"


def test_every_linear_mse_task_uses_the_same_fitting_path():
    """Tasks with the same head type and loss must be fit the same way, or they are not comparable.

    This replaces an earlier test that pinned "delaney4 aligns 3x worse than clogp". That gap was an
    artifact: `fit_aux_heads` routed on `scalar_mse`, so `clogp` got the closed-form ridge while
    `delaney4` — the same linear head with the same MSE loss, just 4-dimensional — fell through to
    SGD. The comparison was between two fitting methods, not two aux tasks. With both on the ridge
    path they measure comparably.

    Guarding the invariant rather than the number, because the number was never the finding.
    """
    from auxalign.auxtasks import registry

    b = gate_0b(seeds=(0,), device="cpu", hidden=256, cap=192)
    # `gate_0b` rows carry the fit method as "fit"; the sweep runner renames it to "aux_fit" in its
    # own records. Reading the runner's name here silently produced None for every task and the
    # comparison passed against a set of Nones.
    fits = {r["aux"]: r.get("fit") for r in b["rows"]}
    linear_mse = [a for a in fits if registry.spec(a).mse_head]
    assert linear_mse, "no linear-MSE tasks in the gate set"
    assert {fits[a] for a in linear_mse} == {"least-squares"}, (
        f"linear+MSE tasks were fit by different methods: { {a: fits[a] for a in linear_mse} }"
    )
