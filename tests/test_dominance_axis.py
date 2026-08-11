"""The headline figure's x-axis must be reproducible from the data.

`CLOGP_DOMINANCE` is a hardcoded dict that orders every endpoint in the paper. A hardcoded constant
that nothing checks is a constant that drifts away from the data it claims to describe — which is
exactly what happened: the paper's prose said "on the training fold" while the values are the
whole-dataset correlation, and nothing caught it because nothing recomputed them.

Marked `slow` because it reads the real endpoint files, which are not present in a bare checkout.
Run with `uv run pytest tests/ -q -m ""`.
"""

from __future__ import annotations

import pytest

from auxalign.figures import CLOGP_DOMINANCE, compute_clogp_dominance

pytestmark = pytest.mark.slow


def test_clogp_dominance_matches_data():
    """Every pinned value reproduces to the precision it is quoted at (3 decimals)."""
    live = compute_clogp_dominance()
    assert set(live) == set(CLOGP_DOMINANCE)
    for name, pinned in CLOGP_DOMINANCE.items():
        assert live[name] == pytest.approx(pinned, abs=1e-3), (  # the precision they are quoted at
            f"{name}: pinned {pinned} but the data says {live[name]:.4f} — the paper's x-axis "
            "no longer describes the endpoints it is plotted from"
        )


def test_dominance_is_split_invariant():
    """The axis must not depend on which split happened to be loaded.

    It is a whole-dataset correlation, so it cannot — but the ordering of the paper's central figure
    rests on that, and a future change that quietly restricted it to the train fold would make the
    axis split-dependent (Caco-2 moves 0.419 -> 0.012 between the mw and logp splits).
    """
    a = compute_clogp_dominance(["caco2_wang"], split="random")
    b = compute_clogp_dominance(["caco2_wang"], split="logp")
    # 1e-6, not exact: `y` is stored float32 and standardised with the *train fold* mean/std, which
    # differs per split. That is an affine map, so the correlation is invariant in exact
    # arithmetic and agrees to float32 rounding in practice.
    assert a["caco2_wang"] == pytest.approx(b["caco2_wang"], abs=1e-6)
