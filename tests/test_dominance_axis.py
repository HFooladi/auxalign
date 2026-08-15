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

from auxalign.figures import CLOGP_DOMINANCE, CLOGP_DOMINANCE_RAW, compute_clogp_dominance

pytestmark = pytest.mark.slow


@pytest.mark.parametrize(
    "pinned,curation",
    [(CLOGP_DOMINANCE, None), (CLOGP_DOMINANCE_RAW, "raw")],
    ids=["v1", "raw"],
)
def test_clogp_dominance_matches_data(pinned, curation):
    """Every pinned value reproduces to the precision it is quoted at (3 decimals).

    Both arms are pinned: the curated values are what the paper reports, and the raw values are what
    every pre-2026-08-15 result was measured on, so the comparison needs them to stay reproducible.
    """
    live = compute_clogp_dominance(curation=curation)
    assert set(live) == set(pinned)
    for name, value in pinned.items():
        assert live[name] == pytest.approx(value, abs=1e-3), (  # the precision they are quoted at
            f"{name}: pinned {value} but the data says {live[name]:.4f} — the paper's x-axis "
            "no longer describes the endpoints it is plotted from"
        )


def test_curation_preserves_the_dominance_ordering():
    """The design argument rests on the *ordering* of the axis, not on the individual values.

    Curation moves AqSolDB by 0.11 and Caco-2 by -0.02, so this is not automatic — it is the
    property that had to survive for the endpoint design to survive re-curation.
    """
    order = list(CLOGP_DOMINANCE)
    for pinned in (CLOGP_DOMINANCE, CLOGP_DOMINANCE_RAW):
        values = [pinned[name] for name in order]
        assert all(a > b for a, b in zip(values, values[1:], strict=False)), values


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
