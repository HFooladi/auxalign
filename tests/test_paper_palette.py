r"""The paper's hand-drawn colors must be the module's colors.

Figure 1 is two bands: a TikZ concept band whose colors are `\definecolor`'d in
`paper/preamble/packages.tex`, and a matplotlib data band whose colors come from
`auxalign.viz`. They are one figure, so a hue that means "the oracle" in the lower band and
something else in the upper one is a reading error the reader has no way to detect.

Nothing else holds the two files together -- LaTeX cannot import from Python -- so this does.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL

PACKAGES = Path(__file__).resolve().parents[1] / "paper" / "preamble" / "packages.tex"

# The slot each name mirrors. Order is load-bearing and is documented beside the definitions:
# blue is the oracle bound, green the validation-selected task, vermillion the thing that fails.
EXPECTED = {
    "oiBlue": CATEGORICAL_COLORS[0],
    "oiVermillion": CATEGORICAL_COLORS[1],
    "oiGreen": CATEGORICAL_COLORS[2],
    "oiGray": NEUTRAL,
}


def _defined() -> dict[str, str]:
    text = PACKAGES.read_text()
    return {
        name: "#" + hexval.lower()
        for name, hexval in re.findall(
            r"\\definecolor\{(oi[A-Za-z]+)\}\{HTML\}\{([0-9A-Fa-f]{6})\}", text
        )
    }


def test_packages_tex_exists():
    assert PACKAGES.exists(), f"{PACKAGES} is where Figure 1's TikZ colors live"


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_tikz_color_matches_the_module(name):
    defined = _defined()
    assert name in defined, f"{name} is used by paper/figures/fig_overview.tex but not defined"
    assert defined[name] == EXPECTED[name].lower(), (
        f"{name} is {defined[name]} in packages.tex but {EXPECTED[name]} in auxalign.viz -- "
        "Figure 1's two bands would print different hues for the same meaning"
    )


def test_no_stray_oi_colors():
    """A fifth `oi*` color means a slot was added on one side only."""
    assert set(_defined()) == set(EXPECTED)
