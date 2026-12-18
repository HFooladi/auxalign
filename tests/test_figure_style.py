"""House rules every paper figure is held to, so they are checked rather than remembered.

Three failures shipped in the figures before these existed, and each was invisible from the code:
type as small as 5 pt (the journal's floor is 6), negative tick labels set with a hyphen because
the text face has no minus sign, and two x-axis labels that ran off the bottom of the canvas and
were printed cut in half.
"""

from __future__ import annotations

import re
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

REPO = Path(__file__).resolve().parents[1]
PAPER_FIGURE_SOURCES = [
    *sorted((REPO / "src/auxalign/figures").glob("*.py")),
    REPO / "scripts/paper_journal/build_artifacts.py",
]
# `diagnostics.py` draws the figures of the earlier studies, which are not in the paper.
PAPER_FIGURE_SOURCES = [p for p in PAPER_FIGURE_SOURCES if p.name != "diagnostics.py"]


@pytest.fixture
def journal():
    import matplotlib

    matplotlib.use("Agg")
    from auxalign.viz import style_context

    with style_context("journal") as ctx:
        yield ctx


def test_no_type_below_the_journal_floor():
    """No literal font size under `MIN_FONT_PT` in the code that draws the paper's figures."""
    from auxalign.viz import MIN_FONT_PT

    small = []
    for path in PAPER_FIGURE_SOURCES:
        for n, line in enumerate(path.read_text().splitlines(), 1):
            for m in re.finditer(r"\b(?:fontsize|labelsize)=(\d+(?:\.\d+)?)", line):
                if float(m.group(1)) < MIN_FONT_PT:
                    small.append(f"{path.relative_to(REPO)}:{n}: {m.group(0)}")
    assert not small, "type below the 6 pt floor:\n" + "\n".join(small)


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("-5", "$-$5"),
        ("rho = -0.10", "rho = $-$0.10"),
        ("(-0.2)", "($-$0.2)"),
        ("HLM-AZ", "HLM-AZ"),
        ("MDR1-MDCK", "MDR1-MDCK"),
        ("1e-3", "1e-3"),
        ("+0.5", "+0.5"),
        (r"$\rho = -0.2$", r"$\rho = -0.2$"),
    ],
)
def test_minus_sets_signs_and_leaves_hyphens(text, want):
    from auxalign.viz import minus

    assert minus(text) == want


def test_negative_tick_labels_get_a_true_minus(journal):
    """Through math mode: CMU Serif has no U+2212, and a bare hyphen is what used to print."""
    import matplotlib.pyplot as plt

    from auxalign.viz import true_minus_ticks

    fig, ax = plt.subplots()
    ax.plot([-10, 10], [-1, 1])
    true_minus_ticks(fig)
    fig.canvas.draw()
    labels = [t.get_text() for t in ax.get_xticklabels() + ax.get_yticklabels() if t.get_text()]
    negative = [t for t in labels if "-" in t]
    assert negative, labels
    assert all(t.startswith("$-$") for t in negative), negative
    assert not any("\N{MINUS SIGN}" in t for t in labels), labels
    plt.close(fig)


def test_true_minus_leaves_other_contexts_alone():
    """The notebook context keeps matplotlib's own minus handling."""
    import matplotlib.pyplot as plt

    from auxalign.viz import style_context, true_minus_ticks

    with style_context("notebook"):
        fig, ax = plt.subplots()
        ax.plot([-10, 10], [-1, 1])
        true_minus_ticks(fig)
        assert "fix_minus" not in vars(ax.xaxis.get_major_formatter())
        plt.close(fig)


def test_text_off_the_canvas_is_reported(journal, tmp_path):
    import matplotlib.pyplot as plt

    from auxalign.viz import OffCanvasText, offcanvas_text, save_publication_figure

    fig, ax = plt.subplots(figsize=(3, 2))
    fig.subplots_adjust(bottom=0.02)
    ax.set_xlabel("a label with no room below the axes")
    assert "a label with no room below the axes" in offcanvas_text(fig)
    with pytest.warns(OffCanvasText):
        save_publication_figure(fig, tmp_path / "clipped", formats=("pdf",))
    plt.close(fig)


def test_text_inside_the_canvas_is_not_reported(journal, tmp_path):
    import matplotlib.pyplot as plt

    from auxalign.viz import OffCanvasText, offcanvas_text, panel_label, save_publication_figure

    fig, ax = plt.subplots(figsize=(3, 2))
    fig.subplots_adjust(left=0.25, bottom=0.3, top=0.85)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    panel_label(ax, "a")
    assert offcanvas_text(fig) == []
    with warnings.catch_warnings():
        warnings.simplefilter("error", OffCanvasText)
        save_publication_figure(fig, tmp_path / "ok", formats=("pdf",))
    plt.close(fig)


def test_panel_letters_share_one_size_and_weight(journal):
    import matplotlib.pyplot as plt

    from auxalign.viz import PANEL_LETTER_PT, panel_label

    fig, axes = plt.subplots(1, 2)
    for ax, letter in zip(axes, "ab", strict=True):
        panel_label(ax, letter)
    letters = [t for t in fig.findobj(plt.Text) if t.get_gid() == "panel-letter"]
    assert [t.get_text() for t in letters] == ["a", "b"]
    assert {t.get_fontsize() for t in letters} == {PANEL_LETTER_PT}
    assert {t.get_fontweight() for t in letters} == {"bold"}
    plt.close(fig)


def test_a_categorical_axis_has_no_minor_ticks(journal):
    import matplotlib.pyplot as plt

    from auxalign.viz import categorical_axis

    fig, ax = plt.subplots()
    ax.set_yticks(range(4))
    categorical_axis(ax, "y")
    fig.canvas.draw()
    assert len(ax.yaxis.get_minorticklocs()) == 0
    assert len(ax.xaxis.get_minorticklocs()) > 0  # the measured axis keeps the house style
    plt.close(fig)


def test_one_colour_per_entity():
    """cLogP and the random target are one colour each, wherever a paper figure draws them."""
    from auxalign.figures import C_ALT, C_AUX, C_NULL
    from auxalign.viz import CATEGORICAL_COLORS, NEUTRAL

    assert (C_AUX, C_NULL, C_ALT) == (CATEGORICAL_COLORS[0], CATEGORICAL_COLORS[1], NEUTRAL)
    # No paper figure picks cLogP's colour off the palette by position any more.
    offenders = [
        f"{p.relative_to(REPO)}: {m.group(0)}"
        for p in PAPER_FIGURE_SOURCES
        for m in re.finditer(r'"clogp": \(?CATEGORICAL_COLORS\[\d\]', p.read_text())
    ]
    assert not offenders, offenders
