"""Font resolution for the serif contexts.

The Computer Modern Unicode package ships OS/2 metadata matplotlib cannot resolve the way the
filenames suggest: the regular face declares weight 500 rather than 400, and the bold face declares
width *expanded* rather than normal. matplotlib scores a stretch mismatch more heavily than a weight
mismatch, so a request for **bold** scored the regular face (0.24) above the actual bold face (0.25)
and returned the regular one.

The visible symptom was a log line — ``findfont: Failed to find font weight bold, now using 500`` —
but the consequence was silent: every bold title and axis label in the ``notebook`` and ``journal``
contexts rendered unbolded, while ``axes.titleweight`` claimed otherwise.
"""

from __future__ import annotations

import dataclasses

import pytest

pytestmark = pytest.mark.unit


def _entry(fname, name="CMU Serif", style="normal", weight=500, stretch="normal"):
    from matplotlib.font_manager import FontEntry

    return FontEntry(
        fname=fname,
        name=name,
        style=style,
        variant="normal",
        weight=weight,
        stretch=stretch,
        size="scalable",
    )


def test_normalizes_the_two_misdeclared_fields():
    """Regular 500 -> 400, and bold's `expanded` -> `normal`. Nothing else moves."""
    from auxalign.viz import _normalize_cmu_font_metadata

    entries = [
        _entry("cmunrm.otf", weight=500, stretch="normal"),
        _entry("cmunbx.otf", weight=700, stretch="expanded"),
        _entry("cmunti.otf", style="italic", weight=500, stretch="normal"),
        _entry("cmunbi.otf", style="italic", weight=700, stretch="expanded"),
    ]
    fixed = _normalize_cmu_font_metadata(entries)
    assert [(e.weight, e.stretch) for e in entries] == [
        (400, "normal"),
        (700, "normal"),
        (400, "normal"),
        (700, "normal"),
    ]
    assert fixed == 4
    # The face identity must be untouched — this corrects metadata, it does not substitute a font.
    assert [e.fname for e in entries] == ["cmunrm.otf", "cmunbx.otf", "cmunti.otf", "cmunbi.otf"]
    assert [e.style for e in entries] == ["normal", "normal", "italic", "italic"]


def test_is_idempotent():
    """`apply_publication_style` runs once per notebook and once per context switch."""
    from auxalign.viz import _normalize_cmu_font_metadata

    entries = [_entry("cmunbx.otf", weight=700, stretch="expanded")]
    assert _normalize_cmu_font_metadata(entries) == 1
    assert _normalize_cmu_font_metadata(entries) == 0
    assert (entries[0].weight, entries[0].stretch) == (700, "normal")


def test_leaves_other_families_alone():
    """Scoped to the package that has the defect. A weight-500 face elsewhere is a real Medium
    face and must keep its weight, or a caller asking for Medium silently gets Regular."""
    from auxalign.viz import _normalize_cmu_font_metadata

    entries = [
        _entry("SomeSans-Medium.ttf", name="Some Sans", weight=500),
        _entry("DejaVuSerif.ttf", name="DejaVu Serif", weight=400),
        _entry("NimbusRoman-Bold.otf", name="Nimbus Roman", weight=700, stretch="expanded"),
    ]
    assert _normalize_cmu_font_metadata(entries) == 0
    assert [(e.weight, e.stretch) for e in entries] == [
        (500, "normal"),
        (400, "normal"),
        (700, "expanded"),
    ]


def test_handles_an_empty_registry():
    """A machine without the Computer Modern package must be a clean no-op, not a crash."""
    from auxalign.viz import _normalize_cmu_font_metadata

    assert _normalize_cmu_font_metadata([]) == 0


@pytest.mark.integration
def test_bold_resolves_to_the_bold_face_in_every_serif_context():
    """The regression this exists for: a bold request must not return the regular face.

    Skipped where the Computer Modern package is not installed — there the serif stack falls through
    to DejaVu, whose faces are tagged correctly and which never had the problem.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm

    from auxalign.viz import apply_publication_style

    if not any(f.name.startswith("CMU ") for f in fm.fontManager.ttflist):
        pytest.skip("Computer Modern Unicode not installed on this machine")

    for context in ("notebook", "journal", "workshop"):
        apply_publication_style(context=context)
        family = plt.rcParams["font.family"]
        regular = fm.findfont(fm.FontProperties(family=family, weight="normal"))
        bold = fm.findfont(fm.FontProperties(family=family, weight="bold"))
        assert regular != bold, (
            f"{context}: bold and regular resolve to the same file ({regular}), so a bold title "
            "renders unbolded while axes.titleweight claims otherwise"
        )


@pytest.mark.integration
def test_drawing_emits_no_font_weight_warning():
    """The log line the user actually sees."""
    import io
    import logging

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from auxalign.viz import apply_publication_style

    apply_publication_style(context="notebook")
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    log = logging.getLogger("matplotlib.font_manager")
    log.addHandler(handler)
    previous = log.level
    log.setLevel(logging.WARNING)
    try:
        fig, ax = plt.subplots()
        ax.set_title("title")
        ax.set_xlabel("x")
        ax.plot([1, 2], [1, 2])
        fig.canvas.draw()
        plt.close(fig)
    finally:
        log.removeHandler(handler)
        log.setLevel(previous)

    offending = [ln for ln in buf.getvalue().splitlines() if "Failed to find font weight" in ln]
    assert not offending, offending


def test_frozen_font_entries_are_replaced_not_mutated():
    """matplotlib's FontEntry is a frozen dataclass; in-place assignment raises. Pinned because the
    obvious implementation (`entry.weight = 400`) fails only at runtime, on machines that have the
    font — i.e. not in CI."""
    from matplotlib.font_manager import FontEntry

    assert dataclasses.is_dataclass(FontEntry)
    with pytest.raises(dataclasses.FrozenInstanceError):
        _entry("x.otf").weight = 400
