"""The LaTeX column gate: what it rewrites, what it refuses to touch, and the one invariant.

`scripts/tex_width.py` is paper tooling rather than research code, so it lives under `scripts/` and
is loaded here by path -- the only test in this suite that does. The invariant worth a test is the
claim the tool makes about itself: a refill may move a line break and may not move a word. Two
bugs these cases exist because of, both caught in a dry run against the real manuscript:

  * a `%%` note directly below a prose line was gathered into the prose block, so the refill put
    live text after a comment marker and commented out the rest of the paragraph;
  * the first version refilled every block in the file, which rewrote all 18 files to fix 38 lines.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parents[1] / "scripts" / "tex_width.py"
_spec = importlib.util.spec_from_file_location("tex_width", _SRC)
assert _spec is not None and _spec.loader is not None
tw = importlib.util.module_from_spec(_spec)
sys.modules["tex_width"] = tw  # @dataclass resolves its module through sys.modules
_spec.loader.exec_module(tw)


def words(text: str) -> list[str]:
    return text.split()


def test_refill_preserves_every_word_in_order():
    """The invariant. A refill moves line breaks; it must not add, drop or reorder a token."""
    src = (
        "Datasets used in this study come from two different sources: the Theurapeutic Data "
        "Commons (TDC) database\n"
        "\\cite{huang2021tdc} and the Biogen public ADME set of Fang et al \\cite{fang2023adme}. TDC"
        " database contains\n"
        "AI/ML-ready datasets of diverse endpoints including small-molecule properties.\n"
    )
    out = tw.rewrap(src, 100)
    assert words(out) == words(src)
    assert max(len(line) for line in out.split("\n")) <= 100


def test_only_blocks_with_a_long_line_are_touched():
    src = "A short line.\nAnother short one.\n\nAlso short.\n"
    assert tw.rewrap(src, 100) == src


def test_a_comment_is_never_joined_to_the_prose_above_it():
    """The catastrophic case: a refill that moves live text behind a `%` comments it out."""
    src = (
        "\\bmhead{Availability of data and materials} and some prose that runs past the limit here"
        " to force a refill\n"
        "%% FACTUAL, not prose to be rewritten: checkable against manifest.py\n"
        "\\newcommand{\\datadoi}{[deposit DOI pending]}\n"
    )
    out = tw.rewrap(src, 100).split("\n")
    for line in out:
        stripped = line.strip()
        assert not (stripped.startswith("%") and "\\bmhead" in line)
    assert any(line.strip().startswith("%% FACTUAL") for line in out)


def test_comment_blocks_are_refilled_under_their_own_marker():
    src = (
        "%% that obtains it. `auxalign fetch-data` verifies all of them and is covered by"
        " tests/test_manifest.\n"
    )
    out = tw.rewrap(src, 100)
    lines = out.rstrip("\n").split("\n")
    assert all(line.startswith("%% ") for line in lines)
    assert len(lines) == 2  # one marker per line, so compare bodies rather than raw tokens
    assert words(out.replace("%%", "")) == words(src.replace("%%", ""))
    assert max(len(line) for line in lines) <= 100


def test_a_sentence_end_closes_the_block():
    """One thought per line is an authoring style; a refill must not merge two of them."""
    src = (
        "This first sentence is long enough on its own to need a refill because it keeps going"
        " well past the limit.\n"
        "A second sentence the author put on its own line.\n"
    )
    out = tw.rewrap(src, 100).split("\n")
    assert out[-2] == "A second sentence the author put on its own line."


PAD = " padded out with filler words until this line is certainly beyond one hundred columns wide"


@pytest.mark.parametrize(
    ("src", "reason"),
    [
        (f"Row one & column two{PAD} \\\\\n", "table-row"),
        (
            "\\newcommand{\\pendingequation}[1]{\\text{\\textcolor{pendingcolor}"
            "{[Equation pending: \\detokenize{#1}]}}}" + PAD + "\n",
            "macro-def",
        ),
        (f"Some prose{PAD} % and a trailing note\n", "comment"),
        (f"\\begin{{tabular}}{{ll}} a begin line{PAD}\n", "environment"),
        (f"%% a | b | c -- a hand-made table in a comment{PAD}\n", "aligned-comment"),
    ],
)
def test_line_sensitive_lines_are_reported_and_left_alone(tmp_path, src, reason):
    p = tmp_path / "x.tex"
    p.write_text(src, encoding="utf-8")
    assert len(src.rstrip("\n")) > 100, "fixture must actually overrun the limit"
    assert tw.rewrap(src, 100) == src.rstrip(" \n") + "\n"
    offenders = tw.check(p, 100)
    assert [o.reason for o in offenders] == [reason]


def test_math_pipes_in_a_comment_are_prose_not_a_table():
    """`|r|` and `|corr(cLogP, y)|` are how this tree writes absolute values in its notes."""
    src = (
        "%% pins (src/auxalign/data/paper_folds.json), |r| from figures.CLOGP_DOMINANCE and also"
        " |corr(cLogP, y)|. Data card: DATASETS.md.\n"
    )
    assert tw.line_reason(src.rstrip("\n"), False) is None
    out = tw.rewrap(src, 100)
    assert max(len(line) for line in out.split("\n")) <= 100


def test_verbatim_bodies_keep_even_their_trailing_whitespace():
    src = "\\begin{verbatim}\n  literal   text with trailing space   \n\\end{verbatim}\n"
    assert tw.rewrap(src, 20) == src


def test_an_unbreakable_atom_is_reported_but_does_not_fail_the_gate(tmp_path):
    p = tmp_path / "x.tex"
    p.write_text("See \\url{https://example.org/" + "a" * 120 + "} for it.\n", encoding="utf-8")
    assert [o.reason for o in tw.check(p, 100)] == ["unbreakable"]
    assert tw.main([str(p)]) == 0  # reported, not fatal -- no wrap can fix it


def test_heading_breaks_before_its_label():
    src = (
        "\\subsection{The benefit of TTT tracks the endpoint's relationship to cLogP}"
        "\\label{sec:results:dose_response}\n"
    )
    out = tw.rewrap(src, 100).rstrip("\n").split("\n")
    assert out == [
        "\\subsection{The benefit of TTT tracks the endpoint's relationship to cLogP}",
        "\\label{sec:results:dose_response}",
    ]


def test_cite_keys_and_inline_math_are_not_broken():
    src = (
        "The pooled effect \\cite{huang2021tdc, fang2023adme} and the identity $h = \\cos(J w_1,"
        " J w_2)$ both need to survive a refill of this long line.\n"
    )
    out = tw.rewrap(src, 100)
    assert "\\cite{huang2021tdc, fang2023adme}" in out
    assert "$h = \\cos(J w_1, J w_2)$" in out


def test_rewrap_is_idempotent():
    src = (
        "Datasets from the two sources were investigated and selected based on suitability to the"
        " focus and setups of the current study, i.e., datasets with ADME endpoints.\n"
        "%% a comment block that also runs past the hundred column limit and so gets refilled too\n"
    )
    once = tw.rewrap(src, 100)
    assert tw.rewrap(once, 100) == once


def test_vendored_and_generated_files_are_never_walked(tmp_path):
    (tmp_path / "generated").mkdir()
    (tmp_path / "generated" / "numbers.tex").write_text("x" * 200, encoding="utf-8")
    (tmp_path / "sn-jnl.cls").write_text("y" * 200, encoding="utf-8")
    (tmp_path / "real.tex").write_text("ok\n", encoding="utf-8")
    assert [p.name for p in tw.iter_tex([tmp_path])] == ["real.tex"]
