#!/usr/bin/env python3
r"""Keep hand-written LaTeX inside a column limit -- check, and optionally refill.

Nothing in this repo enforced one. ruff holds Python at 100 columns
(``pyproject.toml``), every ``.tex`` file here was hand-written to roughly that
width, and with no gate the prose drifted: one line in the Methods reached 172
columns, where a side-by-side diff of a one-word edit scrolls off the screen.
``latexindent`` is installed on this host but unusable -- its Perl
``YAML::Tiny`` dependency is missing, and installing CPAN modules to break a
line is not a trade worth making -- so this is ~200 lines instead.

**It refills the paragraph that overruns, and nothing else.** A block of prose
or of whole-line comments is rewritten only if one of its own lines is over the
limit; every other block keeps the breaks its author chose. Refilling the whole
file was the first design and rewrote all 18 files to fix 38 lines; breaking
only the long line itself was the second, and left a 6-column orphan
("database", "contains") under every line it cut. The paragraph is the unit a
human would have reflowed by hand.

**A refill cannot move a glyph, and that is the design constraint.** In text mode
TeX turns an end-of-line into a space and collapses runs of spaces, so swapping
a space for "newline + indent" is invisible to the typesetter. Breaking right
after a control word is safe for the same reason from the other side: TeX
already skips the spaces following ``\foo``, so the space that disappears was
never typeset. Verify it the way this repo verifies everything else -- rebuild
and diff ``pdftotext`` output; it is byte-identical.

What is *not* line-insensitive is left alone and REPORTED, never silently
skipped (CLAUDE.md: a hole must be visible):

====================  ==========================================================
``comment``           an unescaped ``%`` mid-line: a trailing comment is
                      load-bearing (it suppresses a space), and a break would
                      move live text into the comment. Whole-line comments are
                      split, under their own marker.
``aligned-comment``   a whole-line comment holding two spaces in a row or a
                      space-padded ``|`` -- a hand-made table, not prose. The
                      padding matters: every pipe in this tree's notes is
                      ``|r|`` or ``|corr(cLogP, y)|``, which is prose.
``verbatim``          ``verbatim``/``lstlisting``/``minted`` bodies, and
                      ``\verb``: literal text, where a newline is not a space.
``table-row``         ``&`` or ``\\``: a break is legal, but it lands in the
                      middle of a column a human reads by alignment.
``environment``       a ``\begin``/``\end`` line, or display math.
``macro-def``         ``\newcommand`` and friends: a newline inside a definition
                      is readable only where its author put it.
``unbreakable``       no break point short enough -- a long URL, a ``\cite``
                      key. Nothing can fix these, so they are reported and do
                      NOT fail the gate.
====================  ==========================================================

Trailing whitespace is stripped outside verbatim environments: these files are
gitignored, so pre-commit's ``trailing-whitespace`` hook never sees them, and
a trailing space is exactly what pushed one of these lines over the limit.

Usage::

    python scripts/tex_width.py paper_journal              # check; exit 1 if over
    python scripts/tex_width.py paper_journal --fix        # refill in place
    python scripts/tex_width.py paper/sections --limit 88
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

LIMIT = 100

# Vendored venue templates and generated LaTeX are not ours to reformat -- the same two exclusions
# .pre-commit-config.yaml makes, for the same two reasons (a rewritten template stops matching what
# the publisher ships; rewritten generated LaTeX stops matching what build_artifacts.py produces,
# which is what `make check-numbers` compares).
EXCLUDE_DIRS = {"generated", "submission", "__pycache__", ".git"}
EXCLUDE_SUFFIXES = (".cls", ".sty", ".bst", ".bbl")

VERBATIM_ENVS = {"verbatim", "Verbatim", "lstlisting", "minted", "alltt", "semiverbatim"}
ALIGN_ENVS = {
    "tabular",
    "tabular*",
    "tabularx",
    "array",
    "align",
    "align*",
    "alignat",
    "gather",
    "gather*",
    "eqnarray",
    "eqnarray*",
    "split",
    "aligned",
    "cases",
    "matrix",
    "pmatrix",
    "bmatrix",
    "algorithmic",
    "algorithm",
    "tikzpicture",
}
NOFLOW_ENVS = VERBATIM_ENVS | ALIGN_ENVS

_COMMENT = re.compile(r"^([ \t]*)(%+)[ \t]?(.*?)[ \t]*$")
_UNESCAPED_PCT = re.compile(r"(?<!\\)%")
# A pipe with space on BOTH sides is a column rule. One-sided is not enough to go on: `|r| from
# figures.CLOGP_DOMINANCE` is notation followed by a word, and it is how these notes are written.
_PIPE_COLUMN = re.compile(r"\s\|\s")
_ENV_EDGE = re.compile(r"\\(begin|end)\{")
_BEGIN_END = re.compile(r"\\(begin|end)\{([^}]*)\}")
_MACRO_DEF = re.compile(
    r"^[ \t]*\\(newcommand|renewcommand|providecommand|def|let|DeclareRobustCommand"
    r"|newenvironment|renewenvironment|newcolumntype|setlength|definecolor)"
)
_SECTIONING = re.compile(r"^[ \t]*\\((sub)*section|paragraph|chapter|caption)\*?[\[{]")
_LABEL_AFTER_GROUP = re.compile(r"\}(?=\\(label|index)\{)")

# Merging whitespace-separated tokens back together is how `\cite{a, b}` and `$a = b$` stay whole.
# The cap is taste, not correctness: stopping early only allows a break inside a brace group, which
# is invisible in text mode -- without it, `\caption{` would swallow a whole caption into one atom.
MERGE_CAP = 48


@dataclass(frozen=True)
class Offender:
    path: Path
    lineno: int
    length: int
    reason: str | None  # None == this tool can split it


def iter_tex(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_file():
            out.append(p)
            continue
        for q in sorted(p.rglob("*.tex")):
            if EXCLUDE_DIRS & set(q.parts):
                continue
            out.append(q)
    return [p for p in out if p.suffix == ".tex" and not p.name.endswith(EXCLUDE_SUFFIXES)]


def line_reason(line: str, in_noflow: bool) -> str | None:
    """Why this line cannot be split, or None if a split at its spaces is safe."""
    s = line.strip()
    if in_noflow:
        return "verbatim"
    if not s:
        return "blank"
    m = _COMMENT.match(line)
    if m:
        body = m.group(3)
        return "aligned-comment" if ("  " in body or _PIPE_COLUMN.search(body)) else None
    if _UNESCAPED_PCT.search(line):
        return "comment"
    if "\\verb" in line:
        return "verbatim"
    if _ENV_EDGE.search(line):
        return "environment"
    if "$$" in line or "\\[" in line or "\\]" in line:
        return "environment"
    if _MACRO_DEF.match(line):
        return "macro-def"
    if "\\\\" in line or "&" in line.replace("\\&", ""):
        return "table-row"
    return None


def atoms(text: str, *, sectioning: bool = False) -> list[str]:
    """Split into chunks a line break may fall between."""
    merged: list[str] = []
    for tok in text.split():
        if merged and len(merged[-1]) < MERGE_CAP and _is_open(merged[-1]):
            merged[-1] = f"{merged[-1]} {tok}"
        else:
            merged.append(tok)
    if not sectioning:
        return merged
    # `\subsection{Title}\label{sec:x}` is one whitespace-free token and routinely overruns. A
    # break before \label is the natural fix and types nothing, so it is the one break point this
    # tool will invent -- and only on a heading or caption line.
    out: list[str] = []
    for a in merged:
        cut = _LABEL_AFTER_GROUP.search(a)
        out.extend([a[: cut.end()], a[cut.end() :]] if cut else [a])
    return out


def _is_open(atom: str) -> bool:
    body = atom.replace("\\{", "").replace("\\}", "").replace("\\$", "")
    return body.count("{") != body.count("}") or body.count("$") % 2 == 1


def fill(chunks: list[str], prefix: str, limit: int) -> list[str]:
    lines: list[str] = []
    cur = ""
    for a in chunks:
        cand = a if not cur else f"{cur} {a}"
        if cur and len(prefix) + len(cand) > limit:
            lines.append(prefix + cur)
            cur = a
        else:
            cur = cand
    if cur:
        lines.append(prefix + cur)
    return lines


def split_line(line: str, limit: int) -> list[str]:
    """One over-long prose or comment line, broken at its own spaces."""
    m = _COMMENT.match(line)
    if m:
        indent, marker, body = m.groups()
        return fill(atoms(body), f"{indent}{marker} ", limit)
    indent = line[: len(line) - len(line.lstrip())]
    return fill(atoms(line.strip(), sectioning=bool(_SECTIONING.match(line))), indent, limit)


def _noflow_after(line: str, depth: int) -> int:
    for kind, env in _BEGIN_END.findall(line):
        if env in NOFLOW_ENVS:
            depth += 1 if kind == "begin" else -1
    return max(depth, 0)


# A line ending a sentence ends its block, so a refill never merges what the author wrote as
# separate thoughts. Without this, a paragraph of one-sentence-per-line prose comes back as a single
# flowing block -- output-identical, since a lone newline is just a space to TeX, but it destroys
# the structure its author is using to draft. Conservative by design: an "et al." or "e.g." at a
# line end blocks a join that would have been fine, which costs nothing.
_SENTENCE_END = re.compile(r"[.!?:;][}\)\"'\u201d]*$")


def _ends_sentence(line: str) -> bool:
    return bool(_SENTENCE_END.search(line.strip()))


def _standalone(line: str) -> bool:
    """A bare macro on its own line -- `\\pending`, `\\maketitle`, `\\footnotesize`."""
    return bool(re.match(r"^[ \t]*\\[a-zA-Z@]+\*?[ \t]*$", line))


def rewrap(text: str, limit: int = LIMIT) -> str:
    """Refill each block holding an over-long line; copy every other block through untouched."""
    lines = text.split("\n")
    trailing_nl = bool(lines) and lines[-1] == ""
    if trailing_nl:
        lines = lines[:-1]

    out: list[str] = []
    i = 0
    depth = 0
    while i < len(lines):
        line = lines[i]
        was_noflow = depth > 0
        depth = _noflow_after(line, depth)

        if was_noflow:
            out.append(line)  # literal text: not even trailing whitespace is ours to touch
            i += 1
            continue

        reason = line_reason(line, False)
        if reason is not None:
            out.append(line.rstrip())
            i += 1
            continue

        m = _COMMENT.match(line)
        if m:
            indent, marker, _ = m.groups()
            block, j = [], i
            while j < len(lines):
                mj = _COMMENT.match(lines[j])
                if mj is None or (mj.group(1), mj.group(2)) != (indent, marker):
                    break
                if line_reason(lines[j], False) is not None:  # an aligned comment ends the block
                    break
                block.append(mj.group(3))
                j += 1
                if _ends_sentence(mj.group(3)):
                    break
            prefix = f"{indent}{marker} "
            over = any(len(lines[k].rstrip()) > limit for k in range(i, j))
            out.extend(
                fill(atoms(" ".join(block)), prefix, limit)
                if over
                else [x.rstrip() for x in lines[i:j]]
            )
            i = j
            continue

        # A prose block: consecutive splittable lines at one indent. A heading, a caption opener or
        # a bare macro on its own line is its own block -- joining it to the paragraph below types
        # the same but reads like a mistake.
        indent = line[: len(line) - len(line.lstrip())]
        solo = bool(_SECTIONING.match(line) or _standalone(line))
        j = i + 1
        if not solo and not _ends_sentence(line):
            while j < len(lines):
                nxt = lines[j]
                # _COMMENT first: line_reason() calls a whole-line comment splittable (it is, as a
                # comment), so without this a `%%` note joins the prose above it and the refill
                # comments out the rest of the paragraph.
                if _COMMENT.match(nxt) or line_reason(nxt, False) is not None:
                    break
                if _SECTIONING.match(nxt) or _standalone(nxt):
                    break
                if nxt[: len(nxt) - len(nxt.lstrip())] != indent:
                    break
                depth = _noflow_after(nxt, depth)
                j += 1
                if _ends_sentence(nxt):
                    break
        block = [lines[k].strip() for k in range(i, j)]
        over = any(len(lines[k].rstrip()) > limit for k in range(i, j))
        if over:
            out.extend(fill(atoms(" ".join(block), sectioning=solo), indent, limit))
        else:
            out.extend(lines[k].rstrip() for k in range(i, j))
        i = j

    return "\n".join(out) + ("\n" if trailing_nl else "")


def check(path: Path, limit: int = LIMIT) -> list[Offender]:
    out: list[Offender] = []
    depth = 0
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        was_noflow = depth > 0
        depth = _noflow_after(line, depth)
        if len(line.rstrip()) <= limit:
            continue
        reason = line_reason(line, was_noflow)
        if reason is None:
            # Splittable in principle. It is still stuck if one atom alone overruns -- a long URL,
            # a \cite key -- because no choice of break points helps.
            reason = (
                None if max(len(x) for x in split_line(line, limit)) <= limit else "unbreakable"
            )
        out.append(Offender(path, n, len(line.rstrip()), reason))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("paths", nargs="+", type=Path, help=".tex files or directories to walk")
    ap.add_argument("--limit", type=int, default=LIMIT, help=f"column limit (default {LIMIT})")
    ap.add_argument("--fix", action="store_true", help="split in place instead of reporting")
    ap.add_argument("--quiet", action="store_true", help="only print the summary")
    args = ap.parse_args(argv)

    files = iter_tex(args.paths)
    if not files:
        print("tex_width: no .tex files matched", file=sys.stderr)
        return 1

    if args.fix:
        changed = []
        for p in files:
            before = p.read_text(encoding="utf-8")
            after = rewrap(before, args.limit)
            if after != before:
                p.write_text(after, encoding="utf-8")
                changed.append(p)
        for p in changed:
            print(f"  rewrote {p}")
        print(f"tex_width: rewrote {len(changed)} of {len(files)} file(s) at {args.limit} columns")

    offenders = [o for p in files for o in check(p, args.limit)]
    splittable = [o for o in offenders if o.reason is None]
    stuck = [o for o in offenders if o.reason is not None]
    if not args.quiet:
        for o in sorted(offenders, key=lambda x: (str(x.path), x.lineno)):
            tag = "" if o.reason is None else f"  [{o.reason}]"
            print(f"  {o.path}:{o.lineno}: {o.length} columns > {args.limit}{tag}")
    if stuck:
        print(f"tex_width: {len(stuck)} line(s) no split can fix -- reported, not fatal")
    if splittable:
        print(f"tex_width: {len(splittable)} line(s) over {args.limit} columns; run with --fix")
        return 1
    print(f"tex_width: {len(files)} file(s) within {args.limit} columns")
    return 0


if __name__ == "__main__":
    sys.exit(main())
