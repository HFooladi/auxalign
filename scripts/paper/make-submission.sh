#!/usr/bin/env bash
# Build a self-contained submission directory from a modular paper tree.
#
#   shared/make-submission.sh <tree-dir> <main-name> [outdir]
#
# Both paper trees reach outside themselves -- `\input{../shared/macros}` and
# BIBINPUTS=../bib -- which is fine for local builds and fatal for anything that
# uploads a source tree: Overleaf's git bridge, an arXiv tarball, and Springer's
# flat-directory requirement all see only the tree itself.
#
# This produces a directory that compiles with nothing above it:
#   * \input{} inlined (latexpand), including ../shared/macros
#   * the bibliography inlined from the .bbl, so no .bib and no bibtex pass
#   * every \includegraphics target copied in flat and its path rewritten
#   * every \externaldocument target's .aux copied in flat and its path rewritten
#   * the class/style files copied alongside
#
# It then TEST-COMPILES the result in an isolated temporary directory, because
# that is the only way to actually prove self-containment rather than assume it.

set -euo pipefail

TREE="${1:?usage: make-submission.sh <tree-dir> <main-name> [outdir]}"
MAIN="${2:?usage: make-submission.sh <tree-dir> <main-name> [outdir]}"
OUT="${3:-$TREE/submission}"

TREE=$(cd "$TREE" && pwd)
OUT=$(mkdir -p "$OUT" && cd "$OUT" && pwd)

command -v latexpand >/dev/null || {
  echo "error: latexpand not found (apt: texlive-extra-utils)" >&2
  exit 1
}

[ -f "$TREE/$MAIN.bbl" ] || {
  echo "error: $TREE/$MAIN.bbl missing -- run \`make\` in $TREE first so bibtex" >&2
  echo "       has produced the bibliography this script inlines." >&2
  exit 1
}

echo "Flattening $TREE/$MAIN.tex -> $OUT/$MAIN.tex"
rm -rf "${OUT:?}"/*
mkdir -p "$OUT"

# latexpand resolves \input relative to its own cwd, so run it inside the tree.
( cd "$TREE" && latexpand --expand-bbl "$MAIN.bbl" "$MAIN.tex" ) > "$OUT/$MAIN.tex"

# Copy the class/style files the document loads.
shopt -s nullglob
for style in "$TREE"/*.sty "$TREE"/*.cls "$TREE"/*.bst; do
  cp "$style" "$OUT/"
done

# Flatten graphics. latexpand does NOT touch \includegraphics, so every path
# that points into a subdirectory would dangle in a flat submission dir.
echo "Flattening graphics references:"
graphics=$(grep -oE '\\includegraphics(\[[^]]*\])?\{[^}]+\}' "$OUT/$MAIN.tex" |
             sed -E 's/.*\{([^}]+)\}/\1/' | sort -u || true)
for ref in $graphics; do
  base=$(basename "$ref")
  found=""
  # The reference may or may not carry an extension; LaTeX tries pdf/png/jpg.
  for candidate in "$TREE/$ref" "$TREE/$ref.pdf" "$TREE/$ref.png" "$TREE/$ref.jpg"; do
    [ -f "$candidate" ] && { found="$candidate"; break; }
  done
  if [ -z "$found" ]; then
    echo "  MISSING  $ref" >&2
    exit 1
  fi
  cp "$found" "$OUT/$(basename "$found")"
  # Rewrite the reference to the flat basename, extension-free so LaTeX picks.
  python3 - "$OUT/$MAIN.tex" "$ref" "${base%.*}" <<'PY'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
open(path, "w").write(text.replace("{" + old + "}", "{" + new + "}"))
PY
  echo "  $ref -> ${base%.*}"
done

# Flatten \externaldocument (the xr package). latexpand leaves it alone, exactly
# as it leaves \includegraphics alone -- but this one fails QUIETLY: a reference
# into the supplement renders "Table ??" with nothing but a LaTeX warning, and the
# single-pass probe below would not have caught it either. So the .aux comes along.
echo "Flattening external-document references:"
external=$(grep -oE '\\externaldocument(\[[^]]*\])?\{[^}]+\}' "$OUT/$MAIN.tex" |
             sed -E 's/.*\{([^}]+)\}/\1/' | sort -u || true)
[ -n "$external" ] || echo "  (none)"
for ref in $external; do
  aux="$TREE/${ref%.aux}.aux"
  if [ ! -f "$aux" ]; then
    echo "  MISSING  $aux -- build that document first, or its labels resolve to ??" >&2
    exit 1
  fi
  cp "$aux" "$OUT/$(basename "$aux")"
  python3 - "$OUT/$MAIN.tex" "$ref" "$(basename "${ref%.aux}")" <<'PY'
import sys
path, old, new = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(path).read()
open(path, "w").write(text.replace("{" + old + "}", "{" + new + "}"))
PY
  echo "  $ref -> $(basename "${ref%.aux}")"
done

# Prove it. A submission that only compiles because a parent directory happened
# to be on the search path is exactly the bug this script exists to prevent, so
# build it somewhere with no parent of its own.
echo "Test-compiling in isolation..."
probe=$(mktemp -d)
trap 'rm -rf "$probe"' EXIT
cp "$OUT"/* "$probe/"
# TWICE, and the second log is the one that is read: one pass cannot have resolved
# a \ref to anything in its own document, so a single-pass log says nothing about
# whether the references survived flattening.
if ( cd "$probe" && for pass in 1 2; do TEXINPUTS= BIBINPUTS= pdflatex \
       -interaction=nonstopmode -halt-on-error "$MAIN.tex" >compile.log 2>&1 || exit 1; done ); then
  pages=$(pdfinfo "$probe/$MAIN.pdf" 2>/dev/null | awk '/^Pages:/{print $2}')
  echo "  OK -- compiles standalone, $pages pages"
else
  echo "  FAILED -- the submission directory is not self-contained:" >&2
  grep -E "^!|not found" "$probe/compile.log" | head -10 >&2
  exit 1
fi

undef=$(grep -cE '^LaTeX Warning: (Reference|Citation)' "$probe/compile.log" || true)
if [ "${undef:-0}" -ne 0 ]; then
  echo "  FAILED -- $undef reference(s)/citation(s) undefined in the FLATTENED build," >&2
  echo "            so the upload would render ?? where the tree renders a number:" >&2
  grep -E '^LaTeX Warning: (Reference|Citation)' "$probe/compile.log" | sort -u | head -5 >&2
  exit 1
fi
echo "  OK -- every reference and citation resolved after flattening"

echo
echo "Ready: $OUT"
ls -1 "$OUT"
