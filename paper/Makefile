# NeurIPS 2026 AI4DD workshop submission.
#
# Adapted from ../MolTTT/paper_workshop/Makefile @ 2026-08-10. Divergences: no `provenance` target
# against a frozen snapshot (auxalign's results/ is gitignored, so numbers.tex records a content
# digest instead and `make check-numbers` compares it against the live records); no check-bib /
# check-macros (there is no sibling journal tree here yet).
#
#   make              build main.pdf
#   make artifacts    regenerate figures + numbers.tex from results/
#   make check-numbers  fail if the prose quotes values the records no longer support
#   make pages        report the page count against the 5-page limit
#   make blind-check  scan the PDF for identity leaks -- run before EVERY upload
#   make verify       every local gate, cheapest failure first
#   make submission   self-contained upload directory, test-compiled in isolation

MAIN = main
LATEX = pdflatex
BIBTEX = bibtex
BIB = references.bib
REPO = ..
PYTHON = $(REPO)/.venv/bin/python
PAGE_LIMIT = 5

.PHONY: all main artifacts figures tables check-numbers pages blind-check check-fresh check-overfull \
        verify submission watch clean distclean help

all: main
main: $(MAIN).pdf

$(MAIN).pdf: $(MAIN).tex preamble/*.tex sections/*.tex tables/generated/numbers.tex $(BIB)
	$(LATEX) $(MAIN)
	@$(MAKE) --no-print-directory bibtex-checked
	$(LATEX) $(MAIN)
	$(LATEX) $(MAIN)

# bibtex exits non-zero merely because nothing is cited yet, so tolerating that is load-bearing --
# but only that. A malformed .bib silently drops entries, which must fail loudly.
.PHONY: bibtex-checked
bibtex-checked:
	@out=$$($(BIBTEX) $(MAIN) 2>&1 || true); \
	echo "$$out"; \
	if echo "$$out" | grep -qE "I'm skipping whatever remains|Warning--|repeated entry"; then \
	  echo "BIBTEX: $(BIB) is malformed -- entries were dropped (note: % is not"; \
	  echo "        a comment character inside an @entry)"; exit 1; fi

# Generated artifacts are committed so a co-author can compile without a working Python
# environment three days before the deadline. Hence an explicit target, not a prerequisite.
figures: artifacts
tables: artifacts
artifacts:
	$(PYTHON) $(REPO)/scripts/paper/build_artifacts.py

# The check pinning cannot do: results/ is not version controlled, so the only way to know the
# prose still matches the records is to recompute and compare.
check-numbers:
	@$(PYTHON) $(REPO)/scripts/paper/build_artifacts.py --check-numbers

# The limit is 5 pages EXCLUDING references and appendix, so this is an upper bound.
# The limit is on the BODY, so a total-page count either fails a compliant paper (refs and appendix
# push it over) or passes a non-compliant one. What matters is the page the bibliography starts on:
# everything before it is body, and that page is shared, so body pages = that page number.
# Off by one until 2026-08-17: it compared the page References *starts on* against the limit, so a
# body filling all five pages -- with References beginning cleanly at the top of page six -- was
# reported OVER. That is a compliant paper ("5 pages max excluding references"), and the check would
# have had content cut to satisfy it. Found by hitting the boundary, which is the only way an
# off-by-one in a bound is ever found.
#
# The two cases are distinguishable: if "References" is the FIRST line of its page, the body occupies
# the pages before it; if it appears partway down, the body occupies that page too. The line-number
# gutter this class prints comes out of pdftotext as bare digits ahead of the text, so those are
# dropped before reading the first line -- without that, "first" is always a number and the check
# silently falls through to the wrong branch.
pages: $(MAIN).pdf
	@n=$$(pdfinfo $(MAIN).pdf | awk '/^Pages:/{print $$2}'); \
	ref=$$(for p in $$(seq 1 $$n); do \
	        if pdftotext -f $$p -l $$p $(MAIN).pdf - 2>/dev/null | grep -q '^References'; \
	        then echo $$p; break; fi; done); \
	if [ -z "$$ref" ]; then \
	  echo "$(MAIN).pdf: no bibliography found -- cannot separate body from refs"; exit 1; fi; \
	first=$$(pdftotext -f $$ref -l $$ref $(MAIN).pdf - 2>/dev/null \
	         | grep -v '^[[:space:]]*$$' | grep -vE '^[0-9]+$$' | head -1); \
	case "$$first" in References*) body=$$((ref - 1)) ;; *) body=$$ref ;; esac; \
	echo "$(MAIN).pdf: $$n pages total, body occupies $$body page(s), References starts p$$ref (limit $(PAGE_LIMIT) excl. refs + appendix)"; \
	if [ "$$body" -le "$(PAGE_LIMIT)" ]; then echo "  OK -- body within the limit"; \
	else echo "  OVER: body occupies $$body pages"; exit 1; fi

# Double-blind is not just an empty author block. LaTeX embeds \jobname paths, matplotlib can bake
# filesystem paths into figure PDFs, and a repo URL pasted from a README sails through
# proofreading. Grep the rendered bytes, not the sources.
# Two classes of pattern, because they are not the same risk.
#
# ANON_AFFIL -- affiliations, this repo's name, the sibling projects, URLs. None of these can ever
# legitimately appear in the PDF, so a hit ANYWHERE is a failure.
#
# ANON_NAMES -- co-author surnames. A surname inside the REFERENCE LIST is not a leak: reference
# lists routinely contain the authors' own names, and double-blind is about first-person
# self-reference, affiliations, acknowledgements and links, not about who happens to have written
# the work you cite. The exception exists because the paper names the Chemprop D-MPNN architecture
# and so must cite Yang et al. (2019), on whose author list a co-author of this paper appears.
# It is scoped to the reference list ONLY -- the same surname anywhere in the body or the appendix
# still fails, which is the case that would actually deanonymise the submission.
ANON_AFFIL = univie|vienna|basf|auxalign|molttt|bindttt|rxnttt|focalign|github\.com|wandb
ANON_NAMES = fooladi|kirchmair|mathea

blind-check: $(MAIN).pdf
	@echo "Scanning $(MAIN).pdf for identity leaks..."
	@txt=$$(pdftotext $(MAIN).pdf - 2>/dev/null); \
	 nref=$$(printf '%s\n' "$$txt" | grep -c '^References$$'); \
	 ncon=$$(printf '%s\n' "$$txt" | grep -c '^Contents$$'); \
	 if [ "$$nref" != "1" ] || [ "$$ncon" != "1" ]; then \
	   echo "  blind-check cannot locate the reference list (References=$$nref Contents=$$ncon)."; \
	   echo "  Refusing to run with an unbounded co-author exception -- fix the anchors."; exit 1; fi; \
	 outside=$$(printf '%s\n' "$$txt" | awk '/^References$$/{r=1} /^Contents$$/{r=0} !r'); \
	 hits=$$( { printf '%s\n' "$$txt" | grep -inE '$(ANON_AFFIL)'; \
	             printf '%s\n' "$$outside" | grep -inE '$(ANON_NAMES)'; } ); \
	 if [ -n "$$hits" ]; then printf '%s\n' "$$hits"; \
	   echo "LEAK: identifying text found in the rendered PDF"; exit 1; fi
	@if strings $(MAIN).pdf | grep -inE '/home/|/Users/|fooladi|auxalign' ; then \
	   echo "LEAK: identifying string embedded in the PDF"; exit 1; fi
	@echo "  OK -- no identifying strings found (co-author surnames permitted in the reference list only)"

# A failed build leaves the PREVIOUS main.pdf in place, and every gate below takes $(MAIN).pdf as
# a prerequisite -- so `make verify` will happily certify a stale artifact. It did: a malformed
# .bib aborted the build after pass one, cross-references never resolved, and verify still said OK
# because it was inspecting a PDF from an earlier run. This checks the log the build actually left.
.PHONY: check-fresh
check-fresh: $(MAIN).pdf
	@if [ ! -f $(MAIN).log ]; then \
	  echo "  no $(MAIN).log -- main.pdf was not produced by this build"; exit 1; fi
	@if [ $(MAIN).log -ot $(MAIN).tex ]; then \
	  echo "  $(MAIN).log is older than $(MAIN).tex -- the build did not complete"; exit 1; fi
	@n=$$(grep -cE '^LaTeX Warning: (Reference|Citation)' $(MAIN).log); n=$${n:-0}; \
	if [ "$$n" -eq 0 ]; then echo "  cross-references resolved"; else \
	  echo "  $$n undefined reference(s)/citation(s) -- the build stopped before converging:"; \
	  grep -E '^LaTeX Warning: (Reference|Citation)' $(MAIN).log | sort -u | head -5; exit 1; fi

# LaTeX has already measured overflow exactly; the answer is in the log.
check-overfull: $(MAIN).pdf
	@n=$$(grep -c 'Overfull \\hbox' $(MAIN).log 2>/dev/null); n=$${n:-0}; \
	if [ "$$n" -eq 0 ]; then echo "  no overfull boxes"; else \
	  echo "  $$n overfull box(es) -- something runs into the margin:"; \
	  grep -A1 'Overfull \\hbox' $(MAIN).log | head -20; fi

verify: $(MAIN).pdf check-fresh check-numbers pages blind-check check-overfull
	@echo "verify: OK"

submission: $(MAIN).pdf pages blind-check check-numbers
	@$(REPO)/scripts/paper/make-submission.sh . $(MAIN) submission
	@cp $(MAIN).pdf submission/

watch:
	latexmk -pdf -pvc $(MAIN)

clean:
	rm -f $(MAIN).aux $(MAIN).bbl $(MAIN).blg $(MAIN).log $(MAIN).out \
	      $(MAIN).toc $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz $(MAIN).run.xml

distclean: clean
	rm -f $(MAIN).pdf
	rm -rf submission

help:
	@sed -n '8,17p' Makefile
