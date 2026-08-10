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
pages: $(MAIN).pdf
	@n=$$(pdfinfo $(MAIN).pdf | awk '/^Pages:/{print $$2}'); \
	ref=$$(for p in $$(seq 1 $$n); do \
	        if pdftotext -f $$p -l $$p $(MAIN).pdf - 2>/dev/null | grep -q '^References'; \
	        then echo $$p; break; fi; done); \
	echo "$(MAIN).pdf: $$n pages total, body ends p$${ref:-?} (limit $(PAGE_LIMIT) excl. refs + appendix)"; \
	if [ -z "$$ref" ]; then \
	  echo "  no bibliography found -- cannot separate body from refs"; exit 1; \
	elif [ "$$ref" -le "$(PAGE_LIMIT)" ]; then echo "  OK -- body within the limit"; \
	else echo "  OVER: body runs to p$$ref"; exit 1; fi

# Double-blind is not just an empty author block. LaTeX embeds \jobname paths, matplotlib can bake
# filesystem paths into figure PDFs, and a repo URL pasted from a README sails through
# proofreading. Grep the rendered bytes, not the sources.
blind-check: $(MAIN).pdf
	@echo "Scanning $(MAIN).pdf for identity leaks..."
	@if pdftotext $(MAIN).pdf - 2>/dev/null | grep -inE \
	     'fooladi|kirchmair|mathea|univie|vienna|basf|auxalign|molttt|bindttt|rxnttt|focalign|github\.com|wandb' ; then \
	   echo "LEAK: identifying text found in the rendered PDF"; exit 1; fi
	@if strings $(MAIN).pdf | grep -inE '/home/|/Users/|fooladi|auxalign' ; then \
	   echo "LEAK: identifying string embedded in the PDF"; exit 1; fi
	@echo "  OK -- no identifying strings found"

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
	      $(MAIN).fls $(MAIN).fdb_latexmk $(MAIN).synctex.gz $(MAIN).run.xml

distclean: clean
	rm -f $(MAIN).pdf
	rm -rf submission

help:
	@sed -n '8,17p' Makefile
