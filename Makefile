# GPU occupancy moves: read `nvidia-smi` before a run and override with `make GPU=0 ...`.
GPU ?= 2
RUN := CUDA_VISIBLE_DEVICES=$(GPU) uv run

.PHONY: sync hooks test test-all lint format notebooks notebooks-check smoke artifacts \
        check-numbers phase0 ladder phase2 lipo ld50 caco2 clearance clean

# Notebooks in commit order: 01 is the tour, 02-07 the decision audit. Order matters for
# `make notebooks` only in that a failure should surface at the earliest broken stage.
NOTEBOOKS := $(sort $(wildcard notebooks/*.py))
NB_IPYNB  := $(patsubst %.py,%.ipynb,$(NOTEBOOKS))

sync:
	uv sync

# Run this once per clone. The .pre-commit-config.yaml existing does NOT mean the hook is active,
# and an inactive hook is indistinguishable from a working one until you inspect what got committed.
hooks:
	uv run pre-commit install
	@echo "installed; verify with: uv run pre-commit run --all-files"

test:
	uv run pytest tests/ -q

test-all:
	uv run pytest tests/ -q -m ""

lint:
	uv run ruff check src/auxalign tests scripts
	uv run ruff format --check src/auxalign tests scripts

format:
	uv run ruff check --fix src/auxalign tests scripts
	uv run ruff format src/auxalign tests scripts

# Committed notebooks carry no outputs (nbstripout), so this is how a reader gets the figures back.
# 02-04 train small models on CPU; 05 trains one then reads the sweeps; 06-07 read results/ only.
notebooks:
	uv run jupytext --sync notebooks/*.py
	@for nb in $(NB_IPYNB); do \
	  echo "--- executing $$nb"; \
	  uv run jupyter nbconvert --to notebook --execute --inplace \
	    --ExecutePreprocessor.kernel_name=auxalign \
	    --ExecutePreprocessor.timeout=2000 $$nb || exit 1; \
	done
	@echo "all notebooks executed; outputs are LOCAL ONLY and will be stripped on commit"

# Does every notebook still run from its committed, output-free state? Executes a scratch copy so
# the working tree stays stripped — a notebook that only "runs" because it is holding stale outputs
# is not running.
#
# The copy lives in notebooks/ rather than a temp dir on purpose: nbconvert sets the kernel's cwd to
# the notebook's own directory, and these notebooks resolve results/ relative to the repo. Running
# them out of /tmp fails for a reason that has nothing to do with the notebook being broken.
notebooks-check:
	@status=0; \
	uv run jupytext --sync notebooks/*.py >/dev/null 2>&1; \
	for nb in $(NB_IPYNB); do \
	  scratch=notebooks/.check_$$(basename $$nb); \
	  cp $$nb $$scratch; \
	  if uv run jupyter nbconvert --to notebook --execute --inplace \
	       --ExecutePreprocessor.kernel_name=auxalign \
	       --ExecutePreprocessor.timeout=2000 $$scratch >/dev/null 2>&1; \
	  then echo "  OK   $$nb"; else echo "  FAIL $$nb"; status=1; fi; \
	  rm -f $$scratch; \
	done; exit $$status

smoke:
	uv run auxalign smoke

# Every figure, table and quoted number of the paper, rebuilt from the record files in results/
# into artifacts/ (~6 min, CPU). The records come from the data deposit or from re-running the
# sweeps -- REPRODUCING.md says how. `make artifacts ONLY=tab_headline` rebuilds one piece.
artifacts:
	uv run python scripts/paper_journal/build_artifacts.py $(if $(ONLY),--only $(ONLY))

# Fails if artifacts/tables/numbers.tex no longer matches what the records produce.
check-numbers:
	uv run python scripts/paper_journal/build_artifacts.py --check-numbers

phase0:
	$(RUN) auxalign phase0

ladder:
	$(RUN) auxalign run experiments/configs/exploratory/phase1/phase1_aqsoldb_ladder.yaml

phase2:
	$(RUN) auxalign phase2 experiments/configs/exploratory/phase2/phase2_design_law.yaml

# Out-of-sample arms. Only after the predicted ranking is committed to docs/04_phase2_results.md —
# scoring a form on an endpoint that was available while choosing it is not an out-of-sample test,
# and the ordering of those commits is the only thing enforcing it. `gate2 --oos <endpoint>` now
# also excludes that endpoint from 2b's form selection, so the two mechanisms agree.
#
# lipo and ld50 are the fit endpoints alongside aqsoldb; caco2 and clearance are the held-out pair
# and are the first genuine pre-registered test of the descriptor rule (see the config headers).
lipo:
	$(RUN) auxalign phase2 experiments/configs/exploratory/phase2/phase2_lipo_ladder.yaml

ld50:
	$(RUN) auxalign phase2 experiments/configs/exploratory/phase2/phase2_ld50_ladder.yaml

caco2:
	$(RUN) auxalign phase2 experiments/configs/exploratory/phase2/phase2_caco2_ladder.yaml

clearance:
	$(RUN) auxalign phase2 experiments/configs/exploratory/phase2/phase2_clearance_ladder.yaml

clean:
	rm -rf dist *.egg-info .pytest_cache .ruff_cache
