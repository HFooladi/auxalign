# GPUs 0/1 on this host are usually saturated; 2 and 3 are idle. Override with `make GPU=3 ...`.
GPU ?= 2
RUN := CUDA_VISIBLE_DEVICES=$(GPU) uv run

.PHONY: sync test test-all lint format smoke phase0 ladder phase2 lipo clean

sync:
	uv sync

test:
	uv run pytest tests/ -q

test-all:
	uv run pytest tests/ -q -m ""

lint:
	uv run ruff check src/auxalign tests
	uv run ruff format --check src/auxalign tests

format:
	uv run ruff check --fix src/auxalign tests
	uv run ruff format src/auxalign tests

smoke:
	uv run auxalign smoke

phase0:
	$(RUN) auxalign run experiments/configs/phase0_esol_rig.yaml

ladder:
	$(RUN) auxalign run experiments/configs/phase1_aqsoldb_ladder.yaml

phase2:
	$(RUN) auxalign phase2 experiments/configs/phase2_design_law.yaml

# Out-of-sample arm. Only after the predicted ranking is committed to docs/04_phase2_results.md —
# scoring a form on an endpoint that was available while choosing it is not an out-of-sample test.
lipo:
	$(RUN) auxalign phase2 experiments/configs/phase2_lipo_ladder.yaml

clean:
	rm -rf dist *.egg-info .pytest_cache .ruff_cache
