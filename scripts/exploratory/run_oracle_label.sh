#!/usr/bin/env bash
#
# Is `oracle_residual` actually the ceiling? — `oracle_label` at level (c), in a detached tmux session.
#
#   ./scripts/exploratory/run_oracle_label.sh                    # start
#   tmux attach -t auxalign-oracles                  # watch (detach: C-b d)
#   tmux kill-session -t auxalign-oracles            # stop
#   uv run python scripts/exploratory/compare_oracles.py         # read the answer (any time; resumable)
#
# Figure 2 draws its ceiling at `oracle_residual` and SS2 asserts it "bounds what any auxiliary task
# could recover at the same arm and step budget". Nothing establishes that, and Phase 2 says the
# opposite is likely: `oracle_label` reads cos +0.926 against `oracle_residual`'s +0.738 on the same
# trunks, and has never been run at level (c). First real cell measured (caco2/scaffold/mlp/seed0,
# instance K=10): oracle_label dMAE -0.2644 with frac_helped 1.00, against oracle_residual -0.0787
# at 0.59, on a baseline of 0.377. If that holds up, every capture ratio in Table 1 is an
# overestimate.
#
# 4,500 cells: 5 endpoints x 5 splits x 2 encoders x 5 seeds x 3 aux x 2 arms x 3 K, at lr 1e-3.
# Resumable — interrupt freely, the checkpoint refills exactly what is missing.
#
# One process, three tasks, on purpose. The D-MPNN path is CUDA-nondeterministic, so a trunk trained
# here is not bitwise the trunk behind `phase3_ttt_v2.jsonl`; running the comparison tasks together
# makes it paired WITHIN a trunk rather than across two runs. `clogp` is the third because
# `_endpoint_baseline` reads the percentage denominator off the clogp cells.
#
# Its own results file, NOT the headline one: `figures.gate_cells` drops `oracle_residual` by NAME
# rather than by the `test_time_available` flag, so `oracle_label` rows merged into
# `phase3_ttt_v2.jsonl` would silently inflate \gateAuc. Fix that filter before merging.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-oracles}"
GPU="${GPU:-2}"
CFG="experiments/configs/exploratory/phase3/phase3_oracle_label.yaml"
LOG="results/oracle_label.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

# GPU occupancy moves on this host; the default is a guess, not a fact (CLAUDE.md).
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

tmux new-session -d -s "$SESSION" -n sweep \
  "CUDA_VISIBLE_DEVICES=$GPU uv run auxalign phase3 $CFG 2>&1 | tee -a $LOG; \
   echo \"[exit \$?] $(date -u +%FT%TZ)\" >> $LOG; exec bash"

echo "started '$SESSION' on GPU $GPU -> $LOG"
echo "  watch:  tmux attach -t $SESSION      (detach: C-b d)"
echo "  read:   uv run python scripts/exploratory/compare_oracles.py"
