#!/usr/bin/env bash
# Ported from scripts/run_recipe_full.sh @ 2026-11-16. Divergences: two configs per shard, run one
# after the other (the split-point/lambda grid, then the arm/K/lr grid); adaptation is scored on
# the VALIDATION fold (`eval_fold: val`); cLogP only; GPU 0 takes three shards, the rest four.
#
# What recipe would a selection that never reads a test label have picked on AqSolDB?
#
#   ./scripts/run_val_selection.sh              # start
#   ./scripts/run_val_selection.sh --status     # progress -- by row count, never by `tmux ls`
#   ./scripts/run_val_selection.sh --merge      # fold the shards back when complete
#   tmux kill-session -t auxalign-valsel        # stop everything
#
# 5,340 cells: 2,100 (sun_aqsoldb_val_grid) + 3,240 (sun_aqsoldb_val_recipe). Fifteen shards, one
# per (split, seed) fold; each holds 140 + 216 cells. Resumable.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-valsel}"
NAMES=(sun_aqsoldb_val_grid sun_aqsoldb_val_recipe)
SHARDS="results/sun_aqsoldb_val_shards"
SHARDLIST=()
gpus=(${GPU0:-1} ${GPU1:-2} ${GPU2:-3} ${GPU3:-0})
i=0
for split in random scaffold umap; do
  for seed in 0 1 2 3 4; do
    SHARDLIST+=("${split:0:4}$seed:${gpus[$((i % 4))]}:--splits $split --seeds $seed")
    i=$((i + 1))
  done
done
RUN="${RUN:-uv run auxalign}"
TARGET=5340

# tmux new-window drops LD_LIBRARY_PATH and CUDA then dies with a misleading Error 803 (CLAUDE.md).
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"
THREADS="OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}"

if [[ "${1:-}" == "--status" ]]; then
  tot=0
  for entry in "${SHARDLIST[@]}"; do
    name="${entry%%:*}"; rest="${entry#*:}"; args="${rest#*:}"
    n=0
    for cfg in "${NAMES[@]}"; do
      f="$SHARDS/$name/$cfg.jsonl"
      if [[ -f "$f" ]]; then n=$((n + $(wc -l < "$f"))); fi
    done
    tot=$((tot + n))
    alive=$(pgrep -f -- "sun_aqsoldb_val_.* $args --results-dir" >/dev/null \
      && echo running || echo "not running")
    printf "  %-9s [%-34s] %5d/356 rows  %s\n" "$name" "$args" "$n" "$alive"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for cfg in "${NAMES[@]}"; do
    # shellcheck disable=SC2086
    $RUN merge "results/$cfg.jsonl" $SHARDS/*/"$cfg.jsonl" --schema sun
  done
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists" >&2
  exit 1
fi
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv,noheader

first=1
for entry in "${SHARDLIST[@]}"; do
  name="${entry%%:*}"; rest="${entry#*:}"; gpu="${rest%%:*}"; args="${rest#*:}"
  dir="$SHARDS/$name"; mkdir -p "$dir"
  one="$ENV_PREFIX $THREADS CUDA_VISIBLE_DEVICES=$gpu $RUN sun"
  cmd="($one experiments/configs/${NAMES[0]}.yaml $args --results-dir $dir; \
        $one experiments/configs/${NAMES[1]}.yaml $args --results-dir $dir) 2>&1 | tee -a $dir/run.log; \
       echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $first -eq 1 ]]; then
    tmux new-session -d -s "$SESSION" -n "$name" "$cmd"; first=0
  else
    tmux new-window -t "$SESSION" -n "$name" "$cmd"
  fi
  echo "  $name [$args] -> GPU $gpu, $dir"
  sleep 10
done
echo "started '$SESSION'"
