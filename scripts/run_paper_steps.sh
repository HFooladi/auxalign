#!/usr/bin/env bash
# Ported from scripts/run_recipe_full.sh @ 2026-12-08. Divergences: nine endpoints at ONE recipe
# instead of one endpoint over the recipe grid, so a shard holds 90 cells (9 endpoints x 2
# objectives x 5 K) and 18 trunks; TARGET is 1,350.
#
# The gain from test-time training against the number of adaptation steps, K in {1, 3, 10, 30, 100},
# at the selected recipe on all nine endpoints -- the data for fig:si:steps. See the config header
# for why K = 10 and 30 are re-run rather than borrowed.
#
#   ./scripts/run_paper_steps.sh              # start
#   ./scripts/run_paper_steps.sh --status     # progress -- NEVER judge by `tmux ls`, see below
#   ./scripts/run_paper_steps.sh --merge      # fold the shards back when complete
#   tmux attach -t auxalign-steps             # watch (detach: C-b d)
#   tmux kill-session -t auxalign-steps       # stop everything
#
# Resumable -- interrupt freely, the checkpoint refills exactly what is missing. Pass shard NAMES
# after the mode to start a subset, e.g. `./scripts/run_paper_steps.sh rand0` for a one-shard check.
#
# FIFTEEN SHARDS, one per (split, seed) fold, 3-4 per card: the instance TTT inner loop adapts one
# molecule at a time, so it is kernel-launch-bound and one process leaves a card mostly idle.
# Shards are even in cell count but not in cost only through the split (fold sizes differ little).
#
# Estimated ~12 GPU-h, ~3 h wall on four cards; K = 100 is about two thirds of it.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-steps}"
CFG="experiments/configs/paper_steps.yaml"
MAIN="results/paper_steps.jsonl"
SHARDS="results/paper_steps_shards"
SHARDLIST=()
gpus=(${GPU0:-0} ${GPU1:-1} ${GPU2:-2} ${GPU3:-3})
i=0
for split in random scaffold umap; do
  for seed in 0 1 2 3 4; do
    SHARDLIST+=("${split:0:4}$seed:${gpus[$((i % 4))]}:--splits $split --seeds $seed")
    i=$((i + 1))
  done
done
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=1350

# `tmux new-window "cmd"` runs cmd WITHOUT a login shell, so ~/.bashrc never runs and
# LD_LIBRARY_PATH is lost. On this host that variable pins the userspace NVIDIA libraries to
# /opt/nvidia-archive/610.43.02/... -- the version matching the LOADED kernel module -- while the
# system default has moved on. Without it every shard dies instantly on `cudaGetDeviceCount() ...
# Error 803: system has unsupported display driver / cuda driver combination`, which reads like a
# broken driver and is not: the same command works from any interactive shell. A failed shard also
# LOOKS alive from outside, because its tmux window drops to `exec bash` -- so --status counts rows.
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"
THREADS="OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}"

if [[ "${1:-}" == "--status" ]]; then
  tot=0
  for entry in "${SHARDLIST[@]}"; do
    name="${entry%%:*}"; rest="${entry#*:}"; args="${rest#*:}"
    f="$SHARDS/$name/paper_steps.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f -- "$CFG $args" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-9s [%-34s] %5d/90 rows  %-11s last write %s\n" \
      "$name" "$args" "$n" "$alive" "$last"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                                            g="paper_steps.jsonl" ;;
      sun_bins)   out="results/paper_steps_bins.jsonl";        g="paper_steps_bins.jsonl" ;;
      sun_curves) out="results/paper_steps_curves.jsonl";      g="paper_steps_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  gate first:  $PYRUN scripts/training_health.py results/paper_steps"
  echo "  reproduce:   K = 10 and 30 must match paper_main_full / paper_adme_full (config header)"
  echo "  then:        make -C paper_journal artifacts"
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

# GPU occupancy moves on this host; the GPU0..GPU3 defaults are a guess, not a fact (CLAUDE.md).
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv,noheader

first=1
for entry in "${SHARDLIST[@]}"; do
  name="${entry%%:*}"; rest="${entry#*:}"; gpu="${rest%%:*}"; args="${rest#*:}"
  # Optional shard names on the command line start only those (a one-shard check before the rest).
  if [[ $# -gt 0 && ! " $* " == *" $name "* ]]; then continue; fi
  dir="$SHARDS/$name"; mkdir -p "$dir"
  cmd="$ENV_PREFIX $THREADS CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG $args --results-dir $dir \
       2>&1 | tee -a $dir/run.log; echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $first -eq 1 ]]; then
    tmux new-session -d -s "$SESSION" -n "$name" "$cmd"; first=0
  else
    tmux new-window -t "$SESSION" -n "$name" "$cmd"
  fi
  echo "  $name [$args] -> GPU $gpu, $dir"
  # A stagger so fifteen data-loading processes do not hit the disk and the UMAP cache at once.
  sleep 10
done

echo "started '$SESSION' -- it survives closing this terminal"
echo "  status:  ./scripts/run_paper_steps.sh --status"
echo "  merge:   ./scripts/run_paper_steps.sh --merge   (when complete)"
