#!/usr/bin/env bash
#
# Stage B — confirm the Stage-A winners at seeds the search never saw, in a detached tmux session.
#
#   ./scripts/run_sun_aqsoldb_confirm.sh            # start (survives closing your terminal)
#   tmux attach -t auxalign-aqconf                  # watch (detach: C-b d)
#   tmux kill-session -t auxalign-aqconf            # stop everything
#   ./scripts/run_sun_aqsoldb_confirm.sh --status   # progress, without attaching
#   ./scripts/run_sun_aqsoldb_confirm.sh --merge    # fold the shards back, then read the answer
#
# 18,000 cells over 625 trunks: 5 splits x 5 seeds x 5 architectures x (probe + 2 lambdas x 2 aux)
# x 3 arms x 2 K x 2 lr x 2 adapted-parameter sets. Resumable -- interrupt freely, the checkpoint
# refills exactly what is missing. Roughly 5 h wall-clock on three cards.
#
# Sharded BY SPLIT, because splits partition the trunk population exactly: a trunk belongs to one
# (split, seed) and nothing crosses. Five splits over three GPUs, so two shards carry two splits.
# NOT seeded from Stage A: every seed here is new, so there is nothing of Stage A's to reuse and a
# copied checkpoint would only risk a provenance mismatch.
#
# Shards write to private `--results-dir` files and are folded back with `auxalign merge --schema
# sun`. Two processes appending to one JSONL each hold a stale view of what is pending and
# interleave writes, which breaks the dedup that makes a sweep resumable.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-aqconf}"
CFG="experiments/configs/sun_aqsoldb_confirm.yaml"
MAIN="results/sun_aqsoldb_confirm.jsonl"
SHARDS="results/sun_aqsoldb_confirm_shards"
# name:GPU:splits -- the two-split shards go on the two cards, the single on the third.
SHARDLIST=("a:${GPU0:-1}:random mw" "b:${GPU1:-2}:scaffold logp" "c:${GPU2:-3}:umap")
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=18000

# `tmux new-window "cmd"` runs cmd WITHOUT a login shell, so ~/.bashrc never runs and
# LD_LIBRARY_PATH is lost. On this host that variable pins the userspace NVIDIA libraries to
# /opt/nvidia-archive/610.43.02/... -- the version matching the LOADED kernel module -- while the
# system default has moved on to 610.57.04. Without it every shard dies instantly on
# `cudaGetDeviceCount() ... Error 803: system has unsupported display driver / cuda driver
# combination`, which reads like a broken driver and is not: the same command works from any
# interactive shell. Forwarding it explicitly is the fix. A failed shard also LOOKS alive from
# outside, because its tmux window drops to `exec bash`, so check --status, not `tmux ls`.
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"

if [[ "${1:-}" == "--status" ]]; then
  tot=0
  for entry in "${SHARDLIST[@]}"; do
    name="${entry%%:*}"; rest="${entry#*:}"; splits="${rest#*:}"
    f="$SHARDS/$name/sun_aqsoldb_confirm.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "sun_aqsoldb_confirm.yaml --splits $splits" >/dev/null && echo running || echo "not running")
    printf "  %-2s [%-16s] %6d rows  %s\n" "$name" "$splits" "$n" "$alive"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                                    g="sun_aqsoldb_confirm.jsonl" ;;
      sun_bins)   out="results/sun_aqsoldb_confirm_bins.jsonl";   g="sun_aqsoldb_confirm_bins.jsonl" ;;
      sun_curves) out="results/sun_aqsoldb_confirm_curves.jsonl"; g="sun_aqsoldb_confirm_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  read:  $PYRUN scripts/training_health.py results/sun_aqsoldb_confirm"
  echo "         $PYRUN scripts/max_gain.py $MAIN"
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

# GPU occupancy moves on this host; these defaults are a guess, not a fact (CLAUDE.md).
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

first=1
for entry in "${SHARDLIST[@]}"; do
  name="${entry%%:*}"; rest="${entry#*:}"; gpu="${rest%%:*}"; splits="${rest#*:}"
  dir="$SHARDS/$name"; mkdir -p "$dir"
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG --splits $splits --results-dir $dir \
       2>&1 | tee -a $dir/run.log; echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $first -eq 1 ]]; then
    tmux new-session -d -s "$SESSION" -n "$name" "$cmd"; first=0
  else
    tmux new-window -t "$SESSION" -n "$name" "$cmd"
  fi
  echo "  $name [$splits] -> GPU $gpu, $dir"
  # A short stagger so three data-loading processes do not hit the disk at once.
  sleep 25
done

echo "started '$SESSION' -- it survives closing this terminal"
echo "  watch:   tmux attach -t $SESSION      (detach: C-b d)"
echo "  status:  ./scripts/run_sun_aqsoldb_confirm.sh --status"
echo "  merge:   ./scripts/run_sun_aqsoldb_confirm.sh --merge"
