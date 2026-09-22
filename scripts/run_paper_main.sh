#!/usr/bin/env bash
#
# The cross-endpoint TTT run the paper's headline rests on, sharded by endpoint in a detached
# tmux session (so the terminal can be closed).
#
#   ./scripts/run_paper_main.sh              # start
#   ./scripts/run_paper_main.sh --status     # progress -- NEVER judge by `tmux ls`, see below
#   ./scripts/run_paper_main.sh --merge      # fold the shards back when complete
#   tmux attach -t auxalign-paper            # watch (detach: C-b d)
#   tmux kill-session -t auxalign-paper      # stop everything
#
# 21,000 cells over 4,725 trained models: 5 endpoints x 3 splits x 5 seeds x 7 architectures x
# {probe, joint} x lambda {0.3,1,3,10} x {clogp, null_random} x instance x K {10,30} x lr
# {1e-3,1e-2}. Resumable -- interrupt freely, the checkpoint refills exactly what is missing.
#
# Sharded BY ENDPOINT because endpoints partition the trunk population exactly and their costs
# differ ~10x. Measured (docs/12 and the sun logs): a trunk costs n x 0.4 ms, and an instance TTT
# cell is ~1.6 s at K=10 / ~4.1 s at K=30 whenever the test fold exceeds instance_cap=256 --
# independent of dataset size. That puts aqsoldb, ld50 and lipophilicity near 4 h each while caco2
# (82 test molecules) and clearance (110) together come to ~3 h, so the two small endpoints share
# one card and the three large ones get their own.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-paper}"
CFG="experiments/configs/paper_main.yaml"
PREREG="docs/13_paper_protocol.md"
MAIN="results/paper_main.jsonl"
SHARDS="results/paper_main_shards"
# name:GPU:endpoints
SHARDLIST=(
  "aqsoldb:${GPU0:-0}:aqsoldb"
  "ld50:${GPU1:-1}:ld50_zhu"
  "lipo:${GPU2:-2}:lipophilicity"
  "small:${GPU3:-3}:caco2_wang clearance_microsome"
)
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=21000

# `tmux new-window "cmd"` runs cmd WITHOUT a login shell, so ~/.bashrc never runs and
# LD_LIBRARY_PATH is lost. On this host that variable pins the userspace NVIDIA libraries to
# /opt/nvidia-archive/610.43.02/... -- the version matching the LOADED kernel module -- while the
# system default has moved on. Without it every shard dies instantly on `cudaGetDeviceCount() ...
# Error 803: system has unsupported display driver / cuda driver combination`, which reads like a
# broken driver and is not: the same command works from any interactive shell. A failed shard also
# LOOKS alive from outside, because its tmux window drops to `exec bash` -- so --status counts rows.
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"

if [[ "${1:-}" == "--status" ]]; then
  tot=0
  for entry in "${SHARDLIST[@]}"; do
    name="${entry%%:*}"; rest="${entry#*:}"; eps="${rest#*:}"
    f="$SHARDS/$name/paper_main.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "paper_main.yaml --endpoints $eps" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-8s [%-34s] %6d rows  %-11s last write %s\n" "$name" "$eps" "$n" "$alive" "$last"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                               g="paper_main.jsonl" ;;
      sun_bins)   out="results/paper_main_bins.jsonl";        g="paper_main_bins.jsonl" ;;
      sun_curves) out="results/paper_main_curves.jsonl";      g="paper_main_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  gate first:  $PYRUN scripts/training_health.py results/paper_main"
  echo "  then:        $PYRUN scripts/paper_results.py"
  exit 0
fi

# The protocol must be on the record BEFORE the run it predicts -- that commit timestamp is the
# only thing separating "frozen in advance" from "written up afterwards". A check in a script is a
# reminder, not a guarantee, but an uncommitted protocol is a guaranteed problem.
if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
  echo "REFUSING TO RUN: $PREREG is not committed." >&2
  echo "The frozen recipe must be on the record before the run it predicts. Commit it first." >&2
  exit 1
fi
if ! git diff --quiet -- "$PREREG" "$CFG"; then
  echo "REFUSING TO RUN: $PREREG or $CFG has uncommitted changes." >&2
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

# GPU occupancy moves on this host; these defaults are a guess, not a fact (CLAUDE.md).
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

first=1
for entry in "${SHARDLIST[@]}"; do
  name="${entry%%:*}"; rest="${entry#*:}"; gpu="${rest%%:*}"; eps="${rest#*:}"
  dir="$SHARDS/$name"; mkdir -p "$dir"
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG --endpoints $eps --results-dir $dir \
       2>&1 | tee -a $dir/run.log; echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $first -eq 1 ]]; then
    tmux new-session -d -s "$SESSION" -n "$name" "$cmd"; first=0
  else
    tmux new-window -t "$SESSION" -n "$name" "$cmd"
  fi
  echo "  $name [$eps] -> GPU $gpu, $dir"
  # A short stagger so four data-loading processes do not hit the disk and the UMAP cache at once.
  sleep 20
done

echo "started '$SESSION' -- it survives closing this terminal"
echo "  status:  ./scripts/run_paper_main.sh --status"
echo "  merge:   ./scripts/run_paper_main.sh --merge   (when complete)"
