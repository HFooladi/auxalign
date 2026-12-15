#!/usr/bin/env bash
#
# Transport D-MPNN's own recipe (docs/15 §4) to three endpoints, sharded by endpoint in a detached
# tmux session (so the terminal can be closed).
#
#   ./scripts/exploratory/run_dmpnn_transport.sh              # start
#   ./scripts/exploratory/run_dmpnn_transport.sh --status     # progress -- NEVER judge by `tmux ls`
#   ./scripts/exploratory/run_dmpnn_transport.sh --merge      # fold the shards back when complete
#
# 90 cells over 90 trained models: 3 endpoints x 3 splits x 5 seeds x {clogp, null_random} at
# architecture (2,0), lambda 1.0, K=10, lr 1e-3, trunk-only, joint. Resumable.
#
# GNN runs are CUDA-NONDETERMINISTIC: verify by record-schema identity and resume idempotency,
# never by golden values.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-dmpnn-tr}"
CFG="experiments/configs/exploratory/dmpnn/dmpnn_transport.yaml"
PREREG="docs/15_dmpnn_protocol.md"
MAIN="results/dmpnn_transport.jsonl"
SHARDS="results/dmpnn_transport_shards"
# name:GPU:endpoints
# name:GPU:endpoints -- back to endpoint sharding, there are three of them
SHARDLIST=(
  "aqsoldb:${GPU0:-0}:aqsoldb"
  "lipo:${GPU1:-1}:lipophilicity"
  "mdr1:${GPU2:-2}:mdr1_er_fang"
)
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=90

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
    f="$SHARDS/$name/dmpnn_transport.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "dmpnn_transport.yaml --endpoints $eps" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-8s [%-34s] %6d rows  %-11s last write %s\n" "$name" "$eps" "$n" "$alive" "$last"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                               g="dmpnn_transport.jsonl" ;;
      sun_bins)   out="results/dmpnn_transport_bins.jsonl";        g="dmpnn_transport_bins.jsonl" ;;
      sun_curves) out="results/dmpnn_transport_curves.jsonl";      g="dmpnn_transport_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  gate first:  $PYRUN scripts/training_health.py results/dmpnn_transport"
  echo "  then:        $PYRUN scripts/paper_results.py --adme results/dmpnn_transport.jsonl"
  exit 0
fi

# The protocol must be on the record BEFORE the run it predicts -- that commit timestamp is the
# only thing separating "frozen in advance" from "written up afterwards". This IS the run docs/15
# said the guard belongs on.
if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
  echo "REFUSING TO RUN: $PREREG is not committed." >&2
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
echo "  status:  ./scripts/exploratory/run_dmpnn_transport.sh --status"
echo "  merge:   ./scripts/exploratory/run_dmpnn_transport.sh --merge   (when complete)"
