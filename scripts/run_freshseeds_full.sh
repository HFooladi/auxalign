#!/usr/bin/env bash
# Ported from scripts/run_recipe_full.sh @ 2026-11-08. Divergences: seeds 5-9 instead of 0-4; ONE
# grid point instead of the TTT axis sweep, so TARGET is 60 rather than 6,480; no overlap with any
# existing file, so no reproduction check.
#
# The frozen recipe at HELD-OUT seeds, on the WHOLE test fold -- whole-fold evidence for the
# paper's "replicates at fresh seeds" claim, whose only previous source
# (`sun_aqsoldb_confirm.jsonl`) ran at `instance_cap: 256`. See the config header.
#
#   ./scripts/run_freshseeds_full.sh              # start
#   ./scripts/run_freshseeds_full.sh --status     # progress -- NEVER judge by `tmux ls`, see below
#   ./scripts/run_freshseeds_full.sh --merge      # fold the shards back when complete
#   tmux attach -t auxalign-freshseeds            # watch (detach: C-b d)
#   tmux kill-session -t auxalign-freshseeds      # stop everything
#
# 60 cells over 45 trunks: 3 splits x 5 seeds x (1 lambda x 2 objectives under joint + 1 probe), at
# one (arm, K, lr, adapted set). Resumable -- interrupt freely, the checkpoint refills what is
# missing. The trunk training is the whole cost here; there are only four rows per fold.
#
# FIFTEEN SHARDS, one per (split, seed) fold, 3-4 per card -- even by construction, since every
# fold holds the same 4 cells and the same 3 trunks.
#
# Estimated ~15-20 min wall, against ~1.5 GPU-h of work.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-freshseeds}"
CFG="experiments/configs/sun_aqsoldb_freshseeds_full.yaml"
MAIN="results/sun_aqsoldb_freshseeds_full.jsonl"
SHARDS="results/sun_aqsoldb_freshseeds_full_shards"
SHARDLIST=()
gpus=(${GPU0:-0} ${GPU1:-1} ${GPU2:-2} ${GPU3:-3})
i=0
for split in random scaffold umap; do
  for seed in 5 6 7 8 9; do
    SHARDLIST+=("${split:0:4}$seed:${gpus[$((i % 4))]}:--splits $split --seeds $seed")
    i=$((i + 1))
  done
done
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=60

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
    f="$SHARDS/$name/sun_aqsoldb_freshseeds_full.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f -- "$CFG $args" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-9s [%-34s] %5d/4 rows  %-11s last write %s\n" \
      "$name" "$args" "$n" "$alive" "$last"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                                            g="sun_aqsoldb_freshseeds_full.jsonl" ;;
      sun_bins)   out="results/sun_aqsoldb_freshseeds_full_bins.jsonl";        g="sun_aqsoldb_freshseeds_full_bins.jsonl" ;;
      sun_curves) out="results/sun_aqsoldb_freshseeds_full_curves.jsonl";      g="sun_aqsoldb_freshseeds_full_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  gate first:  $PYRUN scripts/training_health.py results/sun_aqsoldb_freshseeds_full"
  echo "  reproduce:   (automatic) make -C paper_journal artifacts asserts the paper_main_full overlap"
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
echo "  status:  ./scripts/run_freshseeds_full.sh --status"
echo "  merge:   ./scripts/run_freshseeds_full.sh --merge   (when complete)"
