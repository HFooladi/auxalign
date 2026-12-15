#!/usr/bin/env bash
#
# Stage A pass 2 — the wide TTT search on AqSolDB with cLogP, sharded by split across three GPUs.
#
#   ./scripts/run_sun_aqsoldb_max.sh            # start
#   tmux attach -t auxalign-aqmax               # watch (detach: C-b d)
#   tmux kill-session -t auxalign-aqmax         # stop everything
#   ./scripts/run_sun_aqsoldb_max.sh --merge    # fold the shards back, then read the answer
#
# RUN ONLY AFTER THE HEALTH GATE HAS BEEN READ:
#   uv run auxalign sun experiments/configs/exploratory/sun/sun_aqsoldb_health.yaml     # ~2.4 h, one GPU
#   uv run python scripts/training_health.py results/sun_aqsoldb_max
# Everything downstream of a badly-trained trunk measures the bad training, and this pass costs
# ~3 h on three cards. The gate is what makes that spend worth making.
#
# ~18,100 cells: 3 splits x 3 seeds x 7 architectures x (probe + 5 lambdas x 2 aux) x 4 K x 3 lr
# x 2 adapted-parameter sets. Resumable — interrupt freely, the checkpoint refills what is missing.
#
# The shard is BY SPLIT, one per GPU, because splits partition the trunk population exactly: a
# trunk belongs to one (split, seed) and nothing crosses. Each shard starts from a COPY of the
# health pass's checkpoint, so it skips the (K=10, lr=1e-3, trunk) cells that pass already measured
# instead of recomputing them; the merge dedups the shared rows on the record key.
#
# Shards write to private `--results-dir` files and are folded back with
# `auxalign merge --schema sun`. Two processes appending to one JSONL each hold a stale view of what
# is pending and interleave writes, which breaks the dedup that makes a sweep resumable.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-aqmax}"
CFG="experiments/configs/sun_aqsoldb_max.yaml"
MAIN="results/sun_aqsoldb_max.jsonl"
SHARDS="results/sun_aqsoldb_shards"
SPLITS=(random scaffold umap)
GPUS=("${GPU0:-1}" "${GPU1:-2}" "${GPU2:-3}")
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose
# system python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"

# `tmux new-window "cmd"` runs cmd WITHOUT a login shell, so ~/.bashrc never runs and
# LD_LIBRARY_PATH is lost. On this host that variable pins the userspace NVIDIA libraries to
# /opt/nvidia-archive/610.43.02/... -- the version matching the LOADED kernel module -- while the
# system default has moved on to 610.57.04. Without it every shard dies instantly on
# `cudaGetDeviceCount() ... Error 803: system has unsupported display driver / cuda driver
# combination`, which reads like a broken driver and is not: the same command works from any
# interactive shell. Forwarding it explicitly is the fix. A failed shard also LOOKS alive from
# outside, because its tmux window drops to `exec bash`, so check --status, not `tmux ls`.
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                                     glob="sun_aqsoldb_max.jsonl" ;;
      sun_bins)   out="results/sun_aqsoldb_max_bins.jsonl";        glob="sun_aqsoldb_max_bins.jsonl" ;;
      sun_curves) out="results/sun_aqsoldb_max_curves.jsonl";      glob="sun_aqsoldb_max_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$glob" "$out" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  read:  $PYRUN scripts/training_health.py results/sun_aqsoldb_max"
  echo "         $PYRUN scripts/max_gain.py $MAIN"
  exit 0
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- attach with: tmux attach -t $SESSION" >&2
  exit 1
fi
if [[ ! -f "$MAIN" ]]; then
  echo "REFUSING TO RUN: $MAIN does not exist." >&2
  echo "Run sun_aqsoldb_health.yaml first and read scripts/training_health.py." >&2
  exit 1
fi

# GPU occupancy moves on this host; these defaults are a guess, not a fact (CLAUDE.md).
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader

tmux new-session -d -s "$SESSION" -n "${SPLITS[0]}" "exec bash"
for i in "${!SPLITS[@]}"; do
  split="${SPLITS[$i]}"; gpu="${GPUS[$i]}"; dir="$SHARDS/$split"
  mkdir -p "$dir"
  # Seed the shard with what the health pass already measured, across ALL splits: rows for the
  # other splits are inert here (they key differently) and the ones for this split are skipped.
  for f in results/sun_aqsoldb_max.jsonl results/sun_aqsoldb_max_bins.jsonl \
           results/sun_aqsoldb_max_curves.jsonl; do
    [[ -f "$f" && ! -f "$dir/$(basename "$f")" ]] && cp "$f" "$dir/"
  done
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG --splits $split --results-dir $dir \
       2>&1 | tee -a $dir/run.log; echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $i -eq 0 ]]; then tmux send-keys -t "$SESSION:0" "$cmd" C-m
  else tmux new-window -t "$SESSION" -n "$split" "$cmd"; fi
  echo "  $split -> GPU $gpu, $dir"
  # Stagger the CUDA context creations. Launching all three in the same instant made two of them
  # die on `cudaGetDeviceCount() ... Error 803: unsupported display driver / cuda driver
  # combination` -- transient, not a real driver mismatch: every GPU initialized fine on its own
  # seconds later, and the shard that won the race ran through. A failed shard is not obviously
  # broken from the outside either, because the tmux window drops to `exec bash` and looks alive.
  [[ $i -lt $((${#SPLITS[@]} - 1)) ]] && sleep 20
done

echo "started '$SESSION'"
echo "  watch:  tmux attach -t $SESSION      (detach: C-b d)"
echo "  merge:  ./scripts/run_sun_aqsoldb_max.sh --merge"
