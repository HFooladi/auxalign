#!/usr/bin/env bash
#
# D-MPNN's own recipe search on the development endpoint -- which split point and which aux weight
# -- sharded by SEED in a detached tmux session (so the terminal can be closed).
#
#   ./scripts/exploratory/run_dmpnn_recipe.sh              # start
#   ./scripts/exploratory/run_dmpnn_recipe.sh --status     # progress -- NEVER judge by `tmux ls`, see below
#   ./scripts/exploratory/run_dmpnn_recipe.sh --merge      # fold the shards back when complete
#   tmux attach -t auxalign-dmpnn              # watch (detach: C-b d)
#   tmux kill-session -t auxalign-dmpnn        # stop everything
#
# 480 cells over 240 trained models: 5 architectures x lambda {0.3,1,3,10} x {clogp, null_random}
# x 3 seeds x {scaffold, umap} x instance x K {10,30} at lr 1e-3. Resumable -- interrupt freely,
# the checkpoint refills exactly what is missing.
#
# SELECTION ONLY. Nothing here may be quoted as a result; the output is a recipe, which docs/15
# freezes and transports to endpoints and seeds this run never touches.
#
# Sharded BY SEED because there is one endpoint: the usual endpoint sharding has nothing to split.
# Three seeds -> three cards; the fourth is left free. D-MPNN trains at ~19.4 s/model on aqsoldb
# (7.5x the MLP), so each shard is ~80 trunks and ~1.5-2 h.
#
# GNN runs are CUDA-NONDETERMINISTIC (index_select / index_add_), so do not expect bitwise
# reproducibility: verify by record-schema identity and resume idempotency (a re-run appends 0
# lines), never by golden values. CLAUDE.md, "GNN runs are CUDA-nondeterministic".
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-dmpnn}"
CFG="experiments/configs/exploratory/dmpnn/dmpnn_aqsoldb_recipe.yaml"
PREREG=""   # selection stage: nothing to pre-register yet (docs/15 gates the TRANSPORT run)
MAIN="results/dmpnn_aqsoldb_recipe.jsonl"
SHARDS="results/dmpnn_aqsoldb_recipe_shards"
# name:GPU:endpoints
# name:GPU:seeds
SHARDLIST=(
  "seed0:${GPU0:-0}:0"
  "seed1:${GPU1:-1}:1"
  "seed2:${GPU2:-2}:2"
)
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=480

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
    f="$SHARDS/$name/dmpnn_aqsoldb_recipe.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "dmpnn_aqsoldb_recipe.yaml --seeds $eps" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-8s [%-34s] %6d rows  %-11s last write %s\n" "$name" "$eps" "$n" "$alive" "$last"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                               g="dmpnn_aqsoldb_recipe.jsonl" ;;
      sun_bins)   out="results/dmpnn_aqsoldb_recipe_bins.jsonl";        g="dmpnn_aqsoldb_recipe_bins.jsonl" ;;
      sun_curves) out="results/dmpnn_aqsoldb_recipe_curves.jsonl";      g="dmpnn_aqsoldb_recipe_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  gate first:  $PYRUN scripts/training_health.py results/dmpnn_aqsoldb_recipe"
  echo "  then:        $PYRUN scripts/paper_results.py --adme results/dmpnn_aqsoldb_recipe.jsonl"
  exit 0
fi

# No pre-registration guard here, and that is deliberate rather than an omission: this stage is
# allowed to search, exactly as docs/12 searched for the MLP recipe before docs/13 froze it. The
# guard belongs on the TRANSPORT run, which docs/15 will gate the way run_paper_adme.sh gates
# docs/14. What keeps this honest is that the transport run uses endpoints, splits and seeds this
# one never saw.
if ! git diff --quiet -- "$CFG"; then
  echo "REFUSING TO RUN: $CFG has uncommitted changes -- commit the grid you are about to run." >&2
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
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG --seeds $eps --results-dir $dir \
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
echo "  status:  ./scripts/exploratory/run_dmpnn_recipe.sh --status"
echo "  merge:   ./scripts/exploratory/run_dmpnn_recipe.sh --merge   (when complete)"
