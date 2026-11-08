#!/usr/bin/env bash
# Ported from scripts/run_paper_main.sh @ 2026-11-08. Divergences: one grid point instead of a
# sensitivity grid, so TARGET is 1,215 rather than 21,000; nine endpoints in one run rather than
# paper_main's five plus paper_adme's four; the pre-registration it guards is docs/17; shards are
# balanced by test-fold size, which is what instance-TTT cost scales with once instance_cap is null.
#
# The descriptor-choice run of docs/17, sharded by endpoint in a detached tmux session (so the
# terminal can be closed).
#
#   ./scripts/run_paper_descriptors.sh              # start
#   ./scripts/run_paper_descriptors.sh --status     # progress -- NEVER judge by `tmux ls`, see below
#   ./scripts/run_paper_descriptors.sh --merge      # fold the shards back when complete
#   tmux attach -t auxalign-descriptors             # watch (detach: C-b d)
#   tmux kill-session -t auxalign-descriptors       # stop everything
#
# 1,215 cells over 1,215 trained models: 9 endpoints x 3 splits x 5 seeds x 9 aux tasks at ONE
# frozen recipe (joint, (2,2), lambda 1.0, instance, K=30, lr 1e-3, trunk). Resumable -- interrupt
# freely, the checkpoint refills exactly what is missing.
#
# Sharded BY ENDPOINT because endpoints partition the trunk population exactly. Cost model (docs/12
# and the sun logs): a trunk is n x 0.4 ms, and an instance TTT cell is ~4.1 s per 256 scored
# molecules at K=30 -- with instance_cap null that is the whole test fold, so the driver is test-fold
# size. Estimated per endpoint: aqsoldb ~40 min, ld50 ~34, lipophilicity ~18, hlm/rlm ~14 each,
# mdr1 ~12, kinetic solubility ~10, clearance ~5, caco2 ~4. Balanced four ways: ~45 min wall.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-descriptors}"
CFG="experiments/configs/paper_descriptors.yaml"
PREREG="docs/17_descriptor_choice_protocol.md"
MAIN="results/paper_descriptors.jsonl"
SHARDS="results/paper_descriptors_shards"
# name:GPU:endpoints
SHARDLIST=(
  "aqsoldb:${GPU0:-0}:aqsoldb"
  "ld50:${GPU1:-1}:ld50_zhu"
  "mid:${GPU2:-2}:lipophilicity hlm_fang caco2_wang"
  "small:${GPU3:-3}:rlm_fang mdr1_er_fang solubility_fang clearance_microsome"
)
# Overridable because `uv run` needs the interpreter `.python-version` pins; on a host whose system
# python has drifted, run with  RUN=.venv/bin/auxalign PYRUN=.venv/bin/python  ...
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
TARGET=1215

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
    f="$SHARDS/$name/paper_descriptors.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "paper_descriptors.yaml --endpoints $eps" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-8s [%-52s] %5d rows  %-11s last write %s\n" "$name" "$eps" "$n" "$alive" "$last"
  done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${1:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                                    g="paper_descriptors.jsonl" ;;
      sun_bins)   out="results/paper_descriptors_bins.jsonl";      g="paper_descriptors_bins.jsonl" ;;
      sun_curves) out="results/paper_descriptors_curves.jsonl";    g="paper_descriptors_curves.jsonl" ;;
    esac
    # shellcheck disable=SC2086
    $RUN merge "$out" $SHARDS/*/"$g" --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves)"
  echo "  gate first:  $PYRUN scripts/training_health.py results/paper_descriptors"
  echo "  then:        $PYRUN scripts/paper_descriptor_results.py"
  exit 0
fi

# The protocol must be on the record BEFORE the run it predicts -- that commit timestamp is the
# only thing separating "frozen in advance" from "written up afterwards". A check in a script is a
# reminder, not a guarantee, but an uncommitted protocol is a guaranteed problem.
if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
  echo "REFUSING TO RUN: $PREREG is not committed." >&2
  echo "The frozen recipe and the predictions must be on the record before the run. Commit first." >&2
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

# GPU occupancy moves on this host; the GPU0..GPU3 defaults are a guess, not a fact (CLAUDE.md).
nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.free --format=csv,noheader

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
echo "  status:  ./scripts/run_paper_descriptors.sh --status"
echo "  merge:   ./scripts/run_paper_descriptors.sh --merge   (when complete)"
