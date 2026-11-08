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
# THE COST MODEL IN docs/12 DOES NOT APPLY TO THIS RUN, and the first launch of it (2026-11-08) was
# laid out from that model and had to be killed 11 minutes in. Two reasons, both measured here:
#
#   - `secs` on a row counts the TTT measurement ONLY. Under `regime: joint` every cell trains its
#     own trunk, and that training is the dominant cost and is not in `secs`: 14.8 s/cell by `secs`
#     on aqsoldb against ~132 s/cell of wall clock. Reading `secs` is how 1,215 cells came to be
#     estimated at 45 minutes.
#   - Cost scales with n, not with the test fold, for the same reason. Measured wall per cell:
#     aqsoldb (n=8808) 132 s, ld50 (7338) 132 s, lipophilicity (4100) 94 s, rlm (3054) 73 s, so
#     roughly n x 0.018 s. 135 cells per endpoint puts the whole run at ~22 GPU-h.
#
# So shards are balanced on n x 135, not on endpoint count -- the first layout gave one card 135
# cells and another 540 and would have run 11 h with two cards idle for six of them.
#
# THREE SHARDS PER CARD, because the instance TTT inner loop adapts ONE MOLECULE AT A TIME: it is
# kernel-launch-bound, not compute-bound, and one process leaves the card at 26-37% utilization
# (measured). Three concurrent processes per GPU use what is already paid for. Memory is a
# non-issue (an MLP trunk is 1.8M parameters against 53 GB free), and OMP_NUM_THREADS is pinned
# because twelve processes each defaulting to 256 BLAS threads would thrash the host.
#
# Estimated ~2.5-4 h wall, against ~22 GPU-h of work.
set -euo pipefail

cd "$(dirname "$0")/.."
SESSION="${SESSION:-auxalign-descriptors}"
CFG="experiments/configs/paper_descriptors.yaml"
PREREG="docs/17_descriptor_choice_protocol.md"
MAIN="results/paper_descriptors.jsonl"
SHARDS="results/paper_descriptors_shards"
# name:GPU:<flags passed verbatim to `auxalign sun`>
#
# Twelve shards, three per card, balanced on n x cells (see the cost note above). The two largest
# endpoints are split BY SPLIT rather than given a card each: one 5.9 h shard would otherwise set
# the wall clock for the whole run. Every shard is an exact slice of the grid -- `--endpoints` and
# `--splits` only restrict what a process enumerates, and the checkpoint keys are unchanged -- so
# the union is the same 1,215 cells however the lines below are regrouped.
SHARDLIST=(
  "aq_rnd:${GPU0:-0}:--endpoints aqsoldb --splits random"
  "aq_scf:${GPU0:-0}:--endpoints aqsoldb --splits scaffold"
  "aq_umap:${GPU0:-0}:--endpoints aqsoldb --splits umap"
  "ld50_rnd:${GPU1:-1}:--endpoints ld50_zhu --splits random"
  "ld50_scf:${GPU1:-1}:--endpoints ld50_zhu --splits scaffold"
  "ld50_umap:${GPU1:-1}:--endpoints ld50_zhu --splits umap"
  "lipo:${GPU2:-2}:--endpoints lipophilicity"
  "hlm:${GPU2:-2}:--endpoints hlm_fang"
  "tiny:${GPU2:-2}:--endpoints clearance_microsome caco2_wang"
  "rlm:${GPU3:-3}:--endpoints rlm_fang"
  "mdr1:${GPU3:-3}:--endpoints mdr1_er_fang"
  "sol:${GPU3:-3}:--endpoints solubility_fang"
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
# Twelve processes each defaulting to one BLAS thread per core (256 here) would spend their time in
# the scheduler. The work per process is small matmuls on a 512-wide MLP, which does not use many
# threads anyway.
THREADS="OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}"

if [[ "${1:-}" == "--status" ]]; then
  tot=0
  for entry in "${SHARDLIST[@]}"; do
    name="${entry%%:*}"; rest="${entry#*:}"; args="${rest#*:}"
    f="$SHARDS/$name/paper_descriptors.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f -- "$CFG $args" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/$name/run.log" ]] && date -r "$SHARDS/$name/run.log" +%H:%M:%S || echo "-")
    printf "  %-10s [%-46s] %5d rows  %-11s last write %s\n" "$name" "$args" "$n" "$alive" "$last"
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
  # A stagger so twelve data-loading processes do not hit the disk and the UMAP cache at once.
  sleep 15
done

echo "started '$SESSION' -- it survives closing this terminal"
echo "  status:  ./scripts/run_paper_descriptors.sh --status"
echo "  merge:   ./scripts/run_paper_descriptors.sh --merge   (when complete)"
