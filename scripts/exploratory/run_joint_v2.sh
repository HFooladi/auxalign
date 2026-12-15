#!/usr/bin/env bash
#
# The multi-task control at the corrected trunk, sharded across two GPUs in a detached tmux session.
#
#   ./scripts/exploratory/run_joint_v2.sh                   # start
#   tmux attach -t auxalign-joint               # watch (detach: C-b d)
#   tmux kill-session -t auxalign-joint         # stop everything
#
# WHY. The paper claims this comparison shares a single-task baseline with Phase 3 -- fig_threeway's
# caption calls the origin "neither helped". It never did: `probe_mae` here matched `base_mae` there
# in 0 of 480 v1 cells, mean gap 0.019 and max 0.167. The cause was the main-head ordering bug, and
# joint.py's workaround for it was pinned to the wrong task list. With the ordering fixed the two
# match by construction, and this run is what makes the claim true.
#
# 1,000 cells: 5 endpoints x 4 shifted splits x 2 encoders x 5 seeds x 5 aux. ~2 GPU-hours.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-joint}"
SHARDS="results/joint_shards"

if ! git diff --quiet HEAD -- experiments/configs/exploratory/joint/joint_v2.yaml; then
  echo "REFUSING TO RUN: experiments/configs/exploratory/joint/joint_v2.yaml has uncommitted changes."; exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists — attach with: tmux attach -t $SESSION"; exit 1
fi

mkdir -p "$SHARDS/gpu2" "$SHARDS/gpu3"

# One config, so the shards split by ENDPOINT via --endpoints rather than by config file.
write_shard() {
  local gpu="$1"; shift
  local dir="$SHARDS/gpu$gpu"
  rm -f "$dir/.done" "$dir/.failed"
  {
    echo '#!/usr/bin/env bash'
    echo 'set -o pipefail'
    echo 'cd "$(dirname "$0")/../../.."'
    echo "echo \"=== GPU $gpu: $* ===\""
    echo "CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 uv run auxalign joint \\"
    echo "  experiments/configs/exploratory/joint/joint_v2.yaml --results-dir \"$dir\" --endpoints $* \\"
    echo "  2>&1 | tee -a \"$dir/run.log\" && touch \"$dir/.done\" || touch \"$dir/.failed\""
    echo "if [ -e \"$dir/.done\" ]; then echo '=== GPU $gpu DONE ==='; else echo '=== GPU $gpu FAILED ==='; fi"
    echo 'exec bash'
  } > "$dir/run.sh"
  chmod +x "$dir/run.sh"
}

# Split by dataset size: the cost here is training, so it tracks molecules, not cells.
write_shard 2 caco2_wang clearance_microsome lipophilicity
write_shard 3 aqsoldb ld50_zhu

cat > "$SHARDS/merge.sh" <<EOF
#!/usr/bin/env bash
cd "\$(dirname "\$0")/../.."
echo "waiting for both shards..."
for g in 2 3; do
  while [ ! -e "$SHARDS/gpu\$g/.done" ] && [ ! -e "$SHARDS/gpu\$g/.failed" ]; do sleep 30; done
done
if [ -e "$SHARDS/gpu2/.failed" ] || [ -e "$SHARDS/gpu3/.failed" ]; then
  echo "!! a shard FAILED — not merging. Inspect $SHARDS/gpu*/run.log"; exec bash
fi
cat "$SHARDS/gpu2/joint_v2.jsonl" "$SHARDS/gpu3/joint_v2.jsonl" > results/joint_v2.jsonl
echo "joint: \$(wc -l < results/joint_v2.jsonl) rows"
echo
echo "=== the check this run exists for: probe_mae here must equal base_mae in phase3_ttt_v2 ==="
exec bash
EOF
chmod +x "$SHARDS/merge.sh"

tmux new-session -d -s "$SESSION" -n gpu2  "$SHARDS/gpu2/run.sh"
tmux new-window  -t "$SESSION"    -n gpu3  "$SHARDS/gpu3/run.sh"
tmux new-window  -t "$SESSION"    -n merge "$SHARDS/merge.sh"

echo "started tmux session '$SESSION' with windows: gpu2, gpu3, merge"
echo "  watch:  tmux attach -t $SESSION      (detach: C-b d)"
echo "  stop:   tmux kill-session -t $SESSION"
