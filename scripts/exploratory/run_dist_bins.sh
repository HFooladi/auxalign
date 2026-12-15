#!/usr/bin/env bash
#
# The headline TTT cell, re-run to record each molecule's outcome against its own distance from
# train. Sharded across two GPUs in a detached tmux session.
#
#   ./scripts/exploratory/run_dist_bins.sh                  # start
#   tmux attach -t auxalign-dist                # watch (detach: C-b d)
#   tmux kill-session -t auxalign-dist          # stop everything
#
# WHY THIS EXISTS. `fig_shift` asks whether a fold further from train benefits more, over 25 fold
# means. Its x-coordinate is a fold mean, and `app:shiftcdf` measures fold spreads ranging from 0.09
# to 0.51 -- so two folds can sit at the same coordinate and contain quite different molecules. The
# comparison also confounds distance with construction, since the most distant fold is the only
# cluster holdout. This run asks the same question INSIDE one fold, where trunk, split, seed,
# auxiliary task and step budget are fixed and only the molecule's position varies.
#
# It also closes a hole in Section 3.4. That section concludes the molecule cannot be chosen, but it
# tested one label-free signal -- sign(r_aux)*h. Distance-to-train is a different label-free signal
# and the one a reader will ask about ("just adapt the compounds far from the training set"). It has
# never been tested here.
#
# ~2,750 cells: 5 endpoints x 5 splits x 2 encoders x 5 seeds x {10,11} aux, at (instance, K=10,
# 1e-3) only. Cell time is ~40 min; the 250 trunks are the rest. Resumable.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-dist}"
SHARDS="results/dist_shards"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists — attach with: tmux attach -t $SESSION"
  exit 1
fi

mkdir -p "$SHARDS/gpu2" "$SHARDS/gpu3"

write_shard() {
  local gpu="$1"; shift
  local dir="$SHARDS/gpu$gpu"
  rm -f "$dir/.done" "$dir/.failed"
  {
    echo '#!/usr/bin/env bash'
    echo 'set -o pipefail'
    echo 'cd "$(dirname "$0")/../../.."'
    echo "echo \"=== GPU $gpu: $* ===\""
    echo "ok=1"
    for cfg in "$@"; do
      echo "if [ \$ok -eq 1 ]; then"
      echo "  echo '--- $cfg ---'"
      echo "  CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 uv run auxalign phase3 \\"
      echo "    experiments/configs/exploratory/phase3/$cfg --results-dir \"$dir\" 2>&1 | tee -a \"$dir/run.log\" || ok=0"
      echo "fi"
    done
    echo "if [ \$ok -eq 1 ]; then touch \"$dir/.done\"; echo '=== GPU $gpu DONE ==='"
    echo "else touch \"$dir/.failed\"; echo '=== GPU $gpu FAILED ==='; fi"
    echo 'exec bash'
  } > "$dir/run.sh"
  chmod +x "$dir/run.sh"
}

# Same balance as the main run: the small endpoints carry many cheap trunks, the large ones few
# expensive trunks.
write_shard 2 phase3_dist_caco2.yaml phase3_dist_lipo.yaml phase3_dist_clearance.yaml
write_shard 3 phase3_dist_aqsoldb.yaml phase3_dist_ld50.yaml

cat > "$SHARDS/merge.sh" <<EOF
#!/usr/bin/env bash
cd "\$(dirname "\$0")/../.."
echo "waiting for both shards..."
for g in 2 3; do
  while [ ! -e "$SHARDS/gpu\$g/.done" ] && [ ! -e "$SHARDS/gpu\$g/.failed" ]; do sleep 60; done
done
if [ -e "$SHARDS/gpu2/.failed" ] || [ -e "$SHARDS/gpu3/.failed" ]; then
  echo "!! a shard FAILED — not merging. Inspect $SHARDS/gpu*/run.log"
  exec bash
fi
# Two shards, disjoint endpoints, so this is a concatenation that the dedup only has to police.
cat "$SHARDS/gpu2/phase3_dist_bins.jsonl" "$SHARDS/gpu3/phase3_dist_bins.jsonl" \\
  > results/phase3_dist_bins.jsonl
cat "$SHARDS/gpu2/phase3_dist.jsonl" "$SHARDS/gpu3/phase3_dist.jsonl" \\
  > results/phase3_dist.jsonl
echo "bins: \$(wc -l < results/phase3_dist_bins.jsonl) rows"
echo "cells: \$(wc -l < results/phase3_dist.jsonl) rows"
echo
echo "=== DIST RUN COMPLETE — the MLP cells must reproduce phase3_ttt.jsonl exactly; check that first ==="
exec bash
EOF
chmod +x "$SHARDS/merge.sh"

tmux new-session -d -s "$SESSION" -n gpu2  "$SHARDS/gpu2/run.sh"
tmux new-window  -t "$SESSION"    -n gpu3  "$SHARDS/gpu3/run.sh"
tmux new-window  -t "$SESSION"    -n merge "$SHARDS/merge.sh"

echo "started tmux session '$SESSION' with windows: gpu2, gpu3, merge"
echo "  watch:  tmux attach -t $SESSION      (detach: C-b d)"
echo "  peek:   tail -f $SHARDS/gpu3/run.log"
echo "  stop:   tmux kill-session -t $SESSION"
