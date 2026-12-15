#!/usr/bin/env bash
#
# Phase 3 at the corrected trunk, sharded across two GPUs in a detached tmux session.
#
#   ./scripts/exploratory/run_phase3_v2.sh                  # start
#   tmux attach -t auxalign-p3                  # watch (detach: C-b d)
#   tmux kill-session -t auxalign-p3            # stop everything
#
# WHY. `build_model` built the main head after the auxiliary heads, so head creation consumed RNG
# before it and the main head's initialization moved with the length of the task list. The trunk is
# trained through that head, so every cell in results/phase3_ttt.jsonl was measured on a trunk the
# corrected code does not reproduce. See CLAUDE.md, "A model's trunk must not depend on which aux
# tasks the config lists".
#
# The task lists are NOT hand-written. They are validation ranks 1-8 from the selection rule
# registered in docs/09 section 9 -- before the phase-2 arm it reads existed -- and applied
# unedited in section 10, plus `clogp` as the common reference column and the two controls.
#
# Ranks 4-8 are in the SAME config as ranks 1-3 on purpose. Run separately they train a different
# trunk, which is how the first selection control came to compare tasks across models whose
# baseline MAE differed by up to 0.18 while reporting them as paired.
#
# ~65,000 cells: 5 endpoints x {10,11} aux x 5 splits x 2 encoders x 5 seeds x 2 arms x 4 K x 3 lr.
# ~16 GPU-hours of cell time plus trunks. Resumable; the provenance guard refuses to resume a file
# written under different settings, which includes anything written before the ordering fix.
#
# Also writes phase3_ttt_v2_bins.jsonl -- per-molecule outcome against per-molecule distance from
# train, the within-fold question fig_shift cannot ask.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-p3}"
SHARDS="results/p3_shards"
PREREG="docs/09_ttt_selection.md"

if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
  echo "REFUSING TO RUN: $PREREG is not committed."; exit 1
fi
if ! git diff --quiet HEAD -- "$PREREG" experiments/configs/exploratory/phase3/phase3_v2_*.yaml; then
  echo "REFUSING TO RUN: $PREREG or a phase3_v2 config has uncommitted changes."
  echo "Whatever is on disk is what the run tests; commit it so the record matches."
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists — attach with: tmux attach -t $SESSION"; exit 1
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

# The two costs pull opposite ways: instance TTT is capped at 256 molecules per cell so its cost
# tracks CELLS, while the 50 trunks each endpoint trains track DATASET SIZE.
#   gpu2: caco2 + lipo + clearance  = 38,400 cells over  6,110 molecules  (many cheap trunks)
#   gpu3: aqsoldb + ld50            = 24,000 cells over 17,330 molecules  (few expensive trunks)
write_shard 2 phase3_v2_caco2.yaml phase3_v2_lipo.yaml phase3_v2_clearance.yaml
write_shard 3 phase3_v2_aqsoldb.yaml phase3_v2_ld50.yaml

cat > "$SHARDS/merge.sh" <<EOF
#!/usr/bin/env bash
cd "\$(dirname "\$0")/../.."
echo "waiting for both shards..."
for g in 2 3; do
  while [ ! -e "$SHARDS/gpu\$g/.done" ] && [ ! -e "$SHARDS/gpu\$g/.failed" ]; do sleep 60; done
done
if [ -e "$SHARDS/gpu2/.failed" ] || [ -e "$SHARDS/gpu3/.failed" ]; then
  echo "!! a shard FAILED — not merging. Inspect $SHARDS/gpu*/run.log"; exec bash
fi
# Disjoint endpoints, so this is a concatenation the dedup only has to police.
uv run auxalign merge --schema phase3 results/phase3_ttt_v2.jsonl \
  "$SHARDS/gpu2/phase3_ttt_v2.jsonl" "$SHARDS/gpu3/phase3_ttt_v2.jsonl" || exec bash
cat "$SHARDS/gpu2/phase3_ttt_v2_bins.jsonl" "$SHARDS/gpu3/phase3_ttt_v2_bins.jsonl" \
  > results/phase3_ttt_v2_bins.jsonl
echo "cells: \$(wc -l < results/phase3_ttt_v2.jsonl)   bins: \$(wc -l < results/phase3_ttt_v2_bins.jsonl)"
echo
echo "=== the joint arm still needs re-running at 5 seeds before the paper is rebuilt ==="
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
