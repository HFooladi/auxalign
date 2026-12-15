#!/usr/bin/env bash
#
# Phase 2 re-run at the corrected trunk, sharded across two GPUs in a detached tmux session.
#
#   ./scripts/exploratory/run_phase2_v2.sh                  # start
#   tmux attach -t auxalign-p2                  # watch (detach: C-b d)
#   tmux kill-session -t auxalign-p2            # stop everything
#
# WHY. `build_model` built the main head after the auxiliary heads, so head creation consumed RNG
# before it and the main head's initialization moved with the length of the task list. The trunk is
# trained through that head, so every alignment number in results/phase2_design.jsonl was measured
# on a trunk the corrected code does not reproduce. See CLAUDE.md and docs/09 section 9.
#
# This produces the arm the SELECTION RULE consumes, and that rule is committed before this runs --
# the script refuses otherwise, because a selection rule registered after the data it reads is not a
# registration.
#
# Two arms: `val` (probe_which=val, what select-aux reads) and the per-endpoint ladders
# (probe_which=test, alpha_modes [val, fixed], what the val-vs-test agreement and the floor
# analysis read). 5 seeds. ~5 GPU-hours of cell time plus trunks; resumable.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-p2}"
SHARDS="results/p2_shards"
PREREG="docs/09_ttt_selection.md"

if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
  echo "REFUSING TO RUN: $PREREG is not committed."; exit 1
fi
if ! git diff --quiet HEAD -- "$PREREG" experiments/configs/exploratory/phase2/phase2_v2_*.yaml; then
  echo "REFUSING TO RUN: $PREREG or a phase2_v2 config has uncommitted changes."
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
      echo "  CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 uv run auxalign phase2 \\"
      echo "    experiments/configs/exploratory/phase2/$cfg --results-dir \"$dir\" 2>&1 | tee -a \"$dir/run.log\" || ok=0"
      echo "fi"
    done
    echo "if [ \$ok -eq 1 ]; then touch \"$dir/.done\"; echo '=== GPU $gpu DONE ==='"
    echo "else touch \"$dir/.failed\"; echo '=== GPU $gpu FAILED ==='; fi"
    echo 'exec bash'
  } > "$dir/run.sh"
  chmod +x "$dir/run.sh"
}

# Balanced by MOLECULES x alpha-modes, not by config count. The val arm covers all five endpoints
# at one alpha mode (~22k molecule-units); each ladder covers one endpoint at two (~2x its size).
# Giving one card the val arm and the other all five ladders is a 1.6:1 split -- the wrong card
# idles for an hour. This is ~1.1:1.
write_shard 2 phase2_v2_val_arm.yaml phase2_v2_lipo_ladder.yaml phase2_v2_clearance_ladder.yaml
write_shard 3 phase2_v2_design_law.yaml phase2_v2_ld50_ladder.yaml phase2_v2_caco2_ladder.yaml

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
# Disjoint keys (different probe_which / endpoints), so the dedup only has to police the join.
uv run auxalign merge --schema phase2 results/phase2_design_v2.jsonl \\
  "$SHARDS/gpu2/phase2_design_v2.jsonl" "$SHARDS/gpu3/phase2_design_v2.jsonl" || exec bash
echo "merged: \$(wc -l < results/phase2_design_v2.jsonl) rows"
echo
echo "=== APPLY THE RULE, do not choose by hand (docs/09 section 9) ==="
uv run auxalign select-aux results/phase2_design_v2.jsonl --curation v1 --probe-which val \\
  --top 3 --always-include clogp --json results/aux_selection_v2.json || exec bash
echo
echo "=== then: commit aux_selection_v2.json BEFORE configuring Phase 3 ==="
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
