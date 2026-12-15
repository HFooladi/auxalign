#!/usr/bin/env bash
#
# The two control arms the paper still needs, sharded across two GPUs in a detached tmux session.
#
#   ./scripts/exploratory/run_control_arms.sh               # start
#   tmux attach -t auxalign-ctrl                # watch (detach: C-b d)
#   tmux kill-session -t auxalign-ctrl          # stop everything
#
# RUN ONLY AFTER docs/09 §6 IS COMMITTED — it registers what the tail arm predicts, and commit order
# is the only thing enforcing that the prediction came first. The script checks.
#
# gpu2: the SELECTION CONTROL. Validation ranks 4-8 per endpoint, identical grid to the ranks 1-3
#       run. Without it the paper shows the selected set contains the best task but not that
#       unselected tasks do worse, which leaves the central claim correlational.
#
# gpu3: the MULTI-TASK CONTROL at curation=v1. joint_baseline.jsonl is 360 rows of curation=raw
#       against a v1 headline, so Table 4 currently describes a different molecule set from every
#       other table in the paper. `tpsa` joins clogp and atom_count so the control covers the task
#       the headline actually uses on Caco-2.
#
# The two write to DIFFERENT result files (phase3_ttt.jsonl vs joint_baseline.jsonl), so unlike the
# earlier sharded runs they cannot collide and need no per-shard results dir. The tail arm does
# share a file with the ranks 1-3 rows, but it is one process: `Checkpoint` dedups within a process
# correctly, and it skips any cell an endpoint's tail shares with another endpoint's head.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-ctrl}"
PREREG="docs/09_ttt_selection.md"
LOGS="results/control_arms"

if ! git diff --quiet -- "$PREREG" experiments/configs/exploratory/phase3/phase3_tail_*.yaml \
                          experiments/configs/exploratory/joint/joint_baseline.yaml; then
  echo "REFUSING TO RUN: $PREREG or a config has uncommitted changes."
  echo "Whatever is on disk is what the run tests; commit it so the record matches."
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists — attach with: tmux attach -t $SESSION"
  exit 1
fi

mkdir -p "$LOGS"
rm -f "$LOGS"/.tail_done "$LOGS"/.tail_failed "$LOGS"/.joint_done "$LOGS"/.joint_failed

cat > "$LOGS/tail.sh" <<'EOF'
#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")/../.."
echo "=== GPU 2: selection control, validation ranks 4-8 ==="
ok=1
for ep in caco2 lipo clearance aqsoldb ld50; do
  [ $ok -eq 1 ] || break
  echo "--- phase3_tail_$ep.yaml ---"
  CUDA_VISIBLE_DEVICES=2 PYTHONUNBUFFERED=1 uv run auxalign phase3 \
    "experiments/configs/exploratory/phase3/phase3_tail_$ep.yaml" 2>&1 | tee -a results/control_arms/tail.log || ok=0
done
if [ $ok -eq 1 ]; then touch results/control_arms/.tail_done; echo "=== TAIL ARM DONE ==="
else touch results/control_arms/.tail_failed; echo "=== TAIL ARM FAILED ==="; fi
exec bash
EOF

cat > "$LOGS/joint.sh" <<'EOF'
#!/usr/bin/env bash
set -o pipefail
cd "$(dirname "$0")/../.."
echo "=== GPU 3: multi-task control at curation=v1 ==="
if CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1 uv run auxalign joint \
     experiments/configs/exploratory/joint/joint_baseline.yaml 2>&1 | tee -a results/control_arms/joint.log; then
  touch results/control_arms/.joint_done; echo "=== JOINT ARM DONE ==="
else
  touch results/control_arms/.joint_failed; echo "=== JOINT ARM FAILED ==="
fi
exec bash
EOF
chmod +x "$LOGS/tail.sh" "$LOGS/joint.sh"

cat > "$LOGS/watch.sh" <<'EOF'
#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
echo "waiting for both control arms..."
for m in tail joint; do
  while [ ! -e "results/control_arms/.${m}_done" ] && [ ! -e "results/control_arms/.${m}_failed" ]; do
    sleep 60
  done
done
echo
for m in tail joint; do
  if [ -e "results/control_arms/.${m}_failed" ]; then echo "!! $m arm FAILED — see results/control_arms/$m.log"
  else echo "   $m arm done"; fi
done
echo
echo "=== score docs/09 §6's predictions before reporting anything ==="
exec bash
EOF
chmod +x "$LOGS/watch.sh"

tmux new-session -d -s "$SESSION" -n tail  "$LOGS/tail.sh"
tmux new-window  -t "$SESSION"    -n joint "$LOGS/joint.sh"
tmux new-window  -t "$SESSION"    -n watch "$LOGS/watch.sh"

echo "started tmux session '$SESSION' with windows: tail (gpu2), joint (gpu3), watch"
echo "  watch:  tmux attach -t $SESSION      (detach: C-b d)"
echo "  peek:   tail -f $LOGS/tail.log"
echo "  stop:   tmux kill-session -t $SESSION"
