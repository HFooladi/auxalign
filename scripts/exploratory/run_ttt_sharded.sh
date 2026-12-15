#!/usr/bin/env bash
#
# Phase 3 — realized TTT on all five endpoints, sharded across two GPUs, in a detached tmux session.
#
#   ./scripts/exploratory/run_ttt_sharded.sh                # start
#   tmux attach -t auxalign-ttt                 # watch (detach: C-b d)
#   tmux kill-session -t auxalign-ttt           # stop everything
#
# RUN ONLY AFTER docs/09_ttt_selection.md IS COMMITTED. The aux tasks in these configs were chosen
# by `select-aux --probe-which val`, which never reads the test fold; scoring TTT on the test fold is
# what makes that blindness worth having, and commit order is the only thing enforcing that the
# choice came first. The script checks, but a check in a script is a reminder, not a guarantee.
#
# 32,400 cells: 5 endpoints x 5 splits x 2 encoders x 5 seeds x {5,6} aux x 2 arms x 4 K x 3 lr.
# Resumable — interrupt freely, the checkpoint refills exactly what is missing.
#
# The shard balances cell count against dataset size, because the two costs pull opposite ways:
# instance TTT is capped at 256 molecules per cell so its cost tracks CELLS, while the 50 trunks each
# endpoint trains track DATASET SIZE.
#   gpu2: caco2 + lipo + clearance  = 19,200 cells over  6,008 molecules  (many cheap trunks)
#   gpu3: aqsoldb + ld50            = 13,200 cells over 16,146 molecules  (few expensive trunks)
#
# Shards write to private `--results-dir` files and are folded back with
# `auxalign merge --schema phase3`. Two processes appending to one JSONL each hold a stale view of
# what is pending and interleave writes, which breaks the dedup that makes a sweep resumable.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-ttt}"
MAIN="results/phase3_ttt.jsonl"
SHARDS="results/ttt_shards"
PREREG="docs/09_ttt_selection.md"

if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
  echo "REFUSING TO RUN: $PREREG is not committed."
  echo "The selection must be on the record before the run it predicts. Commit it first."
  exit 1
fi
if ! git diff --quiet -- "$PREREG" experiments/configs/exploratory/phase3/phase3_v1_*.yaml; then
  echo "REFUSING TO RUN: $PREREG or a phase3_v1 config has uncommitted changes."
  echo "Whatever is on disk is what the run tests; commit it so the record matches."
  exit 1
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists — attach with: tmux attach -t $SESSION"
  exit 1
fi

mkdir -p "$SHARDS/gpu2" "$SHARDS/gpu3"

# Each shard runs its configs in sequence into one private results dir. A config that dies takes the
# shard down rather than being skipped: a partial endpoint merged in silently would be a hole in the
# table that nothing announces.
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

write_shard 2 phase3_v1_caco2.yaml phase3_v1_lipo.yaml phase3_v1_clearance.yaml
write_shard 3 phase3_v1_aqsoldb.yaml phase3_v1_ld50.yaml

# MAIN is listed first so the existing curation=raw rows stay authoritative. The v1 rows are new keys
# (curation is in TTT_KEY_FIELDS) so there is nothing for them to collide with, and any conflict the
# merge reports would itself be the finding.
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

before=\$(wc -l < "$MAIN")
uv run auxalign merge --schema phase3 /tmp/phase3_merged.jsonl \\
  "$MAIN" "$SHARDS/gpu2/phase3_ttt.jsonl" "$SHARDS/gpu3/phase3_ttt.jsonl" || { exec bash; }
after=\$(wc -l < /tmp/phase3_merged.jsonl)
echo "main had \$before rows; merged file has \$after"
if [ "\$after" -lt "\$before" ]; then
  echo "!! merge LOST rows (\$before -> \$after). Refusing to overwrite $MAIN."
  exec bash
fi
cp "$MAIN" "$MAIN.pre_v1_merge.bak"
mv /tmp/phase3_merged.jsonl "$MAIN"
echo "merged into $MAIN (backup at $MAIN.pre_v1_merge.bak)"
echo
uv run auxalign gate3 "$MAIN" --curation v1 || true
echo
echo "=== TTT RUN COMPLETE — score docs/09 §4's predictions before reporting anything ==="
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
