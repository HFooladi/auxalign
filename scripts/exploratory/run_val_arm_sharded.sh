#!/usr/bin/env bash
#
# The Phase-2 validation-fold arm, sharded across two GPUs, in a detached tmux session.
#
#   ./scripts/exploratory/run_val_arm_sharded.sh            # start
#   tmux attach -t auxalign-val                 # watch (detach again with C-b d)
#   tmux kill-session -t auxalign-val           # stop everything
#
# Detached tmux, not `nohup`, because the run is a few hours a shard and the point is to be able to
# close the terminal, come back, and still see what each shard printed rather than only what it left
# in a log. The tmux server outlives the shell that starts it.
#
# WHY SHARDS AND NOT TWO PROCESSES ON ONE FILE. `Checkpoint` reads the whole JSONL at startup to
# decide what is pending and then appends. Two processes on one file each hold a stale view and
# interleave their writes, so the dedup that makes a sweep resumable stops working exactly when it
# matters. Each shard therefore owns a private `--results-dir`, and `auxalign merge --schema phase2`
# folds them back keyed on PHASE2_KEY_FIELDS.
#
# The split is by endpoint and roughly balanced on curated molecule count:
#   gpu2: aqsoldb 8808 + caco2 820  + clearance 1088 = 10,716
#   gpu3: ld50    7338 + lipo  4100                  = 11,438
# Sharding by endpoint rather than by split or seed keeps each `load_endpoint` + `annotate_shift`
# inside one process — that similarity/UMAP annotation is where the wall clock actually goes, not
# the GPU, which sat at ~10% utilization through the single-GPU attempt.
#
# gpu2 is pre-seeded with the val rows an earlier single-GPU run had already finished; `Checkpoint`
# skips them rather than recomputing, so restarting sharded costs nothing already paid for.
#
# The pane scripts are generated into results/shards/ rather than inlined with `bash -c '...'`:
# passing a multi-line script through tmux's own word splitting works right up until one of the
# strings contains a quote, and then it fails in a way that looks like a sweep bug.
set -euo pipefail

cd "$(dirname "$0")/../.."
SESSION="${SESSION:-auxalign-val}"
CONFIG="experiments/configs/exploratory/phase2/phase2_val_arm.yaml"
MAIN="results/phase2_design.jsonl"
SHARDS="results/shards"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists — attach with: tmux attach -t $SESSION"
  exit 1
fi

mkdir -p "$SHARDS/gpu2" "$SHARDS/gpu3"

# A shard leaves a marker saying which way it ended. `pipefail` alone is not enough: the marker has
# to distinguish "finished" from "died", or the merge would fold a partial shard into the main file
# and nothing downstream would say so.
write_shard() {
  local gpu="$1" endpoints="$2" dir="$SHARDS/gpu$1"
  rm -f "$dir/.done" "$dir/.failed"
  cat > "$dir/run.sh" <<EOF
#!/usr/bin/env bash
set -o pipefail
cd "\$(dirname "\$0")/../../.."
echo "=== GPU $gpu: $endpoints ==="
if CUDA_VISIBLE_DEVICES=$gpu PYTHONUNBUFFERED=1 uv run auxalign phase2 "$CONFIG" \\
     --endpoints $endpoints --results-dir "$dir" 2>&1 | tee "$dir/run.log"; then
  touch "$dir/.done";   echo "=== GPU $gpu DONE ==="
else
  touch "$dir/.failed"; echo "=== GPU $gpu FAILED ==="
fi
exec bash
EOF
  chmod +x "$dir/run.sh"
}

write_shard 2 "aqsoldb caco2_wang clearance_microsome"
write_shard 3 "ld50_zhu lipophilicity"

# Waits for both shards, then folds them in. MAIN is listed FIRST on purpose: `merge` keeps the first
# occurrence of a duplicated key, so already-published rows stay authoritative and a shard that
# recomputed a cell cannot silently replace them. On the graph encoders that is not hypothetical —
# index_select/index_add_ are CUDA-nondeterministic, so a recomputed dmpnn cell will legitimately
# disagree, and `merge` prints those disagreements rather than resolving them quietly.
cat > "$SHARDS/merge.sh" <<EOF
#!/usr/bin/env bash
cd "\$(dirname "\$0")/../.."
echo "waiting for both shards..."
for g in 2 3; do
  while [ ! -e "$SHARDS/gpu\$g/.done" ] && [ ! -e "$SHARDS/gpu\$g/.failed" ]; do sleep 20; done
done
if [ -e "$SHARDS/gpu2/.failed" ] || [ -e "$SHARDS/gpu3/.failed" ]; then
  echo "!! a shard FAILED — not merging. Inspect $SHARDS/gpu*/run.log"
  exec bash
fi

before=\$(wc -l < "$MAIN")
uv run auxalign merge --schema phase2 /tmp/phase2_merged.jsonl \\
  "$MAIN" "$SHARDS/gpu2/phase2_design.jsonl" "$SHARDS/gpu3/phase2_design.jsonl" || { exec bash; }
after=\$(wc -l < /tmp/phase2_merged.jsonl)
echo "main had \$before rows; merged file has \$after"
if [ "\$after" -lt "\$before" ]; then
  echo "!! merge LOST rows (\$before -> \$after). Refusing to overwrite $MAIN."
  exec bash
fi
cp "$MAIN" "$MAIN.pre_val_merge.bak"
mv /tmp/phase2_merged.jsonl "$MAIN"
echo "merged into $MAIN (backup at $MAIN.pre_val_merge.bak)"
echo
uv run auxalign select-aux "$MAIN" --curation v1 --probe-which val --top 3 \\
  --json results/aux_selection_v1.json
echo
echo "=== SELECTION READY — do not commit it as a pre-registration without reading it first ==="
exec bash
EOF
chmod +x "$SHARDS/merge.sh"

tmux new-session -d -s "$SESSION" -n gpu2  "$SHARDS/gpu2/run.sh"
tmux new-window  -t "$SESSION"    -n gpu3  "$SHARDS/gpu3/run.sh"
tmux new-window  -t "$SESSION"    -n merge "$SHARDS/merge.sh"

echo "started tmux session '$SESSION' with windows: gpu2, gpu3, merge"
echo "  watch:  tmux attach -t $SESSION      (detach: C-b d)"
echo "  peek:   tail -f $SHARDS/gpu2/run.log"
echo "  stop:   tmux kill-session -t $SESSION"
