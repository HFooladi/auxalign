#!/usr/bin/env bash
#
# The full-test-fold paper runs (docs/13 §9, docs/14 §11), sharded by ENDPOINT x SPLIT in one
# detached tmux session per config, so the terminal can be closed.
#
#   ./scripts/run_paper_full.sh --preflight                  # FIRST, on the run host (~20 min)
#   ./scripts/run_paper_full.sh paper_main_full              # start (likewise paper_adme_full,
#   ./scripts/run_paper_full.sh paper_main_full --status     #   paper_clogp_feature_full)
#   ./scripts/run_paper_full.sh paper_main_full --merge      # fold the shards back when complete
#   tmux attach -t auxalign-paper_main_full                  # watch (detach: C-b d)
#
# Replaces the hardcoded run_paper_main.sh / run_paper_adme.sh for these runs; those two are kept
# unchanged because they are what produced the capped files.
#
# WHY ENDPOINT x SPLIT. Scored on the whole fold, an instance-TTT cell costs ~5.8 ms per molecule
# at K=10 and ~15.1 ms at K=30 (the `secs` field of the capped run). Per endpoint that is ~10 GPU-h
# for aqsoldb (test folds 882/882/559-924), ~9 for ld50, ~5 for lipophilicity; one shard per
# endpoint would make the run as long as aqsoldb. Fifteen shards (twelve for ADME) put the longest
# near 3.5 h. Many shards share a card -- the MLP is tiny and the inner loop is launch-bound -- so
# GPUS lists the cards to round-robin over, and a card may be listed twice.
#
# WHY A PREFLIGHT. The MLP path is bitwise deterministic on ONE host and not across GPU models: an
# RTX 4090 re-training a recorded cell stopped at epoch 17 against the recorded 24. The capped and
# full runs must differ by the cap and nothing else, so the preflight re-trains reference cells of
# the capped run and refuses unless they match bitwise, then checks all 135 folds against their
# pins. A start refuses unless the preflight passed at the current HEAD.
set -euo pipefail

cd "$(dirname "$0")/.."
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
GPUS=(${GPUS:-0 1 2 3})
STAMP="results/paper_preflight.ok"

# `tmux new-window "cmd"` runs cmd WITHOUT a login shell, so LD_LIBRARY_PATH is lost and on this
# host CUDA dies with a misleading "Error 803: unsupported display driver" (CLAUDE.md). A dead
# shard still LOOKS alive, because its window falls back to `exec bash` -- so --status counts rows.
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"

if [[ "${1:-}" == "--preflight" ]]; then
  SESSION="auxalign-preflight"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "session '$SESSION' already exists -- tmux attach -t $SESSION" >&2; exit 1
  fi
  nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=${GPUS[0]} $PYRUN scripts/paper_preflight.py --folds \
       2>&1 | tee results/paper_preflight.log; exec bash"
  tmux new-session -d -s "$SESSION" "$cmd"
  echo "preflight running in tmux '$SESSION' -> results/paper_preflight.log"
  echo "  it writes $STAMP only if this host reproduces the capped run bitwise"
  exit 0
fi

NAME="${1:?usage: run_paper_full.sh <config name> [--status|--merge]  or  --preflight}"
CFG="experiments/configs/${NAME}.yaml"
[[ -f "$CFG" ]] || { echo "no config $CFG" >&2; exit 1; }
SESSION="${SESSION:-auxalign-${NAME}}"
MAIN="results/${NAME}.jsonl"
SHARDS="results/${NAME}_shards"
case "$NAME" in
  paper_adme_full|paper_clogp_feature_adme_full|paper_clogp_rawbits_full)
    PREREG="docs/14_adme_protocol.md" ;;
  *)               PREREG="docs/13_paper_protocol.md" ;;
esac

# Endpoints and splits come from the config itself, so the shard list cannot drift from it.
read -r -a EPS <<<"$($PYRUN -c "import yaml,sys; print(' '.join(yaml.safe_load(open('$CFG'))['endpoints']))")"
read -r -a SPLITS <<<"$($PYRUN -c "import yaml,sys; print(' '.join(yaml.safe_load(open('$CFG'))['splits']))")"
# The expected row count, computed from the spec rather than typed in (skip rows included).
TARGET=$($PYRUN - "$CFG" <<'EOF'
import sys
from auxalign.sun import spec_from_yaml, _ttt_cells
s = spec_from_yaml(sys.argv[1])
n = 0
for enc in s.encoders:
    for _arch in s.architectures_for(enc):
        for reg in s.regimes:
            n += len(s.weights_for(reg)) * len(s.aux_tasks) * len(_ttt_cells(s))
print(n * len(s.endpoints) * len(s.splits) * len(s.seeds))
EOF
)

if [[ "${2:-}" == "--status" ]]; then
  tot=0
  for ep in "${EPS[@]}"; do for sp in "${SPLITS[@]}"; do
    f="$SHARDS/${ep}_${sp}/${NAME}.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "${NAME}.yaml --endpoints $ep --splits $sp" >/dev/null && echo running || echo "not running")
    printf "  %-30s %6d rows  %s\n" "${ep}/${sp}" "$n" "$alive"
  done; done
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{printf "  total %d/%d (%.1f%%)\n", t, T, 100*t/T}'
  exit 0
fi

if [[ "${2:-}" == "--merge" ]]; then
  for schema in sun sun_bins sun_curves; do
    case "$schema" in
      sun)        out="$MAIN";                        g="${NAME}.jsonl" ;;
      sun_bins)   out="results/${NAME}_bins.jsonl";   g="${NAME}_bins.jsonl" ;;
      sun_curves) out="results/${NAME}_curves.jsonl"; g="${NAME}_curves.jsonl" ;;
    esac
    files=$(ls $SHARDS/*/"$g" 2>/dev/null || true)
    [[ -n "$files" ]] || continue
    # shellcheck disable=SC2086
    $RUN merge "$out" $files --schema "$schema"
  done
  echo "merged -> $MAIN (+ _bins, _curves); expected $TARGET rows, have $(wc -l < "$MAIN")"
  echo "  gates:  $PYRUN scripts/paper_full_checks.py"
  exit 0
fi

# ---- start -------------------------------------------------------------------------------------
if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1 || ! git diff --quiet HEAD -- "$PREREG" "$CFG"; then
  echo "REFUSING TO RUN: $PREREG and $CFG must be committed and clean -- the amendment goes on the" >&2
  echo "record before the run it describes." >&2
  exit 1
fi
head=$(git rev-parse HEAD)
# The preflight proves THIS host reproduces the authors' archived run bitwise, which is what lets
# two of their runs differ by one setting and nothing else. A reproduction on other hardware cannot
# pass it -- the MLP path is not bitwise stable across GPU models, and the reference files are not
# in the deposit -- so it can be waived, out loud. Fold identity is still checked on every row
# (`test_fold_sha`) and by `scripts/paper_full_checks.py` afterwards.
if [[ "${PREFLIGHT:-}" == "skip" ]]; then
  echo "PREFLIGHT=skip: not checked against the archived run. Expect the same conclusions and" >&2
  echo "small numerical differences from the deposited records (REPRODUCING.md)." >&2
elif [[ ! -f "$STAMP" ]] || ! grep -q "\"head\": \"$head\"" "$STAMP"; then
  echo "REFUSING TO RUN: no passing preflight at HEAD ${head:0:10}. Run --preflight first," >&2
  echo "or set PREFLIGHT=skip when reproducing on other hardware (REPRODUCING.md)." >&2
  exit 1
fi
if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- tmux attach -t $SESSION" >&2; exit 1
fi

nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv,noheader
echo "$NAME: ${#EPS[@]} endpoints x ${#SPLITS[@]} splits, $TARGET rows expected"

i=0; first=1
for ep in "${EPS[@]}"; do for sp in "${SPLITS[@]}"; do
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"; i=$((i + 1))
  name="${ep}_${sp}"; dir="$SHARDS/$name"; mkdir -p "$dir"
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG --endpoints $ep --splits $sp \
       --results-dir $dir 2>&1 | tee -a $dir/run.log; \
       echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $first -eq 1 ]]; then
    tmux new-session -d -s "$SESSION" -n "$name" "$cmd"; first=0
  else
    tmux new-window -t "$SESSION" -n "$name" "$cmd"
  fi
  echo "  $name -> GPU $gpu, $dir"
  # Stagger so the shards do not all load data and hit the caches at once.
  sleep 10
done; done

echo "started '$SESSION'"
echo "  status:  ./scripts/run_paper_full.sh $NAME --status"
echo "  merge:   ./scripts/run_paper_full.sh $NAME --merge   (when complete)"
