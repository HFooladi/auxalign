#!/usr/bin/env bash
#
# The D-MPNN split-point selection and its transport run (docs/19), sharded by SEED in one detached
# tmux session per config, so the terminal can be closed.
#
#   ./scripts/exploratory/run_dmpnn_arch.sh dmpnn_arch_select              # Stage 1: select on validation
#   ./scripts/exploratory/run_dmpnn_arch.sh dmpnn_arch_select --status     # progress -- NEVER judge by `tmux ls`
#   ./scripts/exploratory/run_dmpnn_arch.sh dmpnn_arch_select --merge      # fold the shards back when complete
#   tmux attach -t auxalign-dmpnn_arch_select                  # watch (detach: C-b d)
#
# Takes a config NAME so one script serves both stages: `dmpnn_arch_select` (Stage 1, allowed to
# search) and `dmpnn_transport_arch` (Stage 3, gated on the committed protocol doc).
#
# WHY THE GATE IS CONDITIONAL. Stage 1 is a selection stage and selection is allowed to search --
# exactly as docs/12 searched for the MLP recipe before docs/13 froze it, and as
# run_dmpnn_recipe.sh is deliberately ungated. What keeps it honest is that the transport run uses
# endpoints, splits and seeds Stage 1 never saw, and that Stage 1 scores the VALIDATION fold, so no
# test label enters the selection. The pre-registration guard belongs on the transport run, where
# the commit timestamp is the only thing separating "frozen in advance" from "written up
# afterwards".
#
# SHARDED BY SEED because every seed does equal work, so the shards finish together. Stage 1 has
# three seeds and Stage 3 five; the shard list is derived from the config, so it cannot drift.
#
# GNN runs are CUDA-NONDETERMINISTIC (index_add_ atomics): verify by record-schema identity and
# resume idempotency (a re-run appends 0 lines), never by golden values, and quote pooled means over
# trained models only -- never a single cell (docs/15 section 9.2).
set -euo pipefail

cd "$(dirname "$0")/../.."
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
# GPU occupancy moves on this host and this default is a guess, not a fact (CLAUDE.md): read
# nvidia-smi before every run and override with  GPUS="0 1" ...
GPUS=(${GPUS:-2 3})

NAME="${1:?usage: run_dmpnn_arch.sh <config name> [--status|--merge]}"
CFG="experiments/configs/exploratory/dmpnn/${NAME}.yaml"
[[ -f "$CFG" ]] || { echo "no config $CFG" >&2; exit 1; }
SESSION="${SESSION:-auxalign-${NAME}}"
MAIN="results/${NAME}.jsonl"
SHARDS="results/${NAME}_shards"
# Stage 1 searches; Stage 3 is pre-registered. Anything else must say which it is.
case "$NAME" in
  dmpnn_arch_select)     PREREG="" ;;
  dmpnn_transport_arch)  PREREG="docs/19_dmpnn_architecture.md" ;;
  # The fresh-seed confirmation arm (docs/19 section 8). Gated: its predictions must be on the
  # record before it runs, exactly like the transport run it confirms.
  dmpnn_transport_arch_confirm) PREREG="docs/19_dmpnn_architecture.md" ;;
  # The nine-endpoint dose-response screen (docs/19 section 10). Gated: its predictions
  # must be on the record before it runs.
  dmpnn_dose_response)   PREREG="docs/19_dmpnn_architecture.md" ;;
  # Exploratory readout comparison (docs/20). Ungated: a search, like dmpnn_arch_select --
  # nothing measured there may be quoted as a result.
  dmpnn_pool_sum|dmpnn_pool_norm) PREREG="" ;;
  # Readout SELECTION on validation folds (docs/20). Ungated: selection may search.
  dmpnn_pool_val_sum|dmpnn_pool_val_norm) PREREG="" ;;
  # The meta-training selection stage (docs/21 section 6). Ungated: selection may search, exactly
  # as dmpnn_arch_select is. `meta_select_base` carries the probe/joint reference arms and trains
  # them ONCE; the per-K files are read against it, so no cell is trained twice.
  meta_select_base|meta_select_k1|meta_select_k4|meta_select_k10) PREREG="" ;;
  # The follow-ups the literature review (docs/22) called for: the MATCHED joint baseline at
  # lambda = 0.1 (MT3's comparison), the head-drift ablation, and the two-stage warm start.
  # Ungated for the same reason -- all three are selection-stage, eval_fold: val.
  meta_select_joint01|meta_select_k10_refit|meta_select_k10_warm) PREREG="" ;;
  # The fully matched comparison at the paper's own auxiliary weight (docs/21 section 9.2 found
  # the lambda axis worth -0.81 points on its own, so meta(1.0) vs joint(1.0) is the arm the
  # section-6 grid never opened). Ungated: selection stage, eval_fold: val.
  meta_select_k10_lam1) PREREG="" ;;
  # The lambda curve under `meta` with its matched `joint` baseline (docs/21 section 11). Ungated:
  # it extends an axis the paper's own nine-endpoint runs already bracket, on validation folds.
  meta_lam_curve) PREREG="" ;;
  # GATED, both of them. `meta_fresh_seeds` is a confirmation arm -- it replicates section 10.1's
  # +1.767 on seeds 3-7, and a confirmation whose predictions are written afterwards confirms
  # nothing. `meta_endpoints` prices a nine-endpoint transport run on three endpoints and carries
  # prediction 6, the riskiest of the six. Section 11 of the doc holds both sets of predictions and
  # must be committed and clean before either runs, exactly as dmpnn_transport_arch_confirm is.
  meta_fresh_seeds|meta_endpoints) PREREG="docs/21_meta_training.md" ;;
  # Nine endpoints at meta's own lambda = 1 (docs/21 section 13). GATED: this is the arm whose
  # number a manuscript sentence would quote, so its four predictions go on the record first.
  meta_endpoints_lam1) PREREG="docs/21_meta_training.md" ;;
  # The inner-loop budget at the headline weight (docs/21 section 15). UNGATED, for the same
  # reason meta_select_k1/k4/k10 are: it is a selection stage on the development endpoint at
  # eval_fold: val, and selection is allowed to search. Its predictions are nonetheless committed
  # in section 15 before it runs -- the gate is about what may be QUOTED, not about honesty.
  meta_k1_lam1|meta_k4_lam1) PREREG="" ;;
  # Does `meta` peak at lambda = 1 on a SECOND endpoint (docs/21 section 15)? GATED: this is a
  # confirmation of a claim the nine-endpoint headline already rests on, and a confirmation whose
  # predictions are written afterwards confirms nothing -- the same reason meta_fresh_seeds is
  # gated. hlm_fang is not the development endpoint.
  meta_lam_curve_hlm) PREREG="docs/21_meta_training.md" ;;
  # THE TRANSPORT RUN (docs/21 section 17): `meta` at the paper's protocol -- test folds, 5 seeds,
  # nine endpoints. GATED, and this is the gate that matters most in the series: it is the FIRST
  # arm whose numbers may be quoted, so its five interval predictions must be on the record before
  # it runs. Section 17.1 also records why the earlier 25-75 GPU-h estimate that argued against it
  # was wrong (~10-17 GPU-h in fact: the baseline is already built and this arm scores one TTT cell
  # per trunk, not four).
  meta_transport) PREREG="docs/21_meta_training.md" ;;
  # Where meta's lambda plateau ends (docs/21 section 18). UNGATED for the same reason
  # meta_k1_lam1 is: selection stage on the development endpoint at eval_fold: val. Predictions are
  # committed in section 18 regardless -- the gate governs what may be QUOTED, not whether the
  # registration happens.
  meta_lam_edge) PREREG="" ;;
  # Nine endpoints at the re-selected readout (docs/20 section 6). Gated.
  dmpnn_norm_nine)       PREREG="docs/20_graph_readout.md" ;;
  dmpnn_norm_probe)      PREREG="docs/20_graph_readout.md" ;;
  *) echo "unknown config '$NAME': add it to the PREREG case so the gate is explicit" >&2; exit 1 ;;
esac

# `tmux new-window "cmd"` runs cmd WITHOUT a login shell, so ~/.bashrc never runs and
# LD_LIBRARY_PATH is lost. On this host that variable pins the userspace NVIDIA libraries to the
# version matching the LOADED kernel module, while the system default has moved on. Without it every
# shard dies instantly on `cudaGetDeviceCount() ... Error 803: system has unsupported display
# driver / cuda driver combination`, which reads like a broken driver and is not: the identical
# command works from any interactive shell. A failed shard also LOOKS alive from outside, because
# its tmux window drops to `exec bash` -- so --status counts rows, never windows.
ENV_PREFIX="LD_LIBRARY_PATH='${LD_LIBRARY_PATH:-}'"

# Seeds come from the config itself, so the shard list cannot drift from what will run.
read -r -a SEEDS <<<"$($PYRUN -c "import yaml; print(' '.join(str(s) for s in yaml.safe_load(open('$CFG'))['seeds']))")"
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
  for sd in "${SEEDS[@]}"; do
    f="$SHARDS/seed${sd}/${NAME}.jsonl"
    n=$([[ -f "$f" ]] && wc -l < "$f" || echo 0); tot=$((tot + n))
    alive=$(pgrep -f "${NAME}.yaml --seeds $sd" >/dev/null && echo running || echo "not running")
    last=$([[ -f "$SHARDS/seed${sd}/run.log" ]] && date -r "$SHARDS/seed${sd}/run.log" +%H:%M:%S || echo "-")
    printf "  seed%-3s %6d rows  %-11s last write %s\n" "$sd" "$n" "$alive" "$last"
  done
  # Plain if/else rather than a ternary: this host's awk rejects `T>0?x:y` inside printf args.
  awk -v t="$tot" -v T="$TARGET" 'BEGIN{p=0; if (T>0) p=100*t/T; printf "  total %d/%d (%.1f%%)\n", t, T, p}'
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
  echo "  gate FIRST:  $PYRUN scripts/training_health.py results/${NAME}"
  echo "  then:        $PYRUN scripts/max_gain.py $MAIN --top 15"
  exit 0
fi

# ---- start -------------------------------------------------------------------------------------
# The config must be on the record before the run it describes -- commit the grid you are about to
# run, so a later reader cannot wonder whether it was edited mid-flight.
if ! git diff --quiet -- "$CFG"; then
  echo "REFUSING TO RUN: $CFG has uncommitted changes -- commit the grid you are about to run." >&2
  exit 1
fi
if [[ -n "$PREREG" ]]; then
  if ! git ls-files --error-unmatch "$PREREG" >/dev/null 2>&1; then
    echo "REFUSING TO RUN: $PREREG is not committed." >&2
    exit 1
  fi
  if ! git diff --quiet -- "$PREREG"; then
    echo "REFUSING TO RUN: $PREREG has uncommitted changes." >&2
    exit 1
  fi
fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "session '$SESSION' already exists -- attach with: tmux attach -t $SESSION" >&2
  exit 1
fi

nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader
echo "$NAME: ${#SEEDS[@]} seed shards, $TARGET rows expected"

i=0; first=1
for sd in "${SEEDS[@]}"; do
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"; i=$((i + 1))
  dir="$SHARDS/seed${sd}"; mkdir -p "$dir"
  cmd="$ENV_PREFIX CUDA_VISIBLE_DEVICES=$gpu $RUN sun $CFG --seeds $sd --results-dir $dir \
       2>&1 | tee -a $dir/run.log; \
       echo \"[exit \$?] \$(date -u +%FT%TZ)\" >> $dir/run.log; exec bash"
  if [[ $first -eq 1 ]]; then
    tmux new-session -d -s "$SESSION" -n "seed${sd}" "$cmd"; first=0
  else
    tmux new-window -t "$SESSION" -n "seed${sd}" "$cmd"
  fi
  echo "  seed$sd -> GPU $gpu, $dir"
  # A short stagger so the shards do not all load data and hit the UMAP cache at once.
  sleep 20
done

echo "started '$SESSION' -- it survives closing this terminal"
echo "  status:  ./scripts/exploratory/run_dmpnn_arch.sh $NAME --status"
echo "  merge:   ./scripts/exploratory/run_dmpnn_arch.sh $NAME --merge   (when complete)"
