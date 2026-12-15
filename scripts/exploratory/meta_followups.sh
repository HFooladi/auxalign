#!/usr/bin/env bash
# ONE COMMAND to read the three follow-up arms: merge, gate, score.
#
#   ./scripts/exploratory/meta_followups.sh            # merge + gate + score
#   ./scripts/exploratory/meta_followups.sh --status   # just progress, while they run
#
# Merge is idempotent (append-only JSONL with a dedup key), so running this on a PARTIAL sweep is
# safe and gives partial numbers -- and running it again after the shards finish picks up the rest.
# The gate runs BEFORE any TTT number is printed, as CLAUDE.md requires for new trunks.
set -uo pipefail
cd "$(dirname "$0")/../.."
RUN="${RUN:-uv run auxalign}"
PYRUN="${PYRUN:-uv run python}"
NAMES=(meta_endpoints meta_lam_curve meta_fresh_seeds meta_endpoints_lam1 meta_k1_lam1 meta_k4_lam1 meta_lam_curve_hlm meta_transport meta_lam_edge)

if [[ "${1:-}" == "--status" ]]; then
  for n in "${NAMES[@]}"; do
    echo "=== $n ==="
    ./scripts/exploratory/run_dmpnn_arch.sh "$n" --status
  done
  exit 0
fi

for n in "${NAMES[@]}"; do
  echo "################ $n ################"
  ./scripts/exploratory/run_dmpnn_arch.sh "$n" --merge || echo "  (merge reported a problem for $n)"
  echo
  echo "---- gate (CLAUDE.md: before any TTT number is read) ----"
  $PYRUN scripts/training_health.py "results/$n" || echo "  (gate failed to run for $n)"
  echo
done

echo "################ docs/21 section 11: the six pre-registered predictions ################"
$PYRUN scripts/exploratory/meta_followups.py
