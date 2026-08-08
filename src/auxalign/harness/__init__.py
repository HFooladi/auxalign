"""Experiment harness: resumable checkpointing, the record schema, and result aggregation."""

from .checkpoint import Checkpoint
from .paths import REPO_ROOT, RESULTS_DIR, results_path
from .records import DIM_FIELDS, KEY_FIELDS, MEASURE_FIELDS, alignment_record
from .results import load_records, load_results, to_frame
from .summarize import (
    aggregate,
    format_ladder,
    format_tier_summary,
    ladder_table,
    skipped_summary,
    tier_summary,
)

__all__ = [
    "Checkpoint",
    "RESULTS_DIR",
    "REPO_ROOT",
    "results_path",
    "alignment_record",
    "KEY_FIELDS",
    "DIM_FIELDS",
    "MEASURE_FIELDS",
    "load_records",
    "load_results",
    "to_frame",
    "aggregate",
    "ladder_table",
    "format_ladder",
    "skipped_summary",
    "tier_summary",
    "format_tier_summary",
]
