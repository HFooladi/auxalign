# Ported from ../focalign/focalign/harness/results.py @ 2026-08-02.
"""Reading side of the harness: load `results/*` back into records or a DataFrame.

Writing is centralized (`Checkpoint`); reading was not, in focalign — every analyzer reopened the
file and re-derived rows by hand. Both on-disk shapes are handled here so analyzers never parse.
"""

from __future__ import annotations

import glob as _glob
import json
import os

from .paths import RESULTS_DIR


def _parse(text: str) -> list[dict]:
    """Parse a results file, detecting JSONL vs a single JSON document **by content**.

    Not by extension: this repo routinely writes `<name>.jsonl.bak` when invalidating cells, and an
    extension check sends that down the single-document branch, where `json.load` dies on line 2.
    Sniffing costs one parse attempt and makes every artifact the repo produces readable.

    Line-by-line parsing tolerates a truncated final line, matching `Checkpoint`'s own read path —
    an analyzer must not crash on a sweep that is still running.
    """
    text = text.strip()
    if not text:
        return []
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        out = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # truncated final line from a hard kill
        return out
    recs = payload.get("records", payload) if isinstance(payload, dict) else payload
    return list(recs) if isinstance(recs, list) else [recs]


def load_records(path_or_glob: str) -> list[dict]:
    """Load records from a JSONL checkpoint, a JSON dump, or a glob over either."""
    paths = sorted(_glob.glob(path_or_glob)) if _glob.has_magic(path_or_glob) else [path_or_glob]
    records: list[dict] = []
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path) as f:
            records.extend(_parse(f.read()))
    return records


def to_frame(records: list[dict]):
    """Records -> pandas DataFrame (one row per record)."""
    import pandas as pd

    return pd.DataFrame(records)


def load_results(name: str, *, results_dir: str = RESULTS_DIR, ext: str = "jsonl"):
    """Convenience: DataFrame for `{results_dir}/{name}.{ext}`."""
    return to_frame(load_records(os.path.join(results_dir, f"{name}.{ext}")))
