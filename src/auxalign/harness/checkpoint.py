# Ported verbatim (behaviour) from ../focalign/focalign/harness/checkpoint.py @ 2026-08-02.
"""Resumable JSONL run-log.

A sweep writes one JSON object per completed cell to an append-only `.jsonl`, flushed and fsynced so
a hard kill loses at most the final half-written line. On restart it reloads the file, skips cells
whose key is already present, and continues. A completed sweep re-run appends **zero** lines — that
idempotency is what makes an interrupted overnight run safe to just restart.

The only thing that varies per sweep is the dedup *key*: the record fields identifying a cell. It is
passed as `key_fields` so the on-disk semantics are explicit and stable. **The record schema and the
key tuple are an invariant of an in-flight sweep** — renaming or reordering them orphans every row
already written.
"""

from __future__ import annotations

import json
import os


class Checkpoint:
    """Append-only JSONL run-log with resume support."""

    def __init__(self, path: str, key_fields: list[str]):
        self.path = path
        self.key_fields = list(key_fields)
        self.records: list[dict] = []
        self._done: set[tuple] = set()
        self._load()

    def _key(self, r: dict) -> tuple:
        return tuple(r[f] for f in self.key_fields)

    def _load(self) -> None:
        if not os.path.exists(self.path):
            return
        with open(self.path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # tolerate a half-written final line from a hard kill
                self.records.append(r)
                self._done.add(self._key(r))

    @property
    def done(self) -> set[tuple]:
        """Completed key-tuples (read-only view of resume state)."""
        return self._done

    def has(self, *key) -> bool:
        """True if a cell with this key-tuple is already recorded."""
        return tuple(key) in self._done

    def append(self, rec: dict) -> None:
        """Persist one completed cell (flush+fsync) and register it in memory.

        The dedup key is derived from the record actually written, so the in-memory `done` set can
        never drift from the file.
        """
        os.makedirs(os.path.dirname(os.path.abspath(self.path)) or ".", exist_ok=True)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records.append(rec)
        self._done.add(self._key(rec))
