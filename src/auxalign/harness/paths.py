# Ported from ../focalign/focalign/harness/paths.py @ 2026-08-02.
"""Canonical output locations, defined once so runner, CLI and analyzers agree."""

from __future__ import annotations

import os

# This file is src/auxalign/harness/paths.py -> repo root is four levels up.
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")


def results_path(name: str) -> str:
    """Absolute path to `name` under the repo `results/` directory, creating the directory."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    return os.path.join(RESULTS_DIR, name)
