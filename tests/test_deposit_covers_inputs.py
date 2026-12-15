"""The data deposit must contain every file the paper's artifacts are built from.

`scripts/paper_journal/build_artifacts.py::INPUTS` is what the builder reads;
`scripts/prepare_deposit.py::RECORDS` is what gets uploaded. They are two hand-kept lists in two
scripts, and until 2026-12-15 nothing compared them: nine inputs were missing from the deposit, so
a reader holding the archive could not have run `make artifacts`.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.unit
def test_every_builder_input_is_deposited():
    builder = _load("build_artifacts", SCRIPTS / "paper_journal" / "build_artifacts.py")
    deposit = _load("prepare_deposit", SCRIPTS / "prepare_deposit.py")
    read = {p.name for p in builder.INPUTS}
    shipped = {Path(rel).name for rel, _ in deposit.RECORDS}
    assert not read - shipped, f"read by the builder but not deposited: {sorted(read - shipped)}"


@pytest.mark.unit
def test_the_deposit_names_each_file_once():
    deposit = _load("prepare_deposit", SCRIPTS / "prepare_deposit.py")
    names = [Path(rel).name for rel, _ in deposit.RECORDS]
    assert len(names) == len(set(names))
