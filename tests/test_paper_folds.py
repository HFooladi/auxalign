"""The 135 folds the paper reports, checked against their committed pins.

`tests/test_curation.py::test_no_train_test_structure_leak_under_random_split` covers one split at
one seed on five endpoints. The paper reports nine endpoints x three splits x five seeds, and a
shifted split is where a leak would matter most, so the leakage and identity checks run on all of
them here. The pin (`auxalign/data/paper_folds.json`) was written from the deposited folds, so a
pass means the loader in this checkout reproduces the folds the paper's numbers were measured on.
"""

from __future__ import annotations

import pytest

from auxalign.data.paper_folds import (
    FOLDS,
    PAPER_CURATION,
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    fold_pin,
    load_pins,
)

CELLS = [(e, s, sd) for e in PAPER_ENDPOINTS for s in PAPER_SPLITS for sd in PAPER_SEEDS]


@pytest.mark.unit
def test_the_pin_covers_exactly_the_paper_folds():
    pins = load_pins()
    assert set(pins) == {fold_id(*c) for c in CELLS}
    for fid, p in pins.items():
        # 80/10/10 on the molecule count. Grouped splits (scaffold, umap) hit it only up to a
        # group, so only the total is exact; the per-fold counts are pinned as they are.
        assert all(p[f"n_{w}"] > 0 for w in FOLDS), fid
        assert len({p[f"sha_{w}"] for w in FOLDS}) == 3, f"{fid}: two folds share a digest"


@pytest.mark.unit
def test_the_fold_size_is_the_same_molecule_count_on_every_split_and_seed():
    """Curation decides the molecule set; the split only partitions it."""
    pins = load_pins()
    for e in PAPER_ENDPOINTS:
        totals = {sum(pins[fold_id(e, s, sd)][f"n_{w}"] for w in FOLDS) for s, sd in _ss()}
        assert len(totals) == 1, f"{e}: molecule count varies across folds: {totals}"


def _ss():
    return [(s, sd) for s in PAPER_SPLITS for sd in PAPER_SEEDS]


@pytest.mark.slow
@pytest.mark.parametrize("endpoint,split,seed", CELLS, ids=[fold_id(*c) for c in CELLS])
def test_paper_fold_matches_its_pin_and_does_not_leak(endpoint, split, seed):
    from auxalign.data.loaders import load_endpoint

    ep = load_endpoint(endpoint, split=split, seed=seed, curation=PAPER_CURATION)

    assert len(set(ep.smiles)) == len(ep.smiles), "duplicate structures survived curation"
    folds = {w: {ep.smiles[int(i)] for i in ep.idx(w)} for w in FOLDS}
    for w in FOLDS:
        assert len(folds[w]) == len(ep.idx(w)), f"duplicate index in {w}"
    assert not folds["train"] & folds["test"], "train/test structure overlap"
    assert not folds["train"] & folds["val"], "train/val structure overlap"
    assert not folds["val"] & folds["test"], "val/test structure overlap"
    assert sum(len(f) for f in folds.values()) == len(ep.smiles), "a molecule is in no fold"

    assert fold_pin(ep) == load_pins()[fold_id(endpoint, split, seed)]
