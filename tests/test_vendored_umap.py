"""The UMAP labels behind the paper's folds ship with the repository.

A UMAP embedding is not reproducible across library versions, so a clone that re-embedded would
measure on different folds from the ones every deposited record carries in `test_fold_sha`. The
labels are vendored in `data/umap_labels/` and read on a cache miss instead.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from auxalign.data import splits as S
from auxalign.data.paper_folds import PAPER_ENDPOINTS, PAPER_SEEDS


@pytest.mark.unit
def test_one_stamped_label_file_per_paper_umap_fold():
    files = sorted(f for f in os.listdir(S.VENDORED_UMAP_DIR) if f.endswith(".npz"))
    assert len(files) == len(PAPER_ENDPOINTS) * len(PAPER_SEEDS)
    for f in files:
        d = np.load(os.path.join(S.VENDORED_UMAP_DIR, f))
        # Unstamped labels would be accepted under ANY toolchain (`_load_umap_labels` stamps them
        # with the current one), which is exactly the silent substitution the stamp exists to stop.
        assert {"labels", "toolchain", "x_sha"} <= set(d.files), f


@pytest.mark.unit
def test_a_cache_miss_reads_the_vendored_labels_instead_of_embedding(tmp_path, monkeypatch):
    cache, vendored = tmp_path / "cache", tmp_path / "vendored"
    cache.mkdir()
    vendored.mkdir()
    monkeypatch.setattr(S, "CACHE_DIR", str(cache))
    monkeypatch.setattr(S, "VENDORED_UMAP_DIR", str(vendored))

    smiles = [f"C{'C' * i}O" for i in range(12)]
    X = np.random.default_rng(0).integers(0, 2, size=(12, 16)).astype(np.float32)
    x_sha = S.hashlib.sha256(np.ascontiguousarray(X).tobytes()).hexdigest()
    # Labels no embedding would produce, so reading them back proves UMAP never ran.
    planted = np.arange(12) % 5
    key = S._umap_key(smiles, 3, 5)
    S._save_umap_labels(str(vendored / f"umap_{key}.npz"), planted, S._umap_toolchain(), x_sha)

    got = S.umap_labels(X, smiles, seed=3, n_clusters=5)

    assert np.array_equal(got, planted)
    assert (cache / f"umap_{key}.npz").exists()


@pytest.mark.unit
def test_vendored_labels_for_another_matrix_are_refused(tmp_path, monkeypatch):
    cache, vendored = tmp_path / "cache", tmp_path / "vendored"
    cache.mkdir()
    vendored.mkdir()
    monkeypatch.setattr(S, "CACHE_DIR", str(cache))
    monkeypatch.setattr(S, "VENDORED_UMAP_DIR", str(vendored))

    smiles = [f"C{'C' * i}O" for i in range(12)]
    X = np.zeros((12, 16), dtype=np.float32)
    key = S._umap_key(smiles, 0, 5)
    S._save_umap_labels(
        str(vendored / f"umap_{key}.npz"), np.zeros(12, int), S._umap_toolchain(), "not-this-matrix"
    )
    with pytest.raises(RuntimeError, match="different input matrix"):
        S.umap_labels(X, smiles, seed=0, n_clusters=5)
