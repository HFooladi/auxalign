# UMAP cluster labels for the paper's folds

One file per (endpoint, seed): the cluster label of every curated molecule under the UMAP split,
for the nine paper endpoints at seeds 0 to 4. `auxalign.data.splits.umap_labels` copies a file from
here into `.cache/` when the cache has none, so a clone reads the folds the paper's results were
measured on instead of fitting a new embedding.

They are vendored because a UMAP embedding is not reproducible across library versions. Each file
records the toolchain it was computed under and a hash of the fingerprint matrix it embedded, and
the loader refuses a mismatch on either rather than recomputing. Under the locked environment
(`uv sync`) both match. The resulting train/validation/test assignments are pinned by content in
`src/auxalign/data/paper_folds.json` and checked by

    uv run pytest tests/test_paper_folds.py -m slow

File names are the cache keys (a hash of the SMILES list, the seed and the UMAP hyperparameters).
Never edit these files.
