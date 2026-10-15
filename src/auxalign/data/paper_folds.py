"""The datasets and folds the paper reports, pinned by content.

The paper's MLP results rest on nine endpoints x three splits x five seeds = 135 folds. This module
names them once (`scripts/prepare_deposit.py`, the fold tests and `docs/16_paper_data.md` all read
it) and pins each fold's size and the SHA-256 of its sorted SMILES (`Endpoint.fold_sha`) in
`paper_folds.json`, committed next to it.

Why a committed pin and not just the deposit: `deposit/` is gitignored and built on demand, so a
clone has nothing to check its splits against. Random and scaffold folds are exact functions of the
checksummed raw files and the seed; the UMAP folds depend on the embedding library's numerics
(`splits._umap_toolchain`). The pin is what turns "the splits are reproducible" from a claim into a
test (`tests/test_paper_folds.py`), and it is the same digest every result row written since
2026-10-15 carries as `test_fold_sha`.

The pin was written from the deposit built 2026-10-05 at `9157a97` -- the folds the paper runs
were measured on -- not from a fresh load, so a regression in the loader shows up as a mismatch
rather than being baked into the pin.
"""

from __future__ import annotations

import json
import os

# Ordered as in the paper: the five TDC/MoleculeNet endpoints of docs/13, then the four Biogen
# endpoints of docs/14. ESOL (96.6% inside AqSolDB) and the two Biogen plasma-protein-binding
# columns (~17-molecule test folds) are excluded; docs/16 gives the reasons.
PAPER_MAIN_ENDPOINTS = ["aqsoldb", "lipophilicity", "caco2_wang", "ld50_zhu", "clearance_microsome"]
PAPER_ADME_ENDPOINTS = ["hlm_fang", "rlm_fang", "solubility_fang", "mdr1_er_fang"]
PAPER_ENDPOINTS = PAPER_MAIN_ENDPOINTS + PAPER_ADME_ENDPOINTS
PAPER_SPLITS = ["random", "scaffold", "umap"]
PAPER_SEEDS = [0, 1, 2, 3, 4]
PAPER_CURATION = "v1"

PIN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper_folds.json")
FOLDS = ("train", "val", "test")


def fold_id(endpoint: str, split: str, seed: int) -> str:
    return f"{endpoint}_{split}_seed{seed}"


def sha_of_smiles(smiles) -> str:
    """The `Endpoint.fold_sha` digest, computed from a SMILES list (e.g. a deposited fold)."""
    import hashlib

    return hashlib.sha256("\n".join(sorted(smiles)).encode()).hexdigest()


def fold_pin(ep) -> dict:
    """What is pinned about one loaded fold: per-fold size and content digest."""
    out = {}
    for which in FOLDS:
        out[f"n_{which}"] = len(ep.idx(which))
        out[f"sha_{which}"] = ep.fold_sha(which)
    return out


def load_pins() -> dict:
    with open(PIN_PATH) as fh:
        return json.load(fh)
