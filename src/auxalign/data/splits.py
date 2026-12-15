# Ported from ../focalign/focalign/data.py (random/scaffold/umap) and
# ../MolTTT/molttt/utils/splitting.py (property split, group split, LOGO) @ 2026-08-02.
# Divergences: MolTTT's Dataset/Subset classes are dropped — every splitter here is index-based, so
# they compose. PropertyBasedSplit is re-expressed as property_split(values, ...) and specialized
# into mw_split / logp_split.
"""Train/val/test splitters, all deterministic and index-based.

Five shift axes, from no shift to strong: ``random`` (the ID control), ``scaffold``, ``umap``,
``mw``, ``logp``. A split is a recorded experiment axis — the hypothesis is about how alignment
*varies* with shift, so a result on one split says nothing on its own.
"""

from __future__ import annotations

import hashlib
import os
import shutil

import numpy as np

from ..harness.paths import REPO_ROOT
from .featurize import CACHE_DIR, murcko_scaffold

# The UMAP cluster labels behind the paper's folds (nine endpoints x five seeds), git-tracked like
# data/raw/. Written by this module on the reference host; see data/umap_labels/README.md.
VENDORED_UMAP_DIR = os.path.join(REPO_ROOT, "data", "umap_labels")

Frac = tuple[float, float, float]
DEFAULT_FRAC: Frac = (0.8, 0.1, 0.1)


# The packages whose numerics decide a UMAP embedding. The cache key is content + seed +
# hyperparameters only, so before 2026-10-15 a toolchain upgrade would silently keep serving labels
# computed under the old one, and a fresh machine would compute different ones -- with nothing on
# disk to say which happened. The labels are therefore stamped with the toolchain and a hash of the
# embedded matrix, and a mismatch on load is an error rather than a recompute: the realized folds
# are deposited (scripts/prepare_deposit.py) and are the authority, so silently replacing them with
# a new embedding would detach every result from the folds it was measured on.
_UMAP_PACKAGES = ("umap-learn", "pynndescent", "numba", "scikit-learn", "numpy")


def _umap_toolchain() -> str:
    from importlib.metadata import version

    return ";".join(f"{p}=={version(p)}" for p in _UMAP_PACKAGES)


def _save_umap_labels(path: str, labels: np.ndarray, toolchain: str, x_sha: str) -> None:
    # Atomic write. NB: the temp name must end in .npz, else np.savez appends the suffix and
    # os.replace looks for a file that does not exist (a real bug focalign hit).
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, labels=labels, toolchain=np.array(toolchain), x_sha=np.array(x_sha))
    os.replace(tmp, path)


def _load_umap_labels(path: str, toolchain: str, x_sha: str) -> np.ndarray:
    d = np.load(path)
    labels = d["labels"]
    if "toolchain" not in d:
        # Written before the stamp existed. Every such file on the reference host was produced
        # under the uv.lock pinned since 2026-08-10 and the Morgan matrix (make_split always passes
        # it), so stamping it with the current values records what was true. A host whose
        # toolchain differs from the lock gets the deposited folds instead, not a stamp.
        _save_umap_labels(path, labels, toolchain, x_sha)
        return labels
    stored_tc, stored_x = str(d["toolchain"]), str(d["x_sha"])
    if stored_x != x_sha:
        raise RuntimeError(
            f"{path}: UMAP labels were computed on a different input matrix "
            f"(x_sha {stored_x[:12]} != {x_sha[:12]}); the split is not the one on disk"
        )
    if stored_tc != toolchain:
        raise RuntimeError(
            f"{path}: UMAP labels were computed under {stored_tc}, this environment is "
            f"{toolchain}. A UMAP embedding is not reproducible across these versions; use the "
            "deposited folds or restore the locked environment (uv sync), never a silent recompute"
        )
    return labels


def _grouped_assign(groups: list[list[int]], n: int, frac: Frac, seed: int):
    """Assign whole groups to folds, largest first, so train holds the common chemistry.

    Largest-first is the MoleculeNet scaffold-split protocol: train gets the dense core of chemical
    space and val/test the rarer, more outlying groups. `seed` only perturbs tie-breaking among
    equal-size groups, so the split is reproducible but not identical across seeds.

    **Each group goes to whichever fold is furthest short of its quota**, rather than filling train,
    then val, then dumping the remainder in test. The sequential form (focalign's, and what this
    was) overshoots each quota by up to one group, and the *last* fold absorbs every overshoot. That
    is invisible with thousands of singleton scaffolds and fatal with a handful of large clusters:
    on AqSolDB's UMAP split — 11 clusters of ~1000 — it produced train 8743 / val 1233 / **test 4**
    against quotas of 7984 / 998 / 998. A 4-molecule test fold is not a split.

    Filling the largest deficit keeps the intent (train's quota is 8x val's, so it still absorbs the
    big central clusters first) while bounding each fold's error by one group instead of piling it
    all onto test.
    """
    ordered = sorted(
        groups,
        key=lambda g: (len(g), hashlib.md5(f"{seed}|{g[0]}".encode()).digest()),
        reverse=True,
    )
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    quotas = (n_tr, n_va, n - n_tr - n_va)
    folds: list[list[int]] = [[], [], []]
    for g in ordered:
        deficits = [q - len(f) for q, f in zip(quotas, folds, strict=True)]
        folds[int(np.argmax(deficits))] += g
    return tuple(np.asarray(f, dtype=int) for f in folds)


def random_split(n: int, frac: Frac = DEFAULT_FRAC, seed: int = 0):
    """Uniform random split — the in-distribution control arm."""
    idx = np.random.default_rng(seed).permutation(n)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    return idx[:n_tr], idx[n_tr : n_tr + n_va], idx[n_tr + n_va :]


def scaffold_split(smiles_list, frac: Frac = DEFAULT_FRAC, seed: int = 0):
    """Bemis-Murcko scaffold split: a whole scaffold group never spans two folds."""
    groups: dict[str, list[int]] = {}
    for i, smi in enumerate(smiles_list):
        groups.setdefault(murcko_scaffold(smi), []).append(i)
    return _grouped_assign(list(groups.values()), len(smiles_list), frac, seed)


def _umap_key(smiles_list, seed: int, n_clusters: int) -> str:
    """The cache key of one UMAP labelling: content + seed + hyperparameters."""
    content = hashlib.md5("\x01".join(smiles_list).encode()).hexdigest()[:8]
    return hashlib.md5(f"umap|{content}|s{seed}|c{n_clusters}|nn100|md0.1".encode()).hexdigest()[
        :12
    ]


def umap_labels(X: np.ndarray, smiles_list, seed: int = 0, n_clusters: int = 10) -> np.ndarray:
    """The UMAP cluster label per molecule -- the grouping `umap_split` then assigns to folds.

    Split out of `umap_split` so an analysis can ask what the groups ARE without also asking how
    they were dealt into folds. `stats.invariance` needs exactly that: its null re-randomizes the
    assignment of these same clusters, so it must read the identical labels rather than recompute
    a cache key and risk reading a different embedding.

    UMAP is slow, so the labels are cached keyed on content + seed + hyperparameters.
    """
    key = _umap_key(smiles_list, seed, n_clusters)
    path = os.path.join(CACHE_DIR, f"umap_{key}.npz")
    if not os.path.exists(path):
        # A clone has no cache. For the paper's 45 UMAP folds the labels are vendored, so the folds
        # the results were measured on are read rather than re-embedded -- a UMAP fit is only
        # reproducible under the locked toolchain, and `_load_umap_labels` below refuses any other.
        vendored = os.path.join(VENDORED_UMAP_DIR, f"umap_{key}.npz")
        if os.path.exists(vendored):
            shutil.copyfile(vendored, path)
    toolchain = _umap_toolchain()
    x_sha = hashlib.sha256(np.ascontiguousarray(X, dtype=np.float32).tobytes()).hexdigest()
    if os.path.exists(path):
        labels = _load_umap_labels(path, toolchain, x_sha)
    else:
        from sklearn.cluster import AgglomerativeClustering
        from umap import UMAP

        n = len(X)
        emb = UMAP(
            n_components=2,
            n_neighbors=min(100, n - 1),
            min_dist=0.1,
            metric="jaccard",
            random_state=seed,
        ).fit_transform(X)

        # UMAP returns non-finite coordinates for points that land in a disconnected component of
        # the k-NN graph. On AqSolDB four molecules have a single Morgan bit set, which under Jaccard
        # puts them at near-maximal distance from everything; their initialization comes back NaN and
        # AgglomerativeClustering then refuses the entire matrix.
        #
        # They get their own cluster rather than being imputed or dropped. Imputing would place
        # structurally unique molecules in the middle of chemical space, which is the opposite of
        # true; dropping would silently shrink the dataset. As a tiny group they land in the held-out
        # end under largest-first assignment — which is where the most unusual molecules belong in an
        # OOD split anyway.
        finite = np.isfinite(emb).all(axis=1)
        n_ok = int(finite.sum())
        if n_ok < 2:
            raise ValueError(
                f"umap_split: only {n_ok} of {n} molecules got a finite embedding; this "
                "fingerprint matrix is too degenerate for a UMAP split"
            )
        labels = np.full(n, -1, dtype=int)
        labels[finite] = AgglomerativeClustering(
            n_clusters=min(n_clusters, n_ok), linkage="ward"
        ).fit_predict(emb[finite])
        if n_ok < n:
            labels[~finite] = labels.max() + 1

        _save_umap_labels(path, labels, toolchain, x_sha)

    return labels


def umap_split(
    X: np.ndarray, smiles_list, frac: Frac = DEFAULT_FRAC, seed: int = 0, n_clusters: int = 10
):
    """Strong-OOD split: UMAP-embed ECFP, cluster, hold out whole clusters (ALineMol-style).

    Produces a markedly larger train-test shift than a scaffold split.
    """
    labels = umap_labels(X, smiles_list, seed=seed, n_clusters=n_clusters)
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        groups.setdefault(int(c), []).append(i)
    return _grouped_assign(list(groups.values()), len(X), frac, seed)


def property_split(values, frac: Frac = DEFAULT_FRAC, from_high: bool = True):
    """Split on a continuous molecular property, extremes held out.

    Sorting by the property and cutting sends the *extreme* end to test, which is a covariate shift
    with a known direction — unlike scaffold/umap, where the direction is whatever the clustering
    found. That makes it the split where a systematic trunk bias (and hence a nonzero ``rho_sign``)
    is most likely to be visible, so it is the Phase-0 gate's split.
    """
    v = np.asarray(values, dtype=np.float64)
    order = np.argsort(v)
    if from_high:
        order = order[::-1]  # highest values last -> they land in test
    n = len(v)
    n_tr, n_va = int(frac[0] * n), int(frac[1] * n)
    return order[:n_tr].copy(), order[n_tr : n_tr + n_va].copy(), order[n_tr + n_va :].copy()


def _rdkit_scalar(smiles_list, fn):
    from rdkit import Chem

    out = np.zeros(len(smiles_list), dtype=np.float64)
    for i, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s)
        out[i] = np.nan if mol is None else float(fn(mol))
    # An unparseable molecule cannot be ordered; park it at the ID end rather than the held-out tail.
    out[~np.isfinite(out)] = np.nanmin(out) if np.isfinite(out).any() else 0.0
    return out


def mw_split(smiles_list, frac: Frac = DEFAULT_FRAC, seed: int = 0):
    """Molecular-weight split: the heaviest molecules are held out."""
    from rdkit.Chem import Descriptors

    return property_split(_rdkit_scalar(smiles_list, Descriptors.ExactMolWt), frac, from_high=True)


def logp_split(smiles_list, frac: Frac = DEFAULT_FRAC, seed: int = 0):
    """Crippen cLogP split: the most lipophilic molecules are held out.

    A second property axis, because MW and cLogP shift different things — and because for a
    solubility endpoint cLogP is the dominant descriptor, making this the most adversarial split
    for a cLogP-predicting aux task.
    """
    from rdkit.Chem import Crippen

    return property_split(_rdkit_scalar(smiles_list, Crippen.MolLogP), frac, from_high=True)


def group_split(groups, held_out, frac_val: float = 0.1, seed: int = 0):
    """Leave-one-group-out: rows whose group is in ``held_out`` become test.

    The remainder is randomly split into train/val. This is the LOAO primitive MolTTT's assay study
    is built on, kept here so an assay-shift arm can be added without re-deriving it.
    """
    groups = np.asarray(groups)
    held = set(np.atleast_1d(held_out).tolist())
    test = np.flatnonzero(np.isin(groups, list(held)))
    pool = np.flatnonzero(~np.isin(groups, list(held)))
    pool = np.random.default_rng(seed).permutation(pool)
    n_va = int(frac_val * len(pool))
    return pool[n_va:], pool[:n_va], test


def eligible_groups(groups, min_size: int = 20, max_frac: float = 0.4):
    """Groups big enough to be a meaningful held-out fold but not so big they gut the train pool."""
    groups = np.asarray(groups)
    uniq, counts = np.unique(groups, return_counts=True)
    n = len(groups)
    return [g for g, c in zip(uniq, counts, strict=True) if c >= min_size and c <= max_frac * n]


SPLITTERS = ("random", "scaffold", "umap", "mw", "logp")


def make_split(kind: str, *, X=None, smiles=None, n=None, frac: Frac = DEFAULT_FRAC, seed: int = 0):
    """Dispatch to a splitter by name. Returns ``(train_idx, val_idx, test_idx)``."""
    if kind == "random":
        return random_split(len(smiles) if n is None else n, frac, seed)
    if kind == "scaffold":
        return scaffold_split(smiles, frac, seed)
    if kind == "umap":
        return umap_split(X, smiles, frac, seed)
    if kind == "mw":
        return mw_split(smiles, frac, seed)
    if kind == "logp":
        return logp_split(smiles, frac, seed)
    raise ValueError(f"unknown split {kind!r}; have {SPLITTERS}")
