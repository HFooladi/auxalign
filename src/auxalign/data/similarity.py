# Ported from ../MolTTT/molttt/utils/similarity.py and ../focalign/focalign/metrics_distance.py
# @ 2026-08-02. Divergences: the two repos' bin edges are unified on focalign's SIM_EDGES; MolTTT's
# merge-undersized-bins logic is kept because thin far-OOD bins are the norm here, not the exception.
"""Distance-to-train on the chemical-similarity axis, and binning of a test fold by it.

Every alignment number in this repo is reported per similarity bin as well as per split, because
the hypothesis under test (`rho_sign` grows with shift) is a statement about that axis.
"""

from __future__ import annotations

import numpy as np

# Mean top-k Tanimoto to train. Bin 0 is the far-OOD tail, the last bin is near-ID.
# Right edge is 1.01 so a perfect 1.0 match lands inside the last bin rather than out of range.
SIM_EDGES = (0.0, 0.15, 0.25, 0.35, 0.50, 1.01)


def morgan_bits(smiles_list, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """0/1 Morgan fingerprint matrix, shape (n, n_bits), float64.

    float64 on purpose: :func:`tanimoto_matrix` forms an (n_test, n_train) product, and in float32
    the accumulated rounding on a 2048-bit dot product is large enough to reorder near-ties in the
    top-k selection. MolTTT carries the same warning.
    """
    from .featurize import smiles_to_fp

    out = []
    for s in smiles_list:
        fp = smiles_to_fp(s, radius=radius, n_bits=n_bits)
        out.append(np.zeros(n_bits, dtype=np.float64) if fp is None else fp.astype(np.float64))
    return np.stack(out)


def tanimoto_matrix(test_fps: np.ndarray, train_fps: np.ndarray) -> np.ndarray:
    """Pairwise Tanimoto, shape (n_test, n_train).

    ``T(a,b) = |a∩b| / (|a| + |b| − |a∩b|)`` computed as a dense product; fine up to a few tens of
    thousands of molecules per side, which is the regime here.
    """
    a = np.asarray(test_fps, dtype=np.float64)
    b = np.asarray(train_fps, dtype=np.float64)
    inter = a @ b.T
    na = a.sum(axis=1, keepdims=True)
    nb = b.sum(axis=1, keepdims=True).T
    union = na + nb - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def mean_topk_tanimoto(
    test_fps: np.ndarray, train_fps: np.ndarray, k: int = 5, *, exclude_self: bool = False
) -> np.ndarray:
    """Mean Tanimoto from each test molecule to its k nearest training neighbours.

    The covariate-distance proxy used throughout MolTTT (there as ``1 − this``). Higher = closer to
    train = less shifted.

    ``exclude_self`` is for the one case where the two arguments are the *same* set: scoring the
    train fold against itself. Every molecule is then its own nearest neighbour at Tanimoto 1.0, so
    the mean top-k comes back inflated by roughly ``(1 − typical)/k`` — measured at +0.12 on Caco-2
    and +0.11 on AqSolDB, which is the difference between "the train fold sits at 0.63" and "it sits
    at 0.50". It defaults to False because the test-against-train call, which is every other call in
    this repo, has no self-match to remove and must stay bit-identical.
    """
    tan = tanimoto_matrix(test_fps, train_fps)
    n_ref = train_fps.shape[0]
    if exclude_self:
        if tan.shape[0] != n_ref:
            raise ValueError(
                f"exclude_self needs a square comparison; got {tan.shape[0]} vs {n_ref} molecules"
            )
        # -1 rather than 0: a masked entry must lose to every real Tanimoto, and 0.0 is a value a
        # genuine pair can take (disjoint fingerprints), which would let it survive into the top-k
        # on a fold where nothing resembles anything.
        np.fill_diagonal(tan, -1.0)
        n_ref -= 1
    k_eff = min(k, n_ref)
    if k_eff <= 0:
        return np.zeros(tan.shape[0])
    idx = np.argpartition(-tan, kth=k_eff - 1, axis=1)[:, :k_eff]
    return np.take_along_axis(tan, idx, axis=1).mean(axis=1)


def sim_to_train(test_smiles, train_smiles, k: int = 5) -> np.ndarray:
    """Convenience wrapper: mean top-k Tanimoto from each test SMILES to the train pool."""
    return mean_topk_tanimoto(morgan_bits(test_smiles), morgan_bits(train_smiles), k=k)


def assign_bins(
    scores: np.ndarray,
    edges=SIM_EDGES,
    min_bin_size: int = 30,
) -> tuple[np.ndarray, dict]:
    """Bin ``scores`` by ``edges``, merging any bin below ``min_bin_size`` into its nearest neighbour.

    Bin ``i`` covers ``[edges[i], edges[i+1])``. Undersized bins are merged (preferring the larger
    neighbour on ties) until every non-empty bin clears the threshold or one bin remains. A gradient
    estimated over a handful of molecules is noise, and silently reporting it as a bin value is how
    a far-OOD "effect" gets manufactured — so merges are returned in a log rather than hidden.

    Returns ``(bin_index_per_score, {"merges": [(src, dst), ...], "edges": edges})``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    edges = tuple(float(e) for e in edges)
    n_bins = len(edges) - 1
    bins = np.clip(np.digitize(scores, edges) - 1, 0, n_bins - 1)

    merges: list[tuple[int, int]] = []
    while True:
        counts = {b: int((bins == b).sum()) for b in np.unique(bins)}
        alive = sorted(counts)
        if len(alive) <= 1:
            break
        small = [b for b in alive if counts[b] < min_bin_size]
        if not small:
            break
        src = min(small, key=lambda b: (counts[b], b))
        others = [b for b in alive if b != src]
        # Nearest surviving bin; on an exact distance tie take the larger one.
        dst = min(others, key=lambda b: (abs(b - src), -counts[b], b))
        bins[bins == src] = dst
        merges.append((int(src), int(dst)))
    return bins, {"merges": merges, "edges": edges, "min_bin_size": min_bin_size}
