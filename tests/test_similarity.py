"""Distance-to-train, and the self-match that inflated it.

`annotate_shift` scores every molecule against the train fingerprints, so a *train* molecule finds
itself among its own nearest neighbours at Tanimoto 1.0 and its mean top-k comes back inflated. The
recorded `train_mean_sim` was 0.625 on Caco-2 against a true 0.504 -- a +0.12 bias that reads as
"the train fold is much closer to itself than the test fold is", which is partly an artifact.

Nothing in the paper quoted `train_mean_sim`, so no published number moved. It stops being harmless
the moment a figure draws the train fold as its no-shift reference, which is what these tests guard.
"""

from __future__ import annotations

import numpy as np

from auxalign.data.loaders import synthetic
from auxalign.data.similarity import mean_topk_tanimoto, morgan_bits

# Distinct enough that no pair is a duplicate, so every self-match is a genuine artifact.
SMI = ["CCO", "CCCO", "c1ccccc1", "CC(=O)O", "CCN", "C1CCCCC1", "CCCCCC", "c1ccncc1"]


def test_train_similarity_excludes_the_self_match():
    """Each train molecule's score must be its top-k over the OTHER train molecules.

    The reference implementation is deliberately the naive one -- drop row i, score against what is
    left -- because it is obviously correct and the fast path is not.
    """
    fps = morgan_bits(SMI)
    k = 3
    got = mean_topk_tanimoto(fps, fps, k=k, exclude_self=True)
    for i in range(len(SMI)):
        others = np.delete(fps, i, axis=0)
        want = mean_topk_tanimoto(fps[i : i + 1], others, k=k)[0]
        assert abs(got[i] - want) < 1e-12, f"row {i}: {got[i]} != {want}"


def test_self_match_inflates_when_not_excluded():
    """The bug, pinned: including the self-match raises every score, and by a lot."""
    fps = morgan_bits(SMI)
    with_self = mean_topk_tanimoto(fps, fps, k=3, exclude_self=False)
    without = mean_topk_tanimoto(fps, fps, k=3, exclude_self=True)
    assert np.all(with_self > without)
    assert with_self.mean() - without.mean() > 0.2


def test_annotate_shift_corrects_train_and_leaves_test_alone():
    """Only train rows move. A test molecule is not in `train_fps`, so it never self-matched.

    This is what makes the fix safe to apply to a repo full of recorded `test_mean_sim` values:
    those were never wrong, and re-running must not change them.
    """
    ep = synthetic(n=64, seed=0, split="mw").annotate_shift()
    assert ep.sim_to_train is not None
    train_fps = morgan_bits([ep.smiles[i] for i in ep.train])
    all_fps = morgan_bits(ep.smiles)

    naive = mean_topk_tanimoto(all_fps, train_fps, k=5)
    # test/val rows: unchanged by the fix, to the bit.
    for which in (ep.test, ep.val):
        assert np.allclose(ep.sim_to_train[which], naive[which], atol=0, rtol=0)
    # train rows: strictly lower than the naive value wherever the fold has room for k neighbours.
    assert np.all(ep.sim_to_train[ep.train] <= naive[ep.train] + 1e-12)
    assert ep.sim_to_train[ep.train].mean() < naive[ep.train].mean()


def test_train_reference_is_not_pinned_at_one():
    """A train fold of distinct molecules must not report near-perfect self-similarity."""
    ep = synthetic(n=64, seed=0, split="random").annotate_shift()
    assert ep.summary()["train_mean_sim"] < 0.999
