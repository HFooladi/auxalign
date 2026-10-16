"""The input featurizers, and the guard that stops a task predicting one of its own inputs.

`morgan_clogp` exists for one comparison: cLogP is computable for any test molecule, so a model can
simply take it as an input, and a test-time-training claim built on cLogP has to beat that baseline.
Which is exactly why the `clogp` task must be refused on it — otherwise the "auxiliary task" would
be reading its own target off the input vector, and the measurement would be a tautology.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import Crippen

from auxalign.auxtasks import registry
from auxalign.data.featurize import (
    FEATURIZERS,
    FP_BITS,
    featurize,
    smiles_to_fp,
    smiles_to_morgan_clogp,
)

pytestmark = pytest.mark.unit

SMILES = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "CCCCCCCCCCCC"]


def test_morgan_clogp_is_morgan_plus_exactly_one_column():
    for smi in SMILES:
        v = smiles_to_morgan_clogp(smi)
        fp = smiles_to_fp(smi)
        assert v.shape == (FP_BITS + 1,)
        assert (v[:-1] == fp).all(), "the fingerprint block must be untouched"
        assert v[-1] == pytest.approx(Crippen.MolLogP(Chem.MolFromSmiles(smi)), rel=1e-6)
        assert v.dtype == np.float32


def test_unparseable_smiles_returns_none_like_every_other_featurizer():
    """`featurize` drops on None; returning a vector for junk would silently corrupt the matrix."""
    assert smiles_to_morgan_clogp("not_a_molecule") is None


def test_clogp_is_refused_on_the_featurizer_that_contains_it():
    """The whole point: the target is literally an input column there."""
    ok, why = registry.compatible("clogp", "mlp", "morgan_clogp")
    assert not ok
    assert "morgan_clogp" in why
    # ...and the pre-existing guard still holds, since MolLogP is an rdkit2d column too.
    assert not registry.compatible("clogp", "mlp", "rdkit2d")[0]
    # ...while plain morgan is fine, which is what the headline runs on.
    assert registry.compatible("clogp", "mlp", "morgan")[0]


def test_other_scalar_tasks_are_unaffected():
    """Only cLogP leaks into this featurizer. A blanket ban would silently shrink the ladder."""
    for task in ("tpsa", "mw", "hbd", "atom_count"):
        assert registry.compatible(task, "mlp", "morgan_clogp")[0], task


def test_cache_does_not_collide_with_plain_morgan():
    """Both are 'morgan-ish' and keyed by name+content; a collision would serve 2048 bits as 2049.

    `_content_key` folds the featurizer name into the signature, so this is a regression test on
    that, not on the cache mechanism.
    """
    X_m, _, _ = featurize("cachetest", SMILES, "morgan")
    X_c, _, _ = featurize("cachetest", SMILES, "morgan_clogp")
    assert X_m.shape[1] == FP_BITS
    assert X_c.shape[1] == FP_BITS + 1
    # Re-reading must return the same widths, i.e. each hit its own cache entry.
    assert featurize("cachetest", SMILES, "morgan")[0].shape[1] == FP_BITS
    assert featurize("cachetest", SMILES, "morgan_clogp")[0].shape[1] == FP_BITS + 1


def test_every_registered_featurizer_handles_junk_and_is_finite():
    for name, fn in FEATURIZERS.items():
        assert fn("not_a_molecule") is None, name
        v = fn("CCO")
        assert v is not None and np.isfinite(v).all(), name


def test_rawbits_variant_scales_only_the_clogp_column():
    """`morgan_clogp_rawbits` is the one-change baseline: bits exactly as plain `morgan` sees them,
    cLogP z-scored on the train fold. `morgan_clogp` z-scores the bits too (docs/14 §12.1)."""
    from auxalign.data.loaders import endpoint_from_arrays

    smi = [f"C{'C' * i}O" for i in range(30)] + [f"c1ccccc1{'C' * i}" for i in range(30)]
    y = np.arange(len(smi), dtype=np.float64)
    kw = dict(split="random", seed=0, annotate=False, curation="raw")
    plain = endpoint_from_arrays("rawbits_test", smi, y, featurizer="morgan", **kw)
    raw = endpoint_from_arrays("rawbits_test", smi, y, featurizer="morgan_clogp_rawbits", **kw)
    both = endpoint_from_arrays("rawbits_test", smi, y, featurizer="morgan_clogp", **kw)
    assert (raw.train == plain.train).all() and (raw.test == plain.test).all()
    assert (raw.X[:, :FP_BITS] == plain.X).all(), "the bits must be bitwise the standard model's"
    c = raw.X[raw.train, FP_BITS]
    assert abs(c.mean()) < 1e-5 and c.std() == pytest.approx(1.0, rel=1e-4)
    assert raw.X[:, FP_BITS] == pytest.approx(both.X[:, FP_BITS], abs=1e-6)
    assert not (both.X[:, :FP_BITS] == plain.X).all(), "morgan_clogp rescales the bits"
    assert not registry.compatible("clogp", "mlp", "morgan_clogp_rawbits")[0]
