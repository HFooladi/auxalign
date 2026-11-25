"""The graph-level readout is a swept axis, and the constraint it has to respect.

`mean` was the only readout until 2026-11-25 and is still the default, so every checksum and
golden value taken before `pool` existed must still reproduce. `sum` and `norm` are size-respecting
alternatives -- `norm` is Chemprop v2's CLI default, a sum divided by a fixed constant rather than
by the atom count.

The invariant these tests exist for: a readout must be a function of ONE molecule's atoms. TTT
takes per-single-molecule gradients, so a readout that reduced across the batch would make a
molecule's adapted prediction depend on what else happened to be scored beside it -- the same
reason the graph encoders use LayerNorm rather than BatchNorm and the reason BatchNorm is not an
option here at all.
"""

import pytest
import torch

from auxalign.models.graph import collate, smiles_to_graph
from auxalign.models.trunks import POOL_NORM, POOLS, _pool, build_trunk

SMILES = ["CCO", "c1ccccc1C(=O)NCCN", "C"]  # 3, 11 and 1 heavy atoms: sizes differ a lot


def _batch(smiles=SMILES):
    return collate([smiles_to_graph(s) for s in smiles], "cpu")


@pytest.mark.parametrize("encoder", ["dmpnn", "gine"])
@pytest.mark.parametrize("pool", POOLS)
def test_every_pool_builds_and_is_parameter_free(encoder, pool):
    """Pooling must not change the parameter count, or it would confound the capacity axis."""
    ref = sum(p.numel() for p in build_trunk(encoder, hidden=64, depth=2, pool="mean").parameters())
    got = sum(p.numel() for p in build_trunk(encoder, hidden=64, depth=2, pool=pool).parameters())
    assert got == ref


@pytest.mark.parametrize("encoder", ["dmpnn", "gine"])
def test_mean_is_the_default(encoder):
    """A trunk built without `pool` must be the pre-2026-11-25 model, bitwise."""
    torch.manual_seed(0)
    a = build_trunk(encoder, hidden=32, depth=2)
    torch.manual_seed(0)
    b = build_trunk(encoder, hidden=32, depth=2, pool="mean")
    batch = _batch()
    assert a.pool == "mean"
    assert torch.equal(a(batch), b(batch))


def test_sum_respects_size_and_mean_does_not():
    """The whole point of `sum`: a bigger molecule gets a bigger representation."""
    batch = _batch()
    h = torch.ones(batch.f_atoms.size(0), 4)
    counts = torch.bincount(batch.atom_batch, minlength=batch.num_graphs).unsqueeze(1).float()
    summed = _pool(h, batch, 4, "sum")
    meaned = _pool(h, batch, 4, "mean")
    assert torch.allclose(summed, counts.expand_as(summed))
    assert torch.allclose(meaned, torch.ones_like(meaned))
    assert not torch.allclose(summed, meaned)


def test_norm_is_sum_over_a_fixed_constant_not_the_atom_count():
    """Chemprop's `norm`: it keeps the size dependence, unlike `mean`."""
    batch = _batch()
    h = torch.randn(batch.f_atoms.size(0), 5)
    assert torch.allclose(_pool(h, batch, 5, "norm"), _pool(h, batch, 5, "sum") / POOL_NORM)


@pytest.mark.parametrize("pool", POOLS)
def test_a_molecule_is_pooled_the_same_alone_as_in_a_batch(pool):
    """THE constraint. A single-molecule gradient must not depend on the batch's other molecules."""
    trunk = build_trunk("dmpnn", hidden=32, depth=3, pool=pool)
    together = trunk(_batch()).detach()
    for i, smi in enumerate(SMILES):
        alone = trunk(_batch([smi])).detach()
        # CPU `index_add_` accumulates sequentially, and a molecule's atoms are summed in the same
        # order either way, so this is exact rather than merely close.
        assert torch.allclose(together[i], alone[0], atol=1e-6), f"{pool} leaked across the batch"


def test_the_mlp_has_no_readout_to_change():
    with pytest.raises(ValueError, match="graph encoders only"):
        build_trunk("mlp", in_dim=16, hidden=8, pool="sum")


def test_an_unknown_pool_is_refused():
    with pytest.raises(ValueError, match="unknown pool"):
        build_trunk("dmpnn", hidden=8, pool="attention")
