# Ported from ../focalign/focalign/models.py @ 2026-08-02.
# Divergences: the MultiTask* wrappers and SoftShareModel are dropped (auxalign has one main task,
# not many); MultiTaskMLP's trunk is extracted as a standalone MLPTrunk so all three encoders share
# one `forward(inp) -> (B, hidden)` signature and AuxAlignModel is encoder-agnostic.
"""Shared trunks: a fingerprint MLP and two graph encoders.

focalign established these sit at opposite ends of the representational-entanglement axis — a wide
fingerprint MLP keeps tasks nearly gradient-disjoint, a graph encoder collapses them into a
lower-rank shared representation. Running both is the H4 (encoder-invariance) check: an aux-task
ranking that survives both is about chemistry, one that does not is about architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .graph import ATOM_FDIM, BOND_FDIM, GraphBatch


class MLPTrunk(nn.Module):
    """Plain MLP over a fixed feature vector (Morgan bits or standardized rdkit2d descriptors)."""

    def __init__(self, in_dim: int, hidden: int = 512, depth: int = 2, dropout: float = 0.25):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.net = nn.Sequential(*layers)
        self.hidden = hidden

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DMPNNEncoder(nn.Module):
    """Directed message-passing network (Chemprop architecture).

    Messages live on directed bonds: the message into bond e=(a->b) sums the hidden states of bonds
    incoming to atom `a` minus the reverse bond's own state, updated `depth-1` times. Atoms then read
    their incoming bond states; a mean-pool over atoms gives one `hidden`-dim vector per molecule.
    """

    def __init__(
        self,
        atom_fdim: int = ATOM_FDIM,
        bond_fdim: int = BOND_FDIM,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        pool: str = "mean",
    ):
        super().__init__()
        if pool not in POOLS:
            raise ValueError(f"unknown pool {pool!r}; have {POOLS}")
        self.depth = depth
        self.hidden = hidden
        self.pool = pool
        self.W_i = nn.Linear(atom_fdim + bond_fdim, hidden, bias=False)
        self.W_m = nn.Linear(hidden, hidden, bias=False)
        self.W_a = nn.Linear(atom_fdim + hidden, hidden)
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def atom_embeddings(self, batch: GraphBatch) -> torch.Tensor:
        """Per-atom hidden states, shape (total_atoms, hidden).

        Exposed separately from :meth:`forward` because atom-level aux tasks (masked-atom
        prediction) need node states, not the pooled graph vector.
        """
        f_atoms, f_bonds = batch.f_atoms, batch.f_bonds
        src, tgt, rev = batch.edge_source, batch.edge_target, batch.rev_index
        n_atoms = f_atoms.size(0)

        h0 = self.act(self.W_i(torch.cat([f_atoms.index_select(0, src), f_bonds], dim=1)))
        h = h0
        for _ in range(self.depth - 1):
            agg = torch.zeros(n_atoms, self.hidden, device=h.device, dtype=h.dtype)
            agg.index_add_(0, tgt, h)
            msg = agg.index_select(0, src) - h.index_select(0, rev)
            h = self.dropout(self.act(h0 + self.W_m(msg)))

        agg = torch.zeros(n_atoms, self.hidden, device=f_atoms.device, dtype=f_atoms.dtype)
        if h.numel():
            agg.index_add_(0, tgt, h)
        return self.dropout(self.act(self.W_a(torch.cat([f_atoms, agg], dim=1))))

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        h_atom = self.atom_embeddings(batch)
        return _pool(h_atom, batch, self.hidden, self.pool)


class GINEEncoder(nn.Module):
    """Graph Isomorphism Network with edge features (GIN, Xu et al. 2019; GINE, Hu et al. 2020).

    Node-centered message passing, architecturally distinct from the edge-centered D-MPNN — a
    second graph encoder so a graph-vs-fingerprint difference cannot be blamed on one architecture.
    LayerNorm rather than GIN's usual BatchNorm: batch statistics would make a single-molecule
    gradient measurement depend on what else happened to be in the batch.
    """

    def __init__(
        self,
        atom_fdim: int = ATOM_FDIM,
        bond_fdim: int = BOND_FDIM,
        hidden: int = 300,
        depth: int = 3,
        dropout: float = 0.0,
        pool: str = "mean",
    ):
        super().__init__()
        if pool not in POOLS:
            raise ValueError(f"unknown pool {pool!r}; have {POOLS}")
        self.depth = depth
        self.hidden = hidden
        self.pool = pool
        self.node_init = nn.Linear(atom_fdim, hidden)
        self.edge_lin = nn.ModuleList([nn.Linear(bond_fdim, hidden) for _ in range(depth)])
        self.mlps = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
                for _ in range(depth)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(depth)])
        self.eps = nn.Parameter(torch.zeros(depth))
        self.dropout = nn.Dropout(dropout)
        self.act = nn.ReLU()

    def atom_embeddings(self, batch: GraphBatch) -> torch.Tensor:
        h = self.act(self.node_init(batch.f_atoms))
        src, tgt = batch.edge_source, batch.edge_target
        for layer in range(self.depth):
            agg = torch.zeros_like(h)
            if src.numel():
                msg = self.act(h.index_select(0, src) + self.edge_lin[layer](batch.f_bonds))
                agg.index_add_(0, tgt, msg)
            h = self.dropout(
                self.act(self.norms[layer](self.mlps[layer]((1.0 + self.eps[layer]) * h + agg)))
            )
        return h

    def forward(self, batch: GraphBatch) -> torch.Tensor:
        return _pool(self.atom_embeddings(batch), batch, self.hidden, self.pool)


# The graph-level readouts. All three are functions of ONE molecule's atoms only, so a
# single-molecule gradient cannot depend on what else is in the batch -- the same constraint that
# rules out BatchNorm here and that makes `GINEEncoder` use LayerNorm. Do not add an option that
# reduces across the batch dimension.
#
# `mean` is CheMeleon's choice and this repo's default. `sum` respects molecule size: a bigger
# molecule gets a bigger representation, which matters for any extensive label. `norm` is
# Chemprop v2's CLI default -- a plain sum divided by a FIXED constant, not by the atom count, so
# it keeps the size dependence of `sum` while putting the magnitude back in mean-like range for a
# ~100-atom molecule.
POOLS = ("mean", "sum", "norm")

# Chemprop v2's `--aggregation-norm` default.
POOL_NORM = 100.0


def _pool(h_atom: torch.Tensor, batch: GraphBatch, hidden: int, how: str = "mean") -> torch.Tensor:
    graph_emb = torch.zeros(batch.num_graphs, hidden, device=h_atom.device, dtype=h_atom.dtype)
    graph_emb.index_add_(0, batch.atom_batch, h_atom)
    if how == "sum":
        return graph_emb
    if how == "norm":
        return graph_emb / POOL_NORM
    if how != "mean":
        raise ValueError(f"unknown pool {how!r}; have {POOLS}")
    counts = torch.bincount(batch.atom_batch, minlength=batch.num_graphs).clamp_min(1)
    return graph_emb / counts.unsqueeze(1)


def build_branch(hidden: int, out_dim: int, depth: int = 0, dropout: float = 0.0) -> nn.Module:
    """A task-private branch: `depth` MLP blocks over the pooled representation, then a readout.

    This is the `theta_m` / `theta_s` half of Sun et al.'s Y-architecture. Their shared feature
    extractor is the first `kappa` layers and each branch is the rest, with the self-supervised
    branch given "the same architecture as the main branch"; the split is the end of ResNet group 2,
    and their appendix reports splitting instead "right before the linear layer" -- which is what
    `depth=0` is, and what this repo did everywhere before this function existed -- as costing
    0.5-1% accuracy.

    The block is deliberately the SAME object as `MLPTrunk`'s (`Linear -> ReLU -> Dropout`), so
    moving the split is a reparameterization at constant total depth rather than a new architecture:
    `MLPTrunk(depth=k)` plus `build_branch(depth=D-k)` has the same layers as `MLPTrunk(depth=D)`
    plus `build_branch(depth=0)`, just partitioned differently between shared and task-private.

    ``depth=0`` returns a **bare** ``nn.Linear``, not ``Sequential(Linear)``, and that is load
    bearing three times over: it draws from the RNG exactly as the old ``nn.Linear(hidden, 1)`` did
    so every pre-branch checksum still reproduces; it keeps `measure.design.head_vectors` working
    (it requires ``hasattr(head, "weight")``); and it keeps the closed-form ridge path live in
    `train.fit_aux_heads`. The whole existing stack is recovered exactly at ``depth=0``.
    """
    if depth <= 0:
        head: nn.Module = nn.Linear(hidden, out_dim)
    else:
        layers: list[nn.Module] = []
        for _ in range(depth):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(hidden, out_dim))
        head = nn.Sequential(*layers)
    # Marks a branch this repo built, which is what `train._branch_depth_of` dispatches the
    # two-stage fit on. A task that supplies its own multi-layer head (ecfp, autoencode, bit_mlm,
    # contrastive, rdkit2d_pca8) is deliberately NOT marked, so its fitting path is unchanged.
    head._auxalign_branch_depth = int(max(depth, 0))
    return head


ENCODERS = ("mlp", "dmpnn", "gine")
GRAPH_ENCODERS = ("dmpnn", "gine")

# focalign's per-encoder defaults; hidden/depth are recorded axes, so these are only the starting
# point of the width sweep, never a value to hardcode at a call site.
DEFAULT_CAPACITY = {
    "mlp": {"hidden": 512, "depth": 2, "dropout": 0.25},
    "dmpnn": {"hidden": 300, "depth": 3, "dropout": 0.0, "pool": "mean"},
    "gine": {"hidden": 300, "depth": 3, "dropout": 0.0, "pool": "mean"},
}


def build_trunk(encoder: str, in_dim: int | None = None, **kw) -> nn.Module:
    """Build a trunk by name. ``in_dim`` is required for ``mlp`` and ignored for graph encoders."""
    cfg = {**DEFAULT_CAPACITY[encoder], **{k: v for k, v in kw.items() if v is not None}}
    if encoder == "mlp":
        if cfg.pop("pool", "mean") != "mean":
            raise ValueError("`pool` applies to the graph encoders only; the mlp has no readout")
        if in_dim is None:
            raise ValueError("the mlp trunk needs in_dim")
        return MLPTrunk(in_dim, **cfg)
    if encoder == "dmpnn":
        return DMPNNEncoder(**cfg)
    if encoder == "gine":
        return GINEEncoder(**cfg)
    raise ValueError(f"unknown encoder {encoder!r}; have {ENCODERS}")
