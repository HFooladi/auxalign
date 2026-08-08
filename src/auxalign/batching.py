"""`Batch` — the one object the model, the aux tasks and the probes all agree on.

It exists so an aux task never has to know whether it is running under a fingerprint MLP or a graph
encoder: it gets `batch.inp` to hand the model, `batch.idx` to look up its own precomputed targets,
and `batch.smiles`/`batch.graphs` when it needs the molecule itself (corruption tasks do).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from .models.graph import Graph, collate
from .models.trunks import GRAPH_ENCODERS


@dataclass
class Batch:
    """One minibatch, in whatever form the active encoder consumes."""

    inp: Any  # (B, D) float tensor for `mlp`, a GraphBatch for graph encoders
    idx: np.ndarray  # (B,) row indices into the Endpoint — the key for target lookup
    y: torch.Tensor  # (B,) standardized main target
    smiles: list[str]
    device: str
    encoder: str
    graphs: list[Graph] | None = None  # uncorrupted source graphs, for corruption tasks
    dtype: torch.dtype = torch.float32  # aux targets must match, or autograd will refuse to mix

    def __len__(self) -> int:
        return len(self.idx)


def model_dtype(model) -> torch.dtype:
    """The dtype a model's parameters live in.

    Callers that build batches for a given model should route through this rather than assuming
    float32: the identity tests run the whole pipeline in float64, and a hardcoded float32 batch
    would fail deep inside a linear layer with an unhelpful "mat1 and mat2 must have the same dtype".
    """
    for p in model.parameters():
        return p.dtype
    return torch.float32


def make_batch(
    endpoint, idx, encoder: str, device: str, dtype: torch.dtype = torch.float32
) -> Batch:
    """Build a `Batch` for rows `idx` of `endpoint`.

    `dtype` exists so the identity tests can run the whole pipeline in float64, where the
    decomposition must hold to ~1e-12. In float32 the same identity only holds to ~1e-6, which is
    not tight enough to distinguish "the math is right" from "the math is nearly right".
    """
    idx = np.asarray(idx, dtype=int)
    y = torch.from_numpy(endpoint.y[idx].astype(np.float32)).to(device=device, dtype=dtype)
    if encoder in GRAPH_ENCODERS:
        graphs = [endpoint.graphs()[i] for i in idx]
        if any(g is None for g in graphs):
            raise ValueError(
                "unparseable molecule reached the graph path; featurize() should have dropped it"
            )
        gb = collate(graphs, device)
        gb.f_atoms = gb.f_atoms.to(dtype)
        gb.f_bonds = gb.f_bonds.to(dtype)
        return Batch(
            gb,
            idx,
            y,
            [endpoint.smiles[i] for i in idx],
            device,
            encoder,
            graphs=graphs,
            dtype=dtype,
        )
    inp = torch.from_numpy(endpoint.X[idx]).to(device=device, dtype=dtype)
    return Batch(inp, idx, y, [endpoint.smiles[i] for i in idx], device, encoder, dtype=dtype)


def rebatch_graphs(batch: Batch, graphs: list[Graph]) -> Batch:
    """A copy of `batch` whose input is a re-collated set of (typically corrupted) graphs.

    Used by Tier-C tasks, which corrupt the molecule and must feed the corrupted version through the
    trunk while keeping the original around to build the target.
    """
    gb = collate(graphs, batch.device)
    gb.f_atoms = gb.f_atoms.to(batch.dtype)
    gb.f_bonds = gb.f_bonds.to(batch.dtype)
    return Batch(
        gb,
        batch.idx,
        batch.y,
        batch.smiles,
        batch.device,
        batch.encoder,
        graphs=graphs,
        dtype=batch.dtype,
    )
