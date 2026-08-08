# Ported from ../focalign/focalign/graph.py @ 2026-08-02 (features and batching verbatim).
# Divergences: added `mask_atom_features` and `perturb_atom_features` — the graph-side corruptions
# Tier-C aux tasks need — plus ELEMENT_SLICE so a masking task can recover the element label.
"""Directed-edge molecular graphs, batching, and the corruptions Tier-C aux tasks inject.

No torch_geometric: NumPy for per-molecule featurization, torch index ops for batching. Keeping the
dependency surface small matters here because the whole repo is a measurement instrument.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import torch
from rdkit import Chem

ELEMENTS = [5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]  # B C N O F Si P S Cl Br I
DEGREES = [0, 1, 2, 3, 4, 5]
CHARGES = [-2, -1, 0, 1, 2]
NUM_HS = [0, 1, 2, 3, 4]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

# Atom feature block layout. The element one-hot comes first, which is what lets a masked-atom task
# read its own label straight off the feature matrix instead of re-parsing the molecule.
N_ELEMENT_SLOTS = len(ELEMENTS) + 1
ELEMENT_SLICE = slice(0, N_ELEMENT_SLOTS)

ATOM_FDIM = (
    N_ELEMENT_SLOTS
    + (len(DEGREES) + 1)
    + (len(CHARGES) + 1)
    + (len(NUM_HS) + 1)
    + (len(HYBRIDIZATIONS) + 1)
    + 1  # aromatic flag
    + 1  # scaled mass
)
BOND_FDIM = 5 + 1 + 1  # bond-type one-hot (+other) + conjugated + in-ring


def _one_hot(value, choices) -> list[float]:
    vec = [0.0] * (len(choices) + 1)
    vec[choices.index(value) if value in choices else -1] = 1.0
    return vec


def _atom_features(atom) -> list[float]:
    return (
        _one_hot(atom.GetAtomicNum(), ELEMENTS)
        + _one_hot(atom.GetTotalDegree(), DEGREES)
        + _one_hot(atom.GetFormalCharge(), CHARGES)
        + _one_hot(atom.GetTotalNumHs(), NUM_HS)
        + _one_hot(atom.GetHybridization(), HYBRIDIZATIONS)
        + [1.0 if atom.GetIsAromatic() else 0.0]
        + [atom.GetMass() * 0.01]
    )


def _bond_features(bond) -> list[float]:
    types = [
        Chem.rdchem.BondType.SINGLE,
        Chem.rdchem.BondType.DOUBLE,
        Chem.rdchem.BondType.TRIPLE,
        Chem.rdchem.BondType.AROMATIC,
    ]
    return (
        _one_hot(bond.GetBondType(), types)
        + [1.0 if bond.GetIsConjugated() else 0.0]
        + [1.0 if bond.IsInRing() else 0.0]
    )


@dataclass
class Graph:
    """One molecule as a directed-edge graph (NumPy arrays)."""

    f_atoms: np.ndarray  # (n_atoms, ATOM_FDIM) float32
    f_bonds: np.ndarray  # (n_edges, BOND_FDIM) float32
    edge_source: np.ndarray  # (n_edges,) int64
    edge_target: np.ndarray  # (n_edges,) int64
    rev_index: np.ndarray  # (n_edges,) int64 — index of the reverse edge
    n_atoms: int
    n_edges: int


def smiles_to_graph(smiles: str) -> Graph | None:
    """Directed-edge molecular graph from SMILES, or None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    f_atoms = np.array([_atom_features(a) for a in mol.GetAtoms()], dtype=np.float32)

    src, tgt, f_bonds, rev = [], [], [], []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = _bond_features(bond)
        e = len(src)
        src += [a, b]
        tgt += [b, a]
        f_bonds += [bf, bf]
        rev += [e + 1, e]  # a->b and b->a are each other's reverse

    n_edges = len(src)
    return Graph(
        f_atoms=f_atoms,
        f_bonds=np.array(f_bonds, dtype=np.float32).reshape(n_edges, BOND_FDIM),
        edge_source=np.array(src, dtype=np.int64),
        edge_target=np.array(tgt, dtype=np.int64),
        rev_index=np.array(rev, dtype=np.int64),
        n_atoms=mol.GetNumAtoms(),
        n_edges=n_edges,
    )


# --------------------------------------------------------------------------- #
# Corruptions (Tier-C aux tasks)
# --------------------------------------------------------------------------- #
def mask_atom_features(g: Graph, p: float, rng: np.random.Generator):
    """Zero the element one-hot of a random ``p`` fraction of atoms.

    Returns ``(corrupted_graph, masked_atom_idx, element_labels)``. The label is the argmax of the
    *original* element block, so the "other" slot is a real class rather than a silent drop —
    BindTTT's floor calculation depends on that distribution being the empirical one.

    Only the element block is zeroed, not the whole feature row: degree, charge and hybridization
    stay, so the task is "which element is this" rather than "reconstruct the atom from nothing",
    which is trivially solvable from degree alone on most organic molecules.
    """
    n = g.n_atoms
    k = max(1, int(round(p * n))) if n else 0
    if k == 0:
        return g, np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    idx = rng.choice(n, size=min(k, n), replace=False)
    labels = g.f_atoms[idx, ELEMENT_SLICE].argmax(axis=1).astype(np.int64)
    f = g.f_atoms.copy()
    f[idx, ELEMENT_SLICE] = 0.0
    return replace(g, f_atoms=f), idx.astype(np.int64), labels


def perturb_atom_features(g: Graph, sigma: float, rng: np.random.Generator):
    """Add N(0, sigma) noise to the two *continuous* atom features (aromatic flag, scaled mass).

    Returns ``(corrupted_graph, noise)`` with noise shaped (n_atoms, 2). Noising only the continuous
    tail keeps the denoising target well-posed: Gaussian noise on a one-hot block would make the
    optimal predictor "undo the noise you can see in the violated simplex constraint", which is a
    property of the corruption, not of chemistry.
    """
    f = g.f_atoms.copy()
    noise = rng.normal(0.0, sigma, size=(g.n_atoms, 2)).astype(np.float32)
    f[:, -2:] += noise
    return replace(g, f_atoms=f), noise


# --------------------------------------------------------------------------- #
# Batching
# --------------------------------------------------------------------------- #
@dataclass
class GraphBatch:
    """A batch of molecular graphs concatenated with offset indices (torch tensors)."""

    f_atoms: torch.Tensor  # (total_atoms, ATOM_FDIM)
    f_bonds: torch.Tensor  # (total_edges, BOND_FDIM)
    edge_source: torch.Tensor  # (total_edges,) global atom indices
    edge_target: torch.Tensor  # (total_edges,) global atom indices
    rev_index: torch.Tensor  # (total_edges,) global edge indices
    atom_batch: torch.Tensor  # (total_atoms,) graph id per atom, for readout pooling
    num_graphs: int
    atom_offsets: np.ndarray | None = None  # (num_graphs,) first global atom index per graph


def collate(graphs: list[Graph], device: str) -> GraphBatch:
    """Concatenate per-molecule graphs into one batch, offsetting atom and edge indices."""
    f_atoms, f_bonds = [], []
    edge_source, edge_target, rev_index, atom_batch = [], [], [], []
    offsets = []
    atom_off, edge_off = 0, 0
    for gi, g in enumerate(graphs):
        offsets.append(atom_off)
        f_atoms.append(g.f_atoms)
        atom_batch.append(np.full(g.n_atoms, gi, dtype=np.int64))
        if g.n_edges:
            f_bonds.append(g.f_bonds)
            edge_source.append(g.edge_source + atom_off)
            edge_target.append(g.edge_target + atom_off)
            rev_index.append(g.rev_index + edge_off)
        atom_off += g.n_atoms
        edge_off += g.n_edges

    def _cat(parts, width, dtype):
        if parts:
            return np.concatenate(parts)
        return np.zeros((0, width) if width else 0, dtype=dtype)

    return GraphBatch(
        f_atoms=torch.from_numpy(np.concatenate(f_atoms)).to(device),
        f_bonds=torch.from_numpy(_cat(f_bonds, BOND_FDIM, np.float32)).to(device),
        edge_source=torch.from_numpy(_cat(edge_source, 0, np.int64)).to(device),
        edge_target=torch.from_numpy(_cat(edge_target, 0, np.int64)).to(device),
        rev_index=torch.from_numpy(_cat(rev_index, 0, np.int64)).to(device),
        atom_batch=torch.from_numpy(np.concatenate(atom_batch)).to(device),
        num_graphs=len(graphs),
        atom_offsets=np.asarray(offsets, dtype=np.int64),
    )
