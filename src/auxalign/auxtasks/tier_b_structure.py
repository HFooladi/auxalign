"""Tier B — computable but *structure-only* targets.

The middle rung, and the one that discriminates the hypothesis. These targets are just as computable
at test time as Tier A's, so `r_aux` is equally observable — but they describe what the molecule *is*
rather than any property related to solubility. If alignment tracks computability, Tier B should
match Tier A. If it tracks task-informativeness (H1), Tier B should sit between Tier A and the SSL
tier. That contrast is the point of the tier existing.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from .base import AuxOut, AuxTask, Floor, reject_branch
from .registry import register


class _FingerprintTask(AuxTask):
    """Multi-label BCE reconstruction of a Morgan fingerprint from the pooled trunk state."""

    tier = "B_structure"
    modality = "both"
    target_kind = "computable"
    scalar_mse = False  # BCE over bits: only cos ≡ s_main·g holds
    standardize_targets = False  # targets are 0/1 bits; z-scoring them would break BCE
    n_bits = 1024
    radius = 2

    def build_targets(self, endpoint) -> np.ndarray:
        from ..data.featurize import smiles_to_fp

        rows = []
        for s in endpoint.smiles:
            v = smiles_to_fp(s, radius=self.radius, n_bits=self.n_bits)
            rows.append(np.zeros(self.n_bits, dtype=np.float32) if v is None else v)
        return np.stack(rows)

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        reject_branch(self.name, branch_depth)
        return nn.Sequential(
            nn.Linear(trunk_dim, trunk_dim), nn.ReLU(), nn.Linear(trunk_dim, self.n_bits)
        )

    def loss(self, model, batch) -> AuxOut:
        logits = model.forward_aux(batch.inp, self.name)
        z = self.batch_targets(batch)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, z)
        # `pred` is the probability, not the logit: the residual must live on the target's scale for
        # sign(r_aux) to mean "over- or under-predicted this bit".
        return AuxOut(loss=loss, pred=torch.sigmoid(logits), target=z)

    def trivial_floor(self, endpoint, which: str = "test") -> Floor:
        """BCE of the per-bit train base rate. ECFP bit vectors are ~99% zeros, so a task that only
        learns "predict zero" sits essentially at this floor while looking like it is learning."""
        t = self.targets
        p = np.clip(t[endpoint.train].mean(axis=0), 1e-6, 1 - 1e-6)
        te = t[endpoint.idx(which)]
        bce = -(te * np.log(p) + (1 - te) * np.log(1 - p)).mean()
        return Floor(float(bce), "per-bit train base rate", "BCE of the marginal bit frequencies")


@register
class Ecfp1024Task(_FingerprintTask):
    name = "ecfp1024"
    n_bits = 1024


@register
class Ecfp2048Task(_FingerprintTask):
    name = "ecfp2048"
    n_bits = 2048


@register
class AutoencodeTask(AuxTask):
    """Reconstruct the model's own input vector from the pooled trunk state.

    The purest "reconstruct the input" objective available on the vector path, and the one whose
    target carries the least information about anything: it is a bijective restatement of what the
    trunk already saw.
    """

    name = "autoencode"
    tier = "B_structure"
    modality = "vector"
    target_kind = "computable"
    scalar_mse = False
    standardize_targets = False

    def build_targets(self, endpoint) -> np.ndarray:
        return endpoint.X.astype(np.float64)

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        reject_branch(self.name, branch_depth)
        return nn.Sequential(
            nn.Linear(trunk_dim, trunk_dim), nn.ReLU(), nn.Linear(trunk_dim, self.target_dim())
        )

    def loss(self, model, batch) -> AuxOut:
        x_hat = model.forward_aux(batch.inp, self.name)
        x = self.batch_targets(batch)
        return AuxOut(loss=((x_hat - x) ** 2).mean(), pred=x_hat, target=x)


# Heavy-atom elements counted by `atom_count`. Anything else falls into a trailing "other" slot, so
# the vector width is fixed regardless of what chemistry the dataset happens to contain.
_COUNT_ELEMENTS = [6, 7, 8, 9, 15, 16, 17, 35, 53]


@register
class AtomCountTask(AuxTask):
    """Predict the per-element heavy-atom composition vector.

    Structure-only like the fingerprint tasks, but low-dimensional and dense rather than sparse and
    high-dimensional — a control for the possibility that Tier B's behaviour is about target
    sparsity rather than about what the target means.
    """

    name = "atom_count"
    tier = "B_structure"
    modality = "both"
    target_kind = "computable"
    scalar_mse = False
    mse_head = True

    def build_targets(self, endpoint) -> np.ndarray:
        from rdkit import Chem

        width = len(_COUNT_ELEMENTS) + 1
        out = np.zeros((len(endpoint.smiles), width), dtype=np.float64)
        index = {z: i for i, z in enumerate(_COUNT_ELEMENTS)}
        for i, s in enumerate(endpoint.smiles):
            mol = Chem.MolFromSmiles(s)
            if mol is None:
                continue
            for atom in mol.GetAtoms():
                out[i, index.get(atom.GetAtomicNum(), width - 1)] += 1.0
        return out

    def loss(self, model, batch) -> AuxOut:
        c_hat = model.forward_aux(batch.inp, self.name)
        c = self.batch_targets(batch)
        return AuxOut(loss=((c_hat - c) ** 2).mean(), pred=c_hat, target=c)
