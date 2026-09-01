"""Tier C — genuine self-supervision. The family that has already failed twice.

These are the objectives MolTTT and BindTTT actually deployed: masked-atom prediction, denoising,
masked-bit modelling, contrastive invariance. Their targets exist only because we corrupted the
input, so `r_aux` measures the corruption rather than the chemistry, and the alignment collapses to
MolTTT's opaque `g` with no observable sign to carry a correlation.

They are in the ladder as the **negative control that is not a strawman**: measured on the same rig,
same encoders, same splits, same statistics as Tier A. Reproducing their ≈0 alignment is a
prerequisite for believing anything the rig says about Tier A.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from ..batching import rebatch_graphs
from .base import AuxOut, AuxTask, Floor, reject_branch
from .registry import register


@register
class MaskAtomTask(AuxTask):
    """Predict the element of masked-out atoms (BindTTT's `atom_type_masking`, measured +0.002)."""

    name = "mask_atom"
    tier = "C_ssl"
    modality = "graph"
    target_kind = "input_derived"
    scalar_mse = False

    def __init__(self, mask_prob: float = 0.15, seed: int = 0, **kw):
        super().__init__(mask_prob=mask_prob, seed=seed, **kw)
        self.mask_prob = mask_prob
        self._rng = np.random.default_rng(seed)

    def build_targets(self, endpoint) -> None:
        return None  # generated per batch from the corruption

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        from ..models.graph import N_ELEMENT_SLOTS
        from ..models.trunks import build_branch

        return build_branch(trunk_dim, N_ELEMENT_SLOTS, branch_depth, dropout)

    def loss(self, model, batch) -> AuxOut:
        from ..models.graph import mask_atom_features

        corrupted, masked_idx, labels = [], [], []
        atom_off = 0
        for g in batch.graphs:
            cg, idx, lab = mask_atom_features(g, self.mask_prob, self._rng)
            corrupted.append(cg)
            masked_idx.append(idx + atom_off)  # index into the *batched* atom axis
            labels.append(lab)
            atom_off += g.n_atoms

        cbatch = rebatch_graphs(batch, corrupted)
        h_atom = model.atom_embeddings(cbatch.inp)
        sel = torch.from_numpy(np.concatenate(masked_idx)).to(batch.device)
        y = torch.from_numpy(np.concatenate(labels)).to(batch.device)
        logits = model.aux_heads[self.name](h_atom.index_select(0, sel))
        return AuxOut(loss=nn.functional.cross_entropy(logits, y), pred=None, target=None)

    def trivial_floor(self, endpoint, which: str = "test") -> Floor:
        """Cross-entropy of the **empirical** element distribution, not ``log k``.

        Organic chemistry is ~75% carbon, so the empirical entropy is far below ``log 12``. BindTTT
        records this exact caveat: scoring against ``log k`` makes a task that learned only the
        marginal look like it learned something.
        """
        from rdkit import Chem

        from ..models.graph import ELEMENTS, N_ELEMENT_SLOTS

        counts = np.zeros(N_ELEMENT_SLOTS, dtype=np.float64)
        index = {z: i for i, z in enumerate(ELEMENTS)}
        for i in endpoint.train:
            mol = Chem.MolFromSmiles(endpoint.smiles[i])
            if mol is None:
                continue
            for atom in mol.GetAtoms():
                counts[index.get(atom.GetAtomicNum(), N_ELEMENT_SLOTS - 1)] += 1.0
        p = counts / max(counts.sum(), 1.0)
        p = p[p > 0]
        return Floor(
            float(-(p * np.log(p)).sum()),
            "empirical element marginal",
            "entropy of the train-fold element distribution (NOT log k)",
        )


@register
class DenoiseFeatTask(AuxTask):
    """Predict injected Gaussian noise from the corrupted input (BindTTT's `denoising`, −0.021).

    On the vector path the noise is added to the whole feature vector; on the graph path only to the
    two continuous atom features, since Gaussian noise on a one-hot block makes the optimal predictor
    "spot the violated simplex constraint" — a property of the corruption, not of chemistry.
    """

    name = "denoise_feat"
    tier = "C_ssl"
    modality = "both"
    target_kind = "input_derived"
    scalar_mse = False

    def __init__(self, sigma: float = 0.3, seed: int = 0, **kw):
        super().__init__(sigma=sigma, seed=seed, **kw)
        self.sigma = sigma
        self._rng = np.random.default_rng(seed)
        self._out_dim: int | None = None

    def fit(self, endpoint, encoder: str = "mlp"):
        from ..models.trunks import GRAPH_ENCODERS

        # Graph path: the target is the 2-dim continuous atom-feature noise, mean-pooled to graph
        # level to match the readout. Vector path: the full input vector.
        self._out_dim = 2 if encoder in GRAPH_ENCODERS else endpoint.n_features
        self.encoder = encoder
        self._fitted = True
        return self

    def build_targets(self, endpoint) -> None:
        return None

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        from ..models.trunks import build_branch

        return build_branch(trunk_dim, self._out_dim, branch_depth, dropout)

    def _graph_loss(self, model, batch) -> AuxOut:
        from ..models.graph import perturb_atom_features

        corrupted, noises = [], []
        for g in batch.graphs:
            cg, noise = perturb_atom_features(g, self.sigma, self._rng)
            corrupted.append(cg)
            noises.append(
                noise.mean(axis=0)
            )  # per-molecule mean noise, matching the mean-pooled readout
        cbatch = rebatch_graphs(batch, corrupted)
        n_hat = model.forward_aux(cbatch.inp, self.name)
        n = torch.from_numpy(np.stack(noises)).to(batch.device)
        return AuxOut(loss=((n_hat - n) ** 2).mean(), pred=n_hat, target=n)

    def loss(self, model, batch) -> AuxOut:
        if batch.graphs is not None:
            return self._graph_loss(model, batch)
        noise = torch.from_numpy(
            self._rng.normal(0.0, self.sigma, size=tuple(batch.inp.shape)).astype(np.float32)
        ).to(batch.device)
        n_hat = model.forward_aux(batch.inp + noise, self.name)
        return AuxOut(loss=((n_hat - noise) ** 2).mean(), pred=n_hat, target=noise)

    def trivial_floor(self, endpoint, which: str = "test") -> Floor:
        """E[σ²] — predicting zero noise. Zero-mean noise makes this exactly the noise variance."""
        return Floor(float(self.sigma**2), "predict-zero", "variance of the injected noise")


@register
class BitMlmTask(AuxTask):
    """Masked-bit modelling on the fingerprint input — the vector-path analogue of MLM.

    Closest available stand-in for MolTTT's SMILES masked-language-modelling task, which is the
    objective its 422-fold null was measured on.
    """

    name = "bit_mlm"
    tier = "C_ssl"
    modality = "vector"
    target_kind = "input_derived"
    scalar_mse = False

    def __init__(self, mask_prob: float = 0.15, seed: int = 0, **kw):
        super().__init__(mask_prob=mask_prob, seed=seed, **kw)
        self.mask_prob = mask_prob
        self._rng = np.random.default_rng(seed)
        self._in_dim: int | None = None

    def fit(self, endpoint, encoder: str = "mlp"):
        self._in_dim = endpoint.n_features
        self.encoder = encoder
        self._fitted = True
        return self

    def build_targets(self, endpoint) -> None:
        return None

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        reject_branch(self.name, branch_depth)
        return nn.Sequential(
            nn.Linear(trunk_dim, trunk_dim), nn.ReLU(), nn.Linear(trunk_dim, self._in_dim)
        )

    def loss(self, model, batch) -> AuxOut:
        x = batch.inp
        keep = torch.from_numpy(
            (self._rng.random(tuple(x.shape)) >= self.mask_prob).astype(np.float32)
        ).to(batch.device)
        logits = model.forward_aux(x * keep, self.name)
        masked = 1.0 - keep
        # Score only the masked positions; averaging over all of them would let the (dominant)
        # visible bits carry the loss and make the objective near-trivial.
        per = nn.functional.binary_cross_entropy_with_logits(logits, x, reduction="none")
        loss = (per * masked).sum() / masked.sum().clamp_min(1.0)
        return AuxOut(loss=loss, pred=torch.sigmoid(logits), target=x)


@register
class ContrastiveTask(AuxTask):
    """NT-Xent invariance between two stochastic views — no target at all, but a projection head.

    Included because contrastive SSL is the family neither MolTTT nor BindTTT ever tested, so its
    ≈0 alignment (H2) is a genuine prediction here rather than a replication.
    """

    name = "contrastive"
    tier = "C_ssl"
    modality = "both"
    target_kind = "none"
    scalar_mse = False

    def __init__(self, temperature: float = 0.1, drop_prob: float = 0.2, seed: int = 0, **kw):
        super().__init__(temperature=temperature, drop_prob=drop_prob, seed=seed, **kw)
        self.temperature = temperature
        self.drop_prob = drop_prob
        self._rng = np.random.default_rng(seed)

    def build_targets(self, endpoint) -> None:
        return None

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        reject_branch(self.name, branch_depth)
        return nn.Sequential(nn.Linear(trunk_dim, trunk_dim), nn.ReLU(), nn.Linear(trunk_dim, 128))

    def _view(self, model, batch):
        if batch.graphs is not None:
            from ..models.graph import perturb_atom_features

            views = [perturb_atom_features(g, self.drop_prob, self._rng)[0] for g in batch.graphs]
            z = model.embed(rebatch_graphs(batch, views).inp)
        else:
            keep = torch.from_numpy(
                (self._rng.random(tuple(batch.inp.shape)) >= self.drop_prob).astype(np.float32)
            ).to(batch.device)
            z = model.embed(batch.inp * keep)
        return nn.functional.normalize(model.aux_heads[self.name](z), dim=-1)

    def loss(self, model, batch) -> AuxOut:
        a, b = self._view(model, batch), self._view(model, batch)
        n = a.shape[0]
        if n < 2:
            # NT-Xent has no negatives at batch size 1, so it degenerates to its *alignment* term
            # alone: pull the two views of the same molecule together. On L2-normalized projections
            # that is 1 - a·b.
            #
            # The previous `a.sum() * 0.0` returned a zero loss with a zero GRADIENT, so the
            # per-sample probe — which runs at batch size 1 — measured nothing and reported a
            # cosine of exactly 0.0000 across every cell. That would have read as a clean
            # confirmation of H2 (generic SSL does not align) when in fact no measurement occurred.
            return AuxOut(loss=(1.0 - (a * b).sum(dim=-1)).mean(), pred=None, target=None)
        logits = (a @ b.T) / self.temperature
        labels = torch.arange(n, device=a.device)
        loss = 0.5 * (
            nn.functional.cross_entropy(logits, labels)
            + nn.functional.cross_entropy(logits.T, labels)
        )
        return AuxOut(loss=loss, pred=None, target=None)

    def trivial_floor(self, endpoint, which: str = "test") -> Floor:
        """log(batch_size) — the chance level of an NT-Xent instance-discrimination problem.

        Batch-size dependent, so it is only meaningful against a recorded batch size. Reported at 64.
        """
        return Floor(float(np.log(64)), "uniform over the batch", "chance NT-Xent at batch size 64")
