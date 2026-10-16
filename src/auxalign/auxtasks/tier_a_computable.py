"""Tier A — computable, *task-informative* targets. The core hypothesis.

Every target here is a deterministic RDKit function of the molecule, so it is available for an
unlabeled test molecule; and every one is physically related to solubility, so the model's error on
it should co-vary with its error on the label. That combination is what BindTTT's docking-score
proxy had (+0.075 alignment) and what none of its four genuine SSL tasks had (≈0).

All of these are barred from the ``rdkit2d`` featurizer: the target is literally an input column
there, so any alignment would be measuring a shortcut rather than chemistry.
"""

from __future__ import annotations

import numpy as np
import torch.nn as nn
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from .base import AuxOut, AuxTask, ScalarRegressionTask, reject_branch
from .registry import register


def _per_molecule(smiles_list, fn) -> np.ndarray:
    out = np.zeros(len(smiles_list), dtype=np.float64)
    for i, s in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(s)
        out[i] = 0.0 if mol is None else float(fn(mol))
    out[~np.isfinite(out)] = 0.0
    return out


def _aromatic_proportion(mol) -> float:
    heavy = mol.GetNumHeavyAtoms()
    if heavy == 0:
        return 0.0
    return sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / heavy


# Each entry: (registry name, RDKit callable, the rdkit2d column it would duplicate).
_SCALARS = {
    "clogp": (Crippen.MolLogP, "MolLogP"),
    "tpsa": (Descriptors.TPSA, "TPSA"),
    "mw": (Descriptors.ExactMolWt, "ExactMolWt"),
    "hbd": (rdMolDescriptors.CalcNumHBD, "NumHDonors"),
    "hba": (rdMolDescriptors.CalcNumHBA, "NumHAcceptors"),
    "rotb": (Descriptors.NumRotatableBonds, "NumRotatableBonds"),
    "fcsp3": (rdMolDescriptors.CalcFractionCSP3, "FractionCSP3"),
    "aromprop": (_aromatic_proportion, None),  # not an rdkit2d column; safe on both featurizers
}


# Featurizers that embed a descriptor OUTSIDE the rdkit2d block, per task name. `morgan_clogp`
# appends cLogP to the Morgan bits as the "just give the model the descriptor" baseline, so the
# `clogp` task would be predicting one of its own inputs there.
_EXTRA_FORBIDDEN = {"clogp": ("morgan_clogp", "morgan_clogp_rawbits")}


def _make_scalar_task(task_name: str, fn, leaked_column: str | None):
    class _Task(ScalarRegressionTask):
        name = task_name
        forbidden_featurizers = (("rdkit2d",) if leaked_column else ()) + _EXTRA_FORBIDDEN.get(
            task_name, ()
        )

        def values(self, endpoint) -> np.ndarray:
            return _per_molecule(endpoint.smiles, fn)

    _Task.__name__ = f"{task_name.capitalize()}Task"
    _Task.__doc__ = (
        f"Predict RDKit {leaked_column or task_name} from the shared trunk. "
        "Computable at test time; scalar MSE, so the h-decomposition is exact."
    )
    return register(_Task)


for _n, (_fn, _col) in _SCALARS.items():
    _make_scalar_task(_n, _fn, _col)


@register
class Delaney4Task(AuxTask):
    """Predict all four descriptors of Delaney's published ESOL equation at once.

    ``logS = 0.16 − 0.63·cLogP − 0.0062·MW + 0.066·RotB − 0.74·AromaticProportion``

    On the `esol_delaney` endpoint the label is *exactly* a linear function of this vector, so the
    main and aux Jacobians must span overlapping directions. That makes it the strongest non-oracle
    positive control the ladder has, and Phase 0 requires it to be at least as aligned as `clogp`.
    """

    name = "delaney4"
    tier = "A_computable"
    modality = "both"
    target_kind = "computable"
    scalar_mse = False  # 4-dim target: only cos ≡ s_main·g holds, not the h split
    mse_head = True  # linear head + MSE loss -> closed-form ridge, same path as clogp
    forbidden_featurizers = ("rdkit2d",)

    def build_targets(self, endpoint) -> np.ndarray:
        s = endpoint.smiles
        return np.stack(
            [
                _per_molecule(s, Crippen.MolLogP),
                _per_molecule(s, Descriptors.ExactMolWt),
                _per_molecule(s, Descriptors.NumRotatableBonds),
                _per_molecule(s, _aromatic_proportion),
            ],
            axis=1,
        )

    def loss(self, model, batch) -> AuxOut:
        z_hat = model.forward_aux(batch.inp, self.name)
        z = self.batch_targets(batch)
        return AuxOut(loss=((z_hat - z) ** 2).mean(), pred=z_hat, target=z)


@register
class Rdkit2dPCATask(AuxTask):
    """Predict the top principal components of the full ~200-descriptor RDKit block.

    A broad physicochemical summary rather than a hand-picked descriptor — it tests whether the
    alignment in Tier A comes from *specific* solubility-relevant chemistry (in which case `clogp`
    beats this) or from generic physchem information (in which case this is competitive).

    The PCA basis is fit on the train fold inside `build_targets`, before the base class's target
    standardization runs, so no test-fold structure enters the target definition.
    """

    name = "rdkit2d_pca8"
    tier = "A_computable"
    modality = "both"
    target_kind = "computable"
    scalar_mse = False
    forbidden_featurizers = ("rdkit2d",)

    def __init__(self, n_components: int = 8, **kw):
        super().__init__(n_components=n_components, **kw)
        self.n_components = n_components

    def build_targets(self, endpoint) -> np.ndarray:
        from sklearn.decomposition import PCA

        from ..data.featurize import featurize

        # Through the cached featurizer, not smiles_to_rdkit2d in a loop: the ~200-descriptor block
        # over ~10k molecules is expensive, and the runner re-instantiates aux tasks once per trunk
        # (24x in a full sweep). featurize() is content-keyed, so this costs once per dataset.
        D, _, _ = featurize(f"{endpoint.name}_pca_src", endpoint.smiles, "rdkit2d")
        D = D.astype(np.float64)
        mu = D[endpoint.train].mean(axis=0)
        sd = D[endpoint.train].std(axis=0) + 1e-8
        Z = np.clip((D - mu) / sd, -10.0, 10.0)
        pca = PCA(n_components=self.n_components, random_state=0).fit(Z[endpoint.train])
        return pca.transform(Z)

    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module:
        reject_branch(self.name, branch_depth)
        return nn.Sequential(
            nn.Linear(trunk_dim, trunk_dim), nn.ReLU(), nn.Linear(trunk_dim, self.target_dim())
        )

    def loss(self, model, batch) -> AuxOut:
        z_hat = model.forward_aux(batch.inp, self.name)
        z = self.batch_targets(batch)
        return AuxOut(loss=((z_hat - z) ** 2).mean(), pred=z_hat, target=z)
