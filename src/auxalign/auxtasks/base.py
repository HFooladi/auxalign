# Shape ported from ../MolTTT/molttt/core/aux_tasks/base.py @ 2026-08-02 (one object owning target
# + head + loss + views), generalized: MolTTT's tasks are all SMILES-token-shaped and all need a
# head. Here `needs_head=False` and `target_kind="none"` are first-class, because Tier-D output-space
# objectives are half of the interesting search space.
"""The ladder contract.

An `AuxTask` declares *what kind of information its target carries*, which is the axis the whole
study varies:

``target_kind="computable"``
    The target is a deterministic function of the molecule (cLogP, TPSA, an ECFP bit vector). The
    aux residual ``r_aux = ẑ − z`` is therefore **observable at test time** — the property that
    distinguishes this tier from everything MolTTT and BindTTT tried.
``target_kind="input_derived"``
    The target exists only because we corrupted the input (which atom was masked, what noise was
    added). ``r_aux`` is a fact about the corruption, not about chemistry.
``target_kind="none"``
    No target at all (prediction variance, augmentation consistency). The alignment collapses back
    to MolTTT's opaque ``g``, with no observable sign to carry a correlation.

``scalar_mse`` marks the tasks for which the exact decomposition
``cos(∇L_main, ∇L_aux) ≡ sign(r_main)·sign(r_aux)·cos(∇ŷ, ∇ẑ)`` holds. For anything else only
``cos ≡ sign(r_main)·g`` holds, and reporting ``h`` would be a category error.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

Tier = Literal["A_computable", "B_structure", "C_ssl", "D_output", "control"]
Modality = Literal["vector", "graph", "both"]
TargetKind = Literal["computable", "input_derived", "none"]


@dataclass
class AuxOut:
    """What an aux loss returns.

    `pred` and `target` are None exactly when the task has no target. For `scalar_mse` tasks both
    are (B,) tensors and their difference is the residual whose sign the mechanism turns on.
    """

    loss: torch.Tensor
    pred: torch.Tensor | None = None
    target: torch.Tensor | None = None


@dataclass
class Floor:
    """The loss a trivial predictor achieves — the bar an aux task must clear to carry any signal.

    BindTTT's denoising aux sat *at* its floor (aux loss 3.22 → 2.96 against a floor of 3.00), which
    made its null result ambiguous: was the gradient misaligned, or was there simply nothing to
    learn? Recording this separates the two.
    """

    value: float
    predictor: str
    note: str = ""


def reject_branch(task_name: str, branch_depth: int) -> None:
    """Refuse a split-point branch on a task that already chose its own head architecture.

    The capacity-conserved comparison the split-point grid rests on is `trunk depth k + branch depth
    D-k = D`. A task whose `create_head` returns its own `Linear -> ReLU -> Linear` would get those
    blocks *plus* the branch, so its real branch depth would exceed the recorded one and the
    accounting would silently stop holding — the `delaney4` failure mode (a difference of fitting
    setup reported as a difference of aux task) in a new costume. Loud beats silent.
    """
    if branch_depth:
        raise NotImplementedError(
            f"aux task {task_name!r} supplies its own multi-layer head, so branch_depth="
            f"{branch_depth} is undefined for it: the branch blocks would stack on top of the "
            "task's own hidden layer and the capacity-conserved split accounting would no longer "
            "hold. Run the split-point grid on tasks whose head is the base linear readout."
        )


class AuxTask(ABC):
    """One rung of the ladder."""

    name: str = "unnamed"
    tier: Tier = "C_ssl"
    modality: Modality = "both"
    target_kind: TargetKind = "computable"
    scalar_mse: bool = False
    # Whether the head is linear with an MSE loss, so it has a closed-form ridge optimum. This is
    # about the FITTING path and is deliberately separate from `scalar_mse`, which is about whether
    # the h-decomposition is exact. Conflating them once meant `clogp` (scalar) was fit by least
    # squares while `delaney4` (4-dim, same head type, same loss) fell through to SGD — so a
    # reported difference between them was a difference of fitting method, not of aux task.
    mse_head: bool = False
    needs_head: bool = True
    # Descriptors this target is BUILT FROM, dropped from the partial-correlation basis in
    # `measure.design.target_stats` alongside the task's own name. Without it a task derived from a
    # basis descriptor gets a degenerate partial correlation: `clogp_resid_y` is
    # `clogp - (a*y + b)`, so residualizing it on a basis containing `clogp` leaves `-a*resid(y)`,
    # which correlates with `resid(y)` at exactly +-1 by construction. That artifact inflated the
    # Phase-2 design-law fit from +0.31 to +0.54.
    basis_exclude: tuple[str, ...] = ()
    # Whether this task's target depends on the TRAINED model rather than on the molecule alone
    # (`oracle_residual`). Such a task cannot be fit before training, so the runner builds its head
    # from a placeholder, trains, then calls `prepare()` and re-fits. Flagged rather than
    # special-cased by name so a future model-dependent control gets the same handling.
    needs_trained_model: bool = False
    # Scope rule: an objective that cannot be evaluated on an unlabeled test molecule is useless for
    # TTT no matter how well it aligns. `oracle_*` controls set this False and are barred from any
    # deployable claim.
    test_time_available: bool = True
    # Featurizers that would leak this task's target into the input.
    forbidden_featurizers: tuple[str, ...] = ()

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.encoder: str = "mlp"  # set by fit(); a few tasks size their head from it
        self._targets: np.ndarray | None = None
        self._t_mean: np.ndarray | float = 0.0
        self._t_std: np.ndarray | float = 1.0
        self._fitted = False

    # ------------------------------------------------------------- targets --
    def build_targets(self, endpoint) -> np.ndarray | None:
        """Raw (unstandardized) targets for every row of `endpoint`, or None for headless tasks."""
        return None

    def fit(self, endpoint, encoder: str = "mlp") -> AuxTask:
        """Build targets and fit their standardization **on the train fold only**.

        Fitting on all rows would leak the test fold's target distribution into the aux loss, which
        is exactly the systematic-offset effect this repo measures — a leaked scaler would
        manufacture the result.

        `encoder` is passed because a few tasks size their head differently on the graph path (the
        denoising target is per-atom there, per-feature on the vector path); tasks that do not care
        ignore it.
        """
        self.encoder = encoder
        if endpoint.featurizer in self.forbidden_featurizers:
            raise ValueError(
                f"aux task {self.name!r} cannot run on featurizer {endpoint.featurizer!r}: its "
                "target is already an input column, so any alignment would be leakage, not chemistry."
            )
        t = self.build_targets(endpoint)
        if t is not None:
            t = np.asarray(t, dtype=np.float64)
            if t.ndim == 1:
                t = t[:, None]
            if self.standardize_targets:
                tr = t[endpoint.train]
                self._t_mean = tr.mean(axis=0)
                self._t_std = tr.std(axis=0) + 1e-8
                t = (t - self._t_mean) / self._t_std
            self._targets = t.astype(np.float32)
        self._fitted = True
        return self

    standardize_targets: bool = True

    @property
    def targets(self) -> np.ndarray:
        if self._targets is None:
            raise RuntimeError(f"{self.name!r} has no targets (target_kind={self.target_kind!r})")
        return self._targets

    def target_dim(self) -> int | None:
        """Output width of the aux head, or None if the task is headless."""
        if self._targets is None:
            return None
        return int(self._targets.shape[1])

    def batch_targets(self, batch) -> torch.Tensor:
        return torch.from_numpy(self.targets[batch.idx]).to(device=batch.device, dtype=batch.dtype)

    # ---------------------------------------------------------------- head --
    def create_head(
        self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0
    ) -> nn.Module | None:
        """The aux head, or None for a headless (Tier-D) objective.

        ``branch_depth`` gives the task its own private blocks before the readout — Sun et al.'s
        ``theta_s`` branch, whose counterpart on the main side is built by the same
        :func:`~auxalign.models.trunks.build_branch`. At the default 0 the head is a bare
        ``nn.Linear``, which is bitwise what this repo built before the argument existed.
        """
        from ..models.trunks import build_branch

        if not self.needs_head:
            return None
        d = self.target_dim()
        if d is None:
            raise RuntimeError(
                f"{self.name!r} declares needs_head but produced no targets; call fit() first"
            )
        return build_branch(trunk_dim, d, branch_depth, dropout)

    # ---------------------------------------------------------------- loss --
    @abstractmethod
    def loss(self, model, batch) -> AuxOut:
        """The aux loss on `batch`, plus prediction and target when it has them."""

    def residual(self, out: AuxOut) -> torch.Tensor | None:
        """``ẑ − z``, or None when the task has no target.

        The invariant a test pins: this is None **iff** ``target_kind == "none"``. Its *sign* is the
        observable half of the mechanism, so a task that silently returns None here would be
        indistinguishable from a Tier-D objective in the records.
        """
        if out.pred is None or out.target is None:
            return None
        return out.pred - out.target

    # ----------------------------------------------------------- lifecycle --
    def prepare(self, model, endpoint, encoder: str, device: str) -> None:
        """Post-training hook. No-op for every task whose target is a function of the molecule.

        Only `needs_trained_model` tasks (and Tier-D's `feat_stat_match`, which needs train-fold
        embedding statistics) do anything here.
        """
        return None

    # --------------------------------------------------------------- views --
    def make_views(self, batch, *, n_views: int, generator: np.random.Generator):
        """`n_views` stochastic views of `batch`. Deterministic tasks return the same batch back."""
        return [batch] * n_views

    # --------------------------------------------------------------- floor --
    def trivial_floor(self, endpoint, which: str = "test") -> Floor:
        """Loss of the best constant predictor, fit on the train fold, evaluated on `which`.

        For standardized MSE targets that is 1.0 by construction (variance of a z-scored variable),
        which is why the value is computed rather than assumed — a task whose targets are not
        standardized, or whose loss is not MSE, has a different floor.

        The predictor is always fit on **train**; `which` only picks the fold it is scored on. A
        val-fold floor is what an aux-task selection needs in order to stay blind to test — filtering
        candidates on a test-fold `aux_informative` would leak the fold the outcome is scored on
        straight back into the choice.
        """
        if self._targets is None:
            return Floor(
                float("nan"), "none", "headless objective has no target to be trivial about"
            )
        t = self._targets
        mean = t[endpoint.train].mean(axis=0)
        return Floor(
            float(((t[endpoint.idx(which)] - mean) ** 2).mean()),
            "train-mean",
            f"MSE of the train-fold mean on the {which} fold",
        )

    # -------------------------------------------------------------- report --
    def describe(self) -> dict:
        return {
            "aux": self.name,
            "tier": self.tier,
            "modality": self.modality,
            "target_kind": self.target_kind,
            "scalar_mse": self.scalar_mse,
            "needs_head": self.needs_head,
            "test_time_available": self.test_time_available,
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} name={self.name!r} tier={self.tier}>"


class ScalarRegressionTask(AuxTask):
    """Base for a single-number MSE target — the tier where the `h` decomposition is exact.

    Subclasses supply `values(smiles) -> np.ndarray` and nothing else.
    """

    tier: Tier = "A_computable"
    modality: Modality = "both"
    target_kind: TargetKind = "computable"
    scalar_mse = True
    mse_head = True
    needs_head = True

    def values(self, endpoint) -> np.ndarray:
        raise NotImplementedError

    def build_targets(self, endpoint) -> np.ndarray:
        return np.asarray(self.values(endpoint), dtype=np.float64)

    def loss(self, model, batch) -> AuxOut:
        z_hat = model.forward_aux(batch.inp, self.name).squeeze(-1)
        z = self.batch_targets(batch).squeeze(-1)
        return AuxOut(loss=((z_hat - z) ** 2).mean(), pred=z_hat, target=z)
