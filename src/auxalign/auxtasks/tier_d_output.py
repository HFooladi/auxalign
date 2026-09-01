"""Tier D — output-space objectives with **no aux head at all**.

These read the main head's output or the trunk embedding directly, so their gradient lives inside
the span of ∇ŷ by construction rather than by luck. That is a principled reason to expect nonzero
alignment which is completely different from Tier A's (which relies on the target correlating with
the label), and it is why the tier exists: if both Tier A and Tier D align but Tier B/C do not, the
mechanism is not "informative target" alone.

`needs_head=False` for all of them. `create_head` returns None, `head_params` returns `[]`, and no
optimizer must ever be handed a parameter group built from that empty list.

**These are measurement-and-TTT-only.** Jointly minimizing prediction variance during training
collapses the main head to a constant — the objective is trivially satisfiable by ignoring the
input — so they only ever appear at `trained_with_aux=False`, which is the transplant-relevant
condition anyway.
"""

from __future__ import annotations

import numpy as np
import torch

from ..batching import rebatch_graphs
from .base import AuxOut, AuxTask, Floor
from .registry import register


class _HeadlessTask(AuxTask):
    tier = "D_output"
    modality = "both"
    target_kind = "none"
    scalar_mse = False
    needs_head = False
    train_compatible = False  # see the module docstring

    def build_targets(self, endpoint) -> None:
        return None

    def create_head(self, trunk_dim: int, *, branch_depth: int = 0, dropout: float = 0.0):
        return None

    def trivial_floor(self, endpoint, which: str = "test") -> Floor:
        return Floor(float("nan"), "none", "output-space objective has no trivial-predictor floor")


def _perturbed(model, batch, drop_prob: float, rng: np.random.Generator) -> torch.Tensor:
    """Main-head prediction on one stochastic view of `batch`."""
    if batch.graphs is not None:
        from ..models.graph import perturb_atom_features

        views = [perturb_atom_features(g, drop_prob, rng)[0] for g in batch.graphs]
        return model.forward_main(rebatch_graphs(batch, views).inp)
    keep = torch.from_numpy(
        (rng.random(tuple(batch.inp.shape)) >= drop_prob).astype(np.float32)
    ).to(batch.device)
    return model.forward_main(batch.inp * keep)


@register
class VarianceMinTask(_HeadlessTask):
    """Minimize the variance of the main prediction across stochastic views.

    The regression analogue of TENT's entropy minimization — "be confident" expressed for a
    continuous output. Its gradient is exactly `∂Var(ŷ)/∂θ`, which lies in the span of ∇ŷ, so the
    label-free geometry term `g` is structurally nonzero. Whether that helps still depends entirely
    on whether reducing spread moves the prediction toward the label or away from it, which is the
    thing no label-free objective can know.
    """

    name = "variance_min"

    def __init__(self, n_views: int = 4, drop_prob: float = 0.1, seed: int = 0, **kw):
        super().__init__(n_views=n_views, drop_prob=drop_prob, seed=seed, **kw)
        self.n_views = n_views
        self.drop_prob = drop_prob
        self._rng = np.random.default_rng(seed)

    def loss(self, model, batch) -> AuxOut:
        preds = torch.stack(
            [_perturbed(model, batch, self.drop_prob, self._rng) for _ in range(self.n_views)]
        )
        return AuxOut(loss=preds.var(dim=0, unbiased=False).mean(), pred=None, target=None)


@register
class AugConsistencyTask(_HeadlessTask):
    """Squared difference between main predictions on two stochastic views.

    Same span as `variance_min` but a paired formulation, which is what most consistency-regularized
    TTT methods actually implement. Kept separate because the two differ in gradient scale, and
    scale is what the TTT step size interacts with.
    """

    name = "aug_consistency"

    def __init__(self, drop_prob: float = 0.1, seed: int = 0, **kw):
        super().__init__(drop_prob=drop_prob, seed=seed, **kw)
        self.drop_prob = drop_prob
        self._rng = np.random.default_rng(seed)

    def loss(self, model, batch) -> AuxOut:
        a = _perturbed(model, batch, self.drop_prob, self._rng)
        b = _perturbed(model, batch, self.drop_prob, self._rng)
        return AuxOut(loss=((a - b) ** 2).mean(), pred=None, target=None)


@register
class FeatStatMatchTask(_HeadlessTask):
    """Pull the batch's trunk-embedding statistics back toward the stored train-fold statistics.

    A differentiable CORAL/BN-adapt: the objective is explicitly "undo the covariate shift in
    feature space". It has no head and no target, but unlike the other two its gradient does *not*
    live in the span of ∇ŷ — it acts on the representation directly. It is the tier's internal
    control for whether output-space span is what matters.

    The reference statistics are first and second moments of the trunk embedding on the train fold,
    captured by `capture_reference` after training. Calling `loss` before that is an error, not a
    silent no-op, because a zero reference would make this a plain feature-norm penalty.
    """

    name = "feat_stat_match"

    def __init__(self, **kw):
        super().__init__(**kw)
        self._ref_mean: torch.Tensor | None = None
        self._ref_std: torch.Tensor | None = None

    def prepare(self, model, endpoint, encoder: str, device: str) -> None:
        """Capture the train-fold embedding statistics this objective pulls toward."""
        self.encoder = encoder
        self.capture_reference(model, endpoint, device)

    @torch.no_grad()
    def capture_reference(self, model, endpoint, device: str, batch_size: int = 256) -> None:
        """Record train-fold embedding moments. Must be called after training, before any measurement."""
        from ..batching import make_batch

        was_training = model.training
        model.eval()
        chunks = []
        for start in range(0, len(endpoint.train), batch_size):
            idx = endpoint.train[start : start + batch_size]
            chunks.append(model.embed(make_batch(endpoint, idx, self.encoder, device).inp))
        z = torch.cat(chunks)
        self._ref_mean = z.mean(dim=0).detach()
        self._ref_std = z.std(dim=0).detach() + 1e-6
        if was_training:
            model.train()

    def loss(self, model, batch) -> AuxOut:
        if self._ref_mean is None:
            raise RuntimeError(
                "feat_stat_match needs capture_reference(model, endpoint, device) first; without a "
                "reference this silently degenerates into a feature-norm penalty."
            )
        z = model.embed(batch.inp)
        d_mean = ((z.mean(dim=0) - self._ref_mean) ** 2).mean()
        # unbiased=False so this stays defined at batch size 1, which the per-sample probe uses.
        # The unbiased std has zero degrees of freedom there and returns NaN, which propagates
        # silently into the cosine — the whole level-(a) column for this task came back NaN before
        # this. With the biased estimator a single molecule has std exactly 0, so the second term is
        # a constant and the gradient comes entirely from the mean term. That is the correct
        # degenerate case: for one molecule, "match the train feature distribution" IS "match the
        # train feature mean".
        d_std = ((z.std(dim=0, unbiased=False) - self._ref_std) ** 2).mean()
        return AuxOut(loss=d_mean + d_std, pred=None, target=None)
