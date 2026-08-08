"""Dissociation probes — the causal control the descriptor ladder cannot provide.

Phase 1 ranked fourteen RDKit descriptors and Phase 2a correlates that ranking against candidate
predictors. But the descriptors are an **observational** sample: `clogp` happens to have both a high
`|h|` and a high `|rho_sign|`, `mw` happens to have the second without the first, and nothing in the
design lets either factor be set independently. A correlation over fourteen points cannot say which
factor *causes* alignment.

These tasks can. Each holds one factor and moves the other, so the prediction is directional and the
falsifier is sharp — if `|cos|` fails to follow the factor that was moved, the two-factor framing is
wrong and the design law does not exist at this level of description.

| probe | moves | holds | predicted effect on `\\|cos\\|` |
|---|---|---|---|
| `clogp_resid_y` | strips F1 (label information) | the descriptor's own geometry | collapse |
| `clogp_monotone` | perturbs F2 (head direction) | F1 (the ordering, hence residual signs) | reduce |
| `probe_embed_orth` | forces `h ≈ 0` by construction | nothing — `rho` free | collapse to floor |
| `probe_label_snr*` | both, together | — | graded, calibrating the score |

**On using labels.** `clogp_resid_y` and `probe_label_snr*` read `y`, and the discipline that keeps them
honest differs between them. `clogp_resid_y` fits its residualization coefficients on the **train
fold only** and then applies a fixed linear rule to any molecule, so it is genuinely computable for
an unlabeled test molecule and keeps `test_time_available=True`. `probe_label_snr*` needs the
label
itself, so it is barred from every deployable claim, exactly as `oracle_label` is — and the
`probe`/`oracle` name prefix is what the registry enforces to keep that visible in any results table.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .base import ScalarRegressionTask
from .registry import register
from .tier_a_computable import _per_molecule

PROBE_TIER = "probe"


def _clogp_values(endpoint) -> np.ndarray:
    from rdkit.Chem import Crippen

    return _per_molecule(endpoint.smiles, Crippen.MolLogP)


@register
class ClogpResidYTask(ScalarRegressionTask):
    """`clogp` with its linear dependence on the label projected out, fit on the train fold.

    Strips factor F1 while leaving the target a deterministic function of the molecule. If
    informativeness about `y` is what drives `rho_sign`, this must collapse `|rho_sign|` toward the
    `null_random` floor; if `|cos|` survives, then whatever `clogp` was contributing was never about
    the label.

    The coefficients come from `y[train]` alone and are then applied unchanged to every row, which
    is exactly how the target would be built at deployment — so this stays test-time available. It
    is fit here rather than in `prepare()` because it needs no trained model, only train labels.
    """

    name = "clogp_resid_y"
    basis_exclude = ("clogp",)
    tier = PROBE_TIER
    target_kind = "computable"
    forbidden_featurizers = ("rdkit2d",)

    def values(self, endpoint) -> np.ndarray:
        t = _clogp_values(endpoint)
        tr = endpoint.train
        y = np.asarray(endpoint.y, dtype=np.float64)
        # Least squares of clogp on y over the train fold, then the residual everywhere.
        A = np.stack([y[tr], np.ones(len(tr))], axis=1)
        coef, *_ = np.linalg.lstsq(A, t[tr], rcond=None)
        return t - (coef[0] * y + coef[1])


@register
class ClogpMonotoneTask(ScalarRegressionTask):
    """A rank-preserving but strongly nonlinear map of `clogp` (rank-gauss).

    Intended as the F2-mover: same ordering of molecules by lipophilicity, hence the same
    information, but a different direction for the ridge head to land on.

    **It does not move F2, and that is the result.** On a pilot ESOL trunk it measured |h| = 0.268
    against `clogp`'s 0.272 and a slightly *higher* |cos|. So the head direction is set by the
    target's ordering, not its scale — a monotone reparameterization is close to a no-op for the
    geometry. Kept in the ladder because a probe that fails to move the factor it was aimed at is
    evidence about what `h` actually depends on, and because the pilot was one trunk at hidden=64;
    the sweep is what settles it.
    """

    name = "clogp_monotone"
    basis_exclude = ("clogp",)
    tier = PROBE_TIER
    target_kind = "computable"
    forbidden_featurizers = ("rdkit2d",)

    def values(self, endpoint) -> np.ndarray:
        from scipy.special import erfinv
        from scipy.stats import rankdata

        t = _clogp_values(endpoint)
        # Rank-gauss over all rows: monotone in `clogp`, so the ordering is preserved exactly.
        # Ties take the *average* rank rather than an arbitrary one, which matters — `argsort` of
        # an `argsort` splits equal clogp values by array position, so two identical molecules
        # would get different targets and the map would not be a function of the molecule at all.
        # Ranks use every row because the map must be defined for a test molecule too, and a rank
        # over a fixed molecule set is not a fitted statistic.
        u = (rankdata(t, method="average") - 0.5) / len(t)
        return np.sqrt(2.0) * erfinv(2.0 * u - 1.0)


@register
class EmbedOrthMainTask(ScalarRegressionTask):
    """A target built so that its head is `M`-orthogonal to the main head: `h ≈ 0` by construction.

    The direct causal test of F2. Take `w_⊥` orthogonal to `w_main` under the trunk metric
    `M = E[J Jᵀ]`, set the target to `Z w_⊥`, and the ridge head recovers `w_⊥` almost exactly
    because the target is *exactly linear* in the embedding. Then `h = cos_M(w_main, w_⊥) ≈ 0`
    whatever the residual signs do, so any surviving `|cos|` is evidence against the decomposition
    itself.

    Needs the trained trunk, so it follows the `oracle_residual` pattern: a zero placeholder shapes
    the head before training, `prepare()` installs the real target afterwards, and
    `finalize_aux_tasks` refits. Without that refit the head would be least-squares fit against the
    placeholder and come back exactly zero — the bug Phase 3 found in `oracle_residual`, where a
    zero head gives `∇ẑ = 0` and the task silently measures nothing.

    Not deployable: the target is defined by the trained trunk, not by the molecule.
    """

    name = "probe_embed_orth"
    tier = PROBE_TIER
    target_kind = "computable"
    test_time_available = False
    needs_trained_model = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self._values: np.ndarray | None = None

    def values(self, endpoint) -> np.ndarray:
        if self._values is None:
            return np.zeros(len(endpoint.smiles), dtype=np.float64)
        if len(self._values) != len(endpoint.smiles):
            raise ValueError(
                f"probe target has {len(self._values)} rows, endpoint has {len(endpoint.smiles)}"
            )
        return self._values

    @property
    def ready(self) -> bool:
        return self._values is not None

    # Molecules the metric is averaged over. `M` enters only through the single vector `M w_main`,
    # so this is 2 backward passes per molecule, not `hidden` — see `measure.design.metric_apply`.
    n_metric_rows = 64

    def prepare(self, model, endpoint, encoder: str, device: str) -> None:
        """Build `Z w_⊥` on the trained trunk and refit the target scaler."""
        from ..measure.design import head_vectors, metric_apply, train_embeddings

        hv = head_vectors(model, self.name)
        if hv is None:
            return
        w_main, _ = hv

        # Orthogonalize under the **exact** trunk metric. An earlier version used the embedding
        # covariance as a stand-in and measured |h| = 0.33 — mid-ladder, above `clogp`'s 0.27 — so
        # the probe was not forcing anything and would have read as just another null. `M` is
        # needed only as `u = M w_main`, and `cos_M(w_main, v) = uᵀv / ...`, so projecting any
        # vector off `u` makes the metric cosine exactly zero for the averaged metric.
        rows = endpoint.idx("test")
        rng = np.random.default_rng(12345)  # the fixed measurement RNG: probing stays reproducible
        if len(rows) > self.n_metric_rows:
            rows = np.sort(rng.choice(rows, size=self.n_metric_rows, replace=False))
        u = metric_apply(model, endpoint, rows, encoder, device, w_main[None, :])[0]

        v = rng.standard_normal(len(w_main))
        denom = float(u @ u)
        if denom <= 1e-24:
            return
        v = v - (float(u @ v) / denom) * u  # uᵀv = 0, hence cos_M(w_main, v) = 0

        Z = train_embeddings(model, endpoint, encoder, device, which="all")
        self._values = Z @ v
        self.fit(endpoint, encoder)


def _make_snr_task(level: float):
    tag = str(level).replace(".", "p")

    class _Task(ScalarRegressionTask):
        name = f"probe_label_snr{tag}"
        tier = PROBE_TIER
        target_kind = "label"
        test_time_available = False
        standardize_targets = False  # y is already train-fold z-scored; keep the SNR interpretable

        def values(self, endpoint) -> np.ndarray:
            y = np.asarray(endpoint.y, dtype=np.float64)
            # Deterministic per-molecule noise, hashed from the SMILES exactly as `null_random`
            # does, so the target does not change under re-measurement and "no alignment" can never
            # be confused with "unstable target".
            noise = np.empty(len(y), dtype=np.float64)
            for i, s in enumerate(endpoint.smiles):
                digest = hashlib.md5(f"label_snr|{tag}|{s}".encode()).digest()
                u = int.from_bytes(digest[:8], "big") / 2**64
                noise[i] = _probit(u)
            return y + level * noise

    _Task.__name__ = f"ProbeLabelSnr{tag.capitalize()}Task"
    _Task.__doc__ = (
        f"`y` plus deterministic noise at sigma={level}. One rung of the interpolation from "
        "`oracle_label` (cosine +1) to `null_random` (cosine 0), which calibrates what a given "
        "design score is worth in alignment units. Needs the label, so it is a probe, not a "
        "deployable task."
    )
    return register(_Task)


def _probit(u: float) -> float:
    from scipy.special import erfinv

    return float(np.sqrt(2.0) * erfinv(2.0 * min(max(u, 1e-12), 1 - 1e-12) - 1.0))


# Three rungs: mild, comparable-to-signal, and dominated by noise.
for _level in (0.25, 1.0, 4.0):
    _make_snr_task(_level)
