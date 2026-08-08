"""The three controls that bracket the instrument.

Nothing this repo reports is interpretable unless these behave. They are not baselines to beat —
they are the calibration that makes a middling number mean something:

* `null_random` — a target with no information at all. **Must** give mean cosine ≈ 0. If it does
  not, the measurement is manufacturing signal and every other number is suspect.
* `oracle_label` — the aux target *is* the main label. **Must** give mean cosine ≈ +1, because then
  `r_aux ≡ r_main` and `∇ẑ ≡ ∇ŷ` up to the head, so the identity forces it. This is the end-to-end
  check that the whole chain (batching, gradients, decomposition) is wired correctly.
* `oracle_residual` — the aux target is the trained model's own error. The cheating upper bound: no
  computable aux task can do better, so it says how much headroom the ladder is competing for.

The two oracles set `test_time_available=False` and are barred from every deployable claim.
"""

from __future__ import annotations

import hashlib

import numpy as np

from .base import ScalarRegressionTask
from .registry import register


@register
class NullRandomTask(ScalarRegressionTask):
    """A fixed random target, deterministic per molecule. The alignment floor.

    The value is derived from a hash of the SMILES rather than drawn from an RNG stream, so the same
    molecule gets the same target in every split, seed and process — the target carries no
    information about anything, but it is not *noise* that changes under re-measurement, which would
    confound "no alignment" with "unstable measurement".
    """

    name = "null_random"
    tier = "control"
    forbidden_featurizers = ()

    def values(self, endpoint) -> np.ndarray:
        out = np.empty(len(endpoint.smiles), dtype=np.float64)
        for i, s in enumerate(endpoint.smiles):
            h = hashlib.md5(f"null_random|{s}".encode()).digest()
            # Uniform in [0,1) from the first 8 bytes, then to a standard normal via the probit.
            u = int.from_bytes(h[:8], "big") / 2**64
            out[i] = np.sqrt(2.0) * _erfinv(2.0 * min(max(u, 1e-12), 1 - 1e-12) - 1.0)
        return out


def _erfinv(x: float) -> float:
    from scipy.special import erfinv

    return float(erfinv(x))


@register
class OracleLabelTask(ScalarRegressionTask):
    """The aux target IS the main label. Ceiling control — must reach cosine ≈ +1.

    Not deployable: it needs the label at test time, which is the whole thing TTT does not have.
    """

    name = "oracle_label"
    tier = "control"
    test_time_available = False
    standardize_targets = False  # the label is already z-scored on the train fold

    def values(self, endpoint) -> np.ndarray:
        return endpoint.y.astype(np.float64)


@register
class OracleResidualTask(ScalarRegressionTask):
    """The aux target is the trained model's own residual — the cheating upper bound.

    An aux task predicting `ŷ − y` has, by construction, exactly the information a TTT step would
    need. It answers "how much is on the table?" so a modest Tier-A number can be read against the
    achievable maximum rather than against zero.

    Targets are supplied by the caller after training (`set_residuals`), because they depend on the
    fitted model rather than on the molecule.
    """

    name = "oracle_residual"
    tier = "control"
    test_time_available = False
    needs_trained_model = True

    def __init__(self, **kw):
        super().__init__(**kw)
        self._residuals: np.ndarray | None = None

    def set_residuals(self, residuals: np.ndarray) -> OracleResidualTask:
        """Attach per-row residuals (standardized units), aligned with the endpoint's rows."""
        self._residuals = np.asarray(residuals, dtype=np.float64)
        return self

    def values(self, endpoint) -> np.ndarray:
        """Residuals if set, otherwise zeros.

        The zero placeholder is what lets the head be *shaped* before training, which has to happen
        because the model is built from its aux heads. It is never measured against: `prepare()`
        replaces it with real residuals and re-fits before any probe runs, and `_ready` records
        whether that happened so a placeholder can never be mistaken for a measurement.
        """
        if self._residuals is None:
            return np.zeros(len(endpoint.smiles), dtype=np.float64)
        if len(self._residuals) != len(endpoint.smiles):
            raise ValueError(
                f"residual vector has {len(self._residuals)} rows, endpoint has {len(endpoint.smiles)}"
            )
        return self._residuals

    @property
    def ready(self) -> bool:
        return self._residuals is not None

    def prepare(self, model, endpoint, encoder: str, device: str) -> None:
        """Compute the trained model's residuals and re-fit the targets on them."""
        from ..train import residuals

        self.set_residuals(residuals(model, endpoint, encoder, device))
        self.fit(endpoint, encoder)
