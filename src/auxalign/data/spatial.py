# Ported from ../MolTTT/molttt/analysis/spatial_statistics.py @ 2026-11-05. Divergences:
#   1. Fingerprints come from `similarity.morgan_bits(radius=3)` rather than MolTTT's
#      `compute_morgan_fingerprints`. auxalign's `featurize.smiles_to_fp` never passes
#      `includeChirality`, so it already inherits RDKit's default `False` and is bit-identical to
#      `GetMorganGenerator(radius=3, fpSize=2048, includeChirality=False)`. That is an RDKit default
#      rather than an explicit argument here, so a test pins it.
#   2. `tanimoto_matrix` takes no `dtype`: auxalign's is float64-only, which is exactly what
#      MolTTT's `dtype=np.float64` call site existed to force.
#   3. `spatial_fingerprints` RAISES on an all-zero row. `morgan_bits` returns a zero vector for an
#      unparseable SMILES where MolTTT raised, and a zero vector scores Tanimoto 0.0 against
#      everything -- i.e. maximally distant from the whole training set, a plausible-looking number.
"""Spatial statistics (:math:`\\Sigma G`, :math:`\\Sigma F'`) for a train/test split.

The vocabulary benchmark papers use to describe *what kind of split this is*. Introduced in
chemistry by Rohrer and Baumann (JCIM 2008, 48, 704-718, the MUV paper) and adapted to train/test
splits by Landrum et al. (SIMPD, J. Cheminf. 2023, 15, 119).

Two cumulative distribution functions over Tanimoto distance ``t``:

``G(t)``   fraction of test molecules whose nearest *other test* molecule is within ``t``. High
           :math:`\\Sigma G` means a clumped, congeneric test set; low means a diverse one.
``F'(t)``  fraction of test molecules whose nearest *train* molecule is within ``t``. High
           :math:`\\Sigma F'` means high train-test similarity.
``S'(t)``  ``F'(t) - G(t)``. Negative means test molecules sit farther from the training pool than
           from each other.

The prime on ``F'`` marks a **direction reversal** of Rohrer and Baumann's ``F``, which measures
from a bootstrap sample of train-and-test to the nearest *test* molecule. It is not a complement.

SIMPD's own objective is stated as ``sum_G - sum_F'``, i.e. :math:`-\\Sigma S'`. Only
``sum_s_prime`` is returned here, and callers negate it; carrying both would put two columns that
are each other's negative one typo apart.

Reproducibility
---------------
Four choices decide whether these numbers are comparable with published ones, and none of them are
recoverable from a table of results, so they are pinned here and recorded alongside any output:

1. **Morgan fingerprints, radius 3, 2048 bits, no chirality** (:data:`SPATIAL_FP`). This is RDKit's
   ``GetMorganGenerator(radius=3)`` default, which is what the reference implementation passes; note
   it differs from this repo's own ``featurize.FP_RADIUS`` of 2, the model's input featurizer. Use
   :func:`spatial_fingerprints` rather than spelling the settings out at a call site.
2. **Distance = 1 - Tanimoto**, accumulated in float64. float32 puts exact grid ties on the wrong
   side of the ``<=`` comparison.
3. **A 101-point grid**, ``np.arange(0, 1.01, 0.01)`` (:data:`SPATIAL_GRID`), so each sum runs 0-101.
4. **No bootstrap.** The reference ``modified_spatial_stats`` resamples its reference set with
   replacement; :func:`spatial_statistics` uses the full training set. This is an empirical call,
   not a simplification: over MolTTT's 422 ChEMBL-34 folds the no-bootstrap median
   :math:`\\Sigma F'` is 55.68 and the bootstrap median is 53.79, against a published median of 55.9
   (95% CI of the median 54.5-57.4). No-bootstrap matches; bootstrap does not. It also makes the
   statistic deterministic, which a cached table wants.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .similarity import morgan_bits, tanimoto_matrix

__all__ = [
    "SPATIAL_FP",
    "SPATIAL_GRID",
    "distance_cdf",
    "nearest_neighbor_distances",
    "spatial_fingerprints",
    "spatial_statistics",
]

#: Distance grid the CDFs are evaluated on: 101 points, both endpoints exact.
SPATIAL_GRID: np.ndarray = np.arange(0, 1.01, 0.01)
SPATIAL_GRID.flags.writeable = False

#: Fingerprint settings the published statistics are computed against. These are RDKit's
#: ``GetMorganGenerator(radius=3)`` defaults, *not* this repo's radius-2 model input.
SPATIAL_FP: dict[str, Any] = {"radius": 3, "n_bits": 2048, "include_chirality": False}


def spatial_fingerprints(smiles: Sequence[str]) -> np.ndarray:
    """Fingerprint SMILES at the settings spatial statistics are defined on.

    A named function rather than two keyword arguments at each call site: the radius is the
    difference between reproducing the published numbers and quietly not.

    Args:
        smiles: SMILES strings.

    Returns:
        Bit matrix of shape ``(len(smiles), 2048)``, float64.

    Raises:
        ValueError: If any SMILES yields an all-zero fingerprint. `morgan_bits` returns zeros for
            an unparseable SMILES, and an all-zero row scores Tanimoto 0.0 against every reference
            -- a nearest-neighbour distance of 1.0, which is a legal value meaning "maximally
            distant" rather than "this molecule does not parse".
    """
    fps = morgan_bits(smiles, radius=SPATIAL_FP["radius"], n_bits=SPATIAL_FP["n_bits"])
    empty = np.flatnonzero(fps.sum(axis=1) == 0)
    if empty.size:
        bad = [smiles[i] for i in empty[:5]]
        raise ValueError(
            f"{empty.size} of {len(fps)} SMILES gave an all-zero fingerprint, e.g. {bad}. "
            "Unparseable or bit-free molecules would score as maximally distant from the training "
            "set rather than as an error; curate them out first."
        )
    return fps


def nearest_neighbor_distances(
    a_fps: np.ndarray,
    b_fps: np.ndarray,
    *,
    exclude_self: bool = False,
    block_size: int = 512,
) -> np.ndarray:
    """Tanimoto distance from each fingerprint in ``a_fps`` to its nearest in ``b_fps``.

    Args:
        a_fps: Query fingerprints, shape (n_a, n_bits), 0/1 values.
        b_fps: Reference fingerprints, shape (n_b, n_bits), 0/1 values.
        exclude_self: Skip the pairing of row ``i`` of ``a_fps`` with row ``i`` of ``b_fps``.
            Exclusion is **positional**, matching the reference implementation's ``ds.pop(i)`` --
            so a molecule duplicated elsewhere in the set still correctly yields a
            nearest-neighbour distance of 0. Requires matching row counts.
        block_size: Rows of ``a_fps`` scored per pass. Bounds peak memory at ``block_size * n_b``
            floats instead of ``n_a * n_b``; the result is a row-wise minimum, so blocking changes
            nothing but the footprint.

    Returns:
        float64 array of shape (n_a,). Entries are ``inf`` where ``b_fps`` offered no candidate at
        all (``exclude_self`` with a single row). The sentinel is ``inf`` rather than this repo's
        ``-1.0`` similarity convention precisely so that no grid point can count it.

    Raises:
        ValueError: If ``exclude_self`` is set and the two arrays differ in length, or if ``b_fps``
            is empty.
    """
    n_a, n_b = a_fps.shape[0], b_fps.shape[0]
    if exclude_self and n_a != n_b:
        raise ValueError(f"exclude_self requires matching row counts, got {n_a} and {n_b}")
    if n_b == 0:
        raise ValueError("b_fps is empty; no nearest neighbour is defined")

    out = np.empty(n_a, dtype=np.float64)
    for start in range(0, n_a, block_size):
        stop = min(start + block_size, n_a)
        # float64 (tanimoto_matrix is float64-only) so that a distance sitting exactly on a
        # SPATIAL_GRID point compares equal to it rather than one ulp above.
        dist = 1.0 - tanimoto_matrix(a_fps[start:stop], b_fps)
        if exclude_self:
            rows = np.arange(stop - start)
            dist[rows, start + rows] = np.inf
        out[start:stop] = dist.min(axis=1)
    return out


def distance_cdf(distances: np.ndarray, *, grid: np.ndarray = SPATIAL_GRID) -> np.ndarray:
    """Empirical CDF of ``distances``, evaluated on ``grid``.

    Args:
        distances: 1-D distances, typically from :func:`nearest_neighbor_distances`.
        grid: Increasing thresholds. Each point reports the fraction of distances ``<= t``
            (inclusive, as in the reference implementation).

    Returns:
        Array of shape ``(len(grid),)``, non-decreasing and within [0, 1].

    Raises:
        ValueError: If ``distances`` is empty.
    """
    distances = np.asarray(distances, dtype=np.float64)
    if distances.size == 0:
        raise ValueError("distances is empty; the CDF is undefined")
    grid = np.asarray(grid, dtype=np.float64)
    return (distances[None, :] <= grid[:, None]).mean(axis=1)


def spatial_statistics(
    test_fps: np.ndarray,
    train_fps: np.ndarray,
    *,
    grid: np.ndarray = SPATIAL_GRID,
) -> dict[str, Any]:
    """G, F' and S' curves and their sums for one train/test split.

    Args:
        test_fps: Held-out fingerprints, shape (n_test, n_bits).
        train_fps: Training-pool fingerprints, shape (n_train, n_bits).
        grid: Distance grid; defaults to :data:`SPATIAL_GRID`.

    Returns:
        Dict with ``g``, ``f_prime``, ``s_prime`` (arrays of ``len(grid)``), ``sum_g``,
        ``sum_f_prime``, ``sum_s_prime`` (floats), and ``n_test`` / ``n_train``.

        A statistic that is undefined comes back as an all-NaN curve and a NaN sum rather than an
        exception: ``G`` needs at least two test molecules, ``F'`` at least one training molecule.
        **The NaN matters.** With a single test molecule the self-excluded distance is ``inf``, no
        grid point counts it, and the sum would otherwise be 0.0 -- a value inside the legal range
        that reads as a real, extremely diverse test set.
    """
    grid = np.asarray(grid, dtype=np.float64)
    n_test, n_train = int(test_fps.shape[0]), int(train_fps.shape[0])

    g = np.full(len(grid), np.nan)
    if n_test >= 2:
        g = distance_cdf(
            nearest_neighbor_distances(test_fps, test_fps, exclude_self=True), grid=grid
        )

    f_prime = np.full(len(grid), np.nan)
    if n_test >= 1 and n_train >= 1:
        f_prime = distance_cdf(nearest_neighbor_distances(test_fps, train_fps), grid=grid)

    s_prime = f_prime - g
    return {
        "g": g,
        "f_prime": f_prime,
        "s_prime": s_prime,
        "sum_g": float(g.sum()),
        "sum_f_prime": float(f_prime.sum()),
        "sum_s_prime": float(s_prime.sum()),
        "n_test": n_test,
        "n_train": n_train,
    }
