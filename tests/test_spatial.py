# Ported from ../MolTTT/tests/unit/analysis/test_spatial_statistics.py @ 2026-11-05.
# Divergences: fixtures build fingerprints through auxalign's float64 `morgan_bits`, so the
# hand-built bit arrays are float64 rather than uint8; four tests are added for the port's own
# divergences (the implicit includeChirality, the all-zero-row guard, and the G-saturation
# companion).
"""Tests for the spatial statistics (ΣG / ΣF′) of a train/test split.

These numbers exist to be compared against published ones, so the properties worth pinning are the
ones that would leave a plausible number in the table rather than raise.

Three are load-bearing:

``test_exact_grid_tie_is_counted_at_its_own_threshold`` — a distance that lands exactly on a grid
point must be counted there. Accumulate the Tanimoto in float32 and ``1 - 1/5`` becomes
0.800000011920929, which is *not* ``<= 0.80``, so the CDF steps one grid point late. Nothing fails;
ΣF′ is just wrong by ~0.08 on roughly one fold in five.

``test_single_test_molecule_gives_nan_not_zero`` — with one test molecule the self-excluded
neighbour distance is ``inf``, no grid point counts it, and ΣG would come out 0.0. Zero is inside
the legal range [0, 101] and reads as a maximally diverse test set.

``test_spatial_fingerprints_match_the_rdkit_generator_bit_for_bit`` — this port reuses
``similarity.morgan_bits`` instead of a dedicated fingerprinter, on the grounds that
``featurize.smiles_to_fp`` never passes ``includeChirality`` and so inherits RDKit's ``False``.
That is an inherited default, not an explicit argument, so it is pinned here: adding the argument
anywhere upstream makes every number in Table S2 non-comparable with the literature while raising
nothing.

The rest anchor the definition itself against RDKit and against hand-computed Jaccard values.
"""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

from auxalign.data.similarity import morgan_bits
from auxalign.data.spatial import (
    SPATIAL_FP,
    SPATIAL_GRID,
    distance_cdf,
    nearest_neighbor_distances,
    spatial_fingerprints,
    spatial_statistics,
)

pytestmark = pytest.mark.unit

# Small, valid, structurally varied SMILES so the real RDKit path runs.
MOLECULES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)O",
    "Cc1ccccc1",
    "CCc1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "OCC1OC(O)C(O)C(O)C1O",
]


@pytest.fixture
def fps():
    """Fingerprints for MOLECULES at the spatial-statistics settings."""
    return spatial_fingerprints(MOLECULES)


@pytest.fixture
def tie_pair():
    """Two 8-bit fingerprints whose Tanimoto distance is exactly 0.80.

    Intersection 1, union 5 -> similarity 1/5, distance 4/5. Exact in float64,
    0.800000011920929 in float32.
    """
    a = np.zeros((1, 8), dtype=np.float64)
    a[0, [0, 1]] = 1
    b = np.zeros((1, 8), dtype=np.float64)
    b[0, [0, 2, 3, 4]] = 1
    return a, b


# --------------------------------------------------------------------------- #
# The grid
# --------------------------------------------------------------------------- #


def test_grid_has_101_points_with_exact_endpoints():
    assert len(SPATIAL_GRID) == 101
    # Both endpoints must be exact: identical molecules give distance exactly 0.0 and disjoint ones
    # exactly 1.0, and each must be counted.
    assert SPATIAL_GRID[0] == 0.0
    assert SPATIAL_GRID[-1] == 1.0


def test_grid_is_immutable():
    # A module-level array callers could edit in place would silently change every table computed
    # afterwards in the same process.
    with pytest.raises(ValueError):
        SPATIAL_GRID[0] = 0.5


# --------------------------------------------------------------------------- #
# nearest_neighbor_distances
# --------------------------------------------------------------------------- #


def test_matches_rdkit_bulk_tanimoto_distance_exactly(fps):
    """The definition is RDKit's, so the arithmetic must agree bit-for-bit."""
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=SPATIAL_FP["radius"],
        fpSize=SPATIAL_FP["n_bits"],
        includeChirality=SPATIAL_FP["include_chirality"],
    )
    rdkit_fps = [generator.GetFingerprint(Chem.MolFromSmiles(s)) for s in MOLECULES]

    reference = np.array(
        [
            min(DataStructs.BulkTanimotoSimilarity(fp, rdkit_fps[4:], returnDistance=1))
            for fp in rdkit_fps[:4]
        ]
    )
    ours = nearest_neighbor_distances(fps[:4], fps[4:])
    assert np.array_equal(ours, reference)


def test_exact_grid_tie_is_counted_at_its_own_threshold(tie_pair):
    """A distance of exactly 0.80 belongs to grid point 0.80, not 0.81.

    This is the float32 regression. Under float32 the CDF first reaches 1.0 at index 81 instead of
    80 and ΣF′ is short by exactly one grid step.
    """
    a, b = tie_pair
    distances = nearest_neighbor_distances(a, b)
    assert distances[0] == 0.8  # exact, not approximately

    cdf = distance_cdf(distances)
    assert cdf[80] == 1.0
    assert cdf[79] == 0.0


def test_identical_fingerprints_are_distance_zero(fps):
    assert np.array_equal(nearest_neighbor_distances(fps, fps), np.zeros(len(fps)))


def test_disjoint_fingerprints_are_distance_one():
    a = np.zeros((1, 8), dtype=np.float64)
    a[0, :4] = 1
    b = np.zeros((1, 8), dtype=np.float64)
    b[0, 4:] = 1
    assert nearest_neighbor_distances(a, b)[0] == 1.0


def test_exclude_self_skips_the_diagonal(fps):
    """Without exclusion every molecule is its own neighbour and G is all zeros."""
    with_self = nearest_neighbor_distances(fps, fps)
    without_self = nearest_neighbor_distances(fps, fps, exclude_self=True)
    assert np.all(with_self == 0.0)
    assert np.all(without_self > 0.0)


def test_exclude_self_is_positional_so_duplicates_stay_at_zero():
    """A molecule duplicated elsewhere in the set has a real neighbour at 0.

    Exclusion drops row i only, matching the reference ``ds.pop(i)``. Dropping by *value* instead
    would report the duplicate as distant. Reachable here: `loaders.synthetic` is pinned to
    `curation="raw"` and emits both "OC" and "CO".
    """
    fps = spatial_fingerprints(["CCO", "c1ccccc1", "CCO"])
    distances = nearest_neighbor_distances(fps, fps, exclude_self=True)
    assert distances[0] == 0.0  # matched by the copy at index 2
    assert distances[2] == 0.0
    assert distances[1] > 0.0


def test_blocking_does_not_change_the_result(fps):
    whole = nearest_neighbor_distances(fps, fps, exclude_self=True, block_size=1024)
    blocked = nearest_neighbor_distances(fps, fps, exclude_self=True, block_size=3)
    assert np.array_equal(whole, blocked)


def test_exclude_self_on_mismatched_shapes_raises(fps):
    with pytest.raises(ValueError, match="matching row counts"):
        nearest_neighbor_distances(fps, fps[:3], exclude_self=True)


def test_empty_reference_set_raises(fps):
    with pytest.raises(ValueError, match="no nearest neighbour"):
        nearest_neighbor_distances(fps, fps[:0])


# --------------------------------------------------------------------------- #
# distance_cdf
# --------------------------------------------------------------------------- #


def test_cdf_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    cdf = distance_cdf(rng.uniform(0, 1, size=40))
    assert np.all(np.diff(cdf) >= 0)
    assert cdf.min() >= 0.0 and cdf.max() <= 1.0
    assert cdf[-1] == 1.0  # every distance is <= 1


def test_cdf_threshold_is_inclusive():
    # A single distance of exactly 0.5 must be counted at t=0.50.
    cdf = distance_cdf(np.array([0.5]))
    assert cdf[50] == 1.0
    assert cdf[49] == 0.0


def test_empty_distances_raises():
    with pytest.raises(ValueError, match="undefined"):
        distance_cdf(np.array([]))


# --------------------------------------------------------------------------- #
# spatial_statistics
# --------------------------------------------------------------------------- #


def test_identical_train_and_test_saturates_f_prime(fps):
    stats = spatial_statistics(fps, fps)
    # Every test molecule has an exact match in train -> F' is 1.0 everywhere.
    assert np.all(stats["f_prime"] == 1.0)
    assert stats["sum_f_prime"] == pytest.approx(101.0)


def test_identical_train_and_test_does_not_saturate_g(fps):
    """G self-excludes, so train == test must NOT saturate it.

    The companion to the test above, and not redundant with it: a bug wiring G to the
    *non*-self-excluded distances saturates both curves, passes
    `test_identical_train_and_test_saturates_f_prime`, and reports every split as maximally
    clumped. The asymmetry is the whole content of the G/F' distinction.
    """
    stats = spatial_statistics(fps, fps)
    assert stats["sum_g"] < stats["sum_f_prime"]
    assert stats["sum_s_prime"] > 0.0
    assert not np.all(stats["g"] == 1.0)


def test_fully_disjoint_train_leaves_only_the_last_grid_point():
    test = np.zeros((2, 8), dtype=np.float64)
    test[:, :4] = 1
    test[1, 0] = 0  # keep the two test molecules distinguishable
    train = np.zeros((2, 8), dtype=np.float64)
    train[:, 4:] = 1
    stats = spatial_statistics(test, train)
    # Distance is exactly 1.0, so only t=1.00 counts it.
    assert stats["sum_f_prime"] == pytest.approx(1.0)


def test_sums_are_the_curves_summed(fps):
    stats = spatial_statistics(fps[:4], fps[4:])
    assert stats["sum_g"] == pytest.approx(stats["g"].sum())
    assert stats["sum_f_prime"] == pytest.approx(stats["f_prime"].sum())
    assert stats["sum_s_prime"] == pytest.approx(stats["sum_f_prime"] - stats["sum_g"], abs=1e-9)


def test_sums_are_within_the_grid_range(fps):
    stats = spatial_statistics(fps[:4], fps[4:])
    for key in ("sum_g", "sum_f_prime"):
        assert 0.0 <= stats[key] <= len(SPATIAL_GRID)


def test_single_test_molecule_gives_nan_not_zero(fps):
    """ΣG is undefined with one test molecule; 0.0 would look like real diversity."""
    stats = spatial_statistics(fps[:1], fps[1:])
    assert np.isnan(stats["sum_g"])
    assert np.all(np.isnan(stats["g"]))
    assert np.isnan(stats["sum_s_prime"])
    # F' is still well defined with a single test molecule.
    assert not np.isnan(stats["sum_f_prime"])


def test_empty_train_pool_gives_nan_f_prime(fps):
    stats = spatial_statistics(fps, fps[:0])
    assert np.isnan(stats["sum_f_prime"])
    assert not np.isnan(stats["sum_g"])


def test_is_deterministic(fps):
    """The reference implementation bootstraps its reference set; this one does not.

    Reintroducing the resample would move ΣF′ by ~2 units and break agreement with the published
    median (55.68 no-bootstrap vs 53.79 bootstrap vs 55.9 published).
    """
    first = spatial_statistics(fps[:4], fps[4:])
    second = spatial_statistics(fps[:4], fps[4:])
    assert first["sum_f_prime"] == second["sum_f_prime"]
    assert np.array_equal(first["f_prime"], second["f_prime"])


def test_reports_the_split_sizes(fps):
    stats = spatial_statistics(fps[:3], fps[3:])
    assert stats["n_test"] == 3
    assert stats["n_train"] == len(MOLECULES) - 3


# --------------------------------------------------------------------------- #
# spatial_fingerprints -- the port's own divergences
# --------------------------------------------------------------------------- #


def test_uses_the_published_fingerprint_settings():
    assert SPATIAL_FP == {"radius": 3, "n_bits": 2048, "include_chirality": False}
    assert spatial_fingerprints(["CCO"]).shape == (1, 2048)


def test_spatial_fingerprints_match_the_rdkit_generator_bit_for_bit():
    """Pins the claim that justified reusing `morgan_bits` instead of a new fingerprinter.

    `featurize.smiles_to_fp` does not pass `includeChirality`, so radius-3 `morgan_bits` is
    RDKit's published setting *by inheritance*. If that ever stops being true the statistics stop
    being comparable with the literature, and nothing else in the repo would notice.
    """
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=SPATIAL_FP["radius"],
        fpSize=SPATIAL_FP["n_bits"],
        includeChirality=SPATIAL_FP["include_chirality"],
    )
    for smi in MOLECULES:
        reference = generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smi))
        assert np.array_equal(spatial_fingerprints([smi])[0], reference.astype(np.float64))


def test_spatial_fingerprints_ignore_stereochemistry():
    """``include_chirality=False`` is what the published numbers are computed on."""
    enantiomers = spatial_fingerprints(["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"])
    assert np.array_equal(enantiomers[0], enantiomers[1])


def test_unparseable_smiles_raises_rather_than_scoring_maximally_distant():
    """An all-zero row is a legal fingerprint that means "distance 1.0 from everything".

    `morgan_bits` returns zeros where MolTTT's fingerprinter raised, so the guard is this port's
    own. The second assertion names the wrong answer, so the guard cannot be deleted as redundant.
    """
    with pytest.raises(ValueError, match="all-zero fingerprint"):
        spatial_fingerprints(["CCO", "not_a_smiles"])

    unguarded = morgan_bits(["not_a_smiles"], radius=SPATIAL_FP["radius"])
    assert unguarded.sum() == 0.0
    assert nearest_neighbor_distances(unguarded, spatial_fingerprints(["CCO"]))[0] == 1.0
