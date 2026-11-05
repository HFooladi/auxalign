"""Tests for the per-fold train/test distance measurements.

The failure this file mostly exists to prevent is not a wrong number, it is a **silently stale**
one. Fold membership is not part of the dedup key and cannot be (`CLAUDE.md`: the `_grouped_assign`
fix left AqSolDB's scaffold split at identical sizes with different molecules), so a re-run against
rows measured on an older splitter finds every key present, appends zero lines and reports success.
`test_a_stale_fold_sha_is_refused_not_reused` is that guard, and it asserts both halves: a corrupt
file raises *and* a correct one still loads. A reader that always raised would pass the first half.

The slow tests pin the numbers the SI table prints, against the counts actually measured over all
135 folds. They pin *exception sets* rather than violation counts, because a count passes through a
regression that moves which fold violates.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from auxalign.data.paper_folds import (
    PAPER_CURATION,
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    load_pins,
)
from auxalign.data.split_stats import (
    SPLIT_STATS_KEY_FIELDS,
    build_split_stats,
    fold_stats,
    guard_fold_identity,
    load_split_stats,
    run_provenance,
    simpd_counts,
    split_stats_record,
)

# --------------------------------------------------------------------------- #
# Unit: the measurement itself, on the synthetic endpoint (no data needed)
# --------------------------------------------------------------------------- #


@pytest.fixture
def synth():
    from auxalign.data.loaders import load_endpoint

    return load_endpoint("synthetic", split="random", seed=0, curation="raw")


@pytest.mark.unit
def test_fold_stats_do_not_mutate_the_endpoint(synth):
    """`CLAUDE.md`: measurement never mutates state. This reads an Endpoint; it must not touch it."""
    before = {
        "sim_to_train": None if synth.sim_to_train is None else synth.sim_to_train.copy(),
        "sim_bin": None if synth.sim_bin is None else synth.sim_bin.copy(),
        "X": synth.X.copy(),
        "y": synth.y.copy(),
        "train": synth.train.copy(),
        "test": synth.test.copy(),
    }
    fold_stats(synth)
    for key, old in before.items():
        new = getattr(synth, key)
        if old is None:
            assert new is None, key
        else:
            assert np.array_equal(old, new), f"{key} was mutated by fold_stats"


@pytest.mark.unit
def test_fold_stats_are_deterministic(synth):
    """No bootstrap, no RNG: two calls must agree to the bit, not approximately."""
    assert fold_stats(synth) == fold_stats(synth)


@pytest.mark.unit
def test_fold_stats_report_the_fold_sizes_it_measured(synth):
    m = fold_stats(synth)
    assert (m["n_train"], m["n_val"], m["n_test"]) == (
        len(synth.train),
        len(synth.val),
        len(synth.test),
    )


@pytest.mark.unit
def test_sum_s_prime_is_the_only_stored_difference(synth):
    """ΣG−ΣF′ is printed as −ΣS′ and never stored, so the two cannot disagree."""
    m = fold_stats(synth)
    assert "sum_s_prime" in m
    assert "g_minus_f" not in m and "sum_gf" not in m
    assert m["sum_s_prime"] == pytest.approx(m["sum_f_prime"] - m["sum_g"], abs=1e-9)


@pytest.mark.unit
def test_precomputed_fingerprints_match_computing_them_per_fold(synth):
    """The 135-fold run reuses one fingerprint matrix per endpoint; that must change no number."""
    from auxalign.data.similarity import morgan_bits
    from auxalign.data.spatial import spatial_fingerprints

    smiles = list(synth.smiles)
    passed = fold_stats(
        synth, fps_sim=morgan_bits(smiles, radius=2), fps_spatial=spatial_fingerprints(smiles)
    )
    assert passed == fold_stats(synth)


@pytest.mark.unit
def test_mismatched_precomputed_fingerprints_raise(synth):
    """Silently scoring a fold against the wrong molecules is the worst available outcome."""
    from auxalign.data.similarity import morgan_bits

    with pytest.raises(ValueError, match="rows for"):
        fold_stats(synth, fps_sim=morgan_bits(list(synth.smiles)[:3], radius=2))


@pytest.mark.unit
def test_a_record_carries_the_shas_of_the_fold_it_measured(synth):
    rec = split_stats_record(synth, fold_stats(synth), secs=0.0)
    for which in ("train", "val", "test"):
        assert rec[f"sha_{which}"] == synth.fold_sha(which)
    assert all(k in rec for k in SPLIT_STATS_KEY_FIELDS)
    assert rec["bootstrap"] is False  # the calibration choice, on every row


# --------------------------------------------------------------------------- #
# Unit: the staleness guards
# --------------------------------------------------------------------------- #


def _row(endpoint="aqsoldb", split="random", seed=0, **over):
    pin = load_pins()[fold_id(endpoint, split, seed)]
    rec = {
        "endpoint": endpoint,
        "curation": PAPER_CURATION,
        "split": split,
        "seed": seed,
        "sha_train": pin["sha_train"],
        "sha_val": pin["sha_val"],
        "sha_test": pin["sha_test"],
        "skip_reason": "",
        "n_train": pin["n_train"],
        "n_val": pin["n_val"],
        "n_test": pin["n_test"],
        "sim_topk": 0.5,
        "sim_topk_sd": 0.1,
        "sim_nn": 0.6,
        "frac_nn_close": 0.8,
        "sim_topk_val": 0.5,
        "sum_f_prime": 50.0,
        "sum_g": 35.0,
        "sum_s_prime": 15.0,
        "secs": 0.1,
    }
    rec.update(run_provenance())
    rec.update(over)
    return rec


@pytest.mark.unit
def test_a_stale_fold_sha_is_refused_not_reused(tmp_path):
    """Both halves matter: a corrupt file must raise AND a correct one must still load."""
    good = tmp_path / "good.jsonl"
    good.write_text(json.dumps(_row()) + "\n")
    assert len(load_split_stats(str(good))) == 1  # the guard is not simply always-on

    stale = tmp_path / "stale.jsonl"
    stale.write_text(json.dumps(_row(sha_test="0" * 64)) + "\n")
    with pytest.raises(ValueError, match=r"aqsoldb_random_seed0 \(test\)"):
        load_split_stats(str(stale))


@pytest.mark.unit
def test_an_unpinned_fold_is_named_rather_than_ignored():
    # Built from a pinned fold, then relabelled: `mw` is a real splitter in `splits.SPLITTERS` but
    # is not among the paper's pinned folds, so a row claiming one must be named, not skipped.
    row = _row()
    row["split"] = "mw"
    with pytest.raises(ValueError, match="not a pinned fold"):
        guard_fold_identity([row])


@pytest.mark.unit
def test_a_provenance_mismatch_is_refused(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(_row(fp_radius_spatial=2)) + "\n")
    with pytest.raises(ValueError, match="different settings"):
        load_split_stats(str(p))


@pytest.mark.unit
def test_a_row_missing_provenance_entirely_is_refused(tmp_path):
    """A pre-provenance row reads as a match under `.get(k)`; `provenance.guard` uses a sentinel."""
    row = _row()
    del row["fp_radius_spatial"]
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="different settings"):
        load_split_stats(str(p))


@pytest.mark.unit
def test_an_empty_file_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="split-stats"):
        load_split_stats(str(tmp_path / "missing.jsonl"))


@pytest.mark.unit
def test_build_is_idempotent(tmp_path):
    """A completed run appends zero lines -- the repo's standard harness invariant."""
    p = str(tmp_path / "s.jsonl")
    first = build_split_stats(
        p,
        endpoints=["synthetic"],
        splits=["random"],
        seeds=[0],
        curation="raw",
        check_pins=False,
        verbose=False,
    )
    n = len(first.records)
    assert n == 1
    second = build_split_stats(
        p,
        endpoints=["synthetic"],
        splits=["random"],
        seeds=[0],
        curation="raw",
        check_pins=False,
        verbose=False,
    )
    assert len(second.records) == n, "a completed cell was recomputed and appended again"


# --------------------------------------------------------------------------- #
# Slow: the numbers the SI table prints, over all 135 pinned folds
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def rows():
    """Every pinned fold's row, from the cache if it is complete and current."""
    try:
        got = load_split_stats()
    except (FileNotFoundError, ValueError) as exc:
        pytest.skip(
            f"results/split_stats.jsonl is absent or stale ({exc}); run `auxalign split-stats`"
        )
    return got


@pytest.fixture(scope="module")
def by(rows):
    return {(r["endpoint"], r["split"], int(r["seed"])): r for r in rows}


@pytest.fixture(scope="module")
def cells():
    out = [(e, s) for e in PAPER_ENDPOINTS for s in PAPER_SEEDS]
    # Assert the set before asserting over it: a loop over an empty collection is the vacuous pass
    # this file is most exposed to. `tests/test_paper_folds.py` sets the precedent.
    assert len(out) == 45
    return out


@pytest.mark.slow
def test_the_cache_covers_exactly_the_pinned_folds(by):
    assert len(by) == 135
    assert set(by) == {
        (e, s, d) for e in PAPER_ENDPOINTS for s in PAPER_SPLITS for d in PAPER_SEEDS
    }


@pytest.mark.slow
def test_aqsoldb_seed0_reproduces_the_pinned_spatial_statistics(by):
    """The acceptance gate. These nine values are also MolTTT's, so this pins cross-repo agreement
    on the statistic without a cross-repo import."""
    expected = {
        "random": (53.64, 37.57, -16.07),
        "scaffold": (39.00, 42.12, 3.11),
        "umap": (31.38, 56.69, 25.31),
    }
    for split, (f, g, gf) in expected.items():
        r = by[("aqsoldb", split, 0)]
        assert r["sum_f_prime"] == pytest.approx(f, abs=0.01), split
        assert r["sum_g"] == pytest.approx(g, abs=0.01), split
        assert -r["sum_s_prime"] == pytest.approx(gf, abs=0.01), split


@pytest.mark.slow
def test_umap_is_the_extreme_split_on_every_fold(by, cells):
    """The claim that is actually universal, 45/45 -- unlike the three-way ordering below."""
    for e, s in cells:
        sims = {sp: by[(e, sp, s)]["sim_topk"] for sp in PAPER_SPLITS}
        gfs = {sp: -by[(e, sp, s)]["sum_s_prime"] for sp in PAPER_SPLITS}
        assert sims["umap"] == min(sims.values()), f"{e} s{s}: umap is not the least similar"
        assert gfs["umap"] == max(gfs.values()), f"{e} s{s}: umap is not the most shifted"


@pytest.mark.slow
def test_the_three_way_ordering_holds_on_endpoint_means_and_names_its_exceptions(by, cells):
    """random > scaffold > umap holds on every endpoint mean but NOT on every fold.

    The exception set is pinned rather than counted: `<= 2 violations` would pass through a
    regression that moved the violation to a different fold.
    """
    for e in PAPER_ENDPOINTS:
        m = {
            sp: float(np.mean([by[(e, sp, s)]["sim_topk"] for s in PAPER_SEEDS]))
            for sp in PAPER_SPLITS
        }
        assert m["random"] > m["scaffold"] > m["umap"], f"{e}: {m}"

    bad = {
        (e, s)
        for e, s in cells
        if not (
            by[(e, "random", s)]["sim_topk"]
            > by[(e, "scaffold", s)]["sim_topk"]
            > by[(e, "umap", s)]["sim_topk"]
        )
    }
    assert bad == {("solubility_fang", 3), ("mdr1_er_fang", 4)}


@pytest.mark.slow
def test_scaffold_splits_lower_sum_g_on_five_endpoints(by):
    """ΣG is non-monotone in split severity, which is why it is a column and not a footnote.

    If this ever stops holding, the spatial family has collapsed into the similarity family and the
    table should shrink rather than keep a redundant column.
    """
    lowered = {
        e
        for e in PAPER_ENDPOINTS
        if float(np.mean([by[(e, "scaffold", s)]["sum_g"] for s in PAPER_SEEDS]))
        < float(np.mean([by[(e, "random", s)]["sum_g"] for s in PAPER_SEEDS]))
    }
    assert lowered == {
        "lipophilicity",
        "caco2_wang",
        "clearance_microsome",
        "hlm_fang",
        "solubility_fang",
    }


@pytest.mark.slow
def test_the_two_families_agree_except_on_sum_g(rows):
    """ΣF′ duplicates the existing axis; ΣG does not. The second half is the non-vacuous one."""
    from scipy.stats import spearmanr

    assert len(rows) == 135
    topk = [r["sim_topk"] for r in rows]
    assert spearmanr([r["sum_f_prime"] for r in rows], topk).statistic > 0.9
    assert abs(spearmanr([r["sum_g"] for r in rows], topk).statistic) < 0.6


@pytest.mark.slow
def test_no_fold_meets_both_simpd_criteria(rows):
    """Pins the counts the SI footnote quotes, so caption and data cannot drift apart."""
    c = simpd_counts(rows)
    assert (c["n_folds"], c["n_window"], c["n_sum_g"], c["n_both"]) == (135, 16, 1, 0)
    assert c["window_splits"] == ["umap"]
