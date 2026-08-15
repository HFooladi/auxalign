"""Structure curation: the traps it exists to avoid, and the invariants downstream code assumes.

Most of these are regression tests for specific wrong answers that `rdMolStandardize` will happily
produce. `ChargeParent` does not reject a molecule it cannot handle — it returns a plausible one.
Cisplatin becomes ammonia, ferrocene becomes cyclopentadiene, and each keeps the label measured on
the original compound. Nothing raises, so nothing catches it except a test that names the case.
"""

from __future__ import annotations

import argparse
import hashlib

import numpy as np
import pytest
from rdkit import Chem

from auxalign.data.curate import (
    COUNTERION_ELEMENTS,
    CURATION_DEFAULT,
    ORGANIC_ELEMENTS,
    REASON_LABEL_CONFLICT,
    REASON_METAL_COUNTERION,
    REASON_NO_ORGANIC_PARENT,
    REASON_TOO_SMALL,
    REASON_UNPARSEABLE,
    REASONS,
    curate_arrays,
    curate_smiles,
    standardize_one,
)
from auxalign.data.loaders import load_endpoint, synthetic
from auxalign.harness.records import KEY_FIELDS
from auxalign.joint import JOINT_KEY_FIELDS
from auxalign.phase2 import PHASE2_KEY_FIELDS
from auxalign.phase3 import TTT_KEY_FIELDS
from auxalign.stats.pooled import TRUNK_KEYS

pytestmark = pytest.mark.unit


def _curate(smiles, y, **kw):
    return curate_arrays("t", smiles, np.asarray(y, dtype=float), cache=False, **kw)


# --------------------------------------------------------------------------- #
# What must be rejected, and what must not
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "smiles,expected",
    [
        ("[Cr].[F].[F].[F]", "[Cr]"),
        ("O.[K].[Li].[Ti]", "O"),  # ChargeParent returns *water*
        ("N.N.Cl[Pt]Cl", "N"),  # cisplatin -> ammonia
        ("[Na+].[Cl-]", "Cl"),
        ("CCCC[Sn](CCCC)(CCCC)CCCC", None),  # tetrabutyltin: the Sn is bonded
    ],
)
def test_rejects_molecules_with_no_organic_fragment(smiles, expected):
    """None of these may survive, and in particular none may survive as `expected`.

    `expected` is what a naive pipeline returns: `ChargeParent` picks the largest fragment and
    hands back a real molecule, which then carries the inorganic compound's measured label into
    training. Naming the wrong answer is the point of the test.
    """
    curated, reason = standardize_one(smiles)
    assert curated is None
    assert reason == REASON_NO_ORGANIC_PARENT
    if expected is not None:
        assert curated != expected


@pytest.mark.parametrize(
    "smiles,naive",
    [
        ("[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1", "C1=CCC=C1"),  # ferrocene -> cyclopentadiene
        ("c1ccccc1.[Hg+2]", "c1ccccc1"),  # phenylmercury -> benzene
        ("CC(=O)[O-].[Nd+3]", "CC(=O)O"),  # neodymium acetate -> acetic acid
    ],
)
def test_rejects_bare_metal_cation_compounds(smiles, naive):
    """The metal is the substance here, not a spectator ion — so the whole row goes.

    These are the cases a bond-based metal test misses: an Fe(2+) or Hg(2+) written as a separate
    ionic fragment carries no bonds at all, so "reject anything with a bonded metal" passes it and
    the compound is silently reduced to `naive`. Only auditing the *discarded* fragments catches it.
    """
    curated, reason = standardize_one(smiles)
    assert curated is None, f"{smiles} survived as {curated!r} (naive answer: {naive})"
    assert reason == REASON_METAL_COUNTERION


@pytest.mark.parametrize(
    "smiles,expected",
    [
        ("CC(=O)[O-].[Na+]", "CC(=O)O"),
        ("[Na+].CC(=O)[O-]", "CC(=O)O"),  # fragment order must not matter
        ("Cl.CN1CCC(O)CC1", "CN1CCC(O)CC1"),  # HCl salt
        ("O=C([O-])CCCC(=O)[O-].[Ca+2]", "O=C(O)CCCC(=O)O"),
    ],
)
def test_keeps_alkali_and_alkaline_earth_salts(smiles, expected):
    """The other half of the trap: these are ordinary salts and must be desalted, not discarded.

    An element whitelist applied to the *raw* molecule rejects all of them, because it sees the Na
    or Ca. On AqSolDB that discards 515 legitimate carboxylates.
    """
    curated, reason = standardize_one(smiles)
    assert reason is None
    assert curated == expected


def test_element_whitelist_is_derived_from_the_graph_vocabulary():
    """Pinned so the fingerprint path and the graph path cannot drift onto different molecule sets.

    `models.graph.ELEMENTS` is the D-MPNN's atom-type vocabulary; anything outside it lands in that
    encoder's single "other" slot. If curation admitted elements the graph model cannot represent,
    an endpoint's membership would depend on which encoder was reading it.
    """
    from rdkit.Chem import GetPeriodicTable

    from auxalign.models.graph import ELEMENTS

    pt = GetPeriodicTable()
    assert ORGANIC_ELEMENTS == frozenset({"H"} | {pt.GetElementSymbol(z) for z in ELEMENTS})
    assert ORGANIC_ELEMENTS < COUNTERION_ELEMENTS
    assert {"Li", "Na", "K", "Mg", "Ca"} <= COUNTERION_ELEMENTS
    # Zn/Ba/Al are excluded on purpose: AqSolDB holds the same carboxylate as its zinc and its
    # barium salt with logS 1.84 apart, so they are different substances.
    assert not ({"Zn", "Ba", "Al"} & COUNTERION_ELEMENTS)


def test_permanent_charge_survives_uncharging():
    """A quaternary ammonium cannot be neutralized; `Uncharger` must leave it charged."""
    curated, reason = standardize_one("CCCCCCCCCCCCCCCCCC[N+](C)(C)C.[Br-]")
    assert reason is None
    assert Chem.GetFormalCharge(Chem.MolFromSmiles(curated)) == 1


def test_rejects_unparseable_and_tiny():
    assert standardize_one("not a molecule!!!")[1] == REASON_UNPARSEABLE
    assert standardize_one("")[1] == REASON_UNPARSEABLE
    assert standardize_one(None)[1] == REASON_UNPARSEABLE
    assert standardize_one("[13CH4]")[1] == REASON_TOO_SMALL


def test_tautomers_are_not_canonicalized():
    """Documents the choice. Neither reference pipeline canonicalizes tautomers, and RDKit's
    `TautomerEnumerator` has documented chirality-loss and non-idempotency problems."""
    assert standardize_one("CC(=O)CC(=O)C")[0] == Chem.CanonSmiles("CC(=O)CC(=O)C")


# --------------------------------------------------------------------------- #
# Duplicate resolution
# --------------------------------------------------------------------------- #
def test_stereoisomers_merge_into_one_row():
    """The leakage fix. Our featurizers are chirality-blind, so these are one input vector."""
    res = _curate(["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"], [1.0, 1.4])
    assert len(res.smiles) == 1
    assert res.y[0] == pytest.approx(1.2)
    assert res.n_members[0] == 2
    assert res.spread[0] == pytest.approx(0.4)


def test_conflicting_group_is_dropped_whole():
    """Averaging a disagreement manufactures a label for a molecule nobody measured."""
    res = _curate(["C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"], [1.0, 3.0])
    assert len(res.smiles) == 0
    assert res.stats["n_conflict_groups"] == 1
    assert res.stats["n_dropped_conflict"] == 2
    assert res.reasons == [REASON_LABEL_CONFLICT, REASON_LABEL_CONFLICT]


def test_spread_threshold_is_inclusive():
    """Pins `<=` against `<`; a boundary flip would silently change every endpoint's size."""
    assert len(_curate(["CCO", "OCC"], [1.0, 2.0]).smiles) == 1  # spread exactly 1.0 -> kept
    assert len(_curate(["CCO", "OCC"], [1.0, 2.001]).smiles) == 0


def test_salt_and_free_acid_are_recognized_as_one_structure():
    """Desalting is what makes these a duplicate group at all; the flag records that it happened."""
    res = _curate(["CC(=O)O", "CC(=O)[O-].[Na+]"], [0.5, 0.7])
    assert len(res.smiles) == 1
    assert res.was_multicomponent[0]
    assert res.y[0] == pytest.approx(0.6)


# --------------------------------------------------------------------------- #
# Invariants downstream code relies on
# --------------------------------------------------------------------------- #
_FIXTURE = [
    "CC(=O)[O-].[Na+]",
    "C[C@H](N)C(=O)O",
    "CC(=O)CC(=O)C",
    "C(C(=O)[O-])[NH3+]",
    "C[N+](C)(C)C.[Br-]",
    "c1ccccc1O",
    "Cl.CN1CCC(O)CC1",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "C[N](=O)=O",
    "OCC(O)C(O)C(O)C(O)CO",
]


def test_idempotent():
    """Load-bearing, not decorative: `esol_delaney_exact` curates once to build its target and is
    then curated again by `endpoint_from_arrays`. If the second pass moved anything, the target
    would describe a molecule no longer in the dataset."""
    once, _ = curate_smiles(_FIXTURE)
    twice, _ = curate_smiles([s for s in once if s is not None])
    assert twice == [s for s in once if s is not None]


def test_deterministic_across_input_order():
    """Guards the (heavy_atoms, canonical_smiles) parent tie-break against fragment-order effects."""
    y = np.arange(len(_FIXTURE), dtype=float)
    a = _curate(_FIXTURE, y)
    order = list(range(len(_FIXTURE)))[::-1]
    b = _curate([_FIXTURE[i] for i in order], y[order])
    assert set(a.smiles) == set(b.smiles)
    assert dict(zip(a.smiles, a.y, strict=True)) == pytest.approx(
        dict(zip(b.smiles, b.y, strict=True))
    )


def test_every_row_is_accounted_for():
    """`skips are recorded, never silent`, as an assertion: no row may simply vanish."""
    smiles = _FIXTURE + ["[Cr].[F].[F].[F]", "garbage!!!", "[Fe+2].c1cc[cH-]c1.c1cc[cH-]c1"]
    res = _curate(smiles, np.arange(len(smiles), dtype=float))
    assert all(r is None or r in REASONS for r in res.reasons)
    n_survived = sum(1 for r in res.reasons if r is None)
    assert len(res.reasons) == len(smiles)
    assert n_survived == int(res.n_members.sum())
    assert res.stats["n_raw"] == len(smiles)
    assert (
        res.stats["n_raw"] == n_survived + res.stats["n_rejected"] + res.stats["n_dropped_conflict"]
    )


def test_stats_reports_every_reason_even_at_zero():
    """A partial table over endpoints must still have a stable column set."""
    res = _curate(["CCO"], [1.0])
    assert set(res.stats["rejected_by_reason"]) == set(REASONS)


def test_one_bad_row_does_not_void_the_batch():
    """The per-row try/except divergence from both reference implementations, which wrap the whole
    list comprehension and lose every molecule when one fails."""
    res = _curate(["CCO", "!!!not a molecule", "c1ccccc1O"], [1.0, 2.0, 3.0])
    assert len(res.smiles) == 2
    assert res.reasons[1] == REASON_UNPARSEABLE


def test_nonfinite_labels_are_dropped():
    res = _curate(["CCO", "c1ccccc1O"], [1.0, np.nan])
    assert len(res.smiles) == 1
    assert res.stats["rejected_by_reason"]["nonfinite_label"] == 1


def test_raw_version_is_an_identity_and_touches_no_rdkit(monkeypatch):
    import auxalign.data.curate as mod

    def explode(*a, **k):  # pragma: no cover - must never be reached
        raise AssertionError("raw curation called RDKit")

    monkeypatch.setattr(mod.Chem, "MolFromSmiles", explode)
    y = np.array([1.0, 2.0])
    res = curate_arrays("t", ["CC(=O)[O-].[Na+]", "CCO"], y, version="raw", cache=False)
    assert res.smiles == ["CC(=O)[O-].[Na+]", "CCO"]
    assert np.array_equal(res.y, y)
    assert np.array_equal(res.keep, np.arange(2))
    assert not res.was_multicomponent.any()


def test_unknown_version_raises():
    with pytest.raises(ValueError, match="unknown curation"):
        _curate(["CCO"], [1.0], version="v9")


def test_length_mismatch_raises():
    with pytest.raises(ValueError, match="targets"):
        _curate(["CCO", "CCC"], [1.0])


# --------------------------------------------------------------------------- #
# The axis
# --------------------------------------------------------------------------- #
def test_synthetic_is_pinned_to_raw():
    """`synthetic` feeds every fast test, and curation is NOT a no-op on it: the generator composes
    head+chain+tail, so it emits both "OC" and "CO" — one molecule, two rows. Curating collapses
    240 -> 235 and rewrites 125 of 240 strings. This endpoint's job is to be identical forever."""
    ep = synthetic(n=240, seed=0)
    assert ep.curation == "raw"
    assert len(ep.smiles) == 240
    digest = hashlib.md5("\x01".join(ep.smiles).encode()).hexdigest()
    assert digest == "1a3019a6fe032bf33ae432d253eabd21"


def test_curation_reaches_the_summary():
    ep = synthetic(n=64, seed=0)
    s = ep.summary()
    assert s["curation"] == "raw"
    for k in ("n_raw", "n_rejected", "n_merged_rows", "n_dropped_conflict", "n_multicomponent"):
        assert k in s


def test_curation_is_in_every_key_field_set():
    """Five separate sets, and missing any one is a silent-wrong-answer bug rather than a crash."""
    for name, fields in [
        ("KEY_FIELDS", KEY_FIELDS),
        ("PHASE2_KEY_FIELDS", PHASE2_KEY_FIELDS),
        ("TTT_KEY_FIELDS", TTT_KEY_FIELDS),
        ("JOINT_KEY_FIELDS", JOINT_KEY_FIELDS),
        ("TRUNK_KEYS", TRUNK_KEYS),
    ]:
        assert "curation" in fields, name


def test_checkpoint_rejects_legacy_rows_loudly(tmp_path):
    """A pre-curation JSONL row must raise, not be silently mapped to a `None` curation.

    Softening `Checkpoint._key` to `.get()` would give a legacy row key `(..., None, ...)` and a new
    raw row `(..., "raw", ...)` — two keys for one cell, so a re-run would duplicate every row
    instead of resuming. Loud is correct; the fix is to backfill the file.
    """
    import json

    from auxalign.harness.checkpoint import Checkpoint

    path = tmp_path / "legacy.jsonl"
    row = {f: "x" for f in KEY_FIELDS if f != "curation"}
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(KeyError, match="curation"):
        Checkpoint(str(path), KEY_FIELDS)


def test_curated_smiles_change_the_featurize_cache_key():
    """Pins the claim that curation needs no manual cache invalidation, rather than assuming it."""
    from auxalign.data.featurize import _content_key

    raw = ["CC(=O)[O-].[Na+]", "CCO"]
    curated = [s for s, _ in (standardize_one(s) for s in raw)]
    assert _content_key("t", raw, "morgan") != _content_key("t", curated, "morgan")


# --------------------------------------------------------------------------- #
# Real data
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_no_train_test_structure_leak_under_random_split():
    """The bug this whole module exists to fix.

    Before curation, 13.0% of AqSolDB's random-split test fold and 13.2% of Caco-2's were molecules
    already present in train — a different salt form or enantiomer of the same structure, identical
    to a chirality-blind featurizer. The random split is the in-distribution control arm that every
    shifted result is measured against, so this inflated the baseline it defines.
    """
    for name in ("esol_measured", "aqsoldb", "lipophilicity", "caco2_wang", "ld50_zhu"):
        ep = load_endpoint(name, split="random", seed=0, curation=CURATION_DEFAULT)
        assert len(set(ep.smiles)) == len(ep.smiles), f"{name}: duplicate structures survived"
        train = {ep.smiles[i] for i in ep.train}
        leaked = [i for i in ep.test if ep.smiles[i] in train]
        assert not leaked, f"{name}: {len(leaked)}/{len(ep.test)} test molecules also in train"


@pytest.mark.slow
def test_aqsoldb_curation_counts_are_pinned():
    """The headline table. These are the numbers the write-up quotes."""
    import pandas as pd

    from auxalign.data.loaders import _read_tdc_tab

    df = _read_tdc_tab("focalign/data/solubility_aqsoldb.tab")
    assert isinstance(df, pd.DataFrame)
    res = curate_arrays("aqsoldb_pinned", df["Drug"], df["Y"].to_numpy(float), cache=False)
    st = res.stats
    assert st["n_raw"] == 9982
    assert st["n_out"] == 8808
    assert st["rejected_by_reason"]["no_organic_parent"] == 367
    assert st["rejected_by_reason"]["metal_or_exotic_counterion"] == 158
    assert st["n_conflict_groups"] == 103
    assert st["n_multicomponent"] == 515


@pytest.mark.slow
def test_no_inorganics_survive_aqsoldb():
    ep = load_endpoint("aqsoldb", split="random", seed=0, curation=CURATION_DEFAULT)
    for smi in ep.smiles:
        mol = Chem.MolFromSmiles(smi)
        assert mol is not None
        els = {a.GetSymbol() for a in mol.GetAtoms()}
        assert "C" in els and els <= ORGANIC_ELEMENTS, smi


@pytest.mark.slow
def test_featurize_drops_nothing_after_curation():
    """Curation already guaranteed parseability, so `featurize`'s silent drop is dead code here."""
    from auxalign.data.featurize import featurize

    ep = load_endpoint("aqsoldb", split="random", seed=0, curation=CURATION_DEFAULT)
    _, _, keep = featurize("aqsoldb_keepcheck", ep.smiles, "morgan")
    assert np.array_equal(keep, np.arange(len(ep.smiles)))


@pytest.mark.slow
def test_esol_exact_target_is_computed_on_the_curated_structure():
    """Catches the ordering trap without paying for Gate 0a.

    `esol_delaney_exact` computes its target from RDKit descriptors. If curation ran after that,
    the target would describe the pre-desalting molecule and the endpoint would stop being exactly
    linear in the descriptors it is supposed to be exactly linear in.
    """
    from rdkit.Chem import Crippen, Descriptors

    from auxalign.data.loaders import DELANEY_COEF

    ep = load_endpoint("esol_delaney_exact", split="random", seed=0)
    want = []
    for smi in ep.smiles:
        mol = Chem.MolFromSmiles(smi)
        heavy = max(mol.GetNumHeavyAtoms(), 1)
        arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / heavy
        want.append(
            DELANEY_COEF["intercept"]
            + DELANEY_COEF["clogp"] * Crippen.MolLogP(mol)
            + DELANEY_COEF["mw"] * Descriptors.ExactMolWt(mol)
            + DELANEY_COEF["rotb"] * Descriptors.NumRotatableBonds(mol)
            + DELANEY_COEF["aromprop"] * arom
        )
    assert ep.inverse_y(ep.y) == pytest.approx(np.asarray(want), abs=1e-3)


# --------------------------------------------------------------------------- #
# Reading a two-arm results file
# --------------------------------------------------------------------------- #
def _write_rows(path, arms):
    import json

    with open(path, "w") as f:
        for arm in arms:
            f.write(json.dumps({**{k: "x" for k in KEY_FIELDS}, "curation": arm}) + "\n")


def test_reader_refuses_to_pool_two_curation_arms(tmp_path):
    """A results file holds both arms by design, so a reader that ignores the axis silently
    describes two different molecule sets as one dataset. Refusing is the only safe default:
    the right arm is not knowable from the file."""
    from auxalign.cli import _load_arm

    path = tmp_path / "mixed.jsonl"
    _write_rows(path, ["raw", "raw", "v1"])
    args = argparse.Namespace(path=str(path), curation=None)
    with pytest.raises(SystemExit) as e:
        _load_arm(args)
    assert e.value.code == 2


def test_reader_selects_the_requested_arm(tmp_path):
    from auxalign.cli import _load_arm

    path = tmp_path / "mixed.jsonl"
    _write_rows(path, ["raw", "raw", "v1"])
    assert len(_load_arm(argparse.Namespace(path=str(path), curation="v1"))) == 1
    assert len(_load_arm(argparse.Namespace(path=str(path), curation="raw"))) == 2


def test_reader_allows_a_single_arm_file_without_the_flag(tmp_path):
    """Back-compat: a file written before the axis existed, or one arm on its own, still reads."""
    from auxalign.cli import _load_arm

    path = tmp_path / "one.jsonl"
    _write_rows(path, ["v1", "v1"])
    assert len(_load_arm(argparse.Namespace(path=str(path), curation=None))) == 2


def test_reader_rejects_an_absent_arm(tmp_path):
    from auxalign.cli import _load_arm

    path = tmp_path / "one.jsonl"
    _write_rows(path, ["v1"])
    with pytest.raises(SystemExit) as e:
        _load_arm(argparse.Namespace(path=str(path), curation="raw"))
    assert e.value.code == 2
