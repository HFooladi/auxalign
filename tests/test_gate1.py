"""Gate 1 logic, tested on synthetic records.

The gate decides whether Phase 1 succeeded, so it has to be right *before* the sweep lands —
otherwise the first time it runs is also the first time it is debugged, against data whose answer is
unknown.
"""

from __future__ import annotations

import pytest

from auxalign.gates import gate_1
from auxalign.harness import alignment_record

pytestmark = pytest.mark.unit

SHIFTED = ("scaffold", "umap", "mw")


def _row(split, encoder, aux, seed, *, cos, ci_lo, informative=True, skip=""):
    return alignment_record(
        {
            "endpoint": "aqsoldb",
            "split": split,
            "encoder": encoder,
            "hidden": 512,
            "featurizer": "morgan",
            "aux": aux,
            "regime": "probe",
            "seed": seed,
            "tier": "A_computable",
            "modality": "both",
            "target_kind": "computable",
            "scalar_mse": True,
            "needs_head": True,
        },
        {
            "mean_cosine": cos,
            "ci_lo": ci_lo,
            "ci_hi": cos + 0.05,
            "rho_sign": -0.4,
            "aux_informative": informative,
            "n": 500,
        },
        skip_reason=skip,
    )


def _panel(winner_cos=0.05, winner_ci=0.01, others_cos=0.001, informative=True):
    """Two encoders x 3 shifted splits + random, with `clogp` as the only positive task."""
    rows = []
    for enc in ("dmpnn", "mlp"):
        for split in (*SHIFTED, "random"):
            for seed in (0, 1, 2):
                is_shifted = split != "random"
                rows.append(
                    _row(
                        split,
                        enc,
                        "clogp",
                        seed,
                        cos=winner_cos if is_shifted else 0.001,
                        ci_lo=winner_ci if is_shifted else -0.01,
                        informative=informative,
                    )
                )
                for other in ("ecfp1024", "mask_atom", "denoise_feat", "null_random"):
                    rows.append(_row(split, enc, other, seed, cos=others_cos, ci_lo=-0.01))
    return rows


def test_gate1_passes_when_a_task_survives_at_both_encoders():
    r = gate_1(_panel())
    assert r["checks"][0]["passed"], "clogp should survive"
    assert [s["aux"] for s in r["survivors"]] == ["clogp"]
    assert r["passed"]


def test_gate1_fails_when_the_task_survives_at_only_one_encoder():
    """A task that only works under one architecture is not a chemical finding."""
    rows = [x for x in _panel() if not (x["encoder"] == "mlp" and x["aux"] == "clogp")]
    rows += [
        _row(sp, "mlp", "clogp", s, cos=0.001, ci_lo=-0.01) for sp in SHIFTED for s in (0, 1, 2)
    ]
    assert not gate_1(rows)["checks"][0]["passed"]


def test_gate1_fails_when_only_one_shifted_split_survives():
    rows = [x for x in _panel() if not (x["aux"] == "clogp" and x["split"] in ("umap", "mw"))]
    rows += [
        _row(sp, e, "clogp", s, cos=0.001, ci_lo=-0.01)
        for sp in ("umap", "mw")
        for e in ("dmpnn", "mlp")
        for s in (0, 1, 2)
    ]
    assert not gate_1(rows)["checks"][0]["passed"]


def test_gate1_requires_the_aux_task_to_be_informative():
    """A task sitting at its trivial-predictor floor cannot count, however significant it looks.

    BindTTT's denoising aux started at its floor, which is what made its null ambiguous.
    """
    assert not gate_1(_panel(informative=False))["checks"][0]["passed"]


def test_gate1_ignores_the_random_split_but_warns_about_it():
    """Significance on the ID control is a warning, not a success — H3 predicts ~0 without shift."""
    rows = [x for x in _panel() if not (x["split"] == "random" and x["aux"] == "clogp")]
    rows += [
        _row("random", e, "clogp", s, cos=0.05, ci_lo=0.02)
        for e in ("dmpnn", "mlp")
        for s in (0, 1, 2)
    ]
    r = gate_1(rows)
    assert r["id_split_hits"], "an ID-split hit must be surfaced"
    # Both encoders must appear — the comprehension bug reported only the last one.
    assert {h.split("/")[0] for h in r["id_split_hits"]} == {"dmpnn", "mlp"}


def test_gate1_skipped_cells_do_not_count_as_evidence():
    rows = _panel()
    rows += [
        _row(sp, "mlp", "mask_atom", s, cos=0.9, ci_lo=0.8, skip="graph-only")
        for sp in SHIFTED
        for s in (0, 1, 2)
    ]
    assert "mask_atom" not in [s["aux"] for s in gate_1(rows)["survivors"]]


def test_gate1_reports_encoder_rank_agreement():
    r = gate_1(_panel())
    assert r["rank_n"] >= 4
    assert -1.0 <= r["rank_corr"] <= 1.0


def test_gate1_format_is_readable_on_a_null_result():
    from auxalign.gates import format_gate1

    rows = [
        _row(sp, e, a, s, cos=0.001, ci_lo=-0.01)
        for sp in SHIFTED
        for e in ("dmpnn", "mlp")
        for a in ("clogp", "ecfp1024")
        for s in (0, 1, 2)
    ]
    text = format_gate1(gate_1(rows))
    assert "No aux task survived" in text
    assert "negative result" in text


def test_gate1_rejects_a_task_that_is_equally_aligned_in_distribution():
    """Significance without a shift effect is not evidence for H3.

    On AqSolDB's random split the test fold has ~998 near-singleton scaffolds, so the clustered
    standard error is ~0.003 and a mean cosine of +0.016 clears "CI excludes zero" — 15 cells did,
    on the in-distribution control. A gate resting on significance alone would pass almost anything
    at this n. What discriminates is whether shift RAISES the alignment.
    """
    # clogp is significant on the shifted splits but no larger than on `random`.
    rows = [x for x in _panel() if x["aux"] != "clogp"]
    for enc in ("dmpnn", "mlp"):
        for s in (0, 1, 2):
            for sp in SHIFTED:
                rows.append(_row(sp, enc, "clogp", s, cos=0.05, ci_lo=0.01))
            rows.append(_row("random", enc, "clogp", s, cos=0.05, ci_lo=0.01))
    r = gate_1(rows)
    assert "clogp" not in [s["aux"] for s in r["survivors"]]
    assert r["shift_ratios"]["clogp"] < 2.0


def test_gate1_accepts_a_task_whose_alignment_grows_with_shift():
    """The H3 shape: ~0 in-distribution, clearly positive under shift."""
    rows = [x for x in _panel() if x["aux"] != "clogp"]
    for enc in ("dmpnn", "mlp"):
        for s in (0, 1, 2):
            for sp in SHIFTED:
                rows.append(_row(sp, enc, "clogp", s, cos=0.05, ci_lo=0.01))
            rows.append(_row("random", enc, "clogp", s, cos=0.002, ci_lo=-0.01))
    r = gate_1(rows)
    assert "clogp" in [s["aux"] for s in r["survivors"]]
    assert r["shift_ratios"]["clogp"] > 10


def test_gate1_shift_ratio_needs_both_encoders():
    """A shift effect visible under only one architecture is not a chemical finding."""
    rows = [x for x in _panel() if x["aux"] != "clogp"]
    for s in (0, 1, 2):
        for sp in SHIFTED:
            rows.append(_row(sp, "dmpnn", "clogp", s, cos=0.05, ci_lo=0.01))
            rows.append(_row(sp, "mlp", "clogp", s, cos=0.05, ci_lo=0.01))
        rows.append(_row("random", "dmpnn", "clogp", s, cos=0.002, ci_lo=-0.01))
        rows.append(_row("random", "mlp", "clogp", s, cos=0.05, ci_lo=0.01))  # no shift effect here
    r = gate_1(rows)
    assert "clogp" not in [s["aux"] for s in r["survivors"]], "the weaker encoder must govern"


def test_gate1_rejects_hits_from_an_undersized_fold():
    """A starved fold cannot produce a hit, however significant it looks.

    A split bug once produced a 4-molecule test fold. Nothing else in the gate looks at fold size,
    so plausible-looking rows with tiny `n` would have counted — this is the check that stops it.
    """
    rows = [x for x in _panel() if x["aux"] != "clogp"]
    for enc in ("dmpnn", "mlp"):
        for s in (0, 1, 2):
            for sp in SHIFTED:
                r = _row(sp, enc, "clogp", s, cos=0.20, ci_lo=0.10)
                r["n"] = 4  # the starved fold
                rows.append(r)
            rows.append(_row("random", enc, "clogp", s, cos=0.001, ci_lo=-0.01))
    res = gate_1(rows)
    assert "clogp" not in [x["aux"] for x in res["survivors"]]
    assert any("scaffold" in u for u in res["undersized_folds"])


def test_gate1_accepts_hits_from_an_adequate_fold():
    """The complement: the same panel with a normal fold size must still survive."""
    rows = [x for x in _panel() if x["aux"] != "clogp"]
    for enc in ("dmpnn", "mlp"):
        for s in (0, 1, 2):
            for sp in SHIFTED:
                r = _row(sp, enc, "clogp", s, cos=0.20, ci_lo=0.10)
                r["n"] = 500
                rows.append(r)
            rows.append(_row("random", enc, "clogp", s, cos=0.001, ci_lo=-0.01))
    res = gate_1(rows)
    assert "clogp" in [x["aux"] for x in res["survivors"]]
    assert not res["undersized_folds"]


def test_tier_summary_separates_oracles_and_reads_h1_h2():
    """Tier aggregates must exclude the oracles and preserve the tier ordering.

    H1 and H2 are claims about tiers, so the aggregate has to be trustworthy: folding
    `oracle_label` (cosine ~1, and undeployable) into its tier's mean would swamp it.
    """
    from auxalign.harness import tier_summary

    rows = []
    spec = {
        "clogp": ("A_computable", 0.03),
        "ecfp1024": ("B_structure", 0.008),
        "mask_atom": ("C_ssl", 0.001),
        "oracle_label": ("control", 1.0),
        "null_random": ("control", 0.001),
    }
    for aux, (tier, cos) in spec.items():
        for sp in (*SHIFTED, "random"):
            for enc in ("mlp", "dmpnn"):
                r = _row(sp, enc, aux, 0, cos=cos if sp != "random" else cos / 3, ci_lo=-0.01)
                r["tier"] = tier
                rows.append(r)

    by_tier = {t["tier"]: t for t in tier_summary(rows)}
    assert "oracle (not deployable)" in by_tier, "oracles must be broken out"
    assert by_tier["oracle (not deployable)"]["shift_cos"] == pytest.approx(1.0)
    # `null_random` stays in `control`; `oracle_label` does not drag it upward.
    assert by_tier["control"]["shift_cos"] == pytest.approx(0.001)
    # The H1 ordering survives aggregation.
    assert (
        by_tier["A_computable"]["shift_cos"]
        > by_tier["B_structure"]["shift_cos"]
        > by_tier["C_ssl"]["shift_cos"]
    )
    # And shift is separated from in-distribution.
    assert by_tier["A_computable"]["shift_ratio"] == pytest.approx(3.0, abs=0.1)
