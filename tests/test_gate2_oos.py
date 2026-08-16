"""Gate 2's out-of-sample arm must not choose its own statistic using the held-out endpoint.

Check 2b picks a winning score form; check 2d-ii then scores *that form* on `oos_endpoint`. Until
2026-08-15 the selection pooled trunks from every endpoint in the file, including the held-out one,
so the out-of-sample test was allowed to see the data it was meant to be blind to.

The selection is not robust to what gets pooled in — adding a third endpoint flipped the winner from
`euclid_corr+shift` to `rep_corr` and moved 2d-ii from +0.296 to +0.233 — so this was a live leak,
not a theoretical one. It biased 2d-ii *upward*, which is why the published FAIL survived it; a pass
would not have been believable.

`gate_2` had no test coverage at all before this file.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.gates import gate_2

pytestmark = pytest.mark.unit

SHIFTED = ("scaffold", "umap", "mw", "logp")
# `_law_eligible` is `test_time_available and scalar_mse`; 2b needs >= 5 such rows per trunk.
ELIGIBLE = ("clogp", "mw", "tpsa", "hba", "hbd", "rotb")


def _row(endpoint, aux, split, encoder, seed, *, cos, h, rho, mode="val"):
    return {
        "endpoint": endpoint,
        "curation": "v1",
        "split": split,
        "encoder": encoder,
        "hidden": 512,
        "featurizer": "morgan",
        "aux": aux,
        "regime": "probe",
        "head_alpha_mode": mode,
        "seed": seed,
        "tier": "A_computable",
        "target_kind": "computable",
        "scalar_mse": True,
        "test_time_available": True,
        "mean_cosine": cos,
        "mean_h": h,
        "rho_sign": rho,
        "h_euclid": h,
        "h_rep": h,
        "corr_train_pearson": rho,
        "partial_corr_train": rho,
        "target_shift": 0.5,
        "target_shift_abs": 0.5,
        "identity_err": 1e-9,
        "n": 300,
        "n_scaffolds": 150,
        "ci_lo": cos - 0.01,
        "ci_hi": cos + 0.01,
    }


def _endpoint_rows(endpoint, *, flip):
    """One endpoint's rows. `flip` reverses the score/cosine relationship, so an endpoint built with
    flip=True rewards the opposite form from one built with flip=False."""
    rows = []
    for i, aux in enumerate(ELIGIBLE):
        base = 0.10 - 0.015 * i
        for split in SHIFTED + ("random",):
            for encoder in ("mlp", "dmpnn"):
                for seed in (0, 1, 2):
                    h = base if not flip else -base
                    rows.append(_row(endpoint, aux, split, encoder, seed, cos=base, h=h, rho=base))
                    rows.append(
                        _row(
                            endpoint,
                            aux,
                            split,
                            encoder,
                            seed,
                            cos=base,
                            h=h,
                            rho=base,
                            mode="fixed",
                        )
                    )
    return rows


def test_form_selection_excludes_the_held_out_endpoint():
    """The recorded selection set must not contain `oos_endpoint`."""
    records = _endpoint_rows("aqsoldb", flip=False) + _endpoint_rows("caco2_wang", flip=True)
    res = gate_2(records, oos_endpoint="caco2_wang")
    assert res["form_excluded_endpoint"] == "caco2_wang"
    assert res["form_fit_endpoints"] == ["aqsoldb"]


def test_the_held_out_endpoint_cannot_change_the_chosen_form():
    """The property that matters, stated as an invariant rather than as a selection set.

    Adding a held-out endpoint whose ladder rewards a *different* form must leave 2b's winner exactly
    where it was with the fit endpoint alone. Before the fix this was false by construction.
    """
    fit_only = _endpoint_rows("aqsoldb", flip=False)
    with_oos = fit_only + _endpoint_rows("caco2_wang", flip=True)

    alone = gate_2(fit_only)
    held_out = gate_2(with_oos, oos_endpoint="caco2_wang")
    assert held_out["best_form"]["form"] == alone["best_form"]["form"]
    assert held_out["best_form"]["median_spearman"] == pytest.approx(
        alone["best_form"]["median_spearman"], abs=1e-12
    )


def test_pooling_still_happens_when_nothing_is_held_out():
    """Without `--oos` there is nothing to hold out, so 2b keeps using every endpoint."""
    records = _endpoint_rows("aqsoldb", flip=False) + _endpoint_rows("lipophilicity", flip=False)
    res = gate_2(records)
    assert res["form_excluded_endpoint"] is None
    assert res["form_fit_endpoints"] == ["aqsoldb", "lipophilicity"]


def test_instrument_checks_stay_pooled():
    """2a is a rig check, not a transfer claim — holding an endpoint out of it would hide a defect
    in exactly the rows the run is about to report."""
    records = _endpoint_rows("aqsoldb", flip=False) + _endpoint_rows("caco2_wang", flip=True)
    records[-1]["identity_err"] = 1.0  # a broken row, in the held-out endpoint
    res = gate_2(records, oos_endpoint="caco2_wang")
    two_a = next(c for c in res["checks"] if c["check"].startswith("2a"))
    assert two_a["value"] == pytest.approx(1.0)
    assert not two_a["passed"], "2a must see a broken row even in the held-out endpoint"


def test_oos_checks_are_absent_without_an_oos_endpoint():
    res = gate_2(_endpoint_rows("aqsoldb", flip=False))
    names = " ".join(c["check"] for c in res["checks"])
    assert "2d-ii" not in names and "2d-iii" not in names
    assert res["oos"]["tested"] is False


def test_unknown_oos_endpoint_is_reported_not_silently_ignored():
    res = gate_2(_endpoint_rows("aqsoldb", flip=False), oos_endpoint="not_an_endpoint")
    assert res["oos"]["tested"] is False
    assert np.isfinite(res["best_form"]["median_spearman"])


# --- the second held-out endpoint --------------------------------------------------------- #
#
# `--oos` scores ONE endpoint. When two are pre-registered as held out, the unscored one stays in
# 2b's selection pool unless it is named — the same leak as above, one endpoint over, and it fired
# on the first curated run: 2b selected `rep_partial+shift` over a pool still containing
# `clearance_microsome`, against `rep_corr` pre-registered on the three fit endpoints alone.


def test_exclude_from_fit_keeps_a_second_held_out_endpoint_out_of_the_selection():
    records = (
        _endpoint_rows("aqsoldb", flip=False)
        + _endpoint_rows("caco2_wang", flip=True)
        + _endpoint_rows("clearance_microsome", flip=True)
    )
    res = gate_2(records, oos_endpoint="caco2_wang", fit_exclude=("clearance_microsome",))
    assert res["form_fit_endpoints"] == ["aqsoldb"]
    assert res["form_excluded_endpoints"] == ["caco2_wang", "clearance_microsome"]


def test_a_second_held_out_endpoint_cannot_change_the_chosen_form():
    """The invariant, not the bookkeeping: naming both holdouts must reproduce the form that the
    fit endpoints alone would have chosen, however the unscored one's ladder is shaped."""
    fit_only = _endpoint_rows("aqsoldb", flip=False)
    both_out = (
        fit_only
        + _endpoint_rows("caco2_wang", flip=True)
        + _endpoint_rows("clearance_microsome", flip=True)
    )

    alone = gate_2(fit_only)
    guarded = gate_2(both_out, oos_endpoint="caco2_wang", fit_exclude=("clearance_microsome",))
    assert guarded["best_form"]["form"] == alone["best_form"]["form"]
    assert guarded["best_form"]["median_spearman"] == pytest.approx(
        alone["best_form"]["median_spearman"], abs=1e-12
    )


def test_naming_only_one_holdout_leaks_the_other_into_the_selection():
    """The bug this parameter exists for, pinned so it cannot come back silently."""
    records = (
        _endpoint_rows("aqsoldb", flip=False)
        + _endpoint_rows("caco2_wang", flip=True)
        + _endpoint_rows("clearance_microsome", flip=True)
    )
    leaky = gate_2(records, oos_endpoint="caco2_wang")
    assert "clearance_microsome" in leaky["form_fit_endpoints"]


def test_2d_iii_compares_against_a_fit_endpoint_not_another_holdout():
    """`others[0]` is alphabetical, so with `aqsoldb` held out the comparison would otherwise fall
    on the other held-out endpoint rather than on a fit one."""
    records = (
        _endpoint_rows("aqsoldb", flip=True)
        + _endpoint_rows("caco2_wang", flip=True)
        + _endpoint_rows("lipophilicity", flip=False)
    )
    res = gate_2(records, oos_endpoint="aqsoldb", fit_exclude=("caco2_wang",))
    assert res["oos"]["fit_endpoint"] == "lipophilicity"
