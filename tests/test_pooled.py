"""Pooling, exclusion bounds and multiplicity control.

The statistics here exist because per-cell significance in this project sits near the noise floor —
median clustered CI half-width ~0.018 on a mean cosine, against Tier-C effects of 0.001-0.003. So
the pooled interval is the trustworthy object and the per-cell count is not, and these tests pin the
properties that makes true.
"""

from __future__ import annotations

import numpy as np
import pytest

from auxalign.stats.pooled import (
    TRUNK_KEYS,
    bh_annotate,
    by_group,
    exclusion_bound,
    pool,
    resolution,
    significance_counts,
)

pytestmark = pytest.mark.unit


def _cells(values, n_trunks=6, tier="C_ssl"):
    """One record per value, spread across `n_trunks` distinct trunks."""
    out = []
    for i, v in enumerate(values):
        out.append(
            {
                "endpoint": "e",
                "split": ["scaffold", "umap", "mw"][i % 3],
                "encoder": ["mlp", "dmpnn"][i % 2],
                "seed": i % n_trunks,
                "tier": tier,
                "mean_cosine": v,
                "ci_lo": v - 0.02,
                "ci_hi": v + 0.02,
                "p_cluster": 0.5,
            }
        )
    return out


def test_pool_clusters_by_trunk_not_by_cell():
    """Cells on one trunk are not independent, so the interval must not shrink as if they were."""
    rng = np.random.default_rng(0)
    # 40 cells, but only 2 trunks, each with a large offset: pooling by cell would report a tight
    # interval around the average of two very different things.
    recs = []
    for t, offset in enumerate((0.10, -0.10)):
        for _ in range(20):
            recs.append(
                {
                    "endpoint": "e",
                    "split": "scaffold",
                    "encoder": "mlp",
                    "seed": t,
                    "mean_cosine": offset + 0.001 * rng.standard_normal(),
                }
            )
    p = pool(recs, n_boot=2000)
    assert p["n_cells"] == 40 and p["n_trunks"] == 2
    # Between-trunk spread is 0.2; a trunk-clustered interval has to be wide enough to show it.
    assert (p["ci_hi"] - p["ci_lo"]) > 0.1


def test_pool_refuses_a_single_cluster():
    """One trunk resampled is itself; a zero-width interval would read as certainty."""
    recs = _cells([0.01] * 10, n_trunks=1)
    for r in recs:
        r["split"], r["encoder"], r["seed"] = "scaffold", "mlp", 0
    p = pool(recs)
    assert p["n_trunks"] == 1
    assert not np.isfinite(p["ci_lo"]) and not np.isfinite(p["ci_hi"])


def test_exclusion_bound_is_the_larger_interval_endpoint():
    """The bound answers 'how big an effect could still hide here', not 'is it nonzero'."""
    recs = _cells(list(np.linspace(-0.002, 0.004, 24)))
    e = exclusion_bound(recs, n_boot=2000)
    assert e["exclusion_bound"] == pytest.approx(max(abs(e["ci_lo"]), abs(e["ci_hi"])))
    assert e["exclusion_bound"] >= abs(e["mean"])


def test_a_true_null_excludes_a_small_bound_and_does_not_exclude_zero():
    """The two questions come apart, which is the whole point of reporting both."""
    rng = np.random.default_rng(1)
    recs = _cells(list(0.001 * rng.standard_normal(48)), n_trunks=8)
    e = exclusion_bound(recs, n_boot=2000)
    assert not e["excludes_zero"]
    assert e["exclusion_bound"] < 0.01, "a tight null must quote a tight bound"


def test_bh_deflates_significant_counts_and_passes_nan_through():
    recs = _cells([0.01] * 20)
    for i, r in enumerate(recs):
        r["p_cluster"] = 0.001 if i < 2 else 0.4
    recs[-1]["p_cluster"] = float("nan")
    annotated = bh_annotate(recs)
    assert annotated[-1]["q_cluster"] is None
    counts = significance_counts(recs)
    assert counts["bh_q_sig"] <= counts["p_cluster_sig"]
    assert counts["bh_q_sig"] == 2


def test_resolution_reports_the_per_cell_noise_floor():
    recs = _cells([0.0] * 10)  # ci half-width is 0.02 by construction
    r = resolution(recs)
    assert r["median_half_width"] == pytest.approx(0.02)


def test_by_group_splits_and_sorts_by_magnitude():
    recs = _cells([0.05] * 12, tier="A") + _cells([0.001] * 12, tier="C")
    rows = by_group(recs, "tier", n_boot=1000)
    assert [r["tier"] for r in rows] == ["A", "C"]
    assert rows[0]["n_cells"] == 12


def test_trunk_keys_are_the_documented_ones():
    """A silent change here would repartition every pooled interval in the project.

    `curation` joined the tuple on 2026-08-15. It has to: two curations give a trunk different
    molecules, so they are different trunks — and `_trunk_key` reads with `record.get`, so leaving
    it out would not raise, it would quietly merge the two into one bootstrap cluster.

    `regime`, `depth`, `branch_depth` and `aux_weight` joined it for `sun.py`. Under
    `regime="joint"` the trunk is trained through one aux task's head at one weight, so joint rows
    differing only in those fields are different trunks; `depth`/`branch_depth` change the trunk
    outright. Same silent-merge failure mode as `curation`, same fix.
    """
    assert TRUNK_KEYS == (
        "endpoint",
        "curation",
        "split",
        "encoder",
        "seed",
        "regime",
        "depth",
        "branch_depth",
        "aux_weight",
    )


def test_new_trunk_keys_do_not_repartition_legacy_records():
    """The whole argument for widening the tuple: it must be inert on rows written before it.

    Every pre-`sun` record lacks the four new fields, so `record.get` returns None for all of them
    uniformly and the partition is unchanged. If this ever fails, every pooled interval in the
    project silently moved.
    """
    from auxalign.stats.pooled import _trunk_key

    legacy = [
        {"endpoint": "aqsoldb", "curation": "v1", "split": "umap", "encoder": "mlp", "seed": s}
        for s in (0, 1, 2)
    ]
    keys = [_trunk_key(r) for r in legacy]
    assert len(set(keys)) == 3, "legacy rows collapsed into fewer clusters"
    old_partition = [
        "|".join(str(r.get(k)) for k in ("endpoint", "curation", "split", "encoder", "seed"))
        for r in legacy
    ]
    # Same grouping, just a longer label: equal-vs-different is what a bootstrap cluster reads.
    assert [a == b for a in old_partition for b in old_partition] == [
        a == b for a in keys for b in keys
    ]


def test_divergence_criterion_is_symmetric_and_counted():
    """The rule must not be a judgement call, and an exclusion must never be silent.

    It removes exactly one cell of 720 at the headline configuration and moves an endpoint's oracle
    from +1.59% of baseline to -8.79%, so it is decided by a criterion rather than per endpoint.
    """
    from auxalign.stats.pooled import divergence_report, divergent

    ok = {"base_mae": 1.0, "delta_mae": -0.2}
    edge = {"base_mae": 1.0, "delta_mae": 1.0}  # exactly doubled: not yet divergent
    blown = {"base_mae": 0.445, "delta_mae": 1.178}  # the real one
    missing = {"base_mae": None, "delta_mae": 0.5}

    assert not divergent(ok)
    assert not divergent(edge), "the criterion is strictly greater, not >="
    assert divergent(blown)
    assert not divergent(missing), "an absent baseline is not evidence of divergence"

    # A large IMPROVEMENT must never be filtered — the rule is about blow-up, not about outliers
    # in the direction that suits the story.
    assert not divergent({"base_mae": 0.5, "delta_mae": -5.0})

    rep = divergence_report([ok, edge, blown, missing])
    assert rep["n_total"] == 4 and rep["n_divergent"] == 1
    assert rep["cells"][0]["delta_mae"] == pytest.approx(1.178)


def test_figures_build_and_match_the_records():
    """The figures must be regenerated from the JSONLs, never hand-assembled.

    Guards the one failure mode that a rendered image cannot show: a figure whose numbers have
    quietly drifted from the data it claims to plot.
    """
    import tempfile
    from pathlib import Path

    from auxalign.figures import (
        ceiling_rows,
        fig_ceiling,
        fig_overview_panels,
        gate_cells,
        headline_cells,
    )

    recs = []
    for ep, base, d_clogp, d_oracle in [
        ("aqsoldb", 1.0, -0.10, -0.50),
        ("ld50_zhu", 1.0, -0.01, -0.50),
    ]:
        for seed in range(3):
            for split in ("scaffold", "umap"):
                for aux, d in (("clogp", d_clogp), ("oracle_residual", d_oracle)):
                    recs.append(
                        {
                            "endpoint": ep,
                            "split": split,
                            "encoder": "mlp",
                            "seed": seed,
                            "aux": aux,
                            "arm": "instance",
                            "steps": 10,
                            "lr": 1e-3,
                            "base_mae": base,
                            "delta_mae": d,
                            "skip_reason": "",
                            # Figure 1(d)'s column. Constant per aux so the pooled AUC below
                            # is predictable, and present on the oracle too so the test can
                            # show that `gate_cells` drops it.
                            "gate_auc": 0.6 if aux == "clogp" else 0.9,
                        }
                    )
    cells, dropped = headline_cells(recs)
    assert dropped == 0 and len(cells) == len(recs)

    with tempfile.TemporaryDirectory() as tmp:
        out = fig_ceiling(recs, Path(tmp))
        panels = fig_overview_panels(recs, Path(tmp))
        assert (Path(tmp) / "fig_overview_panels.pdf").exists()
        assert (Path(tmp) / "fig_overview_panels.png").exists()
    got = {r["endpoint"]: r for r in out["rows"]}
    # Sign is flipped to "improvement", and capture is clogp/oracle.
    assert got["aqsoldb"]["clogp"] == pytest.approx(10.0, abs=0.01)
    assert got["aqsoldb"]["oracle"] == pytest.approx(50.0, abs=0.01)
    assert got["aqsoldb"]["capture"] == pytest.approx(20.0, abs=0.01)
    assert got["ld50_zhu"]["capture"] == pytest.approx(2.0, abs=0.01)
    # Ordered by cLogP dominance, not by effect size.
    assert [r["endpoint"] for r in out["rows"]] == ["aqsoldb", "ld50_zhu"]

    # Figure 1(c) and the standalone figure must be the SAME rows, not two computations that
    # happen to agree today. `ceiling_rows` is the shared path and this is what pins it.
    rows, dropped_again = ceiling_rows(recs)
    assert dropped_again == dropped
    assert rows == out["rows"] == panels["rows"]

    # Figure 1(d)'s population: every deployable cell on a shifted split, and NOT the oracle,
    # whose target is the label and whose gate is therefore not label-free. Half the records are
    # oracle_residual, so dropping it must halve the count -- and must move the pooled AUC off
    # the 0.9 those rows carry.
    gate = gate_cells(recs)
    assert len(gate) == len(recs) // 2
    assert {r["aux"] for r in gate} == {"clogp"}
    assert panels["gate"]["n_cells"] == len(gate)
    assert panels["gate"]["mean"] == pytest.approx(0.6, abs=1e-9)


def test_task_spread_and_ceiling_rows_agree_on_the_oracle_height():
    """Figure 2 and Figure 1(c) must put an endpoint's oracle at the same height.

    The two are drawn by different row builders, and each computed its own denominator until
    `_endpoint_baseline` was factored out: `ceiling_rows` from the cLogP cells, `task_spread_rows`
    from the oracle's. The divergence rule drops different cells for different tasks, so the two
    baselines are not the same number -- on Caco-2 they differed by 0.23 points, which is one
    ceiling line in Figure 1(c) and a visibly different one in Figure 2 for the same endpoint.

    The records below make the disagreement large rather than subtle: the oracle cells carry twice
    the baseline MAE of the cLogP cells, so a per-task denominator would halve one of the two.
    """
    import tempfile
    from pathlib import Path

    from auxalign.figures import ceiling_rows, fig_task_spread, task_spread_rows

    recs = []
    for seed in range(3):
        for split in ("scaffold", "umap"):
            for aux, base, d in (
                ("clogp", 1.0, -0.10),
                ("mw", 1.0, -0.05),
                ("null_random", 1.0, 0.00),
                ("oracle_residual", 2.0, -1.00),
            ):
                recs.append(
                    {
                        "endpoint": "aqsoldb",
                        "split": split,
                        "encoder": "mlp",
                        "seed": seed,
                        "aux": aux,
                        "arm": "instance",
                        "steps": 10,
                        "lr": 1e-3,
                        "base_mae": base,
                        "delta_mae": d,
                        "skip_reason": "",
                    }
                )

    sel = {
        "aqsoldb": {
            "selected": ["clogp"],
            "ranking": [{"aux": "clogp", "rank": 1}, {"aux": "mw", "rank": 2}],
        }
    }
    crows, _ = ceiling_rows(recs, selection={"aqsoldb": "clogp"})
    trows, _ = task_spread_rows(recs, sel)

    # Both must divide by the cLogP cells' 1.0, so the oracle reads -(-1.0)/1.0 = 100%.
    assert crows[0]["oracle"] == pytest.approx(100.0, abs=0.01)
    assert trows[0]["oracle"] == pytest.approx(crows[0]["oracle"], abs=1e-9)
    assert trows[0]["base_mae"] == pytest.approx(crows[0]["base_mae"], abs=1e-9)

    # The ladder carries only ranked tasks; the two reference levels are not points on it.
    assert [t["aux"] for t in trows[0]["tasks"]] == ["clogp", "mw"]
    assert trows[0]["null_random"] == pytest.approx(0.0, abs=0.01)
    assert trows[0]["tasks"][0]["selected"] and not trows[0]["tasks"][1]["selected"]

    with tempfile.TemporaryDirectory() as tmp:
        fig_task_spread(recs, Path(tmp), selection_json=sel)
        assert (Path(tmp) / "fig_task_spread.pdf").exists()
        assert (Path(tmp) / "fig_task_spread.png").exists()


def test_two_joint_rows_differing_only_in_aux_are_different_trunks():
    """The half of the sun widening that got documented and then not implemented.

    `TRUNK_KEYS`' own comment says it: under `regime="joint"` the trunk is trained through ONE aux
    task's head, so `run_sun` builds one trunk per objective and two joint rows differing only in
    `aux` are different models. `aux` was nevertheless left out of the tuple, which merged them
    into one bootstrap cluster — halving the effective cluster count and, with it, widening every
    joint interval for a reason that is not in the data.
    """
    from auxalign.stats.pooled import _trunk_key

    base = {
        "endpoint": "aqsoldb",
        "curation": "v1",
        "split": "umap",
        "encoder": "mlp",
        "seed": 0,
        "depth": 2,
        "branch_depth": 0,
        "aux_weight": 0.3,
    }
    joint = [{**base, "regime": "joint", "aux": a} for a in ("clogp", "null_random")]
    assert _trunk_key(joint[0]) != _trunk_key(joint[1])


def test_probe_rows_share_a_trunk_across_aux_tasks():
    """The other half, and the reason `aux` cannot simply join the tuple unconditionally.

    Under probe ONE trunk serves every aux task — that sharing is what makes the ladder a
    comparison rather than a set of unrelated runs. Splitting those into separate clusters would
    claim independence the design deliberately does not have.
    """
    from auxalign.stats.pooled import _trunk_key

    base = {
        "endpoint": "aqsoldb",
        "curation": "v1",
        "split": "umap",
        "encoder": "mlp",
        "seed": 0,
        "regime": "probe",
        "depth": 2,
        "branch_depth": 0,
        "aux_weight": 0.0,
    }
    probe = [{**base, "aux": a} for a in ("clogp", "null_random", "tpsa")]
    assert len({_trunk_key(r) for r in probe}) == 1


def test_the_aux_split_is_inert_on_every_legacy_row():
    """Every phase1/2/3 headline is `regime="probe"` or has no regime at all, so nothing moves."""
    from auxalign.stats.pooled import _trunk_key

    legacy = [
        {
            "endpoint": "aqsoldb",
            "curation": "v1",
            "split": "umap",
            "encoder": "mlp",
            "seed": 0,
            "aux": a,
        }
        for a in ("clogp", "null_random")
    ]
    assert len({_trunk_key(r) for r in legacy}) == 1, "a legacy row was repartitioned"
    probe = [{**r, "regime": "probe"} for r in legacy]
    assert len({_trunk_key(r) for r in probe}) == 1
