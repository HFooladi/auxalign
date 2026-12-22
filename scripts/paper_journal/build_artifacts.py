#!/usr/bin/env python3
# Pattern ported from ../MolTTT/scripts/paper/build_artifacts.py @ 2026-09-17. Divergences:
# `--check-numbers` compares the whole rendered file (input digest included) instead of only the
# macro values, so a change in the underlying records is caught before any macro's value moves.
"""Regenerate every figure, table and quoted number in the paper from the result files.

**Why this exists.** The prose quotes `\\gainAqsoldb`, never `14.9\\%`. A statistic typed by hand
can silently disagree with the data, with the figure beside it, or with the SI -- so every number
the paper says out loud is written here, once, from the records, into
`artifacts/tables/numbers.tex`, which the manuscript and its SI both load.

**What it reads and writes.** Inputs are the record files named in `INPUTS`, under `results/`;
they come from the data deposit or from re-running the sweeps (REPRODUCING.md says how). Outputs go
to `artifacts/figures/` (PDF and PNG) and `artifacts/tables/` (booktabs `.tex` plus `numbers.tex`).
Before anything is computed, `check_inputs` refuses a file that scored a capped test fold, a
ridge-refit main head, or a joint trunk that is not comparable with the files read beside it.

Run: `make artifacts` (write, ~6 min on CPU) or `make check-numbers` (fail if the committed
numbers.tex no longer matches what the records produce). `--only <name>` rebuilds one piece.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "artifacts"
NUMBERS_PATH = OUT / "tables/numbers.tex"

# Every result file an artifact is built from, named once.
INPUTS: list[Path] = [
    # Keep these in step with `RECORDS` in auxalign/stats/paper_numbers.py, which reads them.
    REPO / "results/paper_main_full.jsonl",  # the five endpoints of docs/13, whole test fold
    REPO / "results/paper_main_full_curves.jsonl",  # -> the null-floor pass rate
    REPO / "results/paper_adme_full.jsonl",  # the four Biogen endpoints of docs/14, whole fold
    REPO / "results/paper_adme_full_curves.jsonl",  # -> the null-floor pass rate
    REPO / "results/paper_clogp_rawbits_full.jsonl",  # cLogP-as-input baseline, nine (docs/14 §13)
    # The frozen recipe at held-out seeds 5-9 on the whole test fold -> \freshGain and friends,
    # the whole-fold evidence for "it replicates at fresh seeds". Its only previous source,
    # sun_aqsoldb_confirm.jsonl, ran at instance_cap 256 and may not be quoted (03-results.tex).
    REPO / "results/sun_aqsoldb_freshseeds_full.jsonl",
    REPO / "results/sun_aqsoldb_freshseeds_full_curves.jsonl",
    # The recipe sensitivity, re-measured on the WHOLE test fold -> fig:recipe, fig:si:grid. It
    # covers only the axes paper_main_full does not already hold uncapped (both arms beyond
    # `instance`, `trunk+aux_head`, K in {1,3}, lr 1e-4, lambda 0.1); see the config header.
    REPO / "results/sun_aqsoldb_recipe_full.jsonl",
    REPO / "results/sun_aqsoldb_recipe_full_curves.jsonl",
    # The SAME AqSolDB models as the two files above, with adaptation scored on the VALIDATION
    # fold (`eval_fold: val` on every row) -> tab:si:valsel, tab:si:valsel_nine and the \valsel*
    # macros ONLY. They answer "what would a selection that reads no test label have picked";
    # no other artifact may read them, and `_valsel_compute` asserts which fold each row scored.
    REPO / "results/sun_aqsoldb_val_grid.jsonl",
    REPO / "results/sun_aqsoldb_val_recipe.jsonl",
    # The two recipe SCREENS. They ran with `instance_cap: 256`, so none of their test-fold
    # measurements may reach the paper -- `check_inputs` enforces that. They are still read for
    # tab:si:health, which uses train/validation curves and the per-trunk fit fields ONLY
    # (fig:health read them too until 2026-12-15; it now reads the headline runs' own curves): `instance_cap` never touches the train or validation folds, and the health gate is the
    # one artifact whose whole subject is training rather than test-time behaviour. Declared in
    # TRAINING_ONLY below with that reason.
    REPO / "results/sun_aqsoldb_max.jsonl",  # -> tab:si:health (fit fields only)
    REPO / "results/sun_aqsoldb_max_curves.jsonl",  # -> tab:si:health
    REPO / "results/split_stats.jsonl",  # train/test distance per fold -> tab:si:splits
    REPO / "results/paper_main_full_bins.jsonl",  # per-distance septiles -> fig:response
    REPO / "results/paper_adme_full_bins.jsonl",  # -- ditto, the Biogen four
    # The Discussion run of docs/17: nine endpoints x eight Tier-A auxiliaries at the frozen
    # point. Its numbers reach the prose through `paper_descriptors_numbers.json`, written by
    # scripts/paper_descriptor_results.py, so no statistic is computed twice.
    REPO / "results/paper_descriptors.jsonl",
    REPO / "results/paper_descriptors_numbers.json",
    REPO / "results/descriptor_dominance.json",
    # The per-fold correlation axis and matched nulls of fig:si:clogp_folds (d)-(e), written
    # by scripts/invariance_axis.py. Precomputed for the same reason descriptor_dominance
    # is -- the nulls plus the clustered bootstrap are ~15 min -- so `make artifacts` fails
    # until that script has run. It READS y[test], descriptively; see its docstring.
    REPO / "results/invariance_folds.json",  # the two correlation axes (docs/17 5)
    # The gain against the number of adaptation steps, K in {1, 3, 10, 30, 100}, at the selected
    # recipe on all nine endpoints -- fig:si:steps. Lists the same `aux_tasks` as the two headline
    # files, so its K = 10 and 30 rows are the SAME cells and `_steps_rows` asserts they agree.
    REPO / "results/paper_steps.jsonl",
    # Dependence WITHOUT the linearity assumption, for the same (endpoint, descriptor) pairs on the
    # same molecules as the |r| axis -- written by scripts/dependence_axis.py (docs/25), which
    # refuses to write unless its own |r| column reproduces that axis. Precomputed because the
    # permutation nulls are ~10 min. Like the axis it describes, it READS y[test], descriptively.
    REPO / "results/dependence_axis.json",
]

# Inputs the paper reads ONLY train/validation fields out of, with the reason. Everything else must
# have scored the whole test fold. `assert_whole_fold` cannot see which fields a caller touches, so
# this is a declaration and every entry is echoed on each build -- keep it as short as the readers
# require, and verify the claim when adding one. Checked: `training_health.gate_rows` reads
# `train_loss_*`, `val_loss_*`, `head_sgd_loss_*`, `aux_floor_val`, `aux_loss_val` and
# `head_alpha`, and no `base_mae`/`ttt_mae`/`delta_mae`.
TRAINING_ONLY: dict[str, str] = {
    "sun_aqsoldb_max.jsonl": "tab:si:health reads its per-trunk fit fields, never an MAE",
}

# A LaTeX macro name is letters only, so each endpoint key needs a stem. Defined here once; a
# second spelling anywhere else is a second number waiting to disagree.
STEM = {
    "aqsoldb": "Aqsoldb",
    "hlm_fang": "Hlm",
    "rlm_fang": "Rlm",
    "lipophilicity": "Lipo",
    "solubility_fang": "Kinsol",
    "caco2_wang": "Caco",
    "ld50_zhu": "Ldfifty",
    "clearance_microsome": "Clearance",
    "mdr1_er_fang": "Mdr",
}


def _deck_compute():
    """The headline statistics, from the one implementation the slide deck also renders.

    `auxalign.stats.paper_numbers.compute` derives them from the same records. Sharing it is what
    stops the paper and the talk from quoting two different numbers for one quantity -- the
    failure docs/13 §7.3 shipped with.
    """
    from auxalign.stats.paper_numbers import compute

    return compute()


def _pct(v):
    return f"{v:+.2f}\\%".replace("-", "$-$")


def _corr(v):
    return f"{v:+.2f}".replace("-", "$-$")


# The one header line that legitimately changes on every build; `--check-numbers` ignores it.
_VOLATILE_PREFIXES = ("%% Built ",)


def _hash_inputs(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


# One per line is what ruff-format does to a tuple of short strings, and pre-commit runs it over
# scripts/ too -- so this is a split string, which the formatter leaves as written.
_WORDS = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty"
).split()


def _word(n: int) -> str:
    """A small count spelled out, for prose and captions where a bare digit reads badly.

    Captions sit beside figure labels that matplotlib spells out ("five seeds pooled", "All nine
    endpoints"), so a caption reading "the 5 seeds" next to one of them looks like a typo. Only
    small counts get a word; past twenty the digit is the readable form, and anything that large
    is a statistic rather than a count, so the digit macro is the right one to quote.
    """
    if not 0 <= n < len(_WORDS):
        raise SystemExit(f"_word: {n} is out of range -- quote the digit macro instead")
    return _WORDS[n]


def _shift_numbers() -> dict[str, float]:
    """Train--test similarity per split and per source group -- the numbers sec:methods:splits quotes.

    The quantity is `sim_topk`, the mean Tanimoto from each test compound to its `topk` nearest
    training neighbours (`data/similarity.py`), averaged over test compounds by the loader. Here it
    is averaged over seeds first (`aggregate_by_split`) and then over endpoints UNWEIGHTED, so a
    900-molecule endpoint counts as much as an 8800-molecule one -- which is what "averaged over the
    nine endpoints" in the prose means, and what makes the TDC/Biogen contrast a statement about
    datasets rather than about AqSolDB's size.

    `fig:shift` displays the same `agg`, so the figure and the prose cannot disagree.
    """
    from auxalign.data.paper_folds import PAPER_ADME_ENDPOINTS, PAPER_MAIN_ENDPOINTS
    from auxalign.data.split_stats import aggregate_by_split, load_split_stats

    agg = aggregate_by_split(load_split_stats())
    tdc, biogen = sorted(PAPER_MAIN_ENDPOINTS), sorted(PAPER_ADME_ENDPOINTS)

    def mean(eps, split):
        vals = [agg[(e, split)]["sim_topk_mean"] for e in eps]
        if len(vals) != len(eps):  # pragma: no cover -- load_split_stats would have raised first
            raise SystemExit(f"split_stats: missing {split} rows for one of {eps}")
        return float(np.mean(vals))

    nine = tdc + biogen
    out = {f"sim{s.capitalize()}": mean(nine, s) for s in ("random", "scaffold", "umap")}
    out["simRandomTdc"] = mean(tdc, "random")
    out["simRandomBiogen"] = mean(biogen, "random")
    # The UMAP endpoints of the two falls below, so the prose can give "from ... to ..." beside
    # each difference instead of the difference alone.
    out["simUmapTdc"] = mean(tdc, "umap")
    out["simUmapBiogen"] = mean(biogen, "umap")
    out["simDropTdc"] = mean(tdc, "random") - mean(tdc, "umap")
    out["simDropBiogen"] = mean(biogen, "random") - mean(biogen, "umap")
    out["simDropRatio"] = out["simDropTdc"] / out["simDropBiogen"]
    # The group SIZES, so fig:shift's caption can name them by macro instead of spelling them out:
    # they follow the endpoint registry, so adding an endpoint cannot leave the caption behind.
    out["nTdc"] = len(tdc)
    out["nBiogen"] = len(biogen)
    return out


def collect_numbers() -> dict[str, tuple[str, str]]:
    """Every macro the prose quotes: `{name: (rendered value, one-line provenance)}`.

    Macro names must be letters only (LaTeX). One place to add them, so a number cannot be defined
    twice with two values.
    """
    d = _deck_compute()
    n: dict[str, tuple[str, str]] = {}

    n["nEndpoints"] = (str(len(d["endpoints"])), "endpoints on the dominance axis")
    n["nDatasets"] = (str(d["datasets"]), "distinct source datasets")
    n["nCells"] = (f"{d['totals']['cells']:,}", "TTT measurements, both runs")
    n["nTrunks"] = (f"{d['totals']['trunks']:,}", "trained models, both runs")
    n["nFolds"] = (str(d["totals"]["folds"]), "endpoint x split x seed folds")
    n["nSplits"] = (str(len(d["totals"]["splits"])), "split types")
    n["nSeeds"] = (str(len(d["totals"]["seeds"])), "seeds per split")
    n["frozenArch"] = (d["frozen"]["arch"].replace(",", ", "), "frozen (trunk, branch) depth")
    n["frozenSteps"] = (str(d["frozen"]["steps"]), "TTT steps at the frozen recipe")
    n["frozenLr"] = (f"{d['frozen']['lr']:g}", "TTT learning rate at the frozen recipe")

    for e in d["endpoints"]:
        st = STEM[e["key"]]
        why = f"{e['key']} ({e['dataset']})"
        n["corr" + st] = (f"{e['r']:.2f}", f"|corr(cLogP, y)|, {why}")
        n["nmol" + st] = (f"{e['n']:,}", f"curated molecules, {why}")
        # Headline: shifted splits only (figures.SHIFTED, the convention since 2026-08-10).
        n["gain" + st] = (_pct(e["gain"]), f"TTT gain, shifted splits, frozen recipe, {why}")
        n["ci" + st] = (f"[{_pct(e['lo'])}, {_pct(e['hi'])}]", f"95% trunk-clustered CI, {why}")
        n["floor" + st] = (_pct(e["floor"]), f"random-target floor, shifted splits, {why}")
        # ...and the all-three-splits version docs/13 §7.2 and docs/14 §9.2 scored, so the paper
        # can report the sensitivity without anyone recomputing it.
        n["gainall" + st] = (_pct(e["gain_all"]), f"TTT gain, ALL splits incl. random, {why}")
        n["ciall" + st] = (
            f"[{_pct(e['lo_all'])}, {_pct(e['hi_all'])}]",
            f"95% CI, all splits, {why}",
        )
        n["floorall" + st] = (_pct(e["floor_all"]), f"floor, all splits, {why}")
        n["learn" + st] = (f"{e['trivial']:.1f}\\%", f"margin over a train-mean predictor, {why}")
        if e["feature"] is not None:
            n["feat" + st] = (
                _pct(e["feature"]),
                f"cLogP as an input feature vs the (2,0) single-task model, {why}",
            )
            n["tttvs" + st] = (_pct(e["ttt_vs_std"]), f"joint+TTT vs single-task, {why}")

    # sec:results:baselines -- tab:baselines' own rows, so prose and table cannot disagree.
    base = _baseline_rows()
    for r in base:
        st = STEM[r["endpoint"]]
        why = f"{r['endpoint']}, shifted splits (tab:baselines)"
        n["jointvs" + st] = (_pct(r["joint"]), f"joint training alone vs single-task, {why}")
        n["jointvsci" + st] = (
            _ci_cell(r["joint_lo"], r["joint_hi"]),
            f"95% trunk-clustered CI of joint alone vs single-task, {why}",
        )
        n["tttvsci" + st] = (
            _ci_cell(r["ttt_lo"], r["ttt_hi"]),
            f"95% trunk-clustered CI of joint+TTT vs single-task, {why}",
        )
        n["tttadds" + st] = (
            f"{r['adds']:+.2f}".replace("-", "$-$"),
            f"joint+TTT minus joint alone, percentage points of single-task MAE, {why}",
        )
        n["maeSingle" + st] = (f"{r['anchor_mae']:.2f}", f"single-task test MAE, raw units, {why}")
    n["jointvsMin"] = (_pct(min(r["joint"] for r in base)), "smallest joint-alone change")
    n["jointvsMax"] = (_pct(max(r["joint"] for r in base)), "largest joint-alone change")
    n["nJointNull"] = (
        str(sum(r["joint_lo"] < 0 < r["joint_hi"] for r in base)),
        "endpoints whose joint-alone interval includes zero",
    )

    # fig:splits and its subsection -- the per-split pooled gain and floor, from the figure's rows.
    n.update(_split_numbers())
    # fig:si:clogp_folds (d)-(e) -- the invariance measure and the one endpoint that fails it.
    n.update(_invariance_numbers())
    # tab:si:dependence -- is a low |r| hiding a non-linear dependence on the auxiliary target?
    n.update(_dependence_numbers(d))
    # fig:si:steps -- how the gain moves with the number of adaptation steps.
    n.update(_steps_numbers(d))
    # \newcommand refuses any name beginning `end` (it reads as an environment's closer), and the
    # failure is an interactive LaTeX prompt that hangs the build rather than an error here.
    assert not [k for k in n if k.startswith("end")], [k for k in n if k.startswith("end")]

    # sec:results:failures -- alignment, divergence counts and the training-fold correlation.
    n.update(_failure_numbers())

    # sec:results:dose_response -- absolute errors, the per-molecule fraction, and the ranges the
    # prose states over the endpoints that gain (interval excludes zero) and those that do not.
    mae = _headline_mae()
    for e in d["endpoints"]:
        st = STEM[e["key"]]
        why = f"{e['key']} ({e['dataset']})"
        n["maeBefore" + st] = (f"{mae[e['key']][0]:.2f}", f"test MAE without TTT, own units, {why}")
        n["maeAfter" + st] = (f"{mae[e['key']][1]:.2f}", f"test MAE with TTT, own units, {why}")
        n["helped" + st] = (f"{100 * e['helped']:.0f}\\%", f"test molecules improved, {why}")
    gains = [e for e in d["endpoints"] if e["lo"] > 0]
    flat = [e for e in d["endpoints"] if e["lo"] <= 0]
    n["nGain"] = (str(len(gains)), "endpoints whose gain interval excludes zero")
    # The permutation test of Methods, per endpoint. It must agree with the interval on which
    # endpoints gain, because the prose says "significant" of the interval-based counts.
    pq = _headline_pvalues()
    for e in d["endpoints"]:
        st = STEM[e["key"]]
        why = f"{e['key']} ({e['dataset']})"
        n["pGain" + st] = (_qfmt(pq[e["key"]][0]), f"sign-flip p, mean gain against zero, {why}")
        n["qGain" + st] = (_qfmt(pq[e["key"]][1]), f"BH q over the nine endpoints, {why}")
    assert {e["key"] for e in gains} == {k for k, (_, q) in pq.items() if q < 0.05}, pq
    n["qGainMax"] = (
        _qfmt(max(pq[e["key"]][1] for e in gains)),
        "largest BH q among the endpoints that gain",
    )
    n["qFlatMin"] = (
        _qfmt(min(pq[e["key"]][1] for e in flat)),
        "smallest BH q among the endpoints that do not gain",
    )
    n["nFlat"] = (str(len(flat)), "endpoints whose gain interval includes zero")
    n["nNoDev"] = (
        str(len(d["endpoints"]) - 1),
        "endpoints with AqSolDB, the development endpoint, excluded",
    )
    for lab, grp, what in (("Gain", gains, "that gain"), ("Flat", flat, "without a gain")):
        h = [100 * e["helped"] for e in grp]
        n[f"helped{lab}Min"] = (f"{min(h):.0f}\\%", f"lowest helped fraction, endpoints {what}")
        n[f"helped{lab}Max"] = (f"{max(h):.0f}\\%", f"highest helped fraction, endpoints {what}")
    fl = [e["floor"] for e in d["endpoints"]]
    assert max(fl) < 0, "the random target no longer raises the error on every endpoint"
    n["floorSmallest"] = (f"{-max(fl):.2f}\\%", "smallest error INCREASE under the random target")
    n["floorLargest"] = (f"{-min(fl):.2f}\\%", "largest error INCREASE under the random target")

    c = d["confound"]
    n["spearNine"] = (_corr(c["nine"]["r_gain"]), "Spearman(|r|, gain), all nine endpoints")
    n["spearFive"] = (_corr(c["five"]["r_gain"]), "Spearman(|r|, gain), the five of docs/13")
    n["spearFour"] = (_corr(c["four"]["r_gain"]), "Spearman(|r|, gain), the four Biogen endpoints")
    n["spearEight"] = (
        _corr(d["spearman_nodev"]),
        "Spearman(|r|, gain), AqSolDB (the development endpoint) excluded",
    )
    n["spearPartial"] = (
        _corr(c["partial_nine"]),
        "partial Spearman(|r|, gain) controlling for learnability, all nine",
    )
    n["spearNineCI"] = (
        f"[{_corr(c['nine_ci'][0])}, {_corr(c['nine_ci'][1])}]",
        f"95% CI, resampling the {c['n_clusters']} datasets rather than the endpoints",
    )
    for key, lab in (("five", "Five"), ("four", "Four"), ("nine", "Nine")):
        n["learnGain" + lab] = (
            _corr(c[key]["learn_gain"]),
            f"Spearman(learnability, gain), the {key}",
        )
        n["collin" + lab] = (
            _corr(c[key]["r_learn"]),
            f"Spearman(|r|, learnability) -- the confound itself, the {key}",
        )

    n["headlineSplits"] = (
        " and ".join(d["headline_splits"]),
        "splits the headline averages (figures.SHIFTED since 2026-08-10; random is the control)",
    )
    n["nHeadlineFolds"] = (
        str(len(d["headline_splits"]) * len(d["totals"]["seeds"])),
        "folds behind each headline endpoint",
    )

    # ---- docs/17, the Discussion run. Every value is READ from the sidecar that
    # scripts/paper_descriptor_results.py wrote; nothing here recomputes a statistic.
    dsc = json.loads((REPO / "results/paper_descriptors_numbers.json").read_text())

    # Counts over the SAME grid `fig:descriptor_choice` and `tab:descriptor_rescue` read, so a
    # descriptor added to the ablation cannot leave the prose behind. Counting the sidecar's cells
    # is not recomputing a statistic -- every VALUE below still comes from the sidecar.
    grid = dsc["grid"]
    desc_eps = sorted({k.split("|")[0] for k in grid})
    alts = sorted({k.split("|")[1] for k in grid} - {"clogp"})
    n_comparisons = sum(1 for v in grid.values() if v.get("q") is not None)
    n["nDesc"] = (str(len(alts) + 1), "auxiliary descriptors in the ablation, cLogP included")
    n["nDescAlt"] = (str(len(alts)), "descriptors that replace cLogP one at a time")
    n["descComparisons"] = (
        str(n_comparisons),
        "paired descriptor-vs-cLogP comparisons, the family the BH correction spans",
    )
    n["descRho"] = (_corr(dsc["within_rho"]), "mean WITHIN-endpoint Spearman(|r|, gain), docs/17")
    n["descRhoCI"] = (
        f"[{_corr(dsc['within_rho_ci'][0])}, {_corr(dsc['within_rho_ci'][1])}]",
        "95% CI, resampling endpoints",
    )
    n["descRhoPos"] = (
        f"{dsc['within_rho_positive'][0]} of {dsc['within_rho_positive'][1]}",
        "endpoints with a positive within-endpoint rank correlation",
    )
    n["descSlope"] = (
        _corr(dsc["fe_slope"]),
        "fixed-effects slope, points of gain per unit |r|, endpoint dummies",
    )
    n["descSlopeCI"] = (
        f"[{_corr(dsc['fe_slope_ci'][0])}, {_corr(dsc['fe_slope_ci'][1])}]",
        "95% CI, resampling endpoints",
    )
    n["descPoints"] = (f"{dsc['n_axis_points']:,}", "(fold, descriptor) points behind the axis")
    n["descCells"] = (f"{dsc['n_cells']:,}", "cells in the descriptor run")
    for key, stem in (
        ("mdr1_er_fang|clogp", "MdrClogp"),
        ("mdr1_er_fang|tpsa", "MdrTpsa"),
        ("mdr1_er_fang|mw", "MdrMw"),
        ("caco2_wang|clogp", "CacoClogp"),
        ("caco2_wang|hbd", "CacoHbd"),
    ):
        g = dsc["grid"].get(key)
        if not g:
            continue
        n["desc" + stem] = (_pct(g["gain"]), f"gain, {key.replace('|', ' / ')}, docs/17")
        n["desc" + stem + "CI"] = (
            f"[{_pct(g['lo'])}, {_pct(g['hi'])}]",
            f"95% CI, {key.replace('|', ' / ')}",
        )
        if g.get("diff") is not None:
            n["desc" + stem + "Diff"] = (
                _pct(g["diff"]),
                f"paired difference vs cLogP, {key.replace('|', ' / ')}",
            )
        if g.get("q") is not None:
            n["desc" + stem + "Q"] = (
                f"{g['q']:.4f}",
                f"BH q over {n_comparisons} comparisons, {key}",
            )
    # The abstract's forms of four numbers the body quotes signed and to two decimals. The
    # abstract words the direction ("reduced ... by"), so a sign would say it twice, and one
    # decimal is what a 350-word summary carries. Same records, same selection as the body macros.
    assert all(e["gain"] > 0 for e in gains) and c["nine"]["r_gain"] > 0
    n["abstractGainMin"] = (
        f"{min(e['gain'] for e in gains):.1f}",
        "smallest gain among the endpoints that gain, unsigned, no unit (opens a range)",
    )
    n["abstractGainMax"] = (
        f"{max(e['gain'] for e in gains):.1f}\\%",
        "largest gain among the endpoints that gain, unsigned",
    )
    n["abstractSpearNine"] = (f"{c['nine']['r_gain']:.2f}", "\\spearNine without its sign")
    _tpsa = dsc["grid"]["mdr1_er_fang|tpsa"]["gain"]
    assert _tpsa > 0
    n["abstractDescMdrTpsa"] = (f"{_tpsa:.1f}\\%", "\\descMdrTpsa, unsigned, one decimal")
    n["descBlind"] = (_pct(dsc["blind"]), "gain of the train-fold-only selection rule")
    n["descAlways"] = (_pct(dsc["always"]), "gain of always-cLogP on the same folds")
    n["descCeiling"] = (_pct(dsc["ceiling"]), "test-optimal choice -- a CEILING, not a result")
    n["descBlindDiff"] = (_pct(dsc["blind_minus_always"]), "blind rule minus always-cLogP")
    n["descBlindDiffCI"] = (
        f"[{_pct(dsc['blind_minus_always_ci'][0])}, {_pct(dsc['blind_minus_always_ci'][1])}]",
        "95% CI -- spans zero, so the rule is not established",
    )
    n["descBlindPicks"] = (
        f"{dsc['blind_picked_clogp']} of {dsc['blind_n_folds']}",
        "folds on which the blind rule picked cLogP",
    )

    # The endpoints cLogP already fits best, and how far the best ALTERNATIVE still falls short on
    # them -- the control half of sec:results:descriptor. |r| is read on the TRAINING fold, the axis
    # the figure plots and the only one a practitioner could consult before adapting.
    kept, drops = [], {}
    for ep in desc_eps:
        cells = {d: grid[f"{ep}|{d}"] for d in [*alts, "clogp"] if f"{ep}|{d}" in grid}
        if max((abs(v["r_train"]), d) for d, v in cells.items())[1] != "clogp":
            continue
        kept.append(ep)
        best = max((v["gain"], d) for d, v in cells.items() if d != "clogp")[1]
        drops[ep] = -cells[best]["diff"]
    n["nClogpBest"] = (
        str(len(kept)),
        "endpoints where cLogP is already the best-correlated Tier-A descriptor, training fold",
    )
    worst_drop, worst_ep = max((v, e) for e, v in drops.items())
    if worst_ep != "lipophilicity":
        raise SystemExit(
            f"descKeptDrop: the worst case moved to {worst_ep}, and sec:results:descriptor names "
            "lipophilicity in prose -- rewrite that sentence, or macro the endpoint name too"
        )
    n["descKeptDrop"] = (
        f"{worst_drop:.2f}",
        "points by which the best alternative still trails cLogP, worst of those endpoints",
    )
    # FLOORED, not rounded: the sentence hedges this as "as much as N percentage points", so a word
    # rounded up would overclaim. Quote \descKeptDrop instead to state the gap exactly.
    n["descKeptDropWord"] = (
        _word(int(worst_drop)),
        'that gap floored to a word, for the "as much as" hedge',
    )

    # MDR1-MDCK is the rescue case. These are the alternatives that beat cLogP there AND survive
    # BH; the sentence names TPSA and counts the rest, so what it quotes is that count less one.
    mdr = [
        d
        for d in alts
        if grid.get(f"mdr1_er_fang|{d}", {}).get("diff", 0.0) > 0
        and grid[f"mdr1_er_fang|{d}"]["q"] < 0.05
    ]
    if "tpsa" not in mdr:
        raise SystemExit(
            "nMdrRescue: TPSA no longer beats cLogP on MDR1-MDCK after BH, and the prose names it"
        )
    n["nMdrRescue"] = (str(len(mdr)), "descriptors beating cLogP on MDR1-MDCK, BH-significant")
    n["nMdrRescueOther"] = (str(len(mdr) - 1), "the same, less TPSA, which the prose names itself")

    # The frozen recipe at HELD-OUT seeds, whole test fold. Quote these for "it replicates at
    # fresh seeds" -- never sun_aqsoldb_confirm, which was capped at 256 molecules per fold.
    fs = _freshseed_numbers()
    n["freshGain"] = (
        _pct(fs["gain"]),
        f"TTT gain at held-out seeds {fs['seeds'][0]}-{fs['seeds'][-1]}, shifted splits, "
        "whole test fold",
    )
    n["freshCI"] = (
        f"[{_pct(fs['lo'])}, {_pct(fs['hi'])}]",
        "95% trunk-clustered CI, held-out seeds",
    )
    if fs["floor"] is not None:
        n["freshFloor"] = (_pct(fs["floor"]), "random-target floor at the same held-out seeds")
    n["freshSeeds"] = (
        f"{fs['seeds'][0]}--{fs['seeds'][-1]}",
        "the held-out seeds, none of which the recipe was frozen on",
    )

    # The three adaptation arms at the frozen point, whole test fold -- fig:si:grid's caption.
    for arm, val in sorted(_arm_numbers().items()):
        n["arm" + arm.capitalize()] = (
            _pct(val),
            f"mean gain, {arm} arm at the frozen recipe, shifted splits, whole test fold",
        )

    b = d["blind_rule"]
    n["blindHits"] = (
        f"{b['hits']} of {b['n']}",
        "endpoints where a validation-only rule picked best",
    )
    n["blindCost"] = (f"{b['mean_cost']:.2f}", "mean points of gain that rule cost")
    n["frozenCost"] = (f"{b['frozen_cost']:.2f}", "mean points the frozen architecture cost")

    # sec:methods:selection / sec:results:recipe / si:results:loeo -- leave-one-endpoint-out.
    lo = _loeo_rows()
    n["loeoNSettings"] = (str(lo["n_settings"]), "configurations in the nine-endpoint grid (LOEO)")
    n["loeoNOthersWord"] = (
        _word(len(lo["endpoints"]) - 1),
        "endpoints a LOEO configuration is selected on, spelled out",
    )
    n["loeoNAxesWord"] = (
        # The split point is two record keys (depth, branch_depth) and one setting.
        _word(len(lo["paper"]) - 1),
        "settings varied in the LOEO grid: regime, split point, lambda, K, learning rate",
    )
    for crit, suffix, what in (
        ("self", "", "gain over the same model"),
        ("prod", "Prod", "reduction in test MAE vs single-task"),
    ):
        c = lo[crit]
        why = f"mean over the nine held-out endpoints, {what}, selection by that quantity"
        n["loeoPaper" + suffix] = (_pct(c["paper"]), f"paper configuration, {why}")
        n["loeoSel" + suffix] = (_pct(c["sel"]), f"configuration chosen on the other eight, {why}")
        n["loeoBest" + suffix] = (_pct(c["best"]), f"each endpoint's own best configuration, {why}")
        n["loeoDiff" + suffix] = (_num(c["diff"]), f"LOEO-selected minus paper, points, {why}")
        n["loeoDiffCI" + suffix] = (
            _ci_num(c["diff_lo"], c["diff_hi"]),
            f"95% fold-clustered CI of LOEO-selected minus paper (conditional on the picks), {why}",
        )
        n["loeoOracleCost" + suffix] = (
            f"{c['best'] - c['paper']:.2f}",
            f"per-endpoint best minus paper configuration, points, {why}",
        )
        n["loeoPaperRank" + suffix] = (
            str(c["paper_rank"]),
            f"rank of the paper configuration among all, by nine-endpoint mean, {what}",
        )
        n["loeoStable" + suffix] = (
            str(c["n_stable"]),
            f"held-out endpoints whose LOEO pick keeps joint training, K=30, lr=1e-3; {what}",
        )
        n["loeoRankRho" + suffix] = (
            _corr(c["rank_rho_median"]),
            f"median pairwise Spearman of the configuration ranking between endpoints, {what}",
        )
        # The argument notes say the major settings never move. If they ever do, say so loudly.
        assert c["n_stable"] == len(c["rows"]), (crit, c["n_stable"])

    # sec:results:recipe -- the one-setting-at-a-time values the prose quotes off fig:recipe.
    rc = _recipe_numbers()
    for name, k in (("One", "1"), ("Three", "3"), ("Ten", "10")):
        n["recipeSteps" + name] = (
            _pct(rc["steps"][k]),
            f"gain at K = {k}, rest of the recipe frozen, AqSolDB, shifted splits (fig:recipe)",
        )
    n["recipeLrLow"] = (_pct(rc["lr"]["0.0001"]), "gain at learning rate 1e-4, as recipeSteps*")
    n["recipeLrHigh"] = (_pct(rc["lr"]["0.01"]), "gain at learning rate 1e-2, as recipeSteps*")
    for name, key, what in (
        ("Arch", "arch", "the seven split points"),
        ("Lambda", "aux_weight", "the five auxiliary weights"),
        ("Adapt", "ttt_adapt", "the two adapted parameter sets"),
    ):
        n["recipeSpread" + name] = (
            f"{rc['spread'][key]:.2f}",
            f"best minus worst gain over {what}, percentage points (fig:recipe)",
        )
    n["probeAqsoldb"] = (
        _pct(rc["probe"]["probe"][0]),
        "TTT gain on the probe-trained model, AqSolDB (tab:si:probe)",
    )
    n["probeDiffAqsoldb"] = (
        _num(rc["probe"]["diff"][0]),
        "joint minus probe, paired by split and seed, AqSolDB, percentage points (tab:si:probe)",
    )
    n["probeDiffAqsoldbCI"] = (
        _ci_num(*rc["probe"]["diff"][1:]),
        "95% CI of that paired difference",
    )

    # Recipe selection repeated on the VALIDATION fold of the development endpoint.
    vs = _valsel_compute()
    nine = _valsel_nine()
    aq = nine["rows"]["aqsoldb"]
    n["valselSettings"] = (str(vs["n"]), "recipe settings compared on AqSolDB")
    n["valselRho"] = (
        f"{vs['rho']:+.2f}".replace("-", "$-$"),
        "Spearman, validation gain vs test gain over those settings (seeds 0-2, three splits)",
    )
    n["valselPaperRank"] = (str(vs["paper_rank_val"]), "rank of the paper recipe by validation")
    n["valselPaperVal"] = (_pct(vs["paper"][0]), "paper recipe, validation gain, selection scope")
    n["valselBestVal"] = (_pct(vs["best_gain"][0]), "validation-selected recipe, validation gain")
    n["valselBestTest"] = (_pct(aq["alt"][0]), "validation-selected recipe, AqSolDB test gain")
    n["valselDiff"] = (
        _num(aq["diff"][0]),
        "validation-selected minus paper recipe, AqSolDB test, percentage points",
    )
    n["valselDiffCI"] = (
        _ci_num(aq["diff"][1], aq["diff"][2]),
        "95% CI of that paired difference (ten split-seed pairs)",
    )
    n["valselSameSign"] = (
        f"{nine['same_verdict']} of {len(nine['rows'])}",
        "endpoints whose gain CI excludes zero under both recipes or under neither",
    )

    # Train--test similarity, sec:methods:splits. Two decimals, matching the prose these replaced;
    # the ratio is quoted to one, because "4.6 times" claims more than five seeds support.
    sh = _shift_numbers()
    why = {
        "simRandom": "train--test similarity, random split, mean over the nine endpoints",
        "simScaffold": "train--test similarity, scaffold split, mean over the nine",
        "simUmap": "train--test similarity, UMAP-cluster split, mean over the nine",
        "simRandomTdc": "train--test similarity, random split, the five TDC endpoints",
        "simRandomBiogen": "train--test similarity, random split, the four Biogen endpoints",
        "simUmapTdc": "train--test similarity, UMAP-cluster split, the five TDC endpoints",
        "simUmapBiogen": "train--test similarity, UMAP-cluster split, the four Biogen endpoints",
        "simDropTdc": "fall in train--test similarity, random -> UMAP, TDC",
        "simDropBiogen": "fall in train--test similarity, random -> UMAP, Biogen",
    }
    for key, reason in why.items():
        n[key] = (f"{sh[key]:.2f}", reason)
    n["simDropRatio"] = (f"{sh['simDropRatio']:.1f}", "simDropTdc / simDropBiogen")
    n["nTdc"] = (f"{sh['nTdc']:.0f}", "endpoints from TDC")
    n["nBiogen"] = (f"{sh['nBiogen']:.0f}", "endpoints from the Biogen ADME set")

    # Spelled-out forms of the counts, DERIVED from the digit macros above rather than computed
    # again, so "five seeds" and "5" cannot come apart. `...WordCap` is for a sentence that opens
    # on the count (fig:shift's caption does).
    for key in (
        "nEndpoints",
        "nSeeds",
        "nSplits",
        "nTdc",
        "nBiogen",
        "nGain",
        "nFlat",
        "nNoDev",
        "nDesc",
        "nDescAlt",
        "nClogpBest",
        "nMdrRescueOther",
        "nHeadlineFolds",
    ):
        value, reason = n[key]
        word = _word(int(value.replace(",", "")))
        n[key + "Word"] = (word, f"{reason}, spelled out")
        n[key + "WordCap"] = (word.capitalize(), f"{reason}, spelled out, sentence-initial")
    return n


def _recipe_pool():
    """The whole-fold development-endpoint pool `fig:recipe`, `fig:si:grid` and the arm macros read.

    Two files, both at `instance_cap: null` and both listing `aux_tasks: [clogp, null_random]` so
    `clogp`'s aux head is built first in each and the trunks are the same models:
    `paper_main_full` carries the architecture and lambda axes, `sun_aqsoldb_recipe_full` the axes
    it lacks (both further arms, `trunk+aux_head`, K in {1,3}, lr 1e-4, lambda 0.1). They overlap
    at the frozen point on purpose; `dedup_cells` keeps one row per cell and raises if the shared
    ones disagree, which is the reproduction check that overlap exists for.
    """
    from auxalign.stats.record_gates import dedup_cells
    from auxalign.sun import SUN_KEY_FIELDS

    rows = []
    for name in ("paper_main_full", "sun_aqsoldb_recipe_full"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            rows += [
                r
                for r in (json.loads(line) for line in fh if line.strip())
                if r.get("endpoint") == "aqsoldb"
            ]
    pool, n_shared = dedup_cells(rows, SUN_KEY_FIELDS)
    assert n_shared > 0, "no overlap between the two files -- the reproduction check did not run"
    return pool, n_shared


def _arm_numbers() -> dict[str, float]:
    """Mean whole-fold gain per adaptation arm at the frozen point -- the SI caption's numbers.

    Quoted through macros rather than typed into the caption, because they moved when the figure
    stopped reading the capped screens: the caption used to state the capped values (+10.0/+6.6/
    +1.2) as literals, and a literal in a caption is a number nothing rebuilds.
    """
    from auxalign.figures import RECIPE_FROZEN, SHIFTED, divergent

    pool, _ = _recipe_pool()
    hold = {k: v for k, v in RECIPE_FROZEN.items() if k != "arm"}
    use = {s for s in SHIFTED if s in ("scaffold", "umap")}
    by_arm: dict[str, list[float]] = {}
    for r in pool:
        if r.get("skip_reason") or r.get("aux") != "clogp" or divergent(r):
            continue
        if r.get("split") not in use:
            continue
        if not all(r.get(k) == v for k, v in hold.items()):
            continue
        by_arm.setdefault(r["arm"], []).append(-100.0 * r["delta_mae"] / r["base_mae"])
    return {a: float(sum(v) / len(v)) for a, v in by_arm.items() if v}


def _split_numbers() -> dict[str, tuple[str, str]]:
    """Macros for fig:splits: `figures.split_breakdown_rows`, the rows the figure itself draws.

    Pooled gain and random-target floor per split with their trunk-clustered intervals, how far
    the pooled gain moves across splits against how far it moves across endpoints within one
    split, and the rank agreement of the endpoints between splits.
    """
    from itertools import combinations

    from scipy.stats import spearmanr

    from auxalign.figures import split_breakdown_rows

    br = split_breakdown_rows(_paper_rows(), encoder="mlp")
    names = {"random": "Random", "scaffold": "Scaffold", "umap": "Umap"}
    pooled = {p["split"]: p for p in br["pooled"]}
    assert set(pooled) == set(names), sorted(pooled)
    n = {}
    for sp, nm in names.items():
        p = pooled[sp]
        why = f"{sp} split, nine endpoints pooled (fig:splits)"
        n["pooledGain" + nm] = (_pct(p["gain"]), f"TTT gain, {why}")
        n["pooledCI" + nm] = (_ci_cell(p["lo"], p["hi"]), f"95% trunk-clustered CI, {why}")
        n["pooledFloor" + nm] = (_pct(p["floor"]), f"random-target floor, {why}")
        n["pooledFloorCI" + nm] = (
            _ci_cell(p["floor_lo"], p["floor_hi"]),
            f"95% CI of the random-target floor, {why}",
        )
        # The prose says the control stays below zero under every split.
        assert p["floor_hi"] < 0, (sp, p["floor_hi"])
    gains = [p["gain"] for p in pooled.values()]
    n["splitSpread"] = (f"{max(gains) - min(gains):.1f}", "pooled gain, max minus min over splits")
    width = {sp: p["floor_hi"] - p["floor_lo"] for sp, p in pooled.items()}
    n["floorWidthRatio"] = (
        f"{width['umap'] / width['random']:.1f}",
        "floor CI width, UMAP-cluster split over random split",
    )

    cell = {(c["endpoint"], c["split"]): c for c in br["cells"]}
    eps = sorted({e for e, _ in cell})
    by_split = {sp: [cell[e, sp]["gain"] for e in eps] for sp in names}
    spread = [max(v) - min(v) for v in by_split.values()]
    n["spreadEndpointMin"] = (f"{min(spread):.1f}", "gain range over endpoints, tightest split")
    n["spreadEndpointMax"] = (f"{max(spread):.1f}", "gain range over endpoints, widest split")
    best = [max(v) for v in by_split.values()]
    n["bestEndpointGainMin"] = (_pct(min(best)), "largest endpoint gain, lowest over splits")
    n["bestEndpointGainMax"] = (_pct(max(best)), "largest endpoint gain, highest over splits")
    rho = [float(spearmanr(by_split[a], by_split[b])[0]) for a, b in combinations(names, 2)]
    n["splitRankMin"] = (_corr(min(rho)), "Spearman of endpoint gains between two splits, lowest")
    n["splitRankMax"] = (_corr(max(rho)), "Spearman of endpoint gains between two splits, highest")
    c = cell["aqsoldb", "umap"]
    n["cellAqsoldbUmapCI"] = (
        f"[{c['lo']:+.1f}, {c['hi']:+.1f}]".replace("-", "$-$"),
        "95% CI of one cell (five trunks): AqSolDB, UMAP-cluster split",
    )
    return n


def _failure_numbers() -> dict[str, tuple[str, str]]:
    """Macros for sec:results:failures and fig:alignment.

    Three groups. Alignment: `figures.alignment_rows`, the rows fig:alignment draws; the within-fold
    rank correlations are sign-flipped so that positive means "better aligned molecules gain more"
    (the records store them against delta MAE, where negative is help). Divergence: the counts of
    tab:si:divergence at the selected step count, for the selected learning rate and the largest
    one. Training-fold correlation: |corr(cLogP, y)| on the training rows of each shifted fold,
    beside the whole-dataset value the paper's axis uses, so "before any model is trained" can be
    said of training data alone.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen
    from scipy.stats import pearsonr

    from auxalign.data.loaders import load_endpoint
    from auxalign.figures import (
        CLOGP_DOMINANCE,
        HEADLINE_FROZEN,
        HEADLINE_SPLITS,
        alignment_rows,
    )
    from auxalign.stats.pooled import divergent

    live = _paper_rows()
    n = {}

    rows = alignment_rows(live)
    imp = np.array([r["improvement"] for r in rows])
    n["alignFolds"] = (str(len(rows)), "folds in fig:alignment")
    for name, key in (("Cos", "mean_cosine"), ("Inner", "mean_inner")):
        v = np.array([r[key] for r in rows])
        n["align" + name + "R"] = (
            _corr(float(pearsonr(v, imp)[0])),
            f"Pearson r across folds, {key} vs realised improvement (fig:alignment a)",
        )
    within = -np.array([r["rho_cos"] for r in rows])
    n["alignWithinMedian"] = (_corr(float(np.median(within))), "within-fold Spearman, median")
    n["alignWithinMin"] = (_corr(float(within.min())), "within-fold Spearman, lowest fold")
    n["alignWithinMax"] = (_corr(float(within.max())), "within-fold Spearman, highest fold")
    # The prose says "in every one of the folds".
    assert (within > 0).all(), int((within <= 0).sum())
    auc = np.array([r["gate_auc"] for r in rows])
    assert np.isfinite(auc).all()
    n["gateAucMedian"] = (f"{np.median(auc):.2f}", "label-free gate, AUC for 'helped', median fold")
    n["gateAucMin"] = (f"{auc.min():.2f}", "label-free gate AUC, lowest fold")
    n["gateAucMax"] = (f"{auc.max():.2f}", "label-free gate AUC, highest fold")

    steps, lr = HEADLINE_FROZEN["steps"], HEADLINE_FROZEN["lr"]
    lr_high = max(r["lr"] for r in live if r["steps"] == steps)
    assert lr_high > lr
    for aux, nm in (("clogp", "Clogp"), ("null_random", "Null")):
        for tag, rate in (("Frozen", lr), ("High", lr_high)):
            cell = [r for r in live if r["aux"] == aux and r["steps"] == steps and r["lr"] == rate]
            bad = sum(divergent(r) for r in cell)
            n["div" + tag + nm] = (
                f"{bad} of {_thousands(len(cell))}",
                f"diverged runs, {aux}, K = {steps}, lr = {rate:g} (tab:si:divergence)",
            )
    n["divLrHigh"] = (f"{lr_high:g}", "largest TTT learning rate in the paper files")

    diffs = []
    for key, whole in CLOGP_DOMINANCE.items():
        vals = []
        for sp in HEADLINE_SPLITS:
            for seed in range(5):
                ep = load_endpoint(key, split=sp, seed=seed)
                tr = np.asarray(ep.train)
                lp = np.array([Crippen.MolLogP(Chem.MolFromSmiles(ep.smiles[i])) for i in tr])
                vals.append(abs(float(np.corrcoef(lp, np.asarray(ep.y)[tr])[0, 1])))
        mean = float(np.mean(vals))
        diffs.append(abs(mean - whole))
        n["corrTrain" + STEM[key]] = (
            f"{mean:.2f}",
            f"|corr(cLogP, y)| on the training fold, mean over shifted folds, {key}",
        )
    n["corrTrainMaxDiff"] = (
        f"{max(diffs):.2f}",
        "largest |training-fold mean - whole-dataset| cLogP correlation over the nine endpoints",
    )
    return n


def _recipe_numbers() -> dict:
    """The values sec:results:recipe quotes: fig:recipe's own rows, and tab:si:probe's AqSolDB row.

    Read from `recipe_rows` and `_probe_contrast`, the functions the figure and the table are
    built from, so the prose cannot state a value the artifact beside it does not show. The
    selected recipe's value on every axis is the headline gain (`\\gainAqsoldb`), asserted.
    """
    from auxalign.figures import RECIPE_FROZEN, recipe_rows

    pool, _ = _recipe_pool()
    axes = {a["key"]: a for a in recipe_rows(pool)["axes"]}
    val = {k: {v["value"]: v["gain"] for v in a["values"]} for k, a in axes.items()}
    probe = _probe_contrast()["aqsoldb"]
    selected = val["steps"][str(RECIPE_FROZEN["steps"])]
    assert abs(selected - probe["joint"][0]) < 1e-9, (selected, probe["joint"][0])
    assert abs(val["regime"]["probe"] - probe["probe"][0]) < 1e-9
    return {
        "steps": val["steps"],
        "lr": val["lr"],
        "spread": {k: a["spread"] for k, a in axes.items()},
        "probe": probe,
    }


def _freshseed_numbers() -> dict:
    """The frozen recipe at seeds 5-9, whole test fold -- the replication the prose quotes.

    Seeds 0-4 froze the recipe, so an interval over them is not a replication however tight it is.
    These are the held-out seeds, and the `null_random` floor is measured in the same file at the
    same setting so the gain is readable without reaching into another run.
    """
    import numpy as np

    from auxalign.figures import RECIPE_FROZEN, SHIFTED, divergent
    from auxalign.stats.clustered import cluster_bootstrap_ci
    from auxalign.stats.pooled import _trunk_key

    use = {s for s in SHIFTED if s in ("scaffold", "umap")}
    with open(REPO / "results/sun_aqsoldb_freshseeds_full.jsonl") as fh:
        rows = [json.loads(line) for line in fh if line.strip()]

    def pick(aux):
        # The floor is read at the IDENTICAL setting, not at a nominal one: a floor measured
        # anywhere else is not the control for this number.
        return [
            r
            for r in rows
            if not r.get("skip_reason")
            and r.get("aux") == aux
            and r.get("split") in use
            and not divergent(r)
            and all(r.get(k) == v for k, v in RECIPE_FROZEN.items())
        ]

    cells, floor = pick("clogp"), pick("null_random")
    assert cells, "no cLogP cells at the frozen recipe in the fresh-seed file"
    g = np.array([-100.0 * r["delta_mae"] / r["base_mae"] for r in cells])
    lo, hi = cluster_bootstrap_ci(g, [_trunk_key(r) for r in cells], n_boot=4000)
    f = [-100.0 * r["delta_mae"] / r["base_mae"] for r in floor]
    return {
        "gain": float(g.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "floor": float(np.mean(f)) if f else None,
        "n": len(cells),
        "seeds": sorted({r["seed"] for r in cells}),
    }


def check_inputs() -> dict:
    """Refuse to build the paper from a capped measurement, or from incomparable joint rows.

    Both conditions are invisible in the numbers and inexpressible in a `key_fields` tuple, so
    `src/auxalign/stats/record_gates.py` is where they are checked and why. Run before anything
    else writes an artifact: a build that fails here is cheap, a paper that quotes a capped
    percentage is not.
    """
    from auxalign.stats.record_gates import (
        assert_joint_comparable,
        assert_main_head_fit,
        assert_whole_fold,
        whole_fold_summary,
    )

    _check_endpoint_labels()
    rep = assert_whole_fold(INPUTS, training_only=TRAINING_ONLY)
    # The paper's models keep the main head training gave them; a ridge-refit file is the same
    # trunks read through a different output layer and must not be pooled in (record_gates gate 3).
    assert_main_head_fit(INPUTS, "sgd", training_only=TRAINING_ONLY)
    measured = sorted(n for n, i in rep.items() if i["measured"])
    # Every file a single figure reads TOGETHER. `paper_descriptors` is deliberately absent from
    # each group: its nine-task config builds `clogp`'s aux head second rather than first, so its
    # joint trunks are different models (CLAUDE.md), which is why `fig:descriptor_choice` reads it
    # alone and the gate below would fire if anyone pooled it.
    # Exactly the groups `build_figures` pools, no more: a group listed here that nothing pools is
    # a check on a comparison the paper does not make, which is how a stale guard starts looking
    # like a guarantee. The curves pair is included because a `joint` trunk's per-epoch losses move
    # with the aux head order for the same reason its MAE does.
    for group in (
        ["paper_main_full.jsonl", "paper_adme_full.jsonl"],  # -> recs
        ["paper_main_full.jsonl", "sun_aqsoldb_recipe_full.jsonl"],  # -> fig:recipe, fig:si:grid
        # -> fig:health, fig:si:health_nine
        ["paper_main_full_curves.jsonl", "paper_adme_full_curves.jsonl"],
        ["paper_main_full.jsonl", "sun_aqsoldb_val_grid.jsonl"],  # -> tab:si:valsel
        ["sun_aqsoldb_recipe_full.jsonl", "sun_aqsoldb_val_recipe.jsonl"],  # -> tab:si:valsel
    ):
        paths = [REPO / "results" / g for g in group]
        if all(p.exists() for p in paths):
            assert_joint_comparable(paths, aux="clogp")
    return {"measured": measured, "report": rep, "summary": whole_fold_summary(rep)}


def build_figures() -> list[str]:
    """Write figures to artifacts/figures/. Planned slots:

    main text -- fig:shift (built), fig:health, fig:recipe, fig:dose_response, fig:splits,
                 fig:failures
    SI        -- fig:si:grid, fig:si:splitpoint
    (fig:overview is a schematic, not built from data.)
    """
    import warnings

    from auxalign.data.split_stats import aggregate_by_split, load_split_stats
    from auxalign.figures import fig_split_separation, split_examples, split_space
    from auxalign.viz import OffCanvasText

    # A label that runs off the page is cut in the printed figure and nothing else says so: the
    # x-axis labels of two panels of fig:si:clogp_folds shipped cut in half. In the paper's build
    # that is an error, not a warning.
    warnings.simplefilter("error", OffCanvasText)

    outdir = OUT / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    # The embedding behind fig:shift costs a UMAP fit (~2 min) and is cached in results/; the
    # figure itself is cheap. A missing cache is reported rather than silently skipped, because a
    # paper that builds without its first figure is worse than one that refuses to build.
    # Absolute: the default is relative to the working directory, so a build started from the
    # manuscript tree used to keep a second copy of the cache there.
    space = split_space(REPO / "results/fig_split_space.npz")
    agg = aggregate_by_split(load_split_stats())
    rows = [{"endpoint": e, "split": sp, **v} for (e, sp), v in agg.items()]
    res = fig_split_separation(space, rows, outdir, examples=split_examples(space))
    assert res["purity"] >= 0.95, res

    # fig:headline -- the comparison the paper turns on. One encoder today; the figure takes a
    # dict so a second architecture is one more entry, not a redesign.
    import json as _json

    from auxalign.figures import fig_headline_compare, headline_compare_rows

    recs = []
    for name in ("paper_main_full", "paper_adme_full"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            recs += [_json.loads(line) for line in fh]
    by_encoder = {"mlp": headline_compare_rows(recs, encoder="mlp")}
    assert len(by_encoder["mlp"]) == 9, by_encoder
    fig_headline_compare(by_encoder, outdir)

    # fig:alignment -- Sun et al. (2020) Fig. 4 on our data, plus the two levels they could not
    # test. No extra computation: every quantity is already on the cell rows.
    from auxalign.figures import (
        alignment_rows,
        fig_alignment_predicts,
        fig_shift_response,
        shift_response_rows,
    )

    cells = alignment_rows(recs, encoder="mlp")
    assert len(cells) == 90, len(cells)
    fig_alignment_predicts(cells, outdir)

    # fig:response -- the per-distance-septile rows, which no figure read until now.
    bins = []
    for name in ("paper_main_full_bins", "paper_adme_full_bins"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            bins += [_json.loads(line) for line in fh]
    within, between = shift_response_rows(bins, recs, encoder="mlp")
    assert len(within) == 7, within
    fig_shift_response(within, between, outdir)

    # fig:splits -- the same gain, unpooled: nine endpoints x three splits, with the aggregate as
    # the bottom row rather than a second panel repeating it.
    from auxalign.figures import fig_split_breakdown, split_breakdown_rows

    br = split_breakdown_rows(recs, encoder="mlp")
    assert len(br["cells"]) == 27, len(br["cells"])
    assert len(br["pooled"]) == 3, br["pooled"]
    fig_split_breakdown(br, outdir)

    # fig:health -- the gate: the TRAIN aux curve cannot tell cLogP from a random target and the
    # VALIDATION curve can. Development endpoint only, which is where the recipe was chosen.
    from auxalign.figures import fig_health, health_rows

    # Read from the curves of the headline runs (2026-12-15), not the two selection screens: the
    # figure then shows the trained models the reported numbers come from, and its AqSolDB panel
    # is the same computation as the first panel of fig:si:health_nine.
    hcurves = _health_curves()
    hrows = health_rows(hcurves)
    assert hrows["epochs"], "no common epochs for fig:health"
    fig_health(hrows, outdir)
    # fig:si:health_nine -- the same curves on every endpoint.
    build_fig_si_health_nine(outdir)

    # fig:recipe -- which recipe axis actually moves the gain, on the development endpoint.
    #
    # Source changed 2026-11-08. It read `sun_aqsoldb_max` + `sun_aqsoldb_confirm`, both of which
    # ran at `instance_cap: 256`: their percentages were scored on at most 256 of aqsoldb's 882
    # test molecules. It now reads the whole fold, from two files that hold the SAME models --
    # `paper_main_full` (the architecture and lambda axes, seeds 0-4, already uncapped) and
    # `sun_aqsoldb_recipe_full` (the axes it lacks: both further arms, `trunk+aux_head`, K in
    # {1,3}, lr 1e-4, lambda 0.1). The two configs list the identical `aux_tasks`, so `clogp`'s aux
    # head is built first in both and the trunks match; `check_inputs` asserts that, and
    # `dedup_cells` asserts the cells they SHARE agree, which is the reproduction check the new
    # config was given an overlap for.
    from auxalign.figures import fig_recipe, recipe_rows

    rrecs, n_shared = _recipe_pool()
    print(f"  fig:recipe: {len(rrecs):,} whole-fold cells ({n_shared} measured in both files)")
    rrows = recipe_rows(rrecs)
    assert len(rrows["axes"]) >= 5, rrows["axes"]
    fig_recipe(rrows, outdir)

    # fig:confound -- the rival explanation. Points and rank correlations come from the deck
    # computation, the same source as \spearFive / \collinFive / \spearPartial.
    from auxalign.figures import fig_confound

    _d = _deck_compute()
    fig_confound(
        {
            "points": [
                {
                    "endpoint": e["key"],
                    "r": e["r"],
                    "learn": e["trivial"],
                    "gain": e["gain"],
                    "biogen": e["biogen"],
                }
                for e in _d["endpoints"]
            ],
            "groups": _d["confound"],
        },
        outdir,
    )

    # fig:si:grid -- the whole grid, including the arm comparison fig:recipe declines to make
    # because it cannot be made at the frozen architecture. Here every arm is read at matched K.
    from auxalign.figures import fig_si_grid, si_grid_rows

    gr = si_grid_rows(rrecs)  # same whole-fold pool as fig:recipe
    assert gr["rows"] and gr["cols"], gr
    fig_si_grid(gr, outdir)

    # fig:si:splitpoint -- the architecture grid under both regimes, across endpoints.
    #
    # Source changed 2026-11-08, from `sun_split_mlp.jsonl` to the two headline files. That sweep
    # ran with `instance_cap: 256`, so every percentage it produced was scored on at most 256 of
    # the test fold's molecules, and the paper reports whole-fold numbers only. The headline files
    # already hold the whole architecture grid under both regimes at `instance_cap: null`, so the
    # re-source costs nothing and gains three things: nine endpoints instead of five, five seeds,
    # and cLogP as the auxiliary throughout rather than a per-endpoint task. Nothing is lost --
    # `si_splitpoint_rows` reads scaffold and umap, so the `mw`/`logp` folds that only
    # `sun_split_mlp` held were never in this figure.
    from auxalign.figures import fig_si_splitpoint, si_splitpoint_rows

    spr = si_splitpoint_rows(recs, aux="clogp")
    assert spr["endpoints"], spr
    assert len(spr["endpoints"]) == 9, spr["endpoints"]
    fig_si_splitpoint(spr, outdir)

    # fig:descriptor_choice -- the Discussion figure. Its records are a SEPARATE run (docs/17) and
    # are deliberately not merged into `recs`: under `joint` a trunk depends on the config's whole
    # aux task list, so the two files' cLogP cells are different models (CLAUDE.md, docs/17 3.1).
    from auxalign.figures import descriptor_choice_rows, fig_descriptor_choice

    with open(REPO / "results/paper_descriptors.jsonl") as fh:
        drecs = [_json.loads(line) for line in fh]
    axis = _json.loads((REPO / "results/descriptor_dominance.json").read_text())
    dch = descriptor_choice_rows(drecs, axis, encoder="mlp")
    assert len(dch["cells"]) == 72, len(dch["cells"])
    fig_descriptor_choice(dch, outdir)
    # fig:si:distributions -- label and cLogP distributions of the curated endpoints.
    build_fig_si_distributions(outdir)
    # fig:si:clogp_folds -- r(cLogP, label) inside every fold of every split, five seeds.
    build_fig_si_clogp_folds(outdir)
    # fig:si:recipe_endpoints -- fig:recipe's comparison repeated on every endpoint.
    build_fig_si_recipe_endpoints(outdir)
    # fig:si:steps -- the gain against the number of adaptation steps, on every endpoint.
    build_fig_si_steps(outdir)
    # fig:loeo -- the configuration chosen without the held-out endpoint, beside the paper's.
    from auxalign.figures import fig_loeo

    fig_loeo(_loeo_rows(), outdir)
    return [
        "fig_loeo",
        "fig_split_separation",
        "fig_headline_compare",
        "fig_alignment",
        "fig_shift_response",
        "fig_split_breakdown",
        "fig_health",
        "fig_recipe",
        "fig_confound",
        "fig_si_grid",
        "fig_si_splitpoint",
        "fig_descriptor_choice",
        "fig_si_distributions",
        "fig_si_clogp_folds",
        "fig_si_recipe_endpoints",
        "fig_si_steps",
        "fig_si_health_nine",
    ]


# tab:endpoints, one row per paper endpoint: (display name, citation key or None, property, label
# and units). Units are typeset here once; every count and statistic beside them is computed.
_ENDPOINT_ROWS = {
    "aqsoldb": ("AqSolDB", "sorkun2019aqsoldb", "Aqueous solubility", r"$\log S$ (mol/L)"),
    "lipophilicity": (
        "Lipophilicity",
        "astrazeneca2016chembl",
        "Distribution coefficient",
        r"$\log D_{7.4}$",
    ),
    "caco2_wang": (
        "Caco-2",
        "wang2016caco2",
        "Caco-2 permeability",
        r"$\log P_{\mathrm{app}}$ (cm/s)",
    ),
    "ld50_zhu": (
        "LD$_{50}$",
        "zhu2009ld50",
        "Rat acute oral toxicity",
        r"$-\log \mathrm{LD}_{50}$ (mol/kg)",
    ),
    "clearance_microsome": (
        # "HLM-AZ", not a bare "Clearance": the Biogen set contributes the SAME property
        # (hlm_fang), so an unqualified label invites the reader to read two laboratories'
        # measurements of one property as two different properties.
        "HLM-AZ",
        "astrazeneca2016chembl",
        "HLM intrinsic clearance",
        r"$\log \mathrm{CL}_{\mathrm{int}}$ ($\mu$L/min/mg)"
        r"\footnotemark[1]",
    ),
    "hlm_fang": (
        "HLM",
        None,
        "HLM intrinsic clearance",
        r"$\log \mathrm{CL}_{\mathrm{int}}$ (mL/min/kg)",
    ),
    "rlm_fang": (
        "RLM",
        None,
        "RLM intrinsic clearance",
        r"$\log \mathrm{CL}_{\mathrm{int}}$ (mL/min/kg)",
    ),
    # "Kinetic solubility", not a bare "Solubility": AqSolDB is also a solubility endpoint, and a
    # reader scanning the table for "solubility" would otherwise land on the wrong row.
    "solubility_fang": (
        "Kinetic solubility",
        None,
        # The assay pH rides on the unit line, not the property line: with the longer row label
        # above, "Kinetic solubility, pH 6.8" is the widest cell in the table and puts it 3pt
        # over \textwidth.
        "Kinetic solubility",
        r"$\log S$ ($\mu$g/mL), pH 6.8",
    ),
    "mdr1_er_fang": (
        "MDR1-MDCK",
        None,
        "P-gp efflux ratio",
        r"$\log \mathrm{ER}$ (B$\to$A / A$\to$B)",
    ),
}


# The paper uses ONE name per endpoint, and `_ENDPOINT_ROWS` above is where it is defined: the
# Methods list it, tab:endpoints heads its rows with it, and every other table prints it verbatim.
# A figure axis sometimes cannot hold it, so this one -- and only this one -- may be shortened.
# Anything else drifting apart is how a reader ends up thinking "Clearance" and "HLM" are two
# properties, which is exactly what this guard exists to prevent.
# These are FIGURE axes only: every table prints `_endpoint_label` below, which is tab:endpoints'
# label verbatim, so the shortening never reaches a table.
_FIGURE_LABEL_SHORTENINGS = {
    "solubility_fang": "Kinetic sol.",  # "Kinetic solubility" collides with the next panel
}


def _endpoint_label(name: str) -> str:
    """tab:endpoints' label for `name`. Every TABLE prints this; only figures may shorten it."""
    row = _ENDPOINT_ROWS.get(name)
    return row[0] if row else name


def _check_endpoint_labels() -> None:
    """Fail the build if the figure label maps and tab:endpoints have drifted apart."""
    from auxalign.figures import EP_SHORT, PRETTY_SHORT

    bad = []
    for name, (label, *_rest) in _ENDPOINT_ROWS.items():
        want = _FIGURE_LABEL_SHORTENINGS.get(name, label)
        for map_name, mapping in (("EP_SHORT", EP_SHORT), ("PRETTY_SHORT", PRETTY_SHORT)):
            got = mapping.get(name)
            if got != want:
                bad.append(f"  {name}: figures.{map_name} says {got!r}, tab:endpoints {want!r}")
    if bad:
        raise SystemExit(
            "endpoint labels disagree between auxalign.figures and tab:endpoints:\n"
            + "\n".join(bad)
            + "\nThe paper must use one name per endpoint. Change `_ENDPOINT_ROWS` and the "
            "figure maps together, or record the shortening in `_FIGURE_LABEL_SHORTENINGS`."
        )
    print(f"  endpoint labels: {len(_ENDPOINT_ROWS)} consistent with tab:endpoints")


def _thousands(n: int) -> str:
    return f"{n:,}".replace(",", "{,}")


def build_tab_endpoints(outdir: Path) -> str:
    """tab:endpoints -- the nine endpoints, grouped by source and ordered by |r(cLogP, y)|.

    Every number is computed: N_raw and N from `Endpoint.curation_stats`, mean and SD from the
    curated labels in their own units (`Endpoint.y_label`), fold sizes from the committed pins
    (`paper_folds.json`, the folds every result was scored on), |r| from `figures.CLOGP_DOMINANCE`
    (itself checked against a recomputation by `tests/test_dominance_axis.py`).
    """
    import numpy as np

    from auxalign.data.loaders import load_endpoint
    from auxalign.data.paper_folds import (
        PAPER_ADME_ENDPOINTS,
        PAPER_CURATION,
        PAPER_MAIN_ENDPOINTS,
        PAPER_SEEDS,
        fold_id,
        load_pins,
    )
    from auxalign.figures import CLOGP_DOMINANCE

    pins = load_pins()

    def row(name: str) -> str:
        label, cite, prop, unit = _ENDPOINT_ROWS[name]
        ep = load_endpoint(name, split="random", seed=0, curation=PAPER_CURATION, annotate=False)
        st, y = ep.curation_stats, ep.y_label
        assert st["n_out"] == len(y), name
        sizes = set()
        for split in ("random", "scaffold"):
            for seed in PAPER_SEEDS:
                pin = pins[fold_id(name, split, seed)]
                sizes.add((pin["n_train"], pin["n_val"], pin["n_test"]))
        # The footnote says random and scaffold folds share one size at every seed; enforce it.
        assert len(sizes) == 1, f"{name}: random/scaffold fold sizes differ: {sizes}"
        _, _, n_te = sizes.pop()
        umap = [pins[fold_id(name, "umap", s)]["n_test"] for s in PAPER_SEEDS]
        shown = label + (f"~\\cite{{{cite}}}" if cite else "")
        # Property over its label and unit, stacked: one column instead of two keeps the table
        # inside the text width without dropping to \scriptsize.
        stacked = rf"\begin{{tabular}}[t]{{@{{}}l@{{}}}}{prop}\\ {unit}\end{{tabular}}"
        return (
            " & ".join(
                [
                    shown,
                    stacked,
                    _thousands(st["n_raw"]),
                    _thousands(st["n_out"]),
                    str(n_te),
                    f"{min(umap)}--{max(umap)}",
                    f"${float(np.mean(y)):.2f} \\pm {float(np.std(y)):.2f}$",
                    f"{CLOGP_DOMINANCE[name]:.2f}",
                ]
            )
            + r" \\"
        )

    def group(title: str, names: list[str]) -> list[str]:
        ordered = sorted(names, key=lambda n: -CLOGP_DOMINANCE[n])
        return [rf"\multicolumn{{8}}{{@{{}}l}}{{\textit{{{title}}}}} \\[2pt]"] + [
            row(n) + "[3pt]" for n in ordered
        ]

    lines = [
        "%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        "%% tab:endpoints; source: scripts/paper_journal/build_artifacts.py::build_tab_endpoints",
        # 3pt column separation (scoped by the table float): the default 6pt overflows the margin.
        r"\setlength{\tabcolsep}{2.6pt}%",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}llrrcccc@{}}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Molecules} & \multicolumn{2}{c}{Test-fold size} & & \\",
        r"\cmidrule{3-4}\cmidrule{5-6}",
        r"Endpoint & Property, label (unit) & Raw\footnotemark[2] & Curated & "
        r"\begin{tabular}[b]{@{}c@{}}Random/\\scaffold\footnotemark[3]\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}UMAP-\\cluster\footnotemark[4]\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}Label\\mean $\pm$ SD\end{tabular} & "
        r"$|r_{\mathrm{cLogP}}|$\footnotemark[5] \\",
        r"\midrule",
        *group(
            r"Therapeutics Data Commons~\cite{huang2021tdc}\footnotemark[6]",
            PAPER_MAIN_ENDPOINTS,
        ),
        r"\midrule",
        *group(r"Biogen public ADME set~\cite{fang2023adme}", PAPER_ADME_ENDPOINTS),
        r"\botrule",
        r"\end{tabular*}",
        # BMC house style (jcheminf submission guidelines, "Preparing tables", read 2026-12-02):
        # "Table titles (max 15 words) should be included above the table, and legends (max 300
        # words) should be included underneath the table." So the caption in 02-methods.tex is the
        # title alone and everything descriptive lives here. The author's wording, verbatim.
        r"\footnotetext{Endpoints are grouped by source and ordered within each source by "
        r"decreasing $|r_{\mathrm{cLogP}}|$, the absolute Pearson correlation between the endpoint "
        r"and cLogP. Compound counts are given before and after curation; the number of compounds "
        r"removed at each curation step is reported in Additional file~1, "
        r"\sitab{tab:si:curation}. "
        r"All endpoints are single-task regressions on curated structures. The label "
        r"mean and SD are of the regression target itself, in the unit given beside it, across all "
        r"curated molecules. Logarithms are base 10.}",
        r"\footnotetext[1]{The one label we transform. TDC distributes this endpoint as a raw "
        r"rate (3--150\,$\mu$L/min/mg, skew $+1.61$); the other eight labels are already "
        r"logarithmic, so we apply $\log_{10}$ to make all nine commensurate. Every other label "
        r"is used as distributed.}",
        r"\footnotetext[2]{Before structure curation. For the Biogen endpoints, the number of the "
        r"3{,}521 compounds measured in that assay.}",
        r"\footnotetext[3]{Random and Bemis--Murcko scaffold splits, 80/10/10 train/validation/"
        r"test; both give the same fold sizes at all five seeds.}",
        r"\footnotetext[4]{UMAP-cluster split: whole clusters are held out, so the test-fold size "
        r"varies with the seed; range over the five seeds.}",
        # NOT "never used to select": the endpoints were chosen to SPAN this axis
        # (Methods, criterion iv), so saying otherwise contradicts the Methods. What is true is
        # the narrower claim: nothing downstream of dataset selection reads it.
        r"\footnotetext[5]{Absolute Pearson correlation between the label and RDKit Crippen "
        r"cLogP, computed across the curated set. The endpoints were chosen to span this axis "
        r"(Section~\ref{sec:methods:datasets}).}",
        # The loader strings, so a reader can pull exactly these five sets rather than infer them
        # from the property names. Order follows the rows above.
        r"\footnotetext[6]{TDC loader names, in the order of the rows above: "
        r"\texttt{Solubility\_AqSolDB}, \texttt{Lipophilicity\_AstraZeneca}, "
        r"\texttt{Caco2\_Wang}, \texttt{LD50\_Zhu} and \texttt{Clearance\_Microsome\_AZ}.}",
    ]
    (outdir / "tab_endpoints.tex").write_text("\n".join(lines) + "\n")
    return "tab_endpoints"


def build_tab_si_curation(outdir: Path) -> str:
    """tab:si:curation -- the curation reconciliation the main table's caption promises.

    Built as a reconciliation rather than a list of counts because the counts CLOSE:

        n_out = n_raw - n_rejected - n_dropped_conflict - n_merged_rows

    holds exactly for all nine endpoints, so a reader can add the row up and land on the curated
    count in the main table. The assertion below is the point of the table: if curation ever starts
    losing molecules through a path these columns do not name, the build fails instead of printing
    a row that does not balance.

    Only four rejection reasons ever fire, so they get columns; the three that are zero for every
    endpoint (non-finite label, standardization error, empty after standardization) are named in a
    footnote instead of adding three empty columns.
    """
    from auxalign.data.loaders import load_endpoint
    from auxalign.data.paper_folds import (
        PAPER_ADME_ENDPOINTS,
        PAPER_CURATION,
        PAPER_MAIN_ENDPOINTS,
    )

    # Reasons that fire on at least one endpoint, in pipeline order.
    SHOWN = ("unparseable", "no_organic_parent", "metal_or_exotic_counterion", "too_small")
    ALWAYS_ZERO = ("nonfinite_label", "standardization_error", "empty_after_standardize")

    stats: dict[str, dict] = {}

    def row(name: str) -> str:
        label = _ENDPOINT_ROWS[name][0]
        st = stats[name] = load_endpoint(
            name, split="random", seed=0, curation=PAPER_CURATION, annotate=False
        ).curation_stats
        rb = st["rejected_by_reason"]
        # The reconciliation, asserted. Also that nothing hides in the reasons we do not print.
        assert sum(rb[k] for k in ALWAYS_ZERO) == 0, f"{name}: a zero-everywhere reason fired: {rb}"
        assert sum(rb[k] for k in SHOWN) == st["n_rejected"], (
            f"{name}: rejection reasons do not sum"
        )
        assert (
            st["n_raw"] - st["n_rejected"] - st["n_dropped_conflict"] - st["n_merged_rows"]
            == st["n_out"]
        ), f"{name}: curation counts do not reconcile: {st}"
        cells = (
            [label, _thousands(st["n_raw"])]
            + [str(rb[k]) for k in SHOWN]
            + [
                str(st["n_merged_rows"]),
                str(st["n_dropped_conflict"]),
                _thousands(st["n_out"]),
                str(st["n_multicomponent"]),
            ]
        )
        return " & ".join(cells) + r" \\"

    def group(title: str, names) -> list[str]:
        return [rf"\multicolumn{{10}}{{@{{}}l}}{{\textit{{{title}}}}} \\[2pt]"] + [
            row(n) for n in names
        ]

    tdc_rows = group(r"Therapeutics Data Commons", PAPER_MAIN_ENDPOINTS)
    adme_rows = group(r"Biogen public ADME set", PAPER_ADME_ENDPOINTS)

    # Footnote 2 quotes the number of MERGED groups. `n_duplicate_groups` counts every repeated
    # structure, including the groups dropped for label conflict, so it is not that number: the
    # footnote read "368 rows from 429 groups" for AqSolDB until 2026-12-15, which cannot be (a
    # merged group removes at least one row). Merged = duplicate - conflict, computed here.
    def merged(name: str) -> tuple[int, int]:
        st = stats[name]
        n_groups = st["n_duplicate_groups"] - st["n_conflict_groups"]
        assert st["n_merged_rows"] >= n_groups, f"{name}: fewer merged rows than merged groups"
        return st["n_merged_rows"], n_groups

    aq_rows, aq_groups = merged("aqsoldb")
    lipo_rows, lipo_groups = merged("lipophilicity")
    # Footnote 3 names its counts in words, so pin them.
    conflict = {n: st["n_conflict_groups"] for n, st in stats.items() if st["n_conflict_groups"]}
    assert conflict == {"aqsoldb": 103, "ld50_zhu": 4, "lipophilicity": 1, "caco2_wang": 1}, (
        conflict
    )

    lines = [
        "%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        "%% tab:si:curation; source: scripts/paper_journal/build_artifacts.py::build_tab_si_curation",
        # 2pt, not the 3pt of tab:endpoints: ten columns overflow the SI text width by 20.4pt at
        # 3pt and by 2.4pt at 2pt, which the shortened "Metal or / exotic" header then absorbs.
        r"\setlength{\tabcolsep}{1.6pt}%",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lrrrrrrrrr@{}}",
        r"\toprule",
        r" & & \multicolumn{4}{c}{Structures rejected\footnotemark[1]} & "
        r"\multicolumn{2}{c}{Rows removed} & & \\",
        r"\cmidrule{3-6}\cmidrule{7-8}",
        r"Endpoint & Raw & "
        r"\begin{tabular}[b]{@{}c@{}}Un-\\parsable\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}No organic\\parent\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}Metal or\\exotic\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}$<2$ heavy\\atoms\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}Duplicates\\merged\footnotemark[2]\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}Label\\conflict\footnotemark[3]\end{tabular} & "
        r"Curated & \begin{tabular}[b]{@{}c@{}}Counterion\\stripped\footnotemark[4]\end{tabular} \\",
        r"\midrule",
        *tdc_rows,
        r"\midrule",
        *adme_rows,
        r"\botrule",
        r"\end{tabular*}",
        # No internal version string: "curation v1" means nothing to a reader, who needs the
        # pipeline and the toolkit version, not our revision number.
        r"\footnotetext{One curation pipeline was applied identically to every endpoint, with "
        r"RDKit 2026.03.4. For every row, Raw $-$ rejected $-$ merged $-$ conflict $=$ Curated.}",
        r"\footnotetext[1]{Rejection reasons, in pipeline order. Three further reasons were checked "
        r"and are zero for all nine endpoints (non-finite label, standardization error, empty "
        r"after standardization), so they are omitted. A molecule was rejected unless it had an "
        r"organic parent fragment and every discarded fragment was an acceptable counterion "
        r"(Li, Na, K, Mg, Ca).}",
        r"\footnotetext[2]{Rows removed by merging repeated structures: molecules that share a "
        r"canonical SMILES string and whose labels span at most one log unit were replaced by "
        rf"their mean. The {aq_rows} rows removed from AqSolDB come from {aq_groups} such groups, "
        rf"and the {lipo_rows} removed from lipophilicity from {lipo_groups}.}}",
        r"\footnotetext[3]{Rows removed because a group of repeated structures spanned more than "
        r"one log unit and was dropped entirely instead of being averaged: 103 such groups in "
        r"AqSolDB, 4 in LD$_{50}$, and 1 each in lipophilicity and Caco-2.}",
        r"\footnotetext[4]{Rows kept but modified: salts whose counterion was stripped to leave "
        r"the organic parent. These are not removals and do not enter the reconciliation.}",
    ]
    (outdir / "tab_si_curation.tex").write_text("\n".join(lines) + "\n")
    return "tab_si_curation"


def build_tab_splits(outdir: Path) -> str:
    """tab:splits -- the splitting procedure as a numbered recipe, one row per split.

    Format follows the author's previous paper (JCIM 2025, 65, 9871): method in the first column,
    the steps in the second, each naming the library call that performs it, so the split can be
    reimplemented from the table alone. The measured consequences are tab:si:splits.

    Every parameter is read from the code rather than typed, so the Methods cannot drift from the
    implementation: fold fractions from `splits.DEFAULT_FRAC`, the cluster count from
    `umap_split`'s signature, fingerprint settings from `featurize.FP_RADIUS/FP_BITS`.
    """
    import inspect

    from auxalign.data import splits as S
    from auxalign.data.featurize import FP_BITS, FP_RADIUS

    tr, va, te = (int(round(100 * f)) for f in S.DEFAULT_FRAC)
    frac = f"{tr}/{va}/{te}"
    n_clusters = inspect.signature(S.umap_split).parameters["n_clusters"].default
    # All three functions: the embedding and clustering settings live in `umap_labels` (which
    # `stats.invariance`'s matched null also reads, so its groups are the split's own), the cache
    # key in `_umap_key`, and the fold assignment in `umap_split`. Reading only some of them is how
    # this guard came to fire, twice, on a pure refactor that moved no hyperparameter.
    src = "".join(inspect.getsource(f) for f in (S._umap_key, S.umap_labels, S.umap_split))
    # Pinned in the cache key, so moving them moves the key rather than only the prose.
    assert "nn100|md0.1" in src, "UMAP hyperparameters moved"
    assert '"jaccard"' in src and '"ward"' in src, "UMAP metric or linkage moved"
    assert S.DEFAULT_FRAC == (0.8, 0.1, 0.1), f"fold fractions moved to {S.DEFAULT_FRAC}"

    # The rule is stated once, in plain words, and referred to by step number afterwards.
    quota = (
        r"Assign each group in its entirety to whichever set is furthest below its target "
        r"size\footnotemark[3], so that molecules sharing a scaffold never fall on opposite "
        r"sides of the split"
    )
    methods = [
        (
            "Random",
            [
                r"Shuffle the curated molecules using a fixed seed "
                r"(\texttt{numpy.random.default\_rng(seed).permutation})",
                rf"Assign the first {tr}\% to the training set, the next {va}\% to the "
                rf"validation set, and the last {te}\% to the test set",
            ],
        ),
        (
            "Scaffold",
            [
                r"Compute the Bemis--Murcko scaffold of every molecule with RDKit "
                r"(\texttt{MurckoScaffold.MurckoScaffoldSmiles}), ignoring stereochemistry",
                r"Group molecules that share a scaffold; molecules without rings have no "
                r"scaffold and together form a single group\footnotemark[2]",
                r"Order the groups from largest to smallest, breaking ties between groups of "
                r"equal size with a seeded hash",
                quota,
            ],
        ),
        (
            "UMAP-cluster",
            [
                rf"Compute Morgan/ECFP4 fingerprints (radius ${FP_RADIUS}$, "
                rf"{_thousands(FP_BITS)} bits) with RDKit "
                r"(\texttt{rdFingerprintGenerator.GetMorganGenerator})",
                r"Reduce them to two dimensions with UMAP (Jaccard distance, 100 neighbors, "
                r"\texttt{min\_dist} = 0.1, \texttt{random\_state} = seed)",
                rf"Cluster the embedding into {n_clusters} groups using agglomerative clustering "
                r"(\texttt{sklearn.cluster.AgglomerativeClustering}, Ward linkage); molecules "
                r"that UMAP cannot place are each assigned to a cluster of their "
                r"own\footnotemark[4]",
                r"Assign each cluster in its entirety to a set using the rule in step~4 of the "
                r"scaffold split, so that entire regions of chemical space are held out at once",
            ],
        ),
    ]

    def cell(steps: list[str]) -> str:
        # \par, not \\ (which would end the table row) and not \newline (which forces a short
        # line and leaves an underfull hbox warning on every step).
        return r"\par ".join(rf"({i}) {t}" for i, t in enumerate(steps, 1))

    lines = [
        "%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        "%% tab:splits; source: scripts/paper_journal/build_artifacts.py::build_tab_splits",
        r"\setlength{\tabcolsep}{4pt}%",
        # Column width measured, not guessed: this is the widest description column that fits the
        # sn-jnl text width at \footnotesize once the method column is set.
        # Ragged right in the description column: justified text in a 9cm column full of
        # \texttt{} call names stretches interword space badly and leaves underfull lines.
        r"\begin{tabular}{@{}l >{\raggedright\arraybackslash}p{9.0cm}@{}}",
        r"\toprule",
        r"Splitting method & Description \\",
        r"\midrule",
        *[rf"{name} & {cell(steps)} \\[4pt]" for name, steps in methods],
        r"\botrule",
        r"\end{tabular}",
        # BMC house style: the caption above the table carries the title only (max 15 words),
        # the legend goes here. The author's wording, verbatim, with three markup substitutions
        # only: `frac` so the proportions cannot drift from splits.DEFAULT_FRAC, \sitab so the
        # SI pointer cannot rot, and LD$_{50}$ for the subscript the rest of the paper uses.
        rf"\footnotetext[1]{{All three splits use the same {frac} training/validation/test "
        r"proportions, are applied to the curated structures, and are repeated with five random "
        r"seeds (0--4). Endpoint values are standardized using the training set alone. The sizes "
        r"of the resulting sets and their train--test similarity are given for every endpoint in "
        r"Additional file~1, "
        r"\sitab{tab:si:splits}. We provide the exact splits used in this work (see Availability "
        r"of data and materials) rather than relying on readers to regenerate them, because a "
        r"UMAP embedding is not guaranteed to be identical across library versions.}",
        r"\footnotetext[2]{Treating all ring-free molecules as a single scaffold group is the "
        r"usual convention, followed by both DeepChem~\cite{ramsundar2019deepchem} and "
        r"Chemprop~\cite{heid2024chemprop}. In AqSolDB and LD$_{50}$, this is the largest group "
        r"in the dataset (roughly a quarter of all compounds), so step~4 assigns it to the "
        r"training set; consequently, the corresponding test sets contain only ring-bearing "
        r"molecules.}",
        r"\footnotetext[3]{Assigning each group to the set that is furthest below its target "
        r"size keeps all three sets close to their targets. Filling the training set first, then "
        r"the validation set, and leaving the remainder for the test set would concentrate all "
        r"of the rounding error in the test set. This is harmless when there are thousands of "
        r"single-molecule groups but severe when there are only a handful of large clusters.}",
        r"\footnotetext[4]{A molecule with only one fingerprint bit set has no close neighbor "
        r"under the Jaccard distance (one minus the Tanimoto similarity), and UMAP returns no "
        r"coordinates for it. Each such molecule is assigned to a cluster of its own rather than "
        r"being placed at the center of the embedding, which would misrepresent it, or being "
        r"discarded, which would silently reduce the size of the dataset.}",
    ]
    (outdir / "tab_splits.tex").write_text("\n".join(lines) + "\n")
    return "tab_splits"


_SPLIT_TITLES = {
    "random": "Random (in-distribution control)",
    "scaffold": "Bemis--Murcko scaffold",
    "umap": "UMAP-cluster",
}


def build_tab_si_splits(outdir: Path) -> str:
    """tab:si:splits -- fold sizes and train/test similarity for all 135 pinned folds.

    Reads `results/split_stats.jsonl` and loads NO endpoint: `make artifacts` already reloads nine
    of them for tab:endpoints and tab:si:curation. `load_split_stats` refuses rows whose provenance
    or whose fold shas disagree with `paper_folds.json`, so the table can only describe the folds
    the paper reports.

    **Only the similarity family is reported.** `auxalign split-stats` also records the
    Rohrer-Baumann / SIMPD spatial statistics, and they are deliberately left out of the paper: the
    one that is not redundant with the column below (SigmaG, Spearman -0.25 against it, against
    +0.97 for SigmaF') measures how clumped the test fold is *internally*, which cannot affect a
    per-molecule TTT result that resets parameters between molecules. Reporting it would add a
    second fingerprint convention and an unmet external criterion for no claim. `docs/16` §4a keeps
    the numbers and the reasoning.
    """
    from auxalign.data.paper_folds import PAPER_ADME_ENDPOINTS, PAPER_MAIN_ENDPOINTS, PAPER_SEEDS
    from auxalign.data.split_stats import NN_CLOSE_T, aggregate_by_split, load_split_stats
    from auxalign.figures import CLOGP_DOMINANCE

    agg = aggregate_by_split(load_split_stats())
    # Same row order as tab:endpoints: source group, then |r| descending inside it.
    order = sorted(PAPER_MAIN_ENDPOINTS, key=lambda n: -CLOGP_DOMINANCE[n]) + sorted(
        PAPER_ADME_ENDPOINTS, key=lambda n: -CLOGP_DOMINANCE[n]
    )

    def size(cell: dict, which: str) -> str:
        v = cell[f"n_{which}"]
        return _thousands(v[0]) if len(v) == 1 else f"{_thousands(v[0])}--{_thousands(v[-1])}"

    def pm(cell: dict, key: str, digits: int) -> str:
        return f"${cell[f'{key}_mean']:.{digits}f} \\pm {cell[f'{key}_sd']:.{digits}f}$"

    def row(name: str, split: str) -> str:
        cell = agg[(name, split)]
        if split != "umap":
            # The footnote claims random and scaffold fold sizes do not move with the seed.
            for which in ("train", "val", "test"):
                assert len(cell[f"n_{which}"]) == 1, f"{name}/{split}: {which} size varies by seed"
        return (
            " & ".join(
                [
                    _ENDPOINT_ROWS[name][0],
                    size(cell, "train"),
                    size(cell, "val"),
                    size(cell, "test"),
                    pm(cell, "sim_topk", 3),
                    pm(cell, "sim_topk_val", 3),
                    pm(cell, "frac_nn_close", 2),
                ]
            )
            + r" \\"
        )

    body: list[str] = []
    for split, title in _SPLIT_TITLES.items():
        body.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\[2pt]")
        body += [row(n, split) for n in order]
        if split != "umap":
            body.append(r"\midrule")

    lines = [
        "%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        "%% tab:si:splits; source: scripts/paper_journal/build_artifacts.py::build_tab_si_splits",
        r"\setlength{\tabcolsep}{2.6pt}%",
        # 7 columns: endpoint, three sizes (right-aligned ints), three centred "mean +- SD" cells.
        r"\begin{tabular*}{\textwidth}{@{\extracolsep\fill}lrrrccc@{}}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Fold size} & \multicolumn{3}{c}{Similarity to the training "
        r"fold\footnotemark[1]} \\",
        r"\cmidrule{2-4}\cmidrule{5-7}",
        r"Endpoint & Train & Val. & Test & "
        r"\begin{tabular}[b]{@{}c@{}}Test,\\mean top-5\end{tabular} & "
        r"\begin{tabular}[b]{@{}c@{}}Validation,\\mean top-5\footnotemark[2]\end{tabular} & "
        rf"\begin{{tabular}}[b]{{@{{}}c@{{}}}}Test, frac.\\$\geq{NN_CLOSE_T:g}$"
        r"\footnotemark[3]\end{tabular} \\",
        r"\midrule",
        *body,
        r"\botrule",
        r"\end{tabular*}",
        r"\footnotetext{Values are means $\pm$ SD over the five seeds. Fold sizes are given as a "
        r"single value where all five seeds agree, which holds by construction for the random and "
        r"scaffold splits. The UMAP-cluster split holds out whole clusters, so the partition "
        r"changes with the seed, and the spread reflects the split itself and not measurement "
        r"error.}",
        r"\footnotetext[1]{Mean Tanimoto similarity to the five nearest training molecules, "
        r"computed on the Morgan fingerprints that the model takes as input (radius 2, 2048 "
        r"bits), so the column reflects the distance the model itself experiences.}",
        r"\footnotetext[2]{The validation fold is drawn by the same rule as the test fold, so "
        r"model selection is not carried out on an easier distribution than the one reported.}",
        rf"\footnotetext[3]{{Fraction of test molecules whose nearest training neighbor has a "
        rf"Tanimoto similarity $\geq{NN_CLOSE_T:g}$, a conventional threshold for a close "
        r"analogue. It is reported for interpretability only; nothing in this work is selected, "
        r"tuned, or excluded on the basis of it.}",
    ]
    assert len(PAPER_SEEDS) == 5, "the footnote says 'over the five seeds'"
    (outdir / "tab_si_splits.tex").write_text("\n".join(lines) + "\n")
    return "tab_si_splits"


def build_tab_descriptor_rescue(outdir: Path) -> str:
    """tab:descriptor_rescue -- cLogP against the best Tier-A auxiliary, per endpoint (docs/17).

    All nine endpoints rather than only the two rescue cells, because the control is the other half
    of the argument: on the endpoints where cLogP is already the best-correlated descriptor (\nClogpBest),
    the best alternative must NOT beat it, and a table showing only MDR1 and Caco-2 would hide
    that. The "best" column is chosen on the TEST outcome and is marked as such in the caption --
    it describes how much is on the table, and the prospective version of the same question is the
    blind rule in the text, which is a different and weaker number.

    Every value is read from `results/paper_descriptors_numbers.json`, written by
    scripts/paper_descriptor_results.py, so the table cannot drift from the report or the figure.
    """
    from auxalign.figures import AUX_SHORT, CLOGP_DOMINANCE

    dsc = json.loads((REPO / "results/paper_descriptors_numbers.json").read_text())
    grid = dsc["grid"]

    def cell(ep, aux):
        return grid.get(f"{ep}|{aux}")

    rows = []
    for ep in CLOGP_DOMINANCE:
        base = cell(ep, "clogp")
        if base is None:
            continue
        others = [
            (a, g)
            for a in AUX_SHORT
            if a != "clogp" and (g := cell(ep, a)) is not None and g.get("gain") is not None
        ]
        if not others:
            continue
        best_aux, best = max(others, key=lambda kv: kv[1]["gain"])
        q = best.get("q")
        # A dagger marks the comparisons that survive BH across all 63; the caption says so. The
        # unmarked ones include Caco-2's hbd, whose own interval excludes zero but whose q is 0.09 --
        # exactly the case a count of "significant cells" would have reported as a win.
        mark = r"$^{\dagger}$" if q is not None and q < 0.05 else ""
        rows.append(
            (
                _endpoint_label(ep),
                f"{base['r_train']:.2f}",
                _pct(base["gain"]),
                AUX_SHORT.get(best_aux, best_aux),
                f"{best['r_train']:.2f}",
                _pct(best["gain"]),
                _pct(best["diff"]) + mark if best.get("diff") is not None else "--",
            )
        )

    # Only the tabular, matching tab_endpoints: the caption and label live in the section file,
    # which is where an author edits them.
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:descriptor_rescue; source: build_artifacts.py::build_tab_descriptor_rescue",
        r"\begin{tabular}{lrr@{\hskip 1.5em}lrrr}",
        r"\toprule",
        r"& \multicolumn{2}{c}{cLogP} & \multicolumn{4}{c}{Best other descriptor} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-7}",
        r"Endpoint & $|r|$ & Gain & Descriptor & $|r|$ & Gain & $\Delta$ vs cLogP \\",
        r"\midrule",
    ]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", ""]
    path = outdir / "tab_descriptor_rescue.tex"
    path.write_text("\n".join(out))
    return path.name


def _headline_cells():
    """The records and the fold selection every main-text table shares.

    Returns `(rows_by_endpoint, splits)` where each entry is the list of frozen-recipe cells for
    that endpoint on the headline splits, cLogP, divergent cells dropped -- exactly the selection
    behind the `\\gain*` macros, so a table built from it cannot disagree with the prose.
    """
    from auxalign.figures import HEADLINE_AUX, HEADLINE_FROZEN, SHIFTED
    from auxalign.stats.pooled import divergent

    splits = tuple(s for s in SHIFTED if s in ("scaffold", "umap"))
    rows = []
    for name in ("paper_main_full", "paper_adme_full"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            rows += [json.loads(line) for line in fh]
    by: dict[str, list] = {}
    for r in rows:
        if (
            r.get("skip_reason")
            or r.get("encoder") != "mlp"
            or r.get("split") not in splits
            or r.get("aux") != HEADLINE_AUX
            or not all(r.get(k) == v for k, v in HEADLINE_FROZEN.items())
            or divergent(r)
        ):
            continue
        by.setdefault(r["endpoint"], []).append(r)
    return by, splits


def _headline_mae() -> dict[str, tuple[float, float]]:
    """Per endpoint: mean test MAE before and after adaptation, in the endpoint's own units.

    The mean over the headline cells of the recorded `base_mae` / `ttt_mae`, which are raw units
    already. Shared by tab:headline and the `\\maeBefore*` / `\\maeAfter*` macros.
    """
    by, _ = _headline_cells()
    return {
        key: (
            float(np.mean([c["base_mae"] for c in cells])),
            float(np.mean([c["ttt_mae"] for c in cells])),
        )
        for key, cells in by.items()
        if cells
    }


@functools.lru_cache(maxsize=1)
def _headline_pvalues() -> dict[str, tuple[float, float]]:
    """Per endpoint: `(p, q)` for the mean gain against zero, the test Methods describes.

    Two-sided sign-flip permutation test with the signs flipped per trained model (10,000
    permutations), then Benjamini-Hochberg over the nine endpoints -- one test per endpoint, the
    family `scripts/paper_results.py` section 2b states. With ten trained models there are 2**10
    sign patterns, so no p below 2/1024 is attainable; several endpoints sit at that floor.
    """
    from auxalign.stats.clustered import bh_qvalues, cluster_sign_flip_test
    from auxalign.stats.pooled import _trunk_key

    by, _ = _headline_cells()
    keys = [e["key"] for e in _deck_compute()["endpoints"]]
    ps = []
    for key in keys:
        cells = by[key]
        gains = [-100.0 * r["delta_mae"] / r["base_mae"] for r in cells]
        ps.append(cluster_sign_flip_test(gains, [_trunk_key(r) for r in cells], n_perm=10000))
    qs = bh_qvalues(ps)
    return {k: (float(p_), float(q_)) for k, p_, q_ in zip(keys, ps, qs, strict=True)}


def _qfmt(q: float) -> str:
    """A q-value to three decimals below 0.1 and two above, so 0.004 and 0.72 both read."""
    return f"{q:.3f}" if q < 0.1 else f"{q:.2f}"


def build_tab_headline(outdir: Path) -> str:
    r"""tab:headline -- the per-endpoint result behind fig:headline, in the endpoint's own units.

    The figure reports percentages because that is the only way nine endpoints share an axis; a
    reader also needs to know whether a 5\% gain is 0.05 or 0.5 log units, which only absolute
    error answers. The records already hold `base_mae` and `ttt_mae` in the endpoint's own units
    (`ttt/adapt.py::_score` inverts the standardisation before scoring), so they are averaged as
    they are. Until 2026-11-18 this function multiplied them by the train fold's `y_std` a second
    time, and the table printed 2.882 for an AqSolDB MAE of 1.253.

    `frac_helped` is in the table because a mean hides it: at the weak end of the axis the method
    is a coin flip per molecule, and the paper says so rather than leaving it to the figure.
    """
    d = _deck_compute()
    mae = _headline_mae()
    deck = {e["key"]: e for e in d["endpoints"]}
    pq = _headline_pvalues()

    rows = []
    for key, e in deck.items():
        if key not in mae:
            continue
        mae_before, mae_after = mae[key]
        helped = 100.0 * e["helped"]  # from the deck, so the table and the prose cannot differ
        rows.append(
            (
                _endpoint_label(key),
                f"{e['r']:.2f}",
                f"{mae_before:.3f}",
                f"{mae_after:.3f}",
                _pct(e["gain"]),
                f"[{_pct(e['lo'])}, {_pct(e['hi'])}]",
                _qfmt(pq[key][1]),
                _pct(e["floor"]),
                f"{helped:.0f}\\%",
            )
        )

    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:headline; source: build_artifacts.py::build_tab_headline",
        # Nine columns overran the text width by 17.7pt at the default 6pt separation.
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"Endpoint & $|r_{\mathrm{cLogP}}|$ & \multicolumn{2}{c}{MAE} & \multicolumn{3}{c}{Gain} & Floor & Helped \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}",
        r"& & before & after & mean & 95\% CI & $q$ & & \\",
        r"\midrule",
    ]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", ""]
    path = outdir / "tab_headline.tex"
    path.write_text("\n".join(out))
    return path.name


def _baseline_rows() -> list[dict]:
    """Per endpoint, the three models of tab:baselines against the single-task anchor.

    `figures.headline_compare_rows` supplies joint-only and joint+TTT as percentage reductions
    against the same fold's anchor, each with its 95% trunk-clustered interval; this adds the
    anchor's own mean test MAE (raw units, the same shifted folds) so a percentage can be turned
    back into units. Shared by the table and the `\\jointvs*` / `\\tttvsci*` / `\\maeSingle*`
    macros, so the two cannot disagree. Ordered by |r|, as tab:headline is.
    """
    from auxalign.figures import (
        HEADLINE_ANCHOR,
        HEADLINE_AUX,
        HEADLINE_SPLITS,
        headline_compare_rows,
    )

    recs = _paper_rows()
    d = _deck_compute()
    order = [e["key"] for e in d["endpoints"]]
    deck = {e["key"]: e for e in d["endpoints"]}
    rows = {r["endpoint"]: r for r in headline_compare_rows(recs, encoder="mlp")}
    out = []
    for key in order:
        if key not in rows or deck[key].get("ttt_vs_std") is None:
            continue
        r = dict(rows[key])
        # The deck computes joint+TTT independently, rounded to 2 dp; \tttvs* quotes that one.
        assert abs(r["ttt"] - deck[key]["ttt_vs_std"]) < 0.00501, (key, r["ttt"])
        anchor = [
            x["base_mae"]
            for x in recs
            if x.get("endpoint") == key
            and x.get("encoder") == "mlp"
            and x.get("split") in HEADLINE_SPLITS
            and x.get("aux") == HEADLINE_AUX
            and all(x.get(k) == v for k, v in HEADLINE_ANCHOR.items())
        ]
        r["anchor_mae"] = float(np.mean(anchor))
        r["adds"] = r["ttt"] - r["joint"]
        out.append(r)
    return out


def build_tab_baselines(outdir: Path) -> str:
    """tab:baselines -- joint training with and without test-time training, against one anchor.

    Both value columns are percentage reductions against the SAME single-task anchor, so the last
    column (what adaptation adds over the jointly trained model it starts from) is one subtraction
    and the table does not hide it. "Multi-task learning already does this" is the reflex
    objection; joint training alone is worth essentially nothing. Each value column carries its
    95% trunk-clustered interval, and the anchor's MAE is given in the endpoint's own units.

    Until 2026-11-15 the table also carried "+cLogP feature" and "TTT - feature" (docs/14 13.1:
    cLogP as an input column MATCHES joint training plus adaptation; the earlier "TTT beats the
    feature ~4x" was withdrawn). That comparison is out of the main text by the user's decision;
    `d["endpoints"][i]["feature"]` and the `\\feat<Stem>` macros are still computed, so an SI
    table can be built from them without a new run.
    """
    rows = [
        (
            _endpoint_label(r["endpoint"]),
            f"{r['dom']:.2f}",
            f"{r['anchor_mae']:.3f}",
            _num(r["joint"]),
            _ci_num(r["joint_lo"], r["joint_hi"]),
            _num(r["ttt"]),
            _ci_num(r["ttt_lo"], r["ttt_hi"]),
            _num(r["adds"]),
        )
        for r in _baseline_rows()
    ]

    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:baselines; source: build_artifacts.py::build_tab_baselines",
        # Eight columns overran the text block by 31pt at the default 6pt column padding.
        r"\setlength{\tabcolsep}{3.7pt}",
        r"\begin{tabular}{@{}lrrrrrrr@{}}",
        r"\toprule",
        r"& & Single-task & \multicolumn{5}{c}{Reduction in test MAE vs.\ single-task (\%)} \\",
        r"\cmidrule(lr){4-8}",
        r"Endpoint & $|r_{\mathrm{cLogP}}|$ & MAE & \multicolumn{2}{c}{Joint only} "
        r"& \multicolumn{2}{c}{Joint + TTT} & TTT $-$ joint \\",
        r"\midrule",
    ]
    out += [" & ".join(r) + r" \\" for r in rows]
    out += [r"\bottomrule", r"\end{tabular}", ""]
    path = outdir / "tab_baselines.tex"
    path.write_text("\n".join(out))
    return path.name


def build_tab_si_health(outdir: Path) -> str:
    """tab:si:health -- the full training-health gate, every setting.

    Rendered from `scripts/training_health.py::gate_rows`, the SAME computation the console gate
    runs, so the SI is a record of the gate rather than a second opinion about it. A dash means the
    check is undefined in that regime (there is no auxiliary curve under `probe`), which is not a
    failure and must not be read as one.

    `null_random` is SUPPOSED to fail `aux_generalizes`: a noise target that generalised would mean
    the rig leaks, so those rows are a control on the checks themselves.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "training_health", REPO / "scripts/training_health.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    g = mod.gate_rows(str(REPO / "results/sun_aqsoldb_max"))

    short = {
        "main_train_falls": "(1)",
        "main_val_falls": "(2)",
        "aux_train_falls": "(3)",
        "aux_val_falls": "(4)",
        "aux_generalizes": "(5)",
        "ridge_interior": "(6)",
    }
    checks = g["checks"]
    header = (
        r"Split point & Training & $\lambda$ & Auxiliary target & $n$ & "
        + " & ".join(short.get(c, c) for c in checks)
        + r" \\"
    )
    # A LONGTABLE, and it carries its own caption -- the one place in this build where the caption
    # is not in the section file. `longtable` cannot sit inside a `table` float, and inside one a
    # tabular this long does not break: it overran the page and dropped its last 12 rows silently.
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:health; source: scripts/training_health.py::gate_rows",
        # Eleven columns overrun the SI text block at the default 6pt gutter (by 50pt, measured).
        r"\setlength{\tabcolsep}{3pt}%",
        r"{\scriptsize",
        r"\begin{longtable}{llrlr" + "r" * len(checks) + r"}",
        # A longtable is not a float, so this table cannot carry a \footnotetext legend below it
        # the way the other SI tables now do; the title/legend split is therefore a sentence
        # boundary inside the one caption. First sentence = 10 words (BMC allows 15).
        r"\caption{Training checks for every setting on the development endpoint. "
        r"Entries are the percentage of trained models that pass each check, for each split point, "
        r"training regime, auxiliary weight, and auxiliary target. Checks (1) and (2): the main "
        r"loss fell during training on the training and on the validation fold; (3) and (4): "
        r"the same for the auxiliary loss; (5): the auxiliary validation loss is below $0.9$ "
        r"times that of a trivial predictor; (6): the selected ridge penalty lies "
        r"inside its grid rather than at one of its ends. A dash marks a check that is undefined "
        r"and is not a failure: under probe training there is no auxiliary training curve, because "
        r"the auxiliary loss never reaches the encoder. The random target is expected to fail "
        r"check (5): a target that carries no information cannot generalize to held-out "
        r"molecules unless information leaks from the test set, so these rows serve as a control "
        r"on the checks themselves.}"
        r"\label{tab:si:health}\\",
        r"\toprule",
        header,
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        header,
        r"\midrule",
        r"\endhead",
        r"\midrule",
        r"\multicolumn{" + str(5 + len(checks)) + r"}{r}{\itshape continued on the next page}\\",
        r"\endfoot",
        r"\bottomrule",
        r"\endlastfoot",
    ]
    for r in g["rows"]:
        vals = []
        for c in checks:
            v = r["checks"][c]
            vals.append("--" if not np.isfinite(v) else f"{100 * v:.0f}")
        out.append(
            f"({r['depth']},{r['branch_depth']}) & {r['regime']} & {r['aux_weight']:g} & "
            + {"clogp": "cLogP", "null_random": "random"}[r["aux"]]
            + f" & {r['n']} & "
            + " & ".join(vals)
            + r" \\"
        )
    out += [r"\end{longtable}", r"}", ""]
    path = outdir / "tab_si_health.tex"
    path.write_text("\n".join(out))
    return path.name


def build_tab_si_breakdown(outdir: Path) -> str:
    """tab:si:breakdown -- the headline, unpooled: every endpoint under every split.

    `tab:headline` pools the shifted splits and `fig:splits` draws them; this is the same
    measurement as numbers, including the in-distribution `random` split that the headline treats
    as a control rather than a result. Five seeds per row, with a trunk-clustered interval.
    """
    from auxalign.figures import EP_SHORT, split_breakdown_rows

    recs = []
    for name in ("paper_main_full", "paper_adme_full"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            recs += [json.loads(line) for line in fh]
    br = split_breakdown_rows(recs, encoder="mlp")
    by = {(c["endpoint"], c["split"]): c for c in br["cells"]}

    splits = br["splits"]
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:breakdown; source: build_artifacts.py::build_tab_si_breakdown",
        r"\begin{tabular}{ll" + "r" * 4 + r"}",
        r"\toprule",
        r"Endpoint & Split & $n$ folds & Gain & 95\% CI & Floor \\",
        r"\midrule",
    ]
    seen = set()
    for ep in [e for e in EP_SHORT if any(k[0] == e for k in by)]:
        for sp in splits:
            c = by.get((ep, sp))
            if c is None:
                continue
            label = _endpoint_label(ep) if ep not in seen else ""
            seen.add(ep)
            out.append(
                f"{label} & {sp} & {c['n_seeds']} & {_pct(c['gain'])} & "
                f"[{_pct(c['lo'])}, {_pct(c['hi'])}] & "
                + (_pct(c["floor"]) if c.get("floor") is not None else "--")
                + r" \\"
            )
        out.append(r"\addlinespace[2pt]")
    out += [r"\bottomrule", r"\end{tabular}", ""]
    path = outdir / "tab_si_breakdown.tex"
    path.write_text("\n".join(out))
    return path.name


def _adapted_sets(tokens: str) -> str:
    """Print the parameter set the Methods names, beside the token the config file carries.

    The figures label this axis with the symbol alone (figures.ADAPTED_SET_LABEL); the deposit's
    YAML and every record carry `trunk` / `trunk+aux_head`. This row is where the two spellings
    are bound, so a reader can go from Algorithm S1's `P` to the thing they have to type.
    """
    pretty = {
        "trunk": r"encoder $\encp$",
        r"trunk+aux\_head": r"encoder and auxiliary head, $\encp \cup \auxp$",
    }
    return ", ".join(pretty.get(t.strip(), t.strip()) for t in tokens.split(","))


def _locked_versions(names: list[str]) -> dict[str, str]:
    """Package versions as pinned in uv.lock, read rather than typed (tab:si:hyperparameters)."""
    import tomllib

    lock = tomllib.loads((REPO / "uv.lock").read_text())
    got = {p["name"]: p["version"] for p in lock["package"] if p["name"] in names}
    missing = set(names) - set(got)
    assert not missing, f"not in uv.lock: {missing}"
    return got


def build_tab_si_hyperparameters(outdir: Path) -> str:
    """tab:si:hyperparameters -- every fixed value and every swept grid, read from the source.

    Nothing here is typed. Fixed values come from the dataclass defaults the code actually runs
    (`TrainConfig`, `TTTConfig`, `DEFAULT_CAPACITY`, `RIDGE_GRID`) and the swept grids are parsed
    out of the committed YAML configs, so a hyperparameter that moves in the implementation moves
    in the table on the next build instead of silently disagreeing with it.

    Parameter counts are measured by building the model at each split point rather than derived
    with a formula, which is what makes the "capacity-conserved diagonal" claim checkable: total
    depth is held at four and only the shared/private partition changes.
    """
    import torch
    import yaml

    from auxalign.auxtasks import registry
    from auxalign.figures import PRETTY_SHORT, SPLIT_LABEL
    from auxalign.models.model import build_model
    from auxalign.models.trunks import DEFAULT_CAPACITY
    from auxalign.train import RIDGE_GRID, TrainConfig
    from auxalign.ttt.adapt import TTTConfig

    tc, ttt = TrainConfig(), TTTConfig()
    cap = DEFAULT_CAPACITY["mlp"]

    def _params(depth: int, branch: int) -> tuple[int, int]:
        task = registry.get("clogp")
        task._targets = np.zeros((2, 1), dtype=np.float32)  # a head needs only the target width
        m = build_model(
            "mlp",
            [task],
            in_dim=2048,
            hidden=cap["hidden"],
            depth=depth,
            branch_depth=branch,
            seed=0,
        )
        trunk = sum(q.numel() for q in m.trunk_params)
        branch_n = sum(q.numel() for q in m.head_params("clogp"))
        del m, task
        torch.manual_seed(0)
        return trunk, branch_n

    archs = [(4, 0), (3, 1), (2, 2), (1, 3), (3, 0), (2, 0), (1, 0)]
    arch_rows = [(f"({d},{b})", *_params(d, b)) for d, b in archs]

    cfg = yaml.safe_load((REPO / "experiments/configs/paper_main_full.yaml").read_text())
    # The nine endpoints ran as two configs that differ in `endpoints` alone (asserted, so a
    # divergence in any other swept axis fails the build instead of printing one config's grid).
    adme = yaml.safe_load((REPO / "experiments/configs/paper_adme_full.yaml").read_text())
    differ = {k for k in set(cfg) | set(adme) if cfg.get(k) != adme.get(k)} - {"name", "endpoints"}
    assert not differ, f"paper_main_full and paper_adme_full differ beyond endpoints: {differ}"
    cfg = {**cfg, "endpoints": list(cfg["endpoints"]) + list(adme["endpoints"])}

    def _tex(x) -> str:
        # Endpoint and task names carry underscores (`caco2_wang`, `null_random`,
        # `trunk+aux_head`); unescaped they are a fatal LaTeX error in text mode, not a cosmetic
        # problem. The build died on exactly this.
        return str(x).replace("_", r"\_")

    def _grid(key, default="--"):
        v = cfg.get(key, default)
        if isinstance(v, list):
            return ", ".join(_tex(x) for x in v)
        return _tex(v)

    fixed = [
        ("Input featurization", r"Morgan/ECFP4, radius 2, 2048 bits"),
        ("Encoder $\\enc_{\\encp}$ width", f"{cap['hidden']}"),
        ("Dropout (training)", f"{cap['dropout']}"),
        (
            "Optimizer (training)",
            f"Adam, learning rate {tc.lr:g}, weight decay {tc.weight_decay:g}",
        ),
        ("Batch size", f"{tc.batch_size}"),
        (
            "Epochs / patience",
            f"{cfg.get('epochs', tc.epochs)} / {cfg.get('patience', tc.patience)}",
        ),
        (
            # The main head is NOT refitted in the paper's runs (refit_main_head: false), so the
            # grid applies to the auxiliary head's fit on the frozen encoder, i.e. probe only.
            "$\\auxhead_{\\auxp}$ ridge grid (probe regime)",
            f"{RIDGE_GRID[0]:g} to {RIDGE_GRID[-1]:g}, selected on validation",
        ),
        ("TTT optimizer", f"{_tex(ttt.optimizer.upper())}, momentum {ttt.momentum:g}"),
        ("TTT gradient clip", f"{ttt.grad_clip:g}"),
        ("Dropout during TTT", "disabled" if ttt.disable_dropout else "enabled"),
        # Read, not transcribed, like every other row: this table's caption promises exactly that,
        # and the value is load-bearing. `instance_cap` caps how many test molecules each TTT cell
        # scores; the development-endpoint recipe screens ran at 256 and are NOT in the paper's
        # numbers for that reason (stats/record_gates.py). A null cap is the whole fold.
        (
            "Molecules scored",
            "whole test fold"
            if cfg.get("instance_cap") is None
            else f"at most {cfg['instance_cap']} per fold",
        ),
    ]
    swept = [
        (
            "Endpoints",
            ", ".join(
                PRETTY_SHORT[e].replace("Kinetic sol.", "kinetic solubility")
                for e in cfg["endpoints"]
            ),
        ),
        (
            "Splits",
            ", ".join(SPLIT_LABEL[x].lower().replace("umap", "UMAP") for x in cfg["splits"]),
        ),
        ("Seeds", _grid("seeds")),
        ("Training regime", _grid("regimes")),
        ("Auxiliary weight $\\lambda$", _grid("aux_weights")),
        (
            "Auxiliary target",
            ", ".join(
                {"clogp": "cLogP", "null_random": "random target"}[t] for t in cfg["aux_tasks"]
            ),
        ),
        ("Split point (encoder, auxiliary head)", ", ".join(f"({d},{b})" for d, b in archs)),
        ("TTT steps $K$", _grid("steps")),
        ("TTT learning rate", _grid("ttt_lrs")),
        ("Adapted parameters", _adapted_sets(_grid("ttt_adapt"))),
    ]

    # Software: the versions the lockfile pins, which is what the shared .venv was synced from;
    # Python at major.minor only, because the two hosts' interpreters differ at the patch level
    # (CLAUDE.md, host gotchas). Hardware: the device kind every headline record carries. The GPU
    # model is not recorded per row, so it is not claimed here.
    lock = _locked_versions(["torch", "rdkit", "numpy", "scikit-learn", "umap-learn"])
    software = [
        ("Python", f"{sys.version_info.major}.{sys.version_info.minor}"),
        ("PyTorch", lock["torch"]),
        ("RDKit", lock["rdkit"]),
        ("NumPy", lock["numpy"]),
        ("scikit-learn", lock["scikit-learn"]),
        ("umap-learn", lock["umap-learn"]),
    ]
    kinds = set()
    for name in ("paper_main_full", "paper_adme_full"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            kinds |= {json.loads(line).get("device_kind") for line in fh}
    kinds.discard(None)
    pretty = {"cuda": "CUDA GPU", "cpu": "CPU"}
    software.append(("Hardware (all runs)", ", ".join(pretty.get(k, k) for k in sorted(kinds))))

    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:hyperparameters; source: build_artifacts.py::build_tab_si_hyperparameters",
        # A wrapping value column: the nine-endpoint list is wider than the text block.
        r"\begin{tabular}{@{}lP{0.6\linewidth}@{}}",
        r"\toprule",
        r"\multicolumn{2}{l}{\textit{Fixed for every run}} \\",
        r"\midrule",
    ]
    out += [f"{k} & {v} \\\\" for k, v in fixed]
    out += [
        r"\midrule",
        r"\multicolumn{2}{l}{\textit{Varied}} \\",
        r"\midrule",
    ]
    out += [f"{k} & {v} \\\\" for k, v in swept]
    out += [
        r"\midrule",
        r"\multicolumn{2}{l}{\textit{Parameters by split point (encoder / auxiliary head)}} \\",
        r"\midrule",
    ]
    out += [f"{a} & {_thousands(t)} / {_thousands(b)} \\\\" for a, t, b in arch_rows]
    out += [
        r"\midrule",
        r"\multicolumn{2}{l}{\textit{Software and hardware}} \\",
        r"\midrule",
    ]
    out += [f"{k} & {v} \\\\" for k, v in software]
    out += [r"\bottomrule", r"\end{tabular}", ""]
    path = outdir / "tab_si_hyperparameters.tex"
    path.write_text("\n".join(out))
    return path.name


# Every table, keyed by the file it writes, so `--only <name>` can reach one of them. The order is
# the build order and is preserved (dicts are ordered), so a full build is unchanged by this.
def _ci_cell(lo: float, hi: float) -> str:
    return f"[{_pct(lo)}, {_pct(hi)}]"


def _num(v: float) -> str:
    """A signed two-decimal number with a typographic minus and NO percent sign.

    For the dense appendix tables, whose captions state that every value is a percentage; the
    sign-per-cell would cost them the page width.
    """
    return f"{v:+.2f}".replace("-", "$-$")


def _ci_num(lo: float, hi: float) -> str:
    return f"[{_num(lo)}, {_num(hi)}]"


def _gain(r: dict) -> float:
    return -100.0 * r["delta_mae"] / r["base_mae"]


def _paper_rows() -> list[dict]:
    """Every live row of the two headline files (nine endpoints, MLP)."""
    rows = []
    for name in ("paper_main_full", "paper_adme_full"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    return [r for r in rows if not r.get("skip_reason") and r.get("encoder") == "mlp"]


def build_tab_si_modes(outdir: Path) -> str:
    """tab:si:modes -- the three adaptation modes x the two adapted parameter sets, on AqSolDB.

    Everything except the mode and the adapted set is held at the frozen recipe, on the pool
    `\\armInstance`/`\\armOnline`/`\\armBatch` are read from, so the encoder-only rows ARE those
    macros (asserted below). The difference column is paired: each run minus the default run of
    the same split and seed, i.e. the same trained model, then bootstrapped over trained models.
    """
    from auxalign.figures import RECIPE_FROZEN, SHIFTED, divergent
    from auxalign.stats.clustered import cluster_bootstrap_ci
    from auxalign.stats.pooled import _trunk_key

    pool, _ = _recipe_pool()
    hold = {k: v for k, v in RECIPE_FROZEN.items() if k not in ("arm", "ttt_adapt")}
    use = {s for s in SHIFTED if s in ("scaffold", "umap")}
    sel = [
        r
        for r in pool
        if not r.get("skip_reason")
        and r.get("aux") == "clogp"
        and r.get("split") in use
        and not divergent(r)
        and all(r.get(k) == v for k, v in hold.items())
    ]
    default = (RECIPE_FROZEN["arm"], RECIPE_FROZEN["ttt_adapt"])
    base = {(r["split"], r["seed"]): r for r in sel if (r["arm"], r["ttt_adapt"]) == default}
    arms = _arm_numbers()

    modes = (("instance", "Per-molecule"), ("online", "Online"), ("batch", "Batch"))
    sets = (("trunk", "encoder"), ("trunk+aux_head", "encoder + auxiliary head"))
    body = []
    for arm, arm_label in modes:
        for adapt, adapt_label in sets:
            rs = [r for r in sel if (r["arm"], r["ttt_adapt"]) == (arm, adapt)]
            assert rs, (arm, adapt)
            g = np.array([_gain(r) for r in rs])
            keys = [_trunk_key(r) for r in rs]
            lo, hi = cluster_bootstrap_ci(g, keys, n_boot=4000)
            if adapt == "trunk":
                # The encoder-only rows are the caption macros of fig:si:grid; one number, one place.
                assert abs(g.mean() - arms[arm]) < 1e-9, (arm, g.mean(), arms[arm])
            if (arm, adapt) == default:
                diff = "--"
            else:
                d = np.array([_gain(r) - _gain(base[(r["split"], r["seed"])]) for r in rs])
                dlo, dhi = cluster_bootstrap_ci(d, keys, n_boot=4000)
                diff = f"{_num(d.mean())} {_ci_num(dlo, dhi)}"
            body.append(
                f"{arm_label if adapt == 'trunk' else ''} & {adapt_label} & {len(rs)} & "
                f"{_num(g.mean())} & {_ci_num(lo, hi)} & {diff} \\\\"
            )
        body.append(r"\addlinespace[2pt]")
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:modes; source: build_artifacts.py::build_tab_si_modes",
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"Mode & Parameters adapted & $n$ & Gain & 95\% CI & Difference to default [95\% CI] \\",
        r"\midrule",
        *body[:-1],
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_modes.tex"
    path.write_text("\n".join(out))
    return path.name


def build_tab_si_divergence(outdir: Path) -> str:
    """tab:si:divergence -- how many runs the predefined divergence rule excluded, and where.

    All nine endpoints, every architecture, auxiliary weight, split and seed of the two headline
    files, counted by the three things that decide it: the auxiliary target, the number of steps
    and the learning rate. `stats.pooled.divergent` is the rule (adapted MAE above twice the
    unadapted MAE), the same function every pooled number drops rows with.
    """
    from auxalign.stats.pooled import divergent

    live = _paper_rows()
    total: dict = {}
    bad: dict = {}
    for r in live:
        k = (r["aux"], r["steps"], r["lr"])
        total[k] = total.get(k, 0) + 1
        bad[k] = bad.get(k, 0) + int(divergent(r))
    names = {"clogp": "cLogP", "null_random": "Random target"}
    body = []
    for aux in ("clogp", "null_random"):
        first = True
        for steps, lr in sorted({(k[1], k[2]) for k in total if k[0] == aux}):
            k = (aux, steps, lr)
            body.append(
                f"{names[aux] if first else ''} & {steps} & {lr:g} & {_thousands(total[k])} & "
                f"{bad[k]} & {100.0 * bad[k] / total[k]:.2f}\\% \\\\"
            )
            first = False
        body.append(r"\addlinespace[2pt]")
    n, nb = sum(total.values()), sum(bad.values())
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:divergence; source: build_artifacts.py::build_tab_si_divergence",
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Auxiliary target & $K$ & $\eta$ & Runs & Excluded & Share \\",
        r"\midrule",
        *body[:-1],
        r"\midrule",
        f"All & & & {_thousands(n)} & {nb} & {100.0 * nb / n:.2f}\\% \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_divergence.tex"
    path.write_text("\n".join(out))
    return path.name


def _probe_contrast() -> dict:
    """Per endpoint: probe gain, joint gain and their paired difference, each `(mean, lo, hi)`.

    Same split point, same adaptation settings, same folds and seeds; only the training regime
    differs. The joint side is the headline selection (`_headline_cells`), so it equals the
    `\\gain*` macros. The difference is paired within (split, seed) and bootstrapped over the
    JOINT models' keys -- one cluster per (split, seed) pair, which is what a pair is.
    Shared by tab:si:probe and the `\\probe*` macros, so the two cannot disagree.
    """
    from auxalign.figures import EP_SHORT, HEADLINE_AUX, HEADLINE_FROZEN
    from auxalign.stats.clustered import cluster_bootstrap_ci
    from auxalign.stats.pooled import _trunk_key, divergent

    joint, splits = _headline_cells()
    hold = {k: v for k, v in HEADLINE_FROZEN.items() if k not in ("regime", "aux_weight")}
    probe: dict[str, list] = {}
    for r in _paper_rows():
        if (
            r["regime"] == "probe"
            and r["aux"] == HEADLINE_AUX
            and r["split"] in splits
            and all(r.get(k) == v for k, v in hold.items())
            and not divergent(r)
        ):
            probe.setdefault(r["endpoint"], []).append(r)

    deck = {e["key"]: e for e in _deck_compute()["endpoints"]}
    out = {}
    for ep in [e for e in EP_SHORT if e in joint]:
        js, ps = joint[ep], probe.get(ep, [])
        assert ps, f"no probe cells for {ep}"
        gj = np.array([_gain(r) for r in js])
        # The deck rounds its gains to two decimals, so agreement is to the printed digit.
        assert abs(gj.mean() - deck[ep]["gain"]) < 0.006, (ep, gj.mean(), deck[ep]["gain"])
        jlo, jhi = cluster_bootstrap_ci(gj, [_trunk_key(r) for r in js], n_boot=4000)
        gp = np.array([_gain(r) for r in ps])
        plo, phi = cluster_bootstrap_ci(gp, [_trunk_key(r) for r in ps], n_boot=4000)
        pj = {(r["split"], r["seed"]): r for r in js}
        pairs = [(r, pj[(r["split"], r["seed"])]) for r in ps if (r["split"], r["seed"]) in pj]
        diff = np.array([_gain(j) - _gain(p) for p, j in pairs])
        dlo, dhi = cluster_bootstrap_ci(diff, [_trunk_key(j) for _, j in pairs], n_boot=4000)
        out[ep] = {
            "r": deck[ep]["r"],
            "probe": (float(gp.mean()), plo, phi),
            "joint": (float(gj.mean()), jlo, jhi),
            "diff": (float(diff.mean()), dlo, dhi),
        }
    return out


def _invariance_rows() -> dict:
    """Pooled excess ratio per (descriptor, split), clustered on endpoints -- (e) and the table.

    One number per cell plus its interval, never a count of cells that cleared a threshold: the
    per-cell permutation p is near the resolution of a nine-endpoint design, so counting the ones
    below 0.05 would be measuring the design (CLAUDE.md). The named exception is reported as an
    exception, by name.
    """
    from auxalign.data.paper_folds import PAPER_ENDPOINTS, PAPER_SPLITS
    from auxalign.stats.clustered import bh_qvalues, cluster_bootstrap_ci

    inv = _invariance_cache()
    out: dict = {"by_descriptor": {}, "clogp_cells": [], "candidates": inv["candidates"]}
    for aux in inv["candidates"]:
        out["by_descriptor"][aux] = {}
        for split in PAPER_SPLITS:
            vals, eps = [], []
            for ep in PAPER_ENDPOINTS:
                v = inv["excess"][ep][split][aux]["ratio"]
                if v:
                    vals.append(v)
                    eps.append(ep)
            lo, hi = cluster_bootstrap_ci(vals, eps, n_boot=4000)
            out["by_descriptor"][aux][split] = {
                "mean": float(np.mean(vals)),
                "ci_lo": lo,
                "ci_hi": hi,
                "n": len(vals),
            }
    for ep in PAPER_ENDPOINTS:
        for split in PAPER_SPLITS:
            c = inv["excess"][ep][split]["clogp"]
            out["clogp_cells"].append(
                {"endpoint": ep, "split": split, "ratio": c["ratio"], "p": c["p"]}
            )
    qs = bh_qvalues([c["p"] for c in out["clogp_cells"]])
    for c, q in zip(out["clogp_cells"], qs, strict=True):
        c["q"] = float(q)
    exceed = [c for c in out["clogp_cells"] if c["q"] < 0.05]
    exceed.sort(key=lambda c: -c["ratio"])
    out["exceed"] = exceed
    # The random split's matched null IS its own construction, so a significant cell there would
    # mean the null is misbuilt and nothing else in the figure or the table could be read.
    floor = [c for c in out["clogp_cells"] if c["split"] == "random" and c["q"] < 0.05]
    if floor:
        raise SystemExit(
            f"invariance floor FAILED: random-split cells exceed their own null {floor}. "
            "The matched null is wrong; rebuild results/invariance_folds.json before trusting "
            "any other column."
        )
    return out


def _invariance_numbers() -> dict[str, tuple[str, str]]:
    """Macros for fig:si:clogp_folds (d)-(e) and the Discussion sentence they support.

    Every value is READ from `results/invariance_folds.json` through `_invariance_rows`, the same
    path the figure and tab:si:invariance take, so the panel, the table and the prose cannot
    disagree about a number.
    """
    from auxalign.data.paper_folds import PAPER_SPLITS

    rows = _invariance_rows()
    n: dict[str, tuple[str, str]] = {}
    word = {"random": "Random", "scaffold": "Scaffold", "umap": "Umap"}
    for split in PAPER_SPLITS:
        c = rows["by_descriptor"]["clogp"][split]
        n[f"invRatio{word[split]}"] = (
            f"{c['mean']:.2f}",
            f"mean observed/null train-test drift for cLogP, {split} split, nine endpoints",
        )
        n[f"invRatioCI{word[split]}"] = (
            f"[{c['ci_lo']:.2f}, {c['ci_hi']:.2f}]",
            "95% CI, resampling the nine endpoints",
        )
        alts = [rows["by_descriptor"][a][split]["mean"] for a in rows["candidates"] if a != "clogp"]
        n[f"invDescRatio{word[split]}"] = (
            f"{float(np.median(alts)):.2f}",
            f"median of the same ratio over the other seven Tier-A descriptors, {split} split",
        )
    worst = rows["exceed"][0] if rows["exceed"] else None
    if worst is None:
        raise SystemExit(
            "no cell exceeds its matched null after BH -- the Discussion names one, so this "
            "needs a prose decision rather than a silently empty macro"
        )
    n["invWorstEndpoint"] = (
        _endpoint_label(worst["endpoint"]),
        "the one endpoint x split whose drift exceeds its matched null at q < 0.05",
    )
    n["invWorstSplit"] = (worst["split"], "its split")
    n["invWorstRatio"] = (f"{worst['ratio']:.2f}", "its observed/null ratio")
    n["invWorstQ"] = (f"{worst['q']:.3f}", "its BH q-value over the 27 endpoint x split cells")
    return n


def build_tab_si_probe(outdir: Path) -> str:
    """tab:si:probe -- test-time training on a probe-trained model against a jointly trained one.

    One row per endpoint of `_probe_contrast`, which holds the selection and the pairing.
    """
    body = []
    for ep, c in _probe_contrast().items():
        (gp, plo, phi), (gj, jlo, jhi), (gd, dlo, dhi) = c["probe"], c["joint"], c["diff"]
        body.append(
            f"{_endpoint_label(ep)} & {c['r']:.2f} & {_num(gp)} & "
            f"{_ci_num(plo, phi)} & {_num(gj)} & {_ci_num(jlo, jhi)} & "
            f"{_num(gd)} & {_ci_num(dlo, dhi)} \\\\"
        )
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:probe; source: build_artifacts.py::build_tab_si_probe",
        r"\setlength{\tabcolsep}{2.5pt}%",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Probe training} & \multicolumn{2}{c}{Joint training} & "
        r"\multicolumn{2}{c}{Joint $-$ probe} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Endpoint & $|r_{\mathrm{cLogP}}|$ & gain & 95\% CI & gain & 95\% CI & mean & 95\% CI \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_probe.tex"
    path.write_text("\n".join(out))
    return path.name


def build_tab_si_invariance(outdir: Path) -> str:
    """tab:si:invariance -- the per-descriptor numbers behind fig:si:clogp_folds (d)-(e).

    Rows are the eight Tier-A descriptors, columns the three splits; each cell is the mean
    observed/null drift ratio over the nine endpoints with a CI from resampling endpoints. One
    means the auxiliary-label relation moved exactly as much as re-partitioning that coarsely
    moves it anyway -- i.e. invariant.
    """
    from auxalign.data.paper_folds import PAPER_SPLITS
    from auxalign.figures import AUX_SHORT

    rows = _invariance_rows()
    body = []
    for aux in rows["candidates"]:
        cells = []
        for split in PAPER_SPLITS:
            c = rows["by_descriptor"][aux][split]
            # Not `_ci_num`: it signs its values, and a leading "+" on a RATIO reads as a
            # change rather than as a level. The reference here is 1, not 0.
            cells.append(f"{c['mean']:.2f} & [{c['ci_lo']:.2f}, {c['ci_hi']:.2f}]")
        label = AUX_SHORT.get(aux, aux)
        # cLogP is the paper's auxiliary; the other seven are context for the Discussion's
        # "and the other physicochemical descriptors", so the row the prose cites is marked.
        name = rf"\textbf{{{label}}}" if aux == "clogp" else label
        body.append(f"{name} & " + " & ".join(cells) + r" \\")
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:invariance; source: build_artifacts.py::build_tab_si_invariance",
        r"\setlength{\tabcolsep}{3.5pt}%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Random} & \multicolumn{2}{c}{Scaffold} & "
        r"\multicolumn{2}{c}{UMAP-cluster} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Descriptor & ratio & 95\% CI & ratio & 95\% CI & ratio & 95\% CI \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_invariance.tex"
    path.write_text("\n".join(out))
    return path.name


DEP_MEASURES = ("pearson", "spearman", "lin_cv", "eta_cv", "info_corr")
DEP_MACRO = {
    "pearson": "Pearson",
    "spearman": "Spearman",
    "lin_cv": "Line",
    "eta_cv": "Spline",
    "info_corr": "Info",
}
DEP_ALPHA = 0.05
DEP_Z = 1.96


def _dependence_rows(deck: dict | None = None) -> dict:
    """`results/dependence_axis.json` joined to the gains the paper already reports.

    Nothing is recomputed here. The gain of each endpoint under cLogP is the deck's (the number
    fig:headline plots), and the gain of each (endpoint, descriptor) cell is
    `paper_descriptors_numbers.json`'s -- so a rank correlation printed from this function is
    between the paper's own y-axis and a new x-axis, never between two fresh numbers.

    `detected` is the Benjamini-Hochberg decision at `DEP_ALPHA` over all 72 pairs, per measure:
    with 72 permutation tests a bare p < 0.05 would flag three or four pairs by chance.
    """
    from auxalign.figures import CLOGP_DOMINANCE
    from auxalign.stats.clustered import bh_qvalues

    dep = json.loads((REPO / "results/dependence_axis.json").read_text())
    rows = dep["rows"]
    pairs = [(e, a) for e in rows for a in rows[e]]
    for m in DEP_MEASURES:
        q = bh_qvalues([rows[e][a][f"{m}_null_p"] for e, a in pairs])
        for (e, a), qv in zip(pairs, q, strict=True):
            rows[e][a][f"{m}_q"] = float(qv)
            rows[e][a][f"{m}_detected"] = bool(qv < DEP_ALPHA)
    for e, a in pairs:
        # The excess is tested against "the relation is linear", not "there is no relation", so
        # its evidence is the scaffold-clustered SE (see stats/dependence.py), not a permutation.
        rows[e][a]["excess_detected"] = bool(rows[e][a]["excess_z"] > DEP_Z)
    grid = json.loads((REPO / "results/paper_descriptors_numbers.json").read_text())["grid"]
    cells = [
        {"endpoint": e, "aux": a, "gain": grid[f"{e}|{a}"]["gain"], **rows[e][a]}
        for e, a in pairs
        if f"{e}|{a}" in grid
    ]
    out = {"meta": dep["meta"], "rows": rows, "cells": cells, "order": list(CLOGP_DOMINANCE)}
    if deck is not None:
        gain = {e["key"]: e["gain"] for e in deck["endpoints"]}
        out["nine"] = [{"endpoint": e, "gain": gain[e], **rows[e]["clogp"]} for e in out["order"]]
    return out


def _dependence_numbers(deck: dict) -> dict[str, tuple[str, str]]:
    """Macros for tab:si:dependence and the sentence answering "Pearson is only linear".

    Each is a statement the data either supports or does not, so none is worded here as a result:
    the comment column says what the number IS, and the prose decides what it means.
    """
    from scipy.stats import spearmanr

    r = _dependence_rows(deck)
    nine, cells = r["nine"], r["cells"]
    n: dict[str, tuple[str, str]] = {}
    for m in DEP_MEASURES:
        lab = DEP_MACRO[m]
        n[f"depGain{lab}Nine"] = (
            _corr(spearmanr([e[m] for e in nine], [e["gain"] for e in nine]).statistic),
            f"Spearman({m}(cLogP, label), gain) over the nine endpoints",
        )
        n[f"depGain{lab}Grid"] = (
            _corr(spearmanr([c[m] for c in cells], [c["gain"] for c in cells]).statistic),
            f"Spearman({m}(descriptor, label), gain) over the {len(cells)} endpoint-descriptor cells",
        )
        n[f"depRank{lab}"] = (
            _corr(spearmanr([e["pearson"] for e in nine], [e[m] for e in nine]).statistic),
            f"Spearman(|r|, {m}) over the nine endpoints: does the ORDERING survive?",
        )
    # The paper's x-axis is the pinned dict; this file's Pearson column must be that same axis.
    assert n["depGainPearsonNine"][0] == _corr(deck["confound"]["nine"]["r_gain"]), (
        "tab:si:dependence's |r| column no longer reproduces \\spearNine"
    )
    worst = max(nine, key=lambda e: e["excess"])
    n["depExcessMax"] = (
        f"{worst['excess']:.3f}",
        "largest non-linear excess for cLogP, nine endpoints",
    )
    n["depExcessMaxEndpoint"] = (
        _endpoint_label(worst["endpoint"]),
        "... and the endpoint it is on",
    )
    n["depExcessNDetected"] = (
        str(sum(e["excess_detected"] for e in nine)),
        "endpoints whose cLogP non-linear excess exceeds 1.96 scaffold-clustered SE",
    )
    n["depNPerm"] = (str(r["meta"]["n_perm"]), "label permutations per (endpoint, descriptor) null")
    n["depNPairs"] = (
        str(sum(len(v) for v in r["rows"].values())),
        "endpoint-descriptor pairs tested",
    )
    for key, lab in (("mdr1_er_fang", "Mdr"), ("clearance_microsome", "Clear")):
        e = r["rows"][key]["clogp"]
        for m in ("spearman", "eta_cv", "info_corr"):
            n[f"dep{DEP_MACRO[m]}{lab}"] = (f"{e[m]:.3f}", f"{m}(cLogP, label), {key}")
        n[f"depInfoNull{lab}"] = (
            f"{e['info_corr_null_q95']:.3f}",
            f"its null's 95th centile, {key}",
        )
        n[f"depInfoQ{lab}"] = (f"{e['info_corr_q']:.3f}", f"BH q of info_corr vs the null, {key}")
    n["depSplineSeMdr"] = (f"{r['rows']['mdr1_er_fang']['clogp']['eta_cv_se']:.3f}", "its SE, MDR1")
    n["depSplineSeClear"] = (
        f"{r['rows']['clearance_microsome']['clogp']['eta_cv_se']:.3f}",
        "its SE, clearance",
    )
    low = [c for c in cells if c["pearson"] < 0.1]
    n["depLowN"] = (str(len(low)), "cells with |r| < 0.1 (a line sees almost nothing)")
    n["depLowInfoDetected"] = (
        str(sum(c["info_corr_detected"] for c in low)),
        "... of which mutual information still detects dependence (BH over 72)",
    )
    n["depLowSplineDetected"] = (
        str(sum(c["eta_cv_detected"] for c in low)),
        "... of which a smooth fit still detects dependence (BH over 72)",
    )
    return n


def build_tab_si_dependence(outdir: Path) -> str:
    """tab:si:dependence -- the cLogP relatedness axis re-measured without assuming linearity.

    One row per endpoint in the paper's |r| order. Columns relax the assumption left to right:
    |r| (linear), |rho| (monotone), out-of-fold line, out-of-fold spline, their difference (the
    like-for-like non-linear excess), and mutual information on the correlation scale beside the
    95th centile of its own permutation null. A dagger marks an excess above 1.96 scaffold-clustered
    SE, and a mutual-information value that clears its per-molecule permutation null after BH.
    The spline column carries no dagger: its permutation null is "no relation at all", which every
    endpoint with a non-zero |r| clears, so the mark would say nothing the |r| column does not.
    """
    r = _dependence_rows(_deck_compute())

    def cell(e, m, fmt="{:.3f}"):
        return fmt.format(e[m]) + (r"$^{\dagger}$" if e[f"{m}_detected"] else "")

    body = []
    for e in r["nine"]:
        body.append(
            " & ".join(
                [
                    _endpoint_label(e["endpoint"]),
                    f"{e['pearson']:.3f}",
                    f"{e['spearman']:.3f}",
                    f"{e['lin_cv']:.3f}",
                    f"{e['eta_cv']:.3f}",
                    cell(e, "excess", "{:+.3f}").replace("-", "$-$"),
                    cell(e, "info_corr"),
                    f"{e['info_corr_null_q95']:.3f}",
                    _pct(e["gain"]),
                ]
            )
            + r" \\"
        )
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:dependence; source: build_artifacts.py::build_tab_si_dependence",
        r"\setlength{\tabcolsep}{4pt}%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r" & linear & monotone & \multicolumn{3}{c}{out-of-fold fit} & "
        r"\multicolumn{2}{c}{mutual information} & \\",
        r"\cmidrule(lr){2-2}\cmidrule(lr){3-3}\cmidrule(lr){4-6}\cmidrule(lr){7-8}",
        r"Endpoint & $|r|$ & $|\rho|$ & line & spline & excess & $r_{I}$ & null 95\% & Gain \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_dependence.tex"
    path.write_text("\n".join(out))
    return path.name


def build_tab_si_health_nine(outdir: Path) -> str:
    """tab:si:health_nine -- the two training criteria of the Methods, on all nine endpoints.

    One row per endpoint and auxiliary target, over the jointly trained models of the frozen
    recipe (split point and auxiliary weight of `HEADLINE_FROZEN`; three splits x five seeds).
    Criterion (i): the main AND the auxiliary validation loss are lower at the kept epoch than at
    the first. Criterion (ii): the auxiliary validation loss at the kept epoch is below 0.9 times
    the loss of a trivial predictor (`aux_floor_val`), the `aux_informative` threshold of the
    records. Reads the per-epoch curves only -- no test-fold quantity.
    """
    from auxalign.figures import EP_SHORT, HEADLINE_FROZEN

    curves = []
    for name in ("paper_main_full_curves", "paper_adme_full_curves"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            curves += [json.loads(line) for line in fh if line.strip()]
    hold = {k: HEADLINE_FROZEN[k] for k in ("depth", "branch_depth", "regime", "aux_weight")}
    model_key = ("endpoint", "split", "seed", "aux")
    by: dict[tuple, list] = {}
    for r in curves:
        if all(r.get(k) == v for k, v in hold.items()):
            by.setdefault(tuple(r[k] for k in model_key), []).append(r)
    acc: dict[tuple, dict[str, list]] = {}
    for key, rs in by.items():
        rs.sort(key=lambda r: r["epoch"])
        best = next((r for r in rs if r["is_best"]), rs[-1])
        first = rs[0]
        main = best["val_loss_main"] < first["val_loss_main"]
        aux = best["val_loss_aux"] < first["val_loss_aux"]
        floor = best["aux_floor_val"]
        a = acc.setdefault(
            (key[0], key[3]), {"main": [], "aux": [], "i": [], "ii": [], "ratio": []}
        )
        a["main"].append(main)
        a["aux"].append(aux)
        a["i"].append(main and aux)
        a["ii"].append(best["val_loss_aux"] < 0.9 * floor)
        a["ratio"].append(best["val_loss_aux"] / floor)
    names = {"clogp": "cLogP", "null_random": "random target"}
    body = []
    for ep in [e for e in EP_SHORT if any(k[0] == e for k in acc)]:
        for aux in ("clogp", "null_random"):
            a = acc[(ep, aux)]
            assert len(a["i"]) == 15, (ep, aux, len(a["i"]))
            body.append(
                f"{_endpoint_label(ep) if aux == 'clogp' else ''} & {names[aux]} & {len(a['i'])} & "
                + " & ".join(f"{sum(a[c])}" for c in ("main", "aux", "i", "ii"))
                + f" & {float(np.median(a['ratio'])):.2f} \\\\"
            )
        body.append(r"\addlinespace[2pt]")
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:health_nine; source: build_artifacts.py::build_tab_si_health_nine",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r" & & & \multicolumn{2}{c}{Validation loss fell} & \multicolumn{2}{c}{Criterion met} & \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Endpoint & Auxiliary target & Models & main & aux. & (i) & (ii) & Loss ratio \\",
        r"\midrule",
        *body[:-1],
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_health_nine.tex"
    path.write_text("\n".join(out))
    return path.name


def build_fig_si_distributions(outdir: Path) -> str:
    """fig:si:distributions -- the label and cLogP distributions of the nine curated endpoints.

    Two rows of nine panels: the endpoint label in its own units (`Endpoint.y_label`) and RDKit
    Crippen cLogP of the same curated molecules. Split-independent, so it reads the molecule set
    once (random split, seed 0 -- the split only orders the rows).
    """
    import matplotlib.pyplot as plt
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Crippen

    from auxalign.data.loaders import load_endpoint
    from auxalign.data.paper_folds import PAPER_CURATION
    from auxalign.figures import C_AUX, EP_SHORT
    from auxalign.viz import figure_size, save_publication_figure, style_context

    RDLogger.DisableLog("rdApp.*")
    eps = [e for e in EP_SHORT if e in _ENDPOINT_ROWS]
    assert len(eps) == 9, eps
    data = {}
    for name in eps:
        ep = load_endpoint(name, split="random", seed=0, curation=PAPER_CURATION, annotate=False)
        y = np.asarray(ep.y_label, dtype=float)
        clogp = np.array([Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in ep.smiles])
        data[name] = (y, clogp)
    # One cLogP axis for all nine, so the panels compare; it covers the central 99% of the pooled
    # values, because a handful of extreme molecules would otherwise flatten every histogram.
    pooled = np.concatenate([c for _, c in data.values()])
    xlo, xhi = np.percentile(pooled, [0.5, 99.5])
    # Nine endpoints do not fit side by side at the text width, so two bands: five, then four.
    # Each band is a label row above a cLogP row.
    ncol = 5
    with style_context("journal"):
        fig, axes = plt.subplots(4, ncol, figsize=figure_size("journal", width="text", aspect=0.66))
        for idx, name in enumerate(eps):
            band, col = divmod(idx, ncol)
            y, clogp = data[name]
            # cLogP in the colour it has in every other figure; the label, which is a different
            # quantity in every panel, in a neutral ink.
            for i, (v, colour, rng) in enumerate(
                ((y, "#7A7A7A", None), (clogp, C_AUX, (xlo, xhi)))
            ):
                ax = axes[2 * band + i, col]
                ax.hist(v, bins=30, range=rng, color=colour, linewidth=0)
                ax.set_yticks([])
                ax.grid(False)
                for side in ("left", "top", "right"):
                    ax.spines[side].set_visible(False)
                ax.tick_params(axis="x", labelsize=6, length=2, pad=1)
                ax.locator_params(axis="x", nbins=4)
                if col == 0:
                    ax.set_ylabel("Label" if i == 0 else "cLogP", fontsize=7)
            axes[2 * band, col].set_title(_endpoint_label(name), fontsize=7, pad=3)
        for ax in axes[2:, len(eps) - ncol :].ravel():
            ax.set_visible(False)
        fig.subplots_adjust(left=0.04, right=0.99, top=0.95, bottom=0.055, wspace=0.2, hspace=0.62)
        save_publication_figure(fig, outdir / "fig_si_distributions")
        plt.close(fig)
    return "fig_si_distributions"


@functools.lru_cache(maxsize=1)
def _invariance_cache() -> dict:
    """`results/invariance_folds.json`, pin-checked on read.

    Written by `scripts/invariance_axis.py`; see its docstring for why it is a precompute (the
    nulls and the clustered bootstrap are ~15 min, well past what `make artifacts` can pay) and
    for the licence under which it reads `y[test]`.

    The pin check is the guard `build_fig_si_clogp_folds` used to perform by loading all 135
    endpoints itself. Checking it here is strictly stronger: it now covers every panel of the
    figure rather than only the three that were computed live, so the two halves of one figure
    cannot come to describe different folds -- which would be invisible in the rendered page.
    """
    from auxalign.data.paper_folds import load_pins

    path = REPO / "results/invariance_folds.json"
    inv = json.loads(path.read_text())
    pins = load_pins()
    assert set(inv["folds"]) == set(pins), "invariance cache does not cover the pinned folds"
    for fid, rec in inv["folds"].items():
        for key, want in pins[fid].items():
            assert rec[key] == want, f"{fid}: {key} differs from paper_folds.json"
    return inv


def build_fig_si_clogp_folds(outdir: Path) -> str:
    """fig:si:clogp_folds -- the auxiliary-label correlation per fold, and whether it is invariant.

    **Row 1, panels (a)-(c)** -- signed r(cLogP, label) per endpoint x split x fold over five
    seeds. The paper's endpoint axis (`figures.CLOGP_DOMINANCE`) is one correlation over every
    molecule of an endpoint; this is the same quantity inside each fold of each split, so a reader
    can see whether the relationship the auxiliary relies on survives in the shifted test folds.
    SIGNED, not |r|: solubility falls with cLogP, and |r| would hide a sign flip near zero.

    **Row 2, panels (d)-(e)** -- the same question answered with a null instead of by eye, because
    by eye gets it wrong. The tempting reading of row 1 is that the test-fold correlation "moves"
    under the scaffold and UMAP-cluster splits, and it does; the question is whether it moves more than
    partitioning this data that coarsely moves it anyway. A textbook `1/sqrt(n-3)` standard error
    says yes, emphatically -- and is wrong twice over (the folds partition one fixed dataset, and
    whole groups move together), which inflated AqSolDB's scaffold drift to 11.5x its supposed
    floor when the honest figure is near 2x. `stats.invariance` builds the matched null instead:
    the same group structure at the same fold sizes, assigned in random order rather than
    largest-first. (d) plots the observed drift against that null, (e) their ratio per endpoint.

    Reads `results/invariance_folds.json` (`scripts/invariance_axis.py`), pin-checked against
    `paper_folds.json` by `_invariance_cache`, so the figure can only describe the folds every
    result was scored on.
    """
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedFormatter, FixedLocator

    from auxalign.data.paper_folds import (
        FOLDS,
        PAPER_ADME_ENDPOINTS,
        PAPER_MAIN_ENDPOINTS,
        PAPER_SEEDS,
        PAPER_SPLITS,
        fold_id,
    )
    from auxalign.figures import CLOGP_DOMINANCE, EP_SHORT, NEUTRAL, SPLIT_COLOR, SPLIT_LABEL
    from auxalign.viz import (
        CATEGORICAL_COLORS,
        figure_size,
        panel_label,
        save_publication_figure,
        style_context,
    )

    inv = _invariance_cache()
    # Same row order as tab:endpoints: source group, then |r| descending inside it.
    order = sorted(PAPER_MAIN_ENDPOINTS, key=lambda n: -CLOGP_DOMINANCE[n]) + sorted(
        PAPER_ADME_ENDPOINTS, key=lambda n: -CLOGP_DOMINANCE[n]
    )
    r = {}  # (endpoint, split, fold) -> array over seeds
    whole = {}  # endpoint -> signed r over every molecule
    for name in order:
        whole[name] = float(inv["whole"][name]["clogp"])
        for split in PAPER_SPLITS:
            per_seed = [
                [inv["folds"][fold_id(name, split, s)]["r"]["clogp"][f] for f in FOLDS]
                for s in PAPER_SEEDS
            ]
            arr = np.asarray(per_seed)
            for j, f in enumerate(FOLDS):
                r[(name, split, f)] = arr[:, j]
    vals = np.concatenate(list(r.values()))
    assert vals.size == len(order) * len(PAPER_SPLITS) * len(FOLDS) * len(PAPER_SEEDS), vals.size
    assert np.isfinite(vals).all()
    # The whole-dataset tick IS the paper's axis; it must reproduce it, sign aside.
    for name, v in whole.items():
        assert abs(abs(v) - CLOGP_DOMINANCE[name]) < 1e-3, (name, v, CLOGP_DOMINANCE[name])
    assert len(inv["candidates"]) == 8, inv["candidates"]
    alts = [c for c in inv["candidates"] if c != "clogp"]

    colours = {"train": CATEGORICAL_COLORS[0], "val": CATEGORICAL_COLORS[2]}
    colours["test"] = CATEGORICAL_COLORS[1]
    dodge = {"train": -0.25, "val": 0.0, "test": 0.25}
    lo, hi = vals.min(), vals.max()
    xlim = (np.floor(lo * 10) / 10 - 0.05, np.ceil(hi * 10) / 10 + 0.05)
    n_main = len(PAPER_MAIN_ENDPOINTS)

    # Row 1 must come out of this taller canvas at exactly the size it had on the old one, or
    # "unchanged" is a claim nobody checked. Its old margins were fractions of a 3.1914in figure;
    # converting them to inches and re-fractionalising against the new height reproduces the panel
    # box (1.3663 x 2.4574 in) and the legend's 0.383in headroom exactly. The figure-level legend
    # is anchored to the figure top, so it keeps its physical position for free.
    H_OLD = figure_size("journal", width="text", aspect=0.62)[1]
    HEAD_IN = (1 - 0.88) * H_OLD
    # 0.16in shorter than it was, and row 2's bottom margin that much taller: at the old sizes
    # the x-axis labels of (d) and (e) hung off the bottom edge of the canvas and were CUT IN HALF
    # in the printed figure (`savefig.bbox` is "standard", so nothing grows the page to fit).
    BAND_IN = (0.88 - 0.11) * H_OLD - 0.16
    # 4.95in, and the number is set by the caption, not by the panels. The SI text block is
    # \textheight = 552.69pt = 7.648in and the float has to hold figure AND caption; the
    # five-panel caption runs ~2.6in, so anything above ~5.0in overfulls the page. Row 1 is fixed
    # at 2.840in (see below), which leaves row 2 ~1.5in -- hence (e)'s smaller markers.
    H = 4.95

    with style_context("journal"):
        fig = plt.figure(figsize=figure_size("journal", width="text", height=H))
        # Two sibling gridspecs, not one 2x3: row 1 shares a categorical y-axis and needs a wide
        # left margin for the endpoint names; (d) is a scatter that wants the full width. One
        # gridspec forces the same margins on both bands.
        gs_top = fig.add_gridspec(
            1,
            len(PAPER_SPLITS),
            wspace=0.12,
            left=0.13,
            right=0.99,
            top=1 - HEAD_IN / H,
            bottom=1 - (HEAD_IN + BAND_IN) / H,
        )
        axes = gs_top.subplots(sharey=True)
        for ax, split in zip(axes, PAPER_SPLITS, strict=True):
            ax.axvline(0.0, color=NEUTRAL, linewidth=0.6, zorder=1)
            ax.axhline(n_main - 0.5, color=NEUTRAL, linewidth=0.5, linestyle=(0, (2, 2)))
            for row, name in enumerate(order):
                ax.plot(
                    [whole[name]] * 2,
                    [row - 0.42, row + 0.42],
                    color=NEUTRAL,
                    linewidth=1.4,
                    alpha=0.55,
                    solid_capstyle="butt",
                    zorder=2,
                )
                for f in FOLDS:
                    v, yy, col = r[(name, split, f)], row + dodge[f], colours[f]
                    ax.plot([v.min(), v.max()], [yy, yy], color=col, linewidth=0.8, zorder=3)
                    ax.scatter(v, [yy] * v.size, s=4, color=col, alpha=0.45, lw=0, zorder=4)
                    ax.scatter([v.mean()], [yy], s=14, color=col, lw=0.4, ec="white", zorder=5)
            ax.set_title(SPLIT_LABEL[split], fontsize=8, pad=3)
            ax.set_xlim(*xlim)
            ax.locator_params(axis="x", nbins=5)
            ax.tick_params(axis="both", labelsize=7, length=2, pad=1.5)
            ax.grid(False)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.set_xlabel(r"Pearson $r$(cLogP, label)", fontsize=7)
        axes[0].set_yticks(range(len(order)), [EP_SHORT[n] for n in order])
        axes[0].set_ylim(len(order) - 0.5, -0.5)
        # A categorical axis: the journal style's minor ticks would read as data rows.
        axes[0].yaxis.set_minor_locator(plt.NullLocator())
        for ax in axes:
            ax.tick_params(axis="y", which="both", length=0)
        handles = [
            Line2D([], [], color=colours[f], marker="o", markersize=4, linewidth=0.8, label=lab)
            for f, lab in (("train", "Train"), ("val", "Validation"), ("test", "Test"))
        ] + [Line2D([], [], color=NEUTRAL, alpha=0.55, linewidth=1.4, label="Whole dataset")]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=4,
            fontsize=7,
            frameon=False,
            bbox_to_anchor=(0.55, 1.0),
            handlelength=1.6,
            columnspacing=1.4,
        )

        # ------------------------------------------------------------------ row 2
        # (e) carries the endpoint names again, so it gets the wide left gutter and (d) does not.
        gs_bot = fig.add_gridspec(
            1,
            2,
            width_ratios=[1.0, 1.12],
            wspace=0.46,
            left=0.105,
            right=0.985,
            # 0.46in of gap, not less: the row-2 panel letters sit just above their axes and
            # row 1's x-axis labels hang just below its, and at 0.38 the two bands collided.
            top=1 - (HEAD_IN + BAND_IN + 0.46) / H,
            bottom=0.082,
        )
        axd = fig.add_subplot(gs_bot[0, 0])
        axe = fig.add_subplot(gs_bot[0, 1])

        # (d) observed drift against its own matched null. A point ON the line is a relation that
        # moved exactly as much as re-partitioning this data that coarsely moves anything; only
        # distance ABOVE the line is evidence that the shift itself broke the relation. The three
        # schemes march up the line together, which is the panel's whole content: the apparent
        # effect in row 1 is mostly the null rising, not the relation failing.
        pts = 0
        for name in order:
            for split in PAPER_SPLITS:
                e = inv["excess"][name][split]["clogp"]
                if e["ratio"] is None:
                    continue
                axd.scatter(
                    e["null_mean"],
                    e["obs_mean"],
                    s=16,
                    color=SPLIT_COLOR[split],
                    lw=0.4,
                    ec="white",
                    zorder=3,
                )
                pts += 1
        assert pts == len(order) * len(PAPER_SPLITS), pts
        both = [
            v
            for name in order
            for split in PAPER_SPLITS
            for v in (
                inv["excess"][name][split]["clogp"]["null_mean"],
                inv["excess"][name][split]["clogp"]["obs_mean"],
            )
            if v
        ]
        axl = (min(both) * 0.6, max(both) * 1.6)
        # Named in the legend below. Written along the line it sat on top of the points that
        # lie on the line, which are the ones the panel is about.
        axd.plot(
            axl,
            axl,
            color=NEUTRAL,
            linewidth=0.7,
            linestyle=(0, (3, 2)),
            zorder=1,
            label="observed = null",
        )
        axd.set_xscale("log")
        axd.set_yscale("log")
        axd.set_xlim(*axl)
        axd.set_ylim(*axl)
        axd.set_aspect("equal", adjustable="box")
        # Plain-text ticks, minors off. A log axis defaults to "4 x 10^-2", and the venue font has
        # no glyph for either the multiplication sign or the unicode minus, so every tick label
        # rendered as a row of boxes. Decades alone are too sparse over this 20x range, hence the
        # 1-2-5 ladder written out.
        dticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.4) if axl[0] <= t <= axl[1]]
        for axis in (axd.xaxis, axd.yaxis):
            axis.set_major_locator(FixedLocator(dticks))
            axis.set_major_formatter(FixedFormatter([f"{t:g}" for t in dticks]))
            axis.set_minor_locator(plt.NullLocator())
        axd.set_xlabel("Drift expected from the grouping alone", fontsize=6.6)
        axd.set_ylabel("Observed train$\\rightarrow$test drift", fontsize=6.6)
        axd.tick_params(labelsize=6.0)
        axd.grid(linewidth=0.4, color="#E8E8E8", alpha=1.0, zorder=0)
        axd.set_axisbelow(True)
        axd.spines[["top", "right"]].set_visible(False)
        for split in PAPER_SPLITS:
            axd.scatter(
                [], [], s=16, color=SPLIT_COLOR[split], lw=0.4, ec="white", label=SPLIT_LABEL[split]
            )
        handles_d, labels_d = axd.get_legend_handles_labels()
        axd.legend(
            handles_d[1:] + handles_d[:1],
            labels_d[1:] + labels_d[:1],
            fontsize=6.0,
            frameon=False,
            loc="upper left",
            handletextpad=0.3,
            handlelength=1.4,
            borderpad=0.1,
            labelspacing=0.25,
        )

        # (e) the same thing per endpoint, as a ratio, with the other seven descriptors behind
        # cLogP so the Discussion's "and the other physicochemical descriptors" is visible rather
        # than asserted. Log x: it is a ratio, and 0.5 and 2.0 should sit the same distance from 1.
        for row, name in enumerate(order):
            for split in PAPER_SPLITS:
                yy = (
                    row
                    + dodge[
                        "train" if split == "random" else ("val" if split == "scaffold" else "test")
                    ]
                )
                faint = [
                    inv["excess"][name][split][a]["ratio"]
                    for a in alts
                    if inv["excess"][name][split][a]["ratio"]
                ]
                if len(faint) >= 4:
                    # The other seven as a SPAN, the idiom row 1 already uses for the five seeds.
                    # Drawn as seven dots they were the loudest thing in the panel and buried the
                    # series the figure is about. INTERQUARTILE, not min-max: over seven
                    # descriptors the extremes are a single weakly correlated one (`hba` or
                    # `rotb`, whose ratios are the noisiest), and spans that wide overlapped three
                    # rows each and read as the data rather than as its backdrop.
                    q1, q3 = np.percentile(faint, [25, 75])
                    axe.plot(
                        [q1, q3],
                        [yy, yy],
                        color=NEUTRAL,
                        alpha=0.5,
                        linewidth=0.8,
                        solid_capstyle="butt",
                        zorder=2,
                    )
                v = inv["excess"][name][split]["clogp"]["ratio"]
                if v:
                    # Smaller than row 1's: (e) packs the same 27 sub-rows into 1.67in
                    # rather than 2.46in, and at s=15 neighbouring schemes touched.
                    axe.scatter(
                        [v], [yy], s=10, color=SPLIT_COLOR[split], lw=0.35, ec="white", zorder=4
                    )
        axe.axvline(1.0, color=NEUTRAL, linewidth=0.8, zorder=1)
        axe.axhline(n_main - 0.5, color=NEUTRAL, linewidth=0.5, linestyle=(0, (2, 2)))
        axe.set_xscale("log")
        axe.xaxis.set_major_locator(FixedLocator([0.5, 1.0, 2.0]))
        axe.xaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2"]))
        axe.xaxis.set_minor_locator(plt.NullLocator())
        axe.set_yticks(range(len(order)), [EP_SHORT[n] for n in order])
        axe.set_ylim(len(order) - 0.5, -1.45)
        axe.yaxis.set_minor_locator(plt.NullLocator())
        axe.tick_params(axis="both", labelsize=6.0)
        axe.tick_params(axis="y", which="both", length=0)
        axe.set_xlabel("Observed drift / matched null", fontsize=6.6)
        axe.grid(axis="x", linewidth=0.4, color="#E8E8E8", alpha=1.0, zorder=0)
        axe.set_axisbelow(True)
        axe.spines[["top", "right"]].set_visible(False)
        axe.annotate(
            "$\\leftarrow$ explained by the grouping",
            xy=(0.97, -0.98),
            xytext=(-3, 0),
            textcoords="offset points",
            fontsize=6.0,
            color=NEUTRAL,
            ha="right",
            va="center",
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        )
        # No legend box: (d) already teaches the three scheme colours and this panel sits beside
        # it, so the only thing left to name is the grey span -- labelled on the row it belongs to,
        # the halo idiom fig:shift uses, rather than in a box that would sit on the bottom rows.
        # Both notes share the headroom row, on either side of the rule: every row of the panel
        # itself is occupied, and an in-panel label landed on the endpoint names at the bottom and
        # on the other note at the top. The grey segment is the key for the IQR spans -- a legend
        # box would have to sit on the data.
        axe.plot(
            [1.15, 1.42],
            [-0.98, -0.98],
            color=NEUTRAL,
            alpha=0.5,
            linewidth=0.8,
            solid_capstyle="butt",
            clip_on=False,
        )
        axe.annotate(
            "other seven, IQR",
            xy=(1.50, -0.98),
            fontsize=6.0,
            color=NEUTRAL,
            ha="left",
            va="center",
        )
        axe.set_xlim(0.33, 3.0)

        for ax, letter in zip([axes[0], axes[1], axes[2], axd, axe], "abcde", strict=True):
            panel_label(ax, letter, dx=-9.0, dy=2.0)
        save_publication_figure(fig, outdir / "fig_si_clogp_folds")
        plt.close(fig)
    return "fig_si_clogp_folds"


STEPS_K = (1, 3, 10, 30, 100)
STEPS_WORD = {1: "One", 3: "Three", 10: "Ten", 30: "Thirty", 100: "Hundred"}
STEPS_AUX = ("clogp", "null_random")
STEPS_SPLITS = ("scaffold", "umap")


def _steps_rows(path: Path | None = None, *, strict: bool = True) -> dict:
    """`results/paper_steps.jsonl` reduced to one mean gain per (endpoint, objective, K).

    **The reproduction check runs here, on every build.** The file re-measures K = 10 and 30 at the
    selected recipe, which the two headline files already hold. Those 540 cells must agree to
    float noise in `base_mae` and `delta_mae` and exactly in `best_epoch`: that is the evidence that
    K = 1, 3 and 100 were measured on the paper's trained models and not on look-alikes (a joint
    trunk depends on the config's head prefix -- CLAUDE.md). `strict=False` skips only the COUNT,
    so a partial file can be previewed while the sweep is running; a disagreeing cell always fails.

    **Divergent runs are kept.** Every other pooled number in the paper drops them
    (`stats.pooled.divergent`); here that would delete exactly the over-adaptation a large K is
    included to show, and a curve that bends back up because its worst runs were removed is a
    wrong curve. They are counted per point instead and the figure marks any point that has one.

    Pooling is the paper's: the scaffold and UMAP-cluster splits, five seeds, so ten trained models per
    point, with the interval resampling those models.
    """
    from auxalign.figures import RECIPE_FROZEN
    from auxalign.stats.clustered import cluster_bootstrap_ci
    from auxalign.stats.pooled import _trunk_key, divergent
    from auxalign.sun import SUN_KEY_FIELDS

    path = path or REPO / "results/paper_steps.jsonl"
    with open(path) as fh:
        rows = [json.loads(line) for line in fh if line.strip()]
    rows = [r for r in rows if not r.get("skip_reason")]
    off = [
        r
        for r in rows
        if any(r[k] != v for k, v in RECIPE_FROZEN.items() if k != "steps") or r["encoder"] != "mlp"
    ]
    assert not off, f"{len(off)} paper_steps rows are not at the selected recipe"

    def key(r):
        return tuple(r[k] for k in SUN_KEY_FIELDS)

    head = {key(r): r for r in _paper_rows()}
    shared = [(r, head[key(r)]) for r in rows if key(r) in head]
    for new, old in shared:
        same = (
            new["best_epoch"] == old["best_epoch"]
            and abs(new["base_mae"] - old["base_mae"]) < 1e-9
            and abs(new["delta_mae"] - old["delta_mae"]) < 1e-9
        )
        assert same, f"paper_steps does not reproduce the headline cell {key(new)}"
    want = 9 * 3 * 5 * len(STEPS_AUX) * 2  # K = 10 and 30, every fold of every endpoint
    if strict:
        assert len(shared) == want, f"{len(shared)} reproduced cells, expected {want}"
        assert len(rows) == want // 2 * len(STEPS_K), len(rows)

    points = {}
    for r in rows:
        if r["split"] in STEPS_SPLITS:
            points.setdefault((r["endpoint"], r["aux"], r["steps"]), []).append(r)
    out = {}
    for (ep, aux, k), cell in points.items():
        gain = [-100.0 * r["delta_mae"] / r["base_mae"] for r in cell]
        lo, hi = cluster_bootstrap_ci(gain, [_trunk_key(r) for r in cell], n_boot=2000)
        out[(ep, aux, k)] = {
            "gain": float(np.mean(gain)),
            "lo": lo,
            "hi": hi,
            "n": len(cell),
            "n_divergent": sum(divergent(r) for r in cell),
            "helped": float(np.mean([r["frac_helped"] for r in cell])),
        }
    return {"points": out, "n_reproduced": len(shared), "n_rows": len(rows)}


def _steps_numbers(deck: dict) -> dict[str, tuple[str, str]]:
    """Macros for fig:si:steps: the pooled gain at each K, where it peaks, and what diverged.

    "The endpoints that gain" is the deck's set (interval excludes zero at the selected recipe),
    the same set `\\nGain` counts, so the pooled curve is over the endpoints the paper already
    names rather than a set chosen after looking at this figure.
    """
    pts = _steps_rows()["points"]
    eps = [e["key"] for e in deck["endpoints"]]
    gainers = [e["key"] for e in deck["endpoints"] if e["lo"] > 0]
    n: dict[str, tuple[str, str]] = {}
    for k in STEPS_K:
        w = STEPS_WORD[k]
        n[f"stepsGain{w}"] = (
            _pct(float(np.mean([pts[(e, "clogp", k)]["gain"] for e in gainers]))),
            f"mean cLogP gain at K={k} over the {len(gainers)} endpoints that gain",
        )
        n[f"stepsFlat{w}"] = (
            _pct(float(np.mean([pts[(e, "clogp", k)]["gain"] for e in eps if e not in gainers]))),
            f"mean cLogP gain at K={k} over the endpoints without a gain",
        )
        n[f"stepsFloor{w}"] = (
            _pct(float(np.mean([pts[(e, "null_random", k)]["gain"] for e in eps]))),
            f"mean random-target gain at K={k} over all nine endpoints",
        )
    best = {e: max(STEPS_K, key=lambda k, e=e: pts[(e, "clogp", k)]["gain"]) for e in gainers}
    for k in (30, 100):
        n[f"stepsPeakAt{STEPS_WORD[k]}"] = (
            str(sum(v == k for v in best.values())),
            f"endpoints that gain whose mean cLogP gain is largest at K={k}",
        )
    for aux, lab in (("clogp", "Clogp"), ("null_random", "Random")):
        n[f"stepsDivergent{lab}"] = (
            str(sum(v["n_divergent"] for (_, a, _k), v in pts.items() if a == aux)),
            f"divergent runs in fig:si:steps, {aux} (kept in the figure, see _steps_rows)",
        )
    return n


def build_fig_si_steps(outdir: Path, rows: dict | None = None) -> str:
    """fig:si:steps -- the gain from adaptation against the number of steps K, on all nine.

    One panel per endpoint in tab:endpoints' order. Solid: cLogP. Dashed: the random target, the
    floor an uninformative objective sets at the same K. Bands are 95% intervals resampling the ten
    trained models behind each point. The vertical line is the selected K = 30.

    Each panel has its own y axis, set by the cLogP curve: the endpoints span a factor of fifty in
    gain, and at K = 100 the random target costs up to 37% -- on an axis that includes it, the
    cLogP curve of every panel is a flat line near the top. So the axis is cut below at
    `-max(3, 0.6 * top)` and a random-target point beyond the cut is WRITTEN at the edge with its
    value, never silently clipped.
    """
    import matplotlib.pyplot as plt

    from auxalign.figures import C_AUX, C_NULL, EP_SHORT, NEUTRAL, RECIPE_FROZEN
    from auxalign.viz import figure_size, round_ticks, save_publication_figure, style_context

    pts = (rows or _steps_rows())["points"]
    eps = [e for e in EP_SHORT if e in _ENDPOINT_ROWS]
    assert len(eps) == 9, eps
    # The two objectives in the colours fig:health gives them. cLogP was vermillion here and blue
    # there, and the random target grey here and vermillion there.
    style = {
        "clogp": (C_AUX, "-", "o", "cLogP"),
        "null_random": (C_NULL, (0, (3, 2)), "s", "Random target"),
    }
    with style_context("journal"):
        fig, axes = plt.subplots(
            3, 3, figsize=figure_size("journal", width="text", height=5.6), sharex=True
        )
        for ax, ep in zip(axes.ravel(), eps, strict=True):
            ax.axhline(0.0, color=NEUTRAL, linewidth=0.7, zorder=1)
            ax.axvline(RECIPE_FROZEN["steps"], color=NEUTRAL, linewidth=0.7, ls=":", zorder=1)
            for aux in ("null_random", "clogp"):
                color, ls, marker, label = style[aux]
                ks = [k for k in STEPS_K if (ep, aux, k) in pts]
                cell = [pts[(ep, aux, k)] for k in ks]
                ax.fill_between(
                    ks, [c["lo"] for c in cell], [c["hi"] for c in cell],
                    color=color, alpha=0.18, linewidth=0, zorder=2,
                )  # fmt: skip
                ax.plot(
                    ks, [c["gain"] for c in cell], color=color, ls=ls, lw=1.1, marker=marker,
                    ms=3.2, mfc="white", mec=color, mew=0.9, label=label, zorder=3,
                )  # fmt: skip
                # A point that contains a divergent run is filled, so it cannot pass as ordinary.
                bad = [(k, c["gain"]) for k, c in zip(ks, cell, strict=True) if c["n_divergent"]]
                if bad:
                    ax.plot(
                        *zip(*bad, strict=True), ls="", marker=marker, ms=3.2, color=color, zorder=4
                    )
            top = max(1.0, 1.12 * max(pts[(ep, "clogp", k)]["hi"] for k in STEPS_K))
            bottom = -max(3.0, 0.6 * top)
            ax.set_ylim(bottom, top)
            n_off = 0
            for k in STEPS_K:
                g = pts[(ep, "null_random", k)]["gain"]
                if g < bottom:
                    # A caret ON the axis where the point left it, and the value beside the
                    # caret, to its RIGHT: the curve leaves the panel to the left of the point,
                    # so a label set on that side was struck through by it. The last K has no
                    # room on its right, so its label goes left and one line up, clear of the
                    # label before it.
                    last = k == STEPS_K[-1]
                    ax.plot(
                        k, bottom, marker=7, ms=3.6, color=style["null_random"][0], lw=0,
                        clip_on=False, zorder=5,
                    )  # fmt: skip
                    # A literal percent sign: this label is drawn by matplotlib, not by LaTeX.
                    ax.annotate(
                        f"$-${abs(g):.0f}%",
                        (k, bottom),
                        textcoords="offset points",
                        xytext=(-3, 3 + 7 * n_off) if last else (3, 3),
                        ha="right" if last else "left",
                        fontsize=6.0,
                        color=style["null_random"][0],
                    )
                    n_off += 1
            ax.set_xscale("log")
            ax.set_xticks(STEPS_K)
            ax.set_xticklabels([str(k) for k in STEPS_K])
            ax.minorticks_off()
            ax.set_title(_endpoint_label(ep), fontsize=7.4, pad=3)
            ax.tick_params(axis="both", labelsize=6.4)
            ax.grid(False)
            round_ticks(ax, "y", nbins=5)
        handles, names = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles[::-1], names[::-1], fontsize=6.8, frameon=False, ncol=2, loc="upper center",
            bbox_to_anchor=(0.53, 1.0), handlelength=2.4,
        )  # fmt: skip
        fig.supxlabel("Number of adaptation steps $K$", fontsize=7.6, y=0.012, fontweight="bold")
        fig.supylabel(
            "Mean reduction in test MAE from adaptation (%)",
            fontsize=7.6,
            x=0.012,
            fontweight="bold",
        )
        fig.subplots_adjust(
            left=0.085, right=0.985, top=0.925, bottom=0.085, wspace=0.24, hspace=0.3
        )
        save_publication_figure(fig, outdir / "fig_si_steps")
        plt.close(fig)
    return "fig_si_steps"


@functools.lru_cache(maxsize=1)
def _health_curves() -> tuple:
    """Per-epoch curves of the headline runs, all nine endpoints. Training folds only."""
    out = []
    for name in ("paper_main_full_curves", "paper_adme_full_curves"):
        with open(REPO / f"results/{name}.jsonl") as fh:
            out += [json.loads(line) for line in fh if line.strip()]
    return tuple(out)


def build_fig_si_health_nine(outdir: Path) -> str:
    """fig:si:health_nine -- fig:health's auxiliary-loss curves, on all nine endpoints.

    One panel per endpoint, the same statistic as fig:health (`figures.health_rows`: mean per
    epoch over the jointly trained models at the selected auxiliary weight, interquartile band,
    each objective's trivial-predictor floor). Nine train/validation PAIRS do not fit the text
    width, so the two folds share a panel: validation solid, training dashed. The band is drawn
    for the validation curves only -- on the training fold it is thinner than the line.
    """
    import matplotlib.pyplot as plt

    from auxalign.figures import C_AUX, C_NULL, EP_SHORT, health_rows
    from auxalign.viz import figure_size, save_publication_figure, style_context

    curves = _health_curves()
    eps = [e for e in EP_SHORT if e in _ENDPOINT_ROWS]
    assert len(eps) == 9, eps
    data = {ep: health_rows(curves, endpoint=ep) for ep in eps}
    colors = {"clogp": C_AUX, "null_random": C_NULL}
    names = {"clogp": "cLogP", "null_random": "random target"}

    with style_context("journal"):
        fig, axes = plt.subplots(
            3, 3, figsize=figure_size("journal", width="text", height=5.6), sharey=True
        )
        for ax, ep in zip(axes.ravel(), eps, strict=True):
            d = data[ep]
            assert d["epochs"] and set(d["floors"]) == set(colors), (ep, d["floors"])
            x = d["epochs"]
            for aux, c in colors.items():
                va, tr = d[f"{aux}|val"], d[f"{aux}|train"]
                ax.fill_between(x, va["lo"], va["hi"], color=c, alpha=0.16, lw=0, zorder=2)
                ax.plot(x, va["mean"], color=c, lw=1.5, zorder=4)
                ax.plot(x, tr["mean"], color=c, lw=1.1, ls=(0, (4, 2)), zorder=3)
                ax.axhline(d["floors"][aux], color=c, ls=(0, (1, 2)), lw=0.9, alpha=0.75, zorder=1)
            ax.set_title(_endpoint_label(ep), fontsize=7.4, pad=3)
            ax.tick_params(labelsize=6.4)
            ax.margins(x=0.02)
            ax.set_ylim(bottom=0)
        handles = [
            plt.Line2D([], [], color=colors["clogp"], lw=1.5, label=names["clogp"]),
            plt.Line2D([], [], color=colors["null_random"], lw=1.5, label=names["null_random"]),
            plt.Line2D([], [], color="0.3", lw=1.5, label="validation fold"),
            plt.Line2D([], [], color="0.3", lw=1.1, ls=(0, (4, 2)), label="training fold"),
            plt.Line2D([], [], color="0.3", lw=0.9, ls=(0, (1, 2)), label="floor"),
        ]
        fig.legend(
            handles=handles,
            loc="upper center",
            ncol=5,
            frameon=False,
            fontsize=7.0,
            bbox_to_anchor=(0.53, 1.0),
            handlelength=2.2,
            columnspacing=1.4,
        )
        fig.supxlabel("Epoch", fontsize=7.6, y=0.012, fontweight="bold")
        fig.supylabel("Auxiliary loss", fontsize=7.6, x=0.012, fontweight="bold")
        fig.subplots_adjust(
            left=0.075, right=0.99, top=0.925, bottom=0.085, wspace=0.07, hspace=0.3
        )
        save_publication_figure(fig, outdir / "fig_si_health_nine")
        plt.close(fig)
    return "fig_si_health_nine"


def build_fig_si_recipe_endpoints(outdir: Path) -> str:
    """fig:si:recipe_endpoints -- fig:recipe's one-setting-at-a-time comparison, on all nine.

    Only the five settings the two headline files vary on every endpoint (training regime, K,
    learning rate, lambda, split point); the adaptation mode and the adapted parameter set were
    varied on AqSolDB alone and stay in fig:recipe. AqSolDB is read from the SAME two files as the
    other eight, not from the wider recipe pool, so all nine panels show the same values.
    Rows keep one order in every panel (fig:recipe sorts by spread; here that would differ per
    panel) and the x axis is shared, so an endpoint with no gain shows as a tight column at zero.
    """
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt

    from auxalign.figures import C_ALT, C_AUX, EP_SHORT, NEUTRAL, RECIPE_FROZEN, recipe_rows
    from auxalign.viz import categorical_axis, figure_size, save_publication_figure, style_context

    order = ("regime", "steps", "lr", "aux_weight", "arch")
    labels = {
        "regime": "Training regime",
        "steps": "Steps $K$",
        "lr": "Learning rate",
        "aux_weight": "Weight $\\lambda$",
        "arch": "Split point",
    }
    selected = {
        "regime": RECIPE_FROZEN["regime"],
        "steps": str(RECIPE_FROZEN["steps"]),
        "lr": str(RECIPE_FROZEN["lr"]),
        "aux_weight": str(RECIPE_FROZEN["aux_weight"]),
        "arch": f"({RECIPE_FROZEN['depth']},{RECIPE_FROZEN['branch_depth']})",
    }

    def show(v: str) -> str:
        return v[:-2] if v.endswith(".0") else v.replace(",", ", ") if v.startswith("(") else v

    rows = _paper_rows()
    eps = [e for e in EP_SHORT if e in _ENDPOINT_ROWS]
    assert len(eps) == 9, eps
    panels = {}
    for ep in eps:
        d = recipe_rows(rows, endpoint=ep)
        by = {a["key"]: a for a in d["axes"]}
        assert set(by) == set(order), (ep, sorted(by))
        # The selected recipe is one cell, so it must be the same number on all five rows.
        sel = {
            k: next(v["gain"] for v in by[k]["values"] if v["value"] == selected[k]) for k in order
        }
        assert max(sel.values()) - min(sel.values()) < 1e-9, (ep, sel)
        panels[ep] = (by, sel["regime"], d["floor"])

    # As in fig:recipe: the selected configuration in the paper's highlight colour, every
    # alternative neutral and open.
    C_PT, C_SEL = C_ALT, C_AUX
    ys = np.arange(len(order))[::-1]
    # One x range for all nine, fixed before drawing so a label can be placed on the side of its
    # interval that has room for it.
    ends = [
        e for by, _, _ in panels.values() for k in order for v in by[k]["values"]
        for e in (v["lo"], v["hi"])
    ]  # fmt: skip
    x_pad = 0.04 * (max(ends) - min(ends))
    x_lo, x_hi = min(ends) - x_pad, max(ends) + x_pad
    with style_context("journal"):
        fig, axes = plt.subplots(
            3, 3, figsize=figure_size("journal", width="text", height=6.9), sharex=True, sharey=True
        )
        fig.subplots_adjust(
            left=0.165, right=0.985, top=0.965, bottom=0.07, wspace=0.08, hspace=0.2
        )
        # Data units per point, to estimate how wide a label is before it is drawn.
        per_pt = (x_hi - x_lo) / (axes[0, 0].get_position().width * fig.get_figwidth() * 72.0)
        for ax, ep in zip(axes.ravel(), eps, strict=True):
            by, sel_gain, floor = panels[ep]
            ax.axvline(0.0, color=NEUTRAL, linewidth=0.7, zorder=1)
            if np.isfinite(floor):
                ax.axvline(floor, color=NEUTRAL, linestyle=(0, (1, 2)), linewidth=0.9, zorder=1)
            ax.axvline(sel_gain, color=C_SEL, linewidth=0.8, alpha=0.45, zorder=1)
            for y, key in zip(ys, order, strict=True):
                vals = by[key]["values"]
                # One track per value inside the row, in order of gain, as in fig:recipe: on a
                # single line the intervals overprinted and the label sat on the markers.
                dys = np.linspace(-0.2, 0.2, len(vals)) if len(vals) > 1 else [0.0]
                track = {}
                for v, dy in zip(vals, dys, strict=True):
                    is_sel = v["value"] == selected[key]
                    yy = track[v["value"]] = y + dy
                    ax.plot(
                        [v["lo"], v["hi"]],
                        [yy, yy],
                        color=C_SEL if is_sel else C_PT,
                        linewidth=1.1 if is_sel else 0.7,
                        alpha=1.0 if is_sel else 0.7,
                        solid_capstyle="butt",
                        zorder=3,
                    )
                    ax.plot(
                        v["gain"],
                        yy,
                        marker="o",
                        ms=4.0 if is_sel else 3.0,
                        mfc=C_SEL if is_sel else "white",
                        mec=C_SEL if is_sel else C_PT,
                        mew=0.8,
                        zorder=5 if is_sel else 4,
                    )
                # Label the alternative furthest from the selected value: the one the row is about.
                far = max(
                    (v for v in vals if v["value"] != selected[key]),
                    key=lambda v: abs(v["gain"] - sel_gain),
                )
                # Beyond the END of its own interval, on its own track, so it touches nothing.
                # On the outer side (left of a worse alternative, right of a better one) unless
                # the panel edge is closer than the label is wide.
                text = show(far["value"])
                width = (3.1 * len(text) + 4.0) * per_pt
                left = far["gain"] < sel_gain
                if left and far["lo"] - width < x_lo:
                    left = False
                elif not left and far["hi"] + width > x_hi:
                    left = True
                ax.annotate(
                    text,
                    (far["lo"] if left else far["hi"], track[far["value"]]),
                    textcoords="offset points",
                    # 5pt, not 2.5: where the interval is narrower than its marker the label
                    # is measured from the interval's end and would touch the marker.
                    xytext=(-5 if left else 5, 0),
                    ha="right" if left else "left",
                    va="center",
                    fontsize=6.0,
                    color=C_PT,
                    # A label may still cross the zero or the floor rule; the halo keeps it whole.
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")],
                    zorder=6,
                )
            for y in ys[:-1]:
                ax.axhline(y - 0.5, color="#E6E6E6", linewidth=0.4, zorder=0)
            ax.set_title(_endpoint_label(ep), fontsize=7.4, pad=3)
            ax.tick_params(axis="x", labelsize=6.4)
            ax.set_yticks(ys)
            ax.set_yticklabels([labels[k] for k in order], fontsize=6.8)
            ax.set_ylim(ys.min() - 0.5, ys.max() + 0.5)
            ax.set_xlim(x_lo, x_hi)
            ax.grid(False)
            categorical_axis(ax, "y")
            ax.xaxis.set_minor_locator(plt.NullLocator())
        fig.supxlabel(
            "Mean reduction in test MAE from adaptation (%)",
            fontsize=7.6,
            y=0.012,
            fontweight="bold",
        )
        save_publication_figure(fig, outdir / "fig_si_recipe_endpoints")
        plt.close(fig)
    return "fig_si_recipe_endpoints"


# ----------------------------------------------------------------------------- #
# Recipe selection on the validation fold (tab:si:valsel, tab:si:valsel_nine, \valsel*).
# ----------------------------------------------------------------------------- #
_VALSEL_FIELDS = (
    "regime",
    "depth",
    "branch_depth",
    "aux_weight",
    "arm",
    "steps",
    "lr",
    "ttt_adapt",
)
# The scope the selection protocol names (sec:methods:selection): seeds 0-2, all three splits.
_VALSEL_SEEDS = (0, 1, 2)


@functools.lru_cache(maxsize=1)
def _valsel_compute() -> dict:
    """Every AqSolDB recipe setting, scored on the validation fold and on the test fold.

    The validation files hold the SAME trained models as the test files (asserted on the training
    fields below); only the scored molecules differ. A setting is the eight-field tuple
    `_VALSEL_FIELDS`; its gain is the mean over the folds of the selection scope.
    """
    from scipy.stats import spearmanr

    from auxalign.figures import RECIPE_FROZEN
    from auxalign.sun import SUN_KEY_FIELDS

    def load(names):
        out = {}
        for name in names:
            with open(REPO / f"results/{name}.jsonl") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r.get("skip_reason") or r["aux"] != "clogp" or r["endpoint"] != "aqsoldb":
                        continue
                    out.setdefault(tuple(r[k] for k in SUN_KEY_FIELDS), r)
        return out

    val = load(["sun_aqsoldb_val_grid", "sun_aqsoldb_val_recipe"])
    test = load(["paper_main_full", "sun_aqsoldb_recipe_full"])
    assert set(val) == set(test), (len(set(val) - set(test)), len(set(test) - set(val)))
    assert all(r.get("eval_fold") == "val" for r in val.values()), "a non-validation row"
    assert all("eval_fold" not in r for r in test.values()), "a validation row among test rows"
    for k, v in val.items():
        for f in ("best_epoch", "n_epochs", "aux_loss_val", "aux_loss_train", "val_mae"):
            assert v[f] == test[k][f], f"{k}: {f} differs -- not the same trained model"
        assert v["test_fold_sha"] != test[k]["test_fold_sha"], f"{k}: same fold scored twice"

    def table(rows):
        acc: dict[tuple, list] = {}
        for r in rows.values():
            if r["seed"] in _VALSEL_SEEDS:
                acc.setdefault(tuple(r[f] for f in _VALSEL_FIELDS), []).append(_gain(r))
        return {c: float(np.mean(g)) for c, g in acc.items()}

    v, t = table(val), table(test)
    paper = tuple(RECIPE_FROZEN[f] for f in _VALSEL_FIELDS)
    order_v = sorted(v, key=v.get, reverse=True)
    order_t = sorted(t, key=t.get, reverse=True)
    best = order_v[0]

    # One setting at a time around the paper recipe. `regime` frees lambda (probe has none) and
    # the split point is one setting made of two fields, as in fig:recipe.
    axes = []
    for name, idx in (
        ("regime", (0,)),
        ("arch", (1, 2)),
        ("aux_weight", (3,)),
        ("arm", (4,)),
        ("steps", (5,)),
        ("lr", (6,)),
        ("ttt_adapt", (7,)),
    ):
        free = set(idx) | ({3} if name == "regime" else set())
        vals = []
        for c in v:
            if any(c[j] != paper[j] for j in range(len(paper)) if j not in free):
                continue
            if name == "regime" and c[0] == "joint" and c[3] != paper[3]:
                continue
            key = tuple(c[j] for j in idx)
            vals.append((key, v[c], t[c], key == tuple(paper[j] for j in idx)))
        axes.append((name, sorted(vals, key=lambda x: -x[1])))
    return {
        "n": len(v),
        "rho": float(spearmanr([v[c] for c in order_v], [t[c] for c in order_v]).statistic),
        "paper_recipe": paper,
        "paper": (v[paper], t[paper]),
        "paper_rank_val": order_v.index(paper) + 1,
        "paper_rank_test": order_t.index(paper) + 1,
        "best": best,
        "best_gain": (v[best], t[best]),
        "best_rank_test": order_t.index(best) + 1,
        "axes": axes,
    }


@functools.lru_cache(maxsize=1)
def _valsel_nine() -> dict:
    """The headline measurement under the validation-selected recipe, beside the paper recipe.

    Nine endpoints, shifted splits, seeds 0-4, cLogP, divergent runs dropped -- the scope of the
    `\\gain*` macros, which the paper-recipe column reproduces (asserted). The difference is paired
    on (split, seed); the two recipes are different trained models, so a pair is a fold.
    """
    from auxalign.figures import EP_SHORT
    from auxalign.stats.clustered import cluster_bootstrap_ci
    from auxalign.stats.pooled import _trunk_key, divergent

    vs = _valsel_compute()
    joint, splits = _headline_cells()
    want = dict(zip(_VALSEL_FIELDS, vs["best"], strict=True))
    alt: dict[str, list] = {}
    for r in _paper_rows():
        if (
            r["aux"] == "clogp"
            and r["split"] in splits
            and all(r.get(k) == x for k, x in want.items())
            and not divergent(r)
        ):
            alt.setdefault(r["endpoint"], []).append(r)
    deck = {e["key"]: e for e in _deck_compute()["endpoints"]}
    rows, same = {}, 0
    for ep in [e for e in EP_SHORT if e in joint]:
        assert alt.get(ep), f"the validation-selected recipe {vs['best']} was not run on {ep}"
        out = {}
        for tag, cells in (("paper", joint[ep]), ("alt", alt[ep])):
            g = np.array([_gain(r) for r in cells])
            lo, hi = cluster_bootstrap_ci(g, [_trunk_key(r) for r in cells], n_boot=4000)
            out[tag] = (float(g.mean()), lo, hi, len(g))
        assert abs(out["paper"][0] - deck[ep]["gain"]) < 0.006, (ep, out["paper"][0])
        pj = {(r["split"], r["seed"]): r for r in joint[ep]}
        pairs = [(r, pj[(r["split"], r["seed"])]) for r in alt[ep] if (r["split"], r["seed"]) in pj]
        d = np.array([_gain(a) - _gain(p) for a, p in pairs])
        lo, hi = cluster_bootstrap_ci(
            d, [f"{a['split']}/{a['seed']}" for a, _ in pairs], n_boot=4000
        )
        out["diff"] = (float(d.mean()), lo, hi, len(d))
        same += (out["paper"][1] > 0) == (out["alt"][1] > 0)
        rows[ep] = out
    return {"rows": rows, "same_verdict": same}


_VALSEL_AXIS = {
    "regime": "Training regime",
    "arch": "Split point",
    "aux_weight": r"Auxiliary weight $\lambda$",
    "arm": "Adaptation mode",
    "steps": "Steps $K$",
    "lr": "Learning rate",
    "ttt_adapt": "Adapted parameters",
}
_VALSEL_VALUE = {
    "instance": "per molecule",
    "trunk": "encoder",
    "trunk+aux_head": "encoder + auxiliary head",
    1e-4: "$10^{-4}$",
    1e-3: "$10^{-3}$",
    1e-2: "$10^{-2}$",
}


def _valsel_show(name: str, key: tuple) -> str:
    if name == "arch":
        return f"$({key[0]},{key[1]})$"
    v = key[0]
    if name == "lr" or isinstance(v, str):
        return _VALSEL_VALUE.get(v, str(v))
    return f"{v:g}"


def build_tab_si_valsel(outdir: Path) -> str:
    """tab:si:valsel -- the recipe comparison on AqSolDB, scored on validation and on test."""
    vs = _valsel_compute()
    body = []
    for name, vals in vs["axes"]:
        for i, (key, gv, gt, is_paper) in enumerate(vals):
            label = _VALSEL_AXIS[name] if i == 0 else ""
            mark = r"$^{\ast}$" if is_paper else ""
            body.append(f"{label} & {_valsel_show(name, key)}{mark} & {_num(gv)} & {_num(gt)} \\\\")
        body.append(r"\addlinespace[2pt]")
    diff = [
        f"{_VALSEL_AXIS[n].split(' $')[0].lower()} {_valsel_show(n, tuple(vs['best'][j] for j in idx))}"
        for n, idx in (("arch", (1, 2)), ("aux_weight", (3,)), ("arm", (4,)), ("steps", (5,)))
        if tuple(vs["best"][j] for j in idx) != tuple(vs["paper_recipe"][j] for j in idx)
    ]
    for j, f in enumerate(_VALSEL_FIELDS):
        if f in ("regime", "lr", "ttt_adapt"):
            assert vs["best"][j] == vs["paper_recipe"][j], (f, vs["best"])
    body += [
        r"\midrule",
        f"Whole configuration & selected configuration$^{{\\ast}}$ & {_num(vs['paper'][0])} & "
        f"{_num(vs['paper'][1])} \\\\",
        f" & best on validation ({', '.join(diff)}) & {_num(vs['best_gain'][0])} & "
        f"{_num(vs['best_gain'][1])} \\\\",
    ]
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:valsel; source: build_artifacts.py::build_tab_si_valsel",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Setting & Value & Validation & Test \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_valsel.tex"
    path.write_text("\n".join(out))
    return path.name


def build_tab_si_valsel_nine(outdir: Path) -> str:
    """tab:si:valsel_nine -- the nine-endpoint result under the validation-selected recipe."""
    nine = _valsel_nine()
    body = []
    for ep, o in nine["rows"].items():
        body.append(
            f"{_endpoint_label(ep)} & {_num(o['paper'][0])} & {_ci_num(*o['paper'][1:3])} & "
            f"{_num(o['alt'][0])} & {_ci_num(*o['alt'][1:3])} & "
            f"{_num(o['diff'][0])} & {_ci_num(*o['diff'][1:3])} \\\\"
        )
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:valsel_nine; source: build_artifacts.py::build_tab_si_valsel_nine",
        r"\setlength{\tabcolsep}{3pt}%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{2}{c}{Selected configuration} & \multicolumn{2}{c}{Selected on validation} & "
        r"\multicolumn{2}{c}{Difference} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
        r"Endpoint & gain & 95\% CI & gain & 95\% CI & mean & 95\% CI \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_valsel_nine.tex"
    path.write_text("\n".join(out))
    return path.name


TABLE_BUILDERS = {
    "tab_endpoints": build_tab_endpoints,
    "tab_splits": build_tab_splits,
    "tab_si_curation": build_tab_si_curation,
    "tab_si_splits": build_tab_si_splits,
    "tab_headline": build_tab_headline,
    "tab_baselines": build_tab_baselines,
    "tab_descriptor_rescue": build_tab_descriptor_rescue,
    "tab_si_hyperparameters": build_tab_si_hyperparameters,
    "tab_si_health": build_tab_si_health,
    "tab_si_breakdown": build_tab_si_breakdown,
    "tab_si_modes": build_tab_si_modes,
    "tab_si_divergence": build_tab_si_divergence,
    "tab_si_probe": build_tab_si_probe,
    "tab_si_invariance": build_tab_si_invariance,
    "tab_si_dependence": build_tab_si_dependence,
    "tab_si_health_nine": build_tab_si_health_nine,
    "tab_si_valsel": build_tab_si_valsel,
    "tab_si_valsel_nine": build_tab_si_valsel_nine,
}


LOEO_CRITERIA = ("self", "prod")


@functools.lru_cache(maxsize=1)
def _loeo_rows() -> dict:
    """Leave-one-endpoint-out selection of the configuration, from the grid that already ran.

    The paper selects its configuration on ONE endpoint (AqSolDB) and applies it to all nine.
    This asks the question that protocol leaves open: had the configuration been chosen on the
    OTHER eight endpoints, never seeing a label of the held-out one, what would it have been and
    what would it have given? `paper_main_full` + `paper_adme_full` hold the same grid on every
    endpoint (regime x split point x lambda x K x lr), so no run is needed.

    Two selection criteria, both in percent and both paired per `(split, seed)` fold:

    * ``self`` -- gain over the SAME model unadapted, the paper's headline quantity;
    * ``prod`` -- reduction in the adapted model's test MAE against the single-task model
      (`figures.HEADLINE_ANCHOR`), i.e. the final error, which also charges a configuration for a
      worse starting model.

    A configuration is scored on an endpoint by its mean over that endpoint's shifted folds, and
    on a set of endpoints by the mean of those means, so every endpoint weighs the same whatever
    its fold size. **Divergent cells are NOT dropped here**, unlike in `_headline_cells`: dropping
    them would flatter exactly the aggressive settings that diverge. The paper-recipe column is
    asserted to equal the headline numbers, which it can only do because that recipe has none.

    The intervals on "selected minus paper" are paired on the fold and resample folds; they are
    conditional on the selection (the argmax is not redone inside the bootstrap).
    """
    from scipy.stats import spearmanr

    from auxalign.figures import (
        CLOGP_DOMINANCE,
        HEADLINE_ANCHOR,
        HEADLINE_AUX,
        HEADLINE_FROZEN,
        HEADLINE_SPLITS,
    )
    from auxalign.stats.clustered import cluster_bootstrap_ci
    from auxalign.stats.pooled import divergent

    axes = ("regime", "depth", "branch_depth", "aux_weight", "steps", "lr")
    fixed = {k: v for k, v in HEADLINE_FROZEN.items() if k not in axes}  # arm, ttt_adapt
    recs = [
        r
        for r in _paper_rows()
        if not r.get("skip_reason")
        and r.get("encoder") == "mlp"
        and r.get("split") in HEADLINE_SPLITS
        and r.get("aux") == HEADLINE_AUX
        and all(r.get(k) == v for k, v in fixed.items())
    ]
    anchor = {
        (r["endpoint"], r["split"], r["seed"]): r["base_mae"]
        for r in recs
        if all(r.get(k) == v for k, v in HEADLINE_ANCHOR.items())
    }
    # setting -> endpoint -> fold -> (G_self, G_prod)
    cell: dict = {}
    n_div = 0
    for r in recs:
        fold = (r["split"], r["seed"])
        a = anchor[(r["endpoint"], *fold)]
        st = tuple(r[k] for k in axes)
        by_fold = cell.setdefault(st, {}).setdefault(r["endpoint"], {})
        assert fold not in by_fold, (st, r["endpoint"], fold)
        by_fold[fold] = (-100.0 * r["delta_mae"] / r["base_mae"], 100.0 * (a - r["ttt_mae"]) / a)
        n_div += bool(divergent(r))

    settings = sorted(cell)
    eps = [e for e in CLOGP_DOMINANCE if all(e in cell[s] for s in settings)]
    folds = sorted(cell[settings[0]][eps[0]])
    # A hole in the grid would let a configuration win by being scored on fewer folds.
    assert len(eps) == 9 and len(folds) == 10, (eps, folds)
    for s in settings:
        for e in eps:
            assert sorted(cell[s][e]) == folds, (s, e)
    paper = tuple(HEADLINE_FROZEN[k] for k in axes)
    i_paper = settings.index(paper)

    def describe(st) -> dict:
        return dict(zip(axes, st, strict=True))

    out: dict = {
        "endpoints": eps,
        "n_settings": len(settings),
        "n_folds": len(folds),
        "n_divergent": n_div,
        "paper": describe(paper),
        "r": {e: CLOGP_DOMINANCE[e] for e in eps},
    }
    for ci, crit in enumerate(LOEO_CRITERIA):
        # F[s, e, f]: per-fold value; M[s, e]: its mean over the folds.
        F = np.array([[[cell[s][e][f][ci] for f in folds] for e in eps] for s in settings])
        M = F.mean(axis=2)
        rows, diffs, clusters = [], [], []
        for j, e in enumerate(eps):
            others = [k for k in range(len(eps)) if k != j]
            i_sel = int(M[:, others].mean(axis=1).argmax())
            i_best = int(M[:, j].argmax())
            d = F[i_sel, j] - F[i_paper, j]
            lo, hi = cluster_bootstrap_ci(F[i_paper, j], list(range(len(folds))))
            dlo, dhi = (
                (0.0, 0.0) if i_sel == i_paper else cluster_bootstrap_ci(d, list(range(len(d))))
            )
            diffs += list(d)
            clusters += [f"{e}|{f[0]}|{f[1]}" for f in folds]
            rows.append(
                {
                    "endpoint": e,
                    "selected": describe(settings[i_sel]),
                    "same_as_paper": i_sel == i_paper,
                    "paper": float(M[i_paper, j]),
                    "paper_lo": lo,
                    "paper_hi": hi,
                    "sel": float(M[i_sel, j]),
                    "best": float(M[i_best, j]),
                    "best_setting": describe(settings[i_best]),
                    "median": float(np.median(M[:, j])),
                    "diff": float(d.mean()),
                    "diff_lo": dlo,
                    "diff_hi": dhi,
                    # This endpoint as the ONE development endpoint: its own best configuration,
                    # scored on the other eight. AqSolDB's row is the paper's protocol restricted
                    # to this grid.
                    "as_dev": float(M[i_best, others].mean()),
                }
            )
        plo, phi = cluster_bootstrap_ci(diffs, clusters)
        rho = spearmanr(M).correlation[np.triu_indices(len(eps), 1)]
        major = ("regime", "steps", "lr")
        out[crit] = {
            "rows": rows,
            "paper": float(np.mean([r["paper"] for r in rows])),
            "sel": float(np.mean([r["sel"] for r in rows])),
            "best": float(np.mean([r["best"] for r in rows])),
            "median": float(np.mean([r["median"] for r in rows])),
            "diff": float(np.mean([r["diff"] for r in rows])),
            "diff_lo": plo,
            "diff_hi": phi,
            # Rank of the paper's configuration among all of them, by the nine-endpoint mean.
            "paper_rank": int((M.mean(axis=1) > M[i_paper].mean()).sum()) + 1,
            "n_stable": sum(all(r["selected"][k] == out["paper"][k] for k in major) for r in rows),
            "rank_rho_median": float(np.median(rho)),
            "rank_rho_min": float(rho.min()),
        }

    # The paper-recipe column IS the headline measurement, or this table contradicts two others.
    head, _ = _headline_cells()
    for r in out["self"]["rows"]:
        want = float(np.mean([_gain(x) for x in head[r["endpoint"]]]))
        assert abs(r["paper"] - want) < 1e-9, (r["endpoint"], r["paper"], want)
    base = {b["endpoint"]: b["ttt"] for b in _baseline_rows()}
    for r in out["prod"]["rows"]:
        assert abs(r["paper"] - base[r["endpoint"]]) < 1e-9, (r["endpoint"], r["paper"])
    return out


def _loeo_setting(s: dict) -> str:
    """`(2,2)` / lambda / K / lr of a selected configuration, as one table cell."""
    exp = int(round(np.log10(s["lr"])))
    assert abs(s["lr"] - 10.0**exp) < 1e-12, s
    return (
        f"{s['regime']} & ({s['depth']},{s['branch_depth']}) & {s['aux_weight']:g} & "
        f"{s['steps']} & $10^{{{exp}}}$"
    )


def build_tab_si_loeo(outdir: Path) -> str:
    """tab:si:loeo -- the configuration chosen on the other eight endpoints, and what it gives.

    One row per held-out endpoint of `_loeo_rows`, selection by the gain over the same model; the
    two value blocks score that one selected configuration both ways. A second block of rows
    repeats it with the final error as the selection criterion.
    """
    d = _loeo_rows()
    body = []
    for crit, title in (
        ("self", "Chosen by gain over the same model without adaptation"),
        ("prod", "Chosen by reduction in test MAE against the single-task model"),
    ):
        c = d[crit]
        body.append(rf"\multicolumn{{11}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
        for r in c["rows"]:
            body.append(
                f"{_endpoint_label(r['endpoint'])} & {_loeo_setting(r['selected'])} & "
                f"{_num(r['paper'])} & {_num(r['sel'])} & {_num(r['diff'])} & "
                f"{_ci_num(r['diff_lo'], r['diff_hi'])} & {_num(r['best'])} \\\\"
            )
        body.append(
            r"Mean & \multicolumn{5}{c}{} & "
            f"{_num(c['paper'])} & {_num(c['sel'])} & {_num(c['diff'])} & "
            f"{_ci_num(c['diff_lo'], c['diff_hi'])} & {_num(c['best'])} \\\\"
        )
        body.append(r"\addlinespace")
    body.pop()
    out = [
        r"%% GENERATED FILE -- do not edit by hand. Regenerate with: make artifacts",
        r"%% tab:si:loeo; source: build_artifacts.py::build_tab_si_loeo",
        r"\setlength{\tabcolsep}{3pt}%",
        r"\begin{tabular}{@{}llcrrrrrrrr@{}}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Chosen on the other eight} & "
        r"\multicolumn{5}{c}{Held-out endpoint (\%)} \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-11}",
        r"Held-out endpoint & regime & split & $\lambda$ & $K$ & $\eta$ & selected & LOEO & "
        r"diff. & 95\% CI & best \\",
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
        "",
    ]
    path = outdir / "tab_si_loeo.tex"
    path.write_text("\n".join(out))
    return path.name


# Registered here, not in the literal above, because the builder is defined after it.
TABLE_BUILDERS["tab_si_loeo"] = build_tab_si_loeo


def build_tables(only: str | None = None) -> list[str]:
    """Write booktabs tables to artifacts/tables/. Planned slots:

    main text -- tab:endpoints (built), tab:splits (built), tab:headline, tab:baselines
    SI        -- tab:si:curation (built), tab:si:splits (built), tab:si:hyperparameters,
                 tab:si:health, tab:si:breakdown

    `only` names a single entry of `TABLE_BUILDERS`; the default builds all of them.
    """
    outdir = OUT / "tables"
    outdir.mkdir(parents=True, exist_ok=True)
    chosen = TABLE_BUILDERS if only is None else {only: TABLE_BUILDERS[only]}
    return [fn(outdir) for fn in chosen.values()]


def render_numbers(numbers: dict[str, tuple[str, str]], inputs) -> str:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    names = ", ".join(Path(p).name for p in inputs) or "no inputs yet"
    lines = [
        "%% GENERATED FILE -- do not edit by hand.",
        "%% Regenerate with: make artifacts",
        f"%% Built {stamp} from commit {commit}",
        f"%% Input digest: {_hash_inputs(inputs)}  ({names})",
        "%%",
        "%% results/ is NOT version controlled, so the digest above is the provenance: it changes",
        "%% whenever the underlying records change, which is what makes a stale numbers.tex",
        "%% detectable rather than silent.",
        "%%",
        "%% Prose must quote these macros rather than literals, so a statistic cannot be retyped",
        "%% wrong or drift away from the figure beside it.",
        "",
    ]
    for k in sorted(numbers):
        v, why = numbers[k]
        lines.append(f"\\newcommand{{\\{k}}}{{{v}}}  % {why}")
    # Exactly one trailing newline. With no macros the list ends in a blank line, and the
    # end-of-file-fixer hook would strip it on commit -- making --check-numbers report the committed
    # file as stale against a builder that could never reproduce it.
    return "\n".join(lines).rstrip("\n") + "\n"


def _stable(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if not ln.startswith(_VOLATILE_PREFIXES)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--check-numbers",
        action="store_true",
        help="fail if numbers.tex differs from what the records produce now",
    )
    # Iterating on one table should not pay for all of them. Measured COLD on the 4-GPU host
    # (2026-11-11), one process per run: `--only tab_endpoints` 7s, `--only figures` 3m26s,
    # `--only tables` 5m21s, a full build ~6min. So the win is naming ONE artifact; the coarse
    # groups save much less, because the cost sits in the few artifacts that bootstrap over
    # ~10k cells rather than in loading data (curation is already disk-cached in curate.py).
    #
    # Do not profile these phases in one process and believe the result: running them in sequence
    # reported build_figures at 21s, 10x under its cold cost, because the phases before it had
    # already computed what it reads. Time `--only` from a fresh interpreter instead.
    #
    # The input gate always runs; it is ~5s and it is the whole-fold/joint guard.
    ap.add_argument(
        "--only",
        metavar="WHAT",
        help=(
            "build part of the set instead of all of it: 'figures', 'tables', 'numbers', or one "
            "table name (" + ", ".join(TABLE_BUILDERS) + "). Naming one table is the fast path "
            "(~7s against ~6min). For ITERATION only: numbers.tex is left alone unless you ask "
            "for it, so finish with a full `make artifacts`."
        ),
    )
    args = ap.parse_args()

    choices = {"figures", "tables", "numbers", *TABLE_BUILDERS}
    if args.only is not None and args.only not in choices:
        print(f"--only {args.only!r} is not one of: {', '.join(sorted(choices))}")
        return 1
    if args.only is not None and args.check_numbers:
        print("--only and --check-numbers do not combine: the check needs every number")
        return 1

    missing = [p for p in INPUTS if not p.exists()]
    if missing:
        print(f"missing input(s): {[str(p) for p in missing]}")
        return 1

    # Before any number is computed: every input that carries a test-fold measurement must have
    # scored the WHOLE fold, and no two files read together may build different joint trunks.
    gate = check_inputs()
    print(f"inputs gated ({len(gate['measured'])} carry a test-fold measurement):")
    print(gate["summary"])

    # `collect_numbers` is the most expensive phase (179s of a 347s full build), so a partial
    # build that does not need numbers.tex must not pay for it.
    if args.only in {"figures", "tables", *TABLE_BUILDERS}:
        if args.only == "figures":
            built = build_figures()
            kind = "figure(s)"
        elif args.only == "tables":
            built = build_tables()
            kind = "table(s)"
        else:
            built = build_tables(only=args.only)
            kind = "table(s)"
        print(f"--only {args.only}: wrote {len(built)} {kind} -- {', '.join(built)}")
        print("numbers.tex NOT rebuilt; run `make artifacts` before you build")
        return 0

    numbers = collect_numbers()
    rendered = render_numbers(numbers, INPUTS)

    if args.only == "numbers":
        NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
        NUMBERS_PATH.write_text(rendered)
        print(f"--only numbers: wrote {NUMBERS_PATH.relative_to(REPO)} ({len(numbers)} macros)")
        return 0

    if args.check_numbers:
        if not NUMBERS_PATH.exists():
            print("numbers.tex missing -- run `make artifacts`")
            return 1
        if _stable(NUMBERS_PATH.read_text()) != _stable(rendered):
            print("numbers.tex is STALE: the records (or the builder) no longer produce it")
            print("rebuild with `make artifacts` and re-read every quoted value")
            return 1
        print(f"numbers.tex matches the records ({len(numbers)} macros, {len(INPUTS)} inputs)")
        return 0

    figs = build_figures()
    tabs = build_tables()
    NUMBERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    NUMBERS_PATH.write_text(rendered)
    print(
        f"wrote {NUMBERS_PATH.relative_to(REPO)} ({len(numbers)} macros); "
        f"{len(figs)} figure(s), {len(tabs)} table(s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
