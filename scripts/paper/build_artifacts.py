#!/usr/bin/env python3
# Pattern ported from ../MolTTT/scripts/paper/build_artifacts.py @ 2026-08-10.
# Divergences: MolTTT reads a frozen data snapshot under data/frozen/<name>/<version> and pins the
# version in the Makefile; auxalign's results are append-only JSONL that are NOT version controlled
# (results/ is gitignored — see the note in README), so provenance is a content hash of the input
# files recorded into numbers.tex instead of a snapshot id. Same guarantee, different mechanism.
"""Regenerate every figure, table and quoted number in the paper from the results JSONLs.

**Why this exists.** Prose must quote `\\capAqsoldb`, never `16.0\\%`. A statistic that is typed by
hand is a statistic that can silently disagree with the data it came from, with the figure beside
it, or with the other paper built from the same work — and by the time anyone notices, the sweeps
have moved on. Every number the paper says out loud is written here, once, from the records.

Run: `make -C paper artifacts` (or `figures` / `tables`, which are the same target — `numbers.tex`
is written from both, so a figures-only build would leave it stale).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

from auxalign.figures import (  # noqa: E402
    CLOGP_DOMINANCE,
    build_all,
    headline_cells,
    load,
    select_arm,
)
from auxalign.stats.pooled import divergence_report, exclusion_bound  # noqa: E402

SHIFTED = ("scaffold", "umap", "mw", "logp")

# The curation arm every artifact is built from. Both result files hold two arms — 15,480 raw and
# 32,400 v1 rows in phase3_ttt.jsonl — and until 2026-08-17 this script called `load()` with no
# filter, which would have pooled two different molecule sets into every table and macro. Stale
# numbers announce themselves through the input digest; pooled ones do not announce themselves at
# all, which is why this is a constant with a flag rather than a default buried in a call.
DEFAULT_CURATION = "v1"


def load_arm(path, curation: str = DEFAULT_CURATION):
    """Records for one curation arm. Raises rather than pooling — see `figures.select_arm`."""
    return select_arm(load(path), curation)


# Auxiliary task names as they appear in prose. Values reach LaTeX in TEXT mode, so an underscore
# is a fatal "Missing $ inserted" rather than a cosmetic problem -- `atom_count` shipped that way
# once. Anything unmapped falls back to the name with underscores turned into spaces.
_PRETTY_AUX = {
    "clogp": "cLogP",
    "tpsa": "TPSA",
    "hbd": "H-bond donor count",
    "hba": "H-bond acceptor count",
    "mw": "molecular weight",
    "rotb": "rotatable bonds",
    "fcsp3": "Fsp$^3$",
    "aromprop": "aromatic proportion",
    "atom_count": "atom count",
    "delaney4": "Delaney-4",
    "rdkit2d_pca8": "RDKit-2D PCA8",
    "ecfp1024": "ECFP-1024",
    "ecfp2048": "ECFP-2048",
}

# Macro names are LaTeX control sequences: letters only, no digits or underscores.
_ROMAN = {
    "aqsoldb": "Aqsoldb",
    "lipophilicity": "Lipo",
    "caco2_wang": "Caco",
    "ld50_zhu": "Ldfifty",
    "clearance_microsome": "Clearance",
}


def _hash_inputs(paths) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def _fmt(v, nd=2, pct=False):
    if v is None or not np.isfinite(v):
        return "n/a"
    return f"{v:.{nd}f}" + ("\\%" if pct else "")


def _joint_numbers(
    joint_path: Path, cells, curation: str = DEFAULT_CURATION
) -> dict[str, tuple[str, str]]:
    """The multi-task control and its null arm.

    Two contrasts, and the difference between them is the whole point of the section. Each auxiliary
    task against *no* auxiliary loss answers "does multi-task training help"; the descriptor against
    `null_random` answers "does the descriptor help, or would any second objective do". The second is
    the one that separates a chemical signal from a regularizer, and it is why the null arm was run.
    """
    out: dict[str, tuple[str, str]] = {}
    if not joint_path.exists():
        return out
    J = select_arm([json.loads(x) for x in open(joint_path) if x.strip()], curation)
    J = [x for x in J if not x.get("skip_reason") and x["split"] in SHIFTED]
    if not J:
        return out

    # Pooling runs ACROSS endpoints whose absolute MAE differs by ~2x, so each cell is normalized by
    # its own baseline before pooling. Dividing a pooled absolute mean by a pooled baseline instead
    # would silently weight the comparison toward whichever endpoint has the largest raw error.
    for x in J:
        x["rel_delta"] = 100.0 * x["joint_delta_mae"] / x["probe_mae"]

    def _ci(v, key):
        # Signed, unlike the headline macros: these are deltas that can fall on either side, and a
        # bare "0.38\%" for a *harmful* change would read as an improvement.
        e = exclusion_bound(v, value_key=key, n_boot=4000)
        return f"{e['mean']:+.2f}\\%", f"[{e['ci_lo']:+.2f}, {e['ci_hi']:+.2f}]"

    for aux, name in (
        ("clogp", "Clogp"),
        ("atom_count", "Atom"),
        ("tpsa", "Tpsa"),
        ("null_random", "Null"),
    ):
        v = [x for x in J if x["aux"] == aux]
        if not v:
            continue
        m, ci = _ci(v, "rel_delta")
        out[f"joint{name}"] = (m, "joint - probe, pooled over endpoints")
        out[f"joint{name}CI"] = (ci, "trunk-clustered")

    # The paired contrast. Both arms start from the same initialization at the same seed and share a
    # probe baseline, so this differences out everything except which loss was added.
    cell = lambda x: (x["endpoint"], x["split"], x["encoder"], x["seed"])  # noqa: E731
    null_by_cell = {cell(x): x for x in J if x["aux"] == "null_random"}
    for aux, name in (("clogp", "Clogp"), ("atom_count", "Atom")):
        paired = []
        for x in J:
            if x["aux"] != aux or cell(x) not in null_by_cell:
                continue
            r = dict(x)
            r["vs_null"] = (
                100.0 * (x["joint_mae"] - null_by_cell[cell(x)]["joint_mae"]) / x["probe_mae"]
            )
            paired.append(r)
        if not paired:
            continue
        m, ci = _ci(paired, "vs_null")
        out[f"vsNull{name}"] = (m, "joint aux - joint null, same cell")
        out[f"vsNull{name}CI"] = (ci, "trunk-clustered")

    # The one cell where an information-free training objective is *significantly* harmful — the
    # training-time echo of the over-adaptation result in Section 3.3.
    v = [x for x in J if x["aux"] == "null_random" and x["endpoint"] == "lipophilicity"]
    if v:
        m, ci = _ci(v, "rel_delta")
        out["jointNullLipo"] = (m, "lipophilicity only")
        out["jointNullLipoCI"] = (ci, "trunk-clustered")

    # The row-by-row comparison the prose makes about Table 2: how many intervals exclude zero on
    # each side, and how much wider the between-model intervals are. Derived from the same
    # per-endpoint bounds the table prints, so the sentence and the table cannot drift apart.
    n_star = {"joint": 0, "ttt": 0, "rows": 0}
    ratios = []
    for ep in CLOGP_DOMINANCE:
        for aux in ("clogp", "atom_count"):
            j = [x for x in J if x["endpoint"] == ep and x["aux"] == aux]
            t = [x for x in cells if x["endpoint"] == ep and x["aux"] == aux]
            if not j or not t:
                continue
            jb = float(np.mean([x["probe_mae"] for x in j]))
            tb = float(np.mean([x["base_mae"] for x in t]))
            ej = exclusion_bound(j, value_key="joint_delta_mae", n_boot=4000)
            et = exclusion_bound(t, value_key="delta_mae", n_boot=4000)
            n_star["rows"] += 1
            n_star["joint"] += bool(ej["excludes_zero"])
            n_star["ttt"] += bool(et["excludes_zero"])
            wj = (ej["ci_hi"] - ej["ci_lo"]) / jb
            wt = (et["ci_hi"] - et["ci_lo"]) / tb
            if wt > 0:
                ratios.append(wj / wt)
    if ratios:
        out["nRowsMulti"] = (str(n_star["rows"]), "endpoint x aux rows in Table 2")
        out["nStarMulti"] = (str(n_star["joint"]), "multi-task intervals excluding zero")
        out["nStarTTT"] = (str(n_star["ttt"]), "TTT intervals excluding zero")
        out["ciWidthMin"] = (f"{min(ratios):.0f}", "CI width ratio, multi-task / TTT")
        out["ciWidthMax"] = (f"{max(ratios):.0f}", "CI width ratio, multi-task / TTT")
        out["ciWidthMed"] = (f"{float(np.median(ratios)):.0f}", "CI width ratio, multi-task / TTT")
    return out


def _selection_numbers(cells, sel_path: Path) -> dict[str, tuple[str, str]]:
    """The per-endpoint validation-selected task, and what it achieved.

    This is the paper's central claim in macro form. `clogp` is NOT the deployable line any more:
    on Caco-2 it does nothing while the val-selected `tpsa` is the largest deployable effect in the
    project, so a figure or table that plots only `clogp` tells the falsified story.

    Read from `results/aux_selection_v1.json` rather than hardcoded, so the macros cannot drift from
    the pre-registration in docs/09 that they describe.
    """
    from auxalign.stats.pooled import pool

    out: dict[str, tuple[str, str]] = {}
    if not sel_path.exists():
        return out
    sel = json.loads(sel_path.read_text())["endpoints"]

    pcts, helped, spreads = {}, 0, {}
    for ep, r in sel.items():
        if ep not in _ROMAN or not r.get("selected"):
            continue
        rom, aux = _ROMAN[ep], r["selected"][0]
        sub = [c for c in cells if c["endpoint"] == ep]
        got = [c for c in sub if c["aux"] == aux]
        orc = [c for c in sub if c["aux"] == "oracle_residual"]
        if not got or not orc:
            continue
        base = float(np.mean([c["base_mae"] for c in got]))
        m = pool(got, value_key="delta_mae")["mean"]
        o = pool(orc, value_key="delta_mae")["mean"]
        pcts[ep] = -100.0 * m / base
        out[f"selTask{rom}"] = (_PRETTY_AUX.get(aux, aux.replace("_", " ")), "docs/09")
        out[f"selPct{rom}"] = (_fmt(-100.0 * m / base, 1, pct=True), "selected task, headline cell")
        out[f"capSel{rom}"] = (
            _fmt(100.0 * m / o, 1, pct=True) if o < 0 else "n/a",
            "selected task / oracle",
        )

        # Spread across auxiliary tasks WITHIN this endpoint. The intro claims Caco-2's exceeds the
        # across-endpoint spread; it does, and on no other endpoint does it come close, so both
        # numbers are emitted and the sentence names Caco-2 explicitly.
        vals = [
            100.0 * pool([c for c in sub if c["aux"] == a], value_key="delta_mae")["mean"] / base
            for a in {c["aux"] for c in sub}
            if a not in ("oracle_residual", "null_random")
        ]
        if len(vals) >= 2:
            spreads[ep] = max(vals) - min(vals)

    if "caco2_wang" in spreads:
        out["spreadCaco"] = (f"{spreads['caco2_wang']:.1f}", "max-min across aux tasks, Caco-2")
    if len(pcts) >= 2:
        out["spreadAcross"] = (
            f"{max(pcts.values()) - min(pcts.values()):.1f}",
            "max-min of the selected task across endpoints",
        )
    # Counted by the criterion docs/09 §2 already registers -- does ANY selected task clear that
    # endpoint's own information-free control -- not by a threshold on the outcome. A bare ">= 1% of
    # baseline" put lipophilicity (0.9%) on the wrong side of a line drawn after seeing the data,
    # which is exactly the move the floor control exists to make unnecessary.
    helped = sum(1 for r in sel.values() if r.get("n_clearing_floor", 0) > 0)
    # A numeral, not a word: \nEndpoints is `str(len(...))`, so a spelled-out companion renders
    # "three of 5" in the prose that pairs them. Both reached the PDF before this was caught.
    out["nHelped"] = (
        str(helped),
        "endpoints with a selected task above their own null floor (docs/09 §2)",
    )

    # The bound a null endpoint actually excludes. CLAUDE.md requires a negative result to name it.
    for ep in ("clearance_microsome", "ld50_zhu"):
        r = sel.get(ep)
        if not r or not r.get("selected"):
            continue
        got = [c for c in cells if c["endpoint"] == ep and c["aux"] == r["selected"][0]]
        if not got:
            continue
        base = float(np.mean([c["base_mae"] for c in got]))
        eb = exclusion_bound(got, value_key="delta_mae", n_boot=4000)
        out[f"bound{_ROMAN[ep]}"] = (
            _fmt(100.0 * eb["exclusion_bound"] / base, 1, pct=True),
            "|dMAE| excluded above this, selected task",
        )

    agree = json.loads(sel_path.read_text()).get("rank_agreement", {})
    rhos = [d["spearman"] for d in agree.values() if d.get("spearman") is not None]
    rhos = [r for r in rhos if np.isfinite(r)]
    if rhos:
        out["rankAgreeLo"] = (f"{min(rhos):.2f}", "min Spearman(val ranking, test ranking)")
        out["rankAgreeHi"] = (f"{max(rhos):.2f}", "max")
    return out


def _shift_and_gate_numbers(records) -> dict[str, tuple[str, str]]:
    """Benefit against shift severity, and the label-free gate.

    The gate macros exist so §3.4 cannot quietly quote `gate3`'s check-2 PASS. That check counts
    cells clearing |rho| >= 0.3 out of thousands, which is the multiplicity artifact CLAUDE.md
    warns about; the pooled number below is the one the prose is allowed to say.
    """
    from auxalign.stats.pooled import divergent, pool

    out: dict[str, tuple[str, str]] = {}
    ok = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("delta_mae") is not None
        and r.get("arm") == "instance"
        and r.get("steps") == 10
        and r.get("lr") == 1e-3
        and not divergent(r)
    ]
    sel_path = REPO / "results/aux_selection_v1.json"
    if ok and sel_path.exists():
        sel = json.loads(sel_path.read_text())["endpoints"]
        top = {ep: r["selected"][0] for ep, r in sel.items() if r.get("selected")}
        for split, name in (("random", "Id"), ("mw", "Mw")):
            g = [r for r in ok if r["split"] == split and r["aux"] == top.get(r["endpoint"])]
            if g:
                base = float(np.mean([r["base_mae"] for r in g]))
                out[f"shiftPct{name}"] = (
                    _fmt(-100.0 * pool(g, value_key="delta_mae")["mean"] / base, 1, pct=True),
                    f"selected task on the {split} split",
                )

    dep = [
        r
        for r in records
        if not r.get("skip_reason")
        and r.get("aux") not in ("oracle_residual",)
        and r.get("split") in SHIFTED
    ]
    auc = [r for r in dep if r.get("gate_auc") is not None and np.isfinite(r["gate_auc"])]
    if auc:
        p = pool(auc, value_key="gate_auc")
        out["gateAuc"] = (f"{p['mean']:.2f}", "label-free gate, pooled over trunks")
        out["gateAucCI"] = (f"[{p['ci_lo']:.2f}, {p['ci_hi']:.2f}]", "trunk-clustered")
    return out


def collect_numbers(ttt_path: Path, curation: str = DEFAULT_CURATION) -> dict[str, tuple[str, str]]:
    """{macro_name: (value, provenance)} — every statistic the prose is allowed to quote."""
    records = load_arm(ttt_path, curation)
    cells, n_dropped = headline_cells(records)
    out: dict[str, tuple[str, str]] = {}

    out["nCells"] = (str(len(records)), "phase3_ttt.jsonl")
    out["nDivergentDropped"] = (str(n_dropped), "divergence rule")
    out["nEndpoints"] = (str(len({r["endpoint"] for r in cells})), "headline cells")
    # The span of the design axis. Quoted in the abstract and twice in the body, so it is a macro:
    # it is derived from CLOGP_DOMINANCE and must not be retyped as a word.
    # The ladder's shape. Quoted in the appendix, so derived rather than counted by hand.
    sys.path.insert(0, str(REPO / "src"))
    from auxalign.auxtasks import registry as _reg

    _tiers = {n: _reg.spec(n).tier for n in _reg.available()}
    _cand = [
        n for n, t in _tiers.items() if t in ("A_computable", "B_structure", "C_ssl", "D_output")
    ]
    out["nAuxCandidates"] = (str(len(_cand)), "candidate aux objectives in the ladder")
    out["nAuxControls"] = (
        str(sum(1 for t in _tiers.values() if t == "control")),
        "bracket controls",
    )
    out["nAuxProbes"] = (str(sum(1 for t in _tiers.values() if t == "probe")), "design-rule probes")
    out["nAuxRegistered"] = (str(len(_tiers)), "everything in the registry")
    out["nAuxNotDeployable"] = (
        str(sum(1 for n in _tiers if not _reg.spec(n).test_time_available)),
        "tasks needing the label or the fitted model",
    )

    _doms = list(CLOGP_DOMINANCE.values())
    out["domRangeFold"] = (f"{max(_doms) / min(_doms):.0f}", "max/min |corr(clogp, y)|")

    for ep, dom in CLOGP_DOMINANCE.items():
        rom = _ROMAN[ep]
        clogp = [r for r in cells if r["endpoint"] == ep and r["aux"] == "clogp"]
        oracle = [r for r in cells if r["endpoint"] == ep and r["aux"] == "oracle_residual"]
        if not clogp or not oracle:
            continue
        base = float(np.mean([r["base_mae"] for r in clogp]))
        ec = exclusion_bound(clogp, value_key="delta_mae", n_boot=4000)
        eo = exclusion_bound(oracle, value_key="delta_mae", n_boot=4000)
        out[f"dom{rom}"] = (f"{dom:.2f}", "corr_train(clogp, y)")
        out[f"clogpPct{rom}"] = (_fmt(-100 * ec["mean"] / base, pct=True), "instance K=10")
        out[f"oraclePct{rom}"] = (_fmt(-100 * eo["mean"] / base, pct=True), "instance K=10")
        out[f"cap{rom}"] = (
            _fmt(100 * ec["mean"] / eo["mean"], 1, pct=True) if eo["mean"] < 0 else "n/a",
            "clogp / oracle",
        )
        out[f"baseMae{rom}"] = (_fmt(base, 3), "unadapted MAE")

    # The two numbers the safety claim rests on, at two scopes. The over-adaptation FIGURE shows only
    # the two physicochemical endpoints, so the number quoted beside it must have that scope too —
    # pooling all five gives 63.8% where the figure's own endpoints give 97.8%, and a reader
    # comparing the two would be right to think one of them was wrong.
    PHYS = ("aqsoldb", "lipophilicity")
    for aux, name in (("null_random", "Null"), ("clogp", "Clogp")):
        base_sel = [
            r
            for r in records
            if not r.get("skip_reason")
            and r["aux"] == aux
            and r["arm"] == "instance"
            and r["lr"] == 1e-2
            and r["steps"] == 30
            and r["split"] in SHIFTED
            and r.get("base_mae")
        ]
        for suffix, v, why in (
            ("", base_sel, "lr 1e-2, K=30, all endpoints"),
            ("Phys", [r for r in base_sel if r["endpoint"] in PHYS], "lr 1e-2, K=30, fig scope"),
        ):
            if v:
                out[f"worstCase{name}{suffix}"] = (
                    _fmt(
                        100 * float(np.mean([r["delta_mae"] / r["base_mae"] for r in v])),
                        1,
                        pct=True,
                    ),
                    why,
                )
    out.update(_joint_numbers(REPO / "results/joint_baseline.jsonl", cells, curation))
    out.update(_selection_numbers(cells, REPO / "results/aux_selection_v1.json"))
    out.update(_shift_and_gate_numbers(records))
    return out


_TEX_NAME = {
    "aqsoldb": "AqSolDB (logS)",
    "lipophilicity": "Lipophilicity (logD)",
    "caco2_wang": "Caco-2 (log $P_{app}$)",
    "ld50_zhu": "LD50 (acute tox.)",
    "clearance_microsome": "Microsomal clearance",
}


def _tabular(rows, header, align, note=None) -> str:
    """A booktabs body. No \\begin{table} wrapper: placement belongs to the section that uses it.

    `note` is emitted as a full-width wrapping row below the rule, which is where a table note
    belongs — a caption that has to define one row's entry stops being a caption. Done with a
    `p{}` multicolumn rather than `threeparttable`: this tree keeps its package list short on
    purpose, and every added package is a way for a co-author's TeX install to fail near a deadline.
    """
    out = [f"\\begin{{tabular}}{{{align}}}", "\\toprule", " & ".join(header) + " \\\\", "\\midrule"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    out += ["\\bottomrule"]
    if note:
        n = len(header)
        out.append(
            f"\\multicolumn{{{n}}}{{@{{}}p{{0.98\\linewidth}}@{{}}}}{{\\footnotesize {note}}} \\\\"
        )
    out += ["\\end{tabular}"]
    return "\n".join(out)


def write_tables(
    ttt_path: Path, joint_path: Path, outdir: Path, curation: str = DEFAULT_CURATION
) -> list[str]:
    """The two tables the paper needs, straight from the records."""
    records = load_arm(ttt_path, curation)
    cells, _ = headline_cells(records)
    written = []

    # --- Table 1: the headline. One row per endpoint, ordered by cLogP dominance. ---
    rows = []
    for ep, dom in sorted(CLOGP_DOMINANCE.items(), key=lambda kv: -kv[1]):
        c = [r for r in cells if r["endpoint"] == ep and r["aux"] == "clogp"]
        o = [r for r in cells if r["endpoint"] == ep and r["aux"] == "oracle_residual"]
        if not c or not o:
            continue
        base = float(np.mean([r["base_mae"] for r in c]))
        ec = exclusion_bound(c, value_key="delta_mae", n_boot=4000)
        eo = exclusion_bound(o, value_key="delta_mae", n_boot=4000)

        # Sign flipped to "improvement", so the table reads larger = better.
        def pct(v, _b=base):
            return -100 * v / _b

        rows.append(
            [
                _TEX_NAME[ep],
                f"{dom:.2f}",
                f"{base:.3f}",
                f"{pct(ec['mean']):.2f} [{pct(ec['ci_hi']):.2f}, {pct(ec['ci_lo']):.2f}]",
                f"{pct(eo['mean']):.2f}",
                f"\\textbf{{{100 * ec['mean'] / eo['mean']:.1f}}}" if eo["mean"] < 0 else "---",
            ]
        )
    t1 = _tabular(
        rows,
        [
            "Endpoint",
            "$|r|$",
            "MAE",
            "cLogP $\\Delta$ (\\%) [95\\% CI]",
            "Oracle (\\%)",
            "Capture (\\%)",
        ],
        "lccccc",
    )
    (outdir / "tab_headline.tex").write_text(t1 + "\n")
    written.append("tab_headline")

    # --- Table 2: the multi-task control. Wide intervals are the point, so they are shown. ---
    if joint_path.exists():
        # select_arm, not a bare read: this file holds 360 raw rows and 480 v1 ones, and pooling
        # them puts two molecule sets in one table. `_joint_numbers` was fixed for this; the table
        # kept its own unfiltered read and had to be fixed separately.
        J = select_arm([json.loads(x) for x in open(joint_path) if x.strip()], curation)
        # Rows are whichever tasks BOTH arms measured, with each endpoint's val-selected task first
        # and marked. Hardcoding ("clogp", "atom_count") predated per-endpoint selection and left
        # Caco-2 compared on `clogp` -- the task that does nothing there -- while the TTT column it
        # is being compared against used `tpsa`.
        sel_path = REPO / "results/aux_selection_v1.json"
        chosen = {}
        if sel_path.exists():
            chosen = {
                e: r["selected"][0]
                for e, r in json.loads(sel_path.read_text())["endpoints"].items()
                if r.get("selected")
            }
        rows2 = []
        for ep, _ in sorted(CLOGP_DOMINANCE.items(), key=lambda kv: -kv[1]):
            in_joint = {x["aux"] for x in J if x["endpoint"] == ep and not x.get("skip_reason")}
            in_ttt = {x["aux"] for x in cells if x["endpoint"] == ep}
            both = in_joint & in_ttt - {"null_random"}
            pick = chosen.get(ep)
            aux_order = ([pick] if pick in both else []) + sorted(both - {pick})
            first = True
            for aux in aux_order:
                j = [
                    x
                    for x in J
                    if not x.get("skip_reason")
                    and x["endpoint"] == ep
                    and x["aux"] == aux
                    and x["split"] in SHIFTED
                ]
                t = [x for x in cells if x["endpoint"] == ep and x["aux"] == aux]
                if not j or not t:
                    continue
                jb = float(np.mean([x["probe_mae"] for x in j]))
                tb = float(np.mean([x["base_mae"] for x in t]))
                ej = exclusion_bound(j, value_key="joint_delta_mae", n_boot=4000)
                et = exclusion_bound(t, value_key="delta_mae", n_boot=4000)

                def star(e):
                    return "$^{*}$" if e["excludes_zero"] else ""

                rows2.append(
                    [
                        _TEX_NAME[ep] if first else "",
                        _PRETTY_AUX.get(aux, aux.replace("_", " "))
                        + ("$^{\\dagger}$" if aux == pick else ""),
                        f"{100 * ej['mean'] / jb:+.2f} [{100 * ej['ci_lo'] / jb:+.2f}, {100 * ej['ci_hi'] / jb:+.2f}]{star(ej)}",
                        f"{100 * et['mean'] / tb:+.2f} [{100 * et['ci_lo'] / tb:+.2f}, {100 * et['ci_hi'] / tb:+.2f}]{star(et)}",
                    ]
                )
                first = False
        t2 = _tabular(
            rows2,
            ["Endpoint", "Aux.", "Multi-task $\\Delta$ (\\%)", "TTT $\\Delta$ (\\%)"],
            "llrr",
            note=(
                r"Adding the auxiliary loss to the \emph{training} objective (multi-task) against "
                r"descending it at test time (TTT), on the same endpoints, splits and seeds; "
                r"negative is improvement and $^{*}$ marks a trunk-clustered interval excluding "
                r"zero. $^{\dagger}$ is the task the validation-fold selection chose for that "
                r"endpoint --- the one the TTT results in the body use. Rows are the tasks measured "
                r"in both arms."
            ),
        )
        (outdir / "tab_multitask.tex").write_text(t2 + "\n")
        written.append("tab_multitask")
    return written


# Endpoint descriptions for the appendix data tables. The target string carries the unit, because
# the label scale is what makes a spread threshold or an MAE readable.
_DATASET_ROWS = [
    ("aqsoldb", "AqSolDB", "aqueous solubility, $\\log S$ (mol/L)", "sorkun2019aqsoldb"),
    ("lipophilicity", "Lipophilicity (AZ)", "octanol/water $\\log D_{7.4}$", "huang2021tdc"),
    ("caco2_wang", "Caco-2 (Wang)", "permeability, $\\log P_{app}$ (cm/s)", "wang2016caco2"),
    (
        "ld50_zhu",
        "LD50 (Zhu)",
        "acute oral toxicity, $\\log(1/\\mathrm{LD}_{50})$",
        "zhu2009ld50",
    ),
    (
        "clearance_microsome",
        "Clearance (AZ HLM)",
        "microsomal $\\mathrm{CL}_{int}$, $\\log_{10}$ ($\\mu$L/min/mg)",
        "huang2021tdc",
    ),
]


# The candidate tiers, in ladder order. `control` and `probe` are deliberately absent: controls
# bracket the instrument (Appendix E) and probes test the design rule, so neither is a candidate
# auxiliary objective and listing them here would inflate the apparent search space by ~40%.
_CANDIDATE_TIERS = ("A_computable", "B_structure", "C_ssl", "D_output")
_TIER_TEX = {
    "A_computable": "A --- computable descriptor",
    "B_structure": "B --- structure reconstruction",
    "C_ssl": "C --- self-supervised",
    "D_output": "D --- output-space",
}
# One line per task, written here rather than scraped from docstrings: several docstrings carry
# internal cross-references ("BindTTT's `denoising`, -0.021") that do not belong in a paper.
_AUX_TEX = {
    "clogp": "RDKit MolLogP",
    "mw": "RDKit ExactMolWt",
    "tpsa": "RDKit TPSA",
    "hba": "RDKit NumHAcceptors",
    "hbd": "RDKit NumHDonors",
    "rotb": "RDKit NumRotatableBonds",
    "fcsp3": "RDKit FractionCSP3",
    "aromprop": "aromatic-atom proportion",
    "delaney4": "all four Delaney ESOL terms at once",
    "rdkit2d_pca8": "top 8 PCs of the $\\sim$200-descriptor RDKit block",
    "atom_count": "per-element heavy-atom composition vector",
    "ecfp1024": "own 1024-bit Morgan fingerprint",
    "ecfp2048": "own 2048-bit Morgan fingerprint",
    "autoencode": "reconstruct the input vector from the pooled trunk",
    "denoise_feat": "predict injected Gaussian noise from a corrupted input",
    "bit_mlm": "masked-bit modelling on the fingerprint",
    "mask_atom": "predict the element of masked-out atoms",
    "contrastive": "NT-Xent invariance between two stochastic views",
    "feat_stat_match": "match batch embedding statistics to the train fold",
    "variance_min": "minimise main-prediction variance across views",
    "aug_consistency": "agree between main predictions on two views",
}


def _threeway_numbers(
    ttt_path: Path, joint_path: Path, curation: str
) -> dict[str, tuple[str, str]]:
    """Paired multi-task-vs-TTT tests, as macros.

    These were typed into two figure captions before this existed, which is the one rule the rest of
    the paper does not break: a hand-typed statistic can silently disagree with the figure beside it.
    """
    from scipy import stats as _st

    out: dict[str, tuple[str, str]] = {}
    sel_path = REPO / "results/aux_selection_v1.json"
    if not joint_path.exists() or not sel_path.exists():
        return out
    sel = json.loads(sel_path.read_text())["endpoints"]
    top = {e: r["selected"][0] for e, r in sel.items() if r.get("selected")}
    J = [
        x
        for x in select_arm([json.loads(x) for x in open(joint_path) if x.strip()], curation)
        if not x.get("skip_reason") and x["split"] in SHIFTED
    ]
    cells, _ = headline_cells(load_arm(ttt_path, curation))
    n_ttt_wins = 0
    for ep, aux in top.items():
        if ep not in _ROMAN:
            continue
        mt, tt = [], []
        for j in J:
            if j["endpoint"] != ep or j["aux"] != aux:
                continue
            t = [
                c
                for c in cells
                if c["endpoint"] == ep
                and c["aux"] == aux
                and c["split"] == j["split"]
                and c["encoder"] == j["encoder"]
                and c["seed"] == j["seed"]
            ]
            if t:
                mt.append(-100 * j["joint_delta_mae"] / j["probe_mae"])
                tt.append(-100 * t[0]["delta_mae"] / t[0]["base_mae"])
        if len(mt) < 6:
            continue
        mt_, tt_ = np.asarray(mt), np.asarray(tt)
        wins = int(np.sum(tt_ > mt_))
        pval = float(_st.wilcoxon(tt_, mt_).pvalue)
        rom = _ROMAN[ep]
        out[f"twWins{rom}"] = (f"{wins}/{len(mt_)}", "cells where TTT beat multi-task, paired")
        out[f"twP{rom}"] = (f"{pval:.3f}", "Wilcoxon signed-rank, TTT vs multi-task")
        n_ttt_wins += bool(pval < 0.05 and wins > len(mt_) / 2)
    out["nTwSig"] = (str(n_ttt_wins), "endpoints where TTT significantly beats multi-task")
    return out


def write_encoder_table(
    ttt_path: Path, phase2_path: Path, outdir: Path, curation: str = DEFAULT_CURATION
) -> tuple[list[str], dict[str, tuple[str, str]]]:
    """The appendix table behind the pooling caveat, plus the macros the main text quotes.

    The body pools the fingerprint MLP and the D-MPNN everywhere. That is a modelling decision, not
    a neutral one, and this is the table that lets a reader audit it: per endpoint, whether the two
    architectures rank the auxiliary ladder alike, and what each of them actually gains from TTT on
    the selected task.

    They do not rank it alike. H4 sets a 0.5 bar on the cross-encoder rank correlation and it clears
    on two of five endpoints. And on Caco-2 -- the endpoint the paper leads with -- the D-MPNN gains
    roughly six times what the MLP does, so the pooled headline is an average over a real
    disagreement rather than over noise.
    """
    from scipy import stats as _st

    from auxalign.figures import PRETTY_SHORT
    from auxalign.stats.pooled import pool

    SHIFTED_ = SHIFTED
    v = [
        r
        for r in load_arm(phase2_path, curation)
        if r.get("probe_which") == "val"
        and r.get("head_alpha_mode") == "val"
        and not r.get("skip_reason")
        and r.get("split") in SHIFTED_
        and r.get("mean_cosine") is not None
    ]
    sel_path = REPO / "results/aux_selection_v1.json"
    if not v or not sel_path.exists():
        return [], {}
    sel = json.loads(sel_path.read_text())["endpoints"]
    cells, _ = headline_cells(load_arm(ttt_path, curation))

    rows, out, agree = [], {}, 0
    for ep in CLOGP_DOMINANCE:
        if ep not in sel or not sel[ep].get("selected"):
            continue
        aux = sel[ep]["selected"][0]
        pairs = []
        for d in sel[ep]["ranking"]:
            a = d["aux"]
            gm = [r for r in v if r["endpoint"] == ep and r["aux"] == a and r["encoder"] == "mlp"]
            gd = [r for r in v if r["endpoint"] == ep and r["aux"] == a and r["encoder"] == "dmpnn"]
            if gm and gd:
                pairs.append(
                    (
                        abs(pool(gm, value_key="mean_cosine")["mean"]),
                        abs(pool(gd, value_key="mean_cosine")["mean"]),
                    )
                )
        rho = (
            float(_st.spearmanr([q[0] for q in pairs], [q[1] for q in pairs]).statistic)
            if len(pairs) >= 4
            else float("nan")
        )
        agree += bool(np.isfinite(rho) and rho >= 0.5)

        pct = {}
        for enc in ("mlp", "dmpnn"):
            g = [
                r for r in cells if r["endpoint"] == ep and r["aux"] == aux and r["encoder"] == enc
            ]
            if g:
                base = float(np.mean([r["base_mae"] for r in g]))
                e_ = exclusion_bound(g, value_key="delta_mae", n_boot=4000)
                pct[enc] = (
                    -100 * e_["mean"] / base,
                    -100 * e_["ci_hi"] / base,
                    -100 * e_["ci_lo"] / base,
                )
        if len(pct) < 2:
            continue
        # Paired on the fold, so the two architectures are compared on identical molecules rather
        # than on two independent samples of them.
        pm, pd = [], []
        for sp in SHIFTED_:
            for sd in sorted({r["seed"] for r in cells}):
                m = [
                    r
                    for r in cells
                    if r["endpoint"] == ep
                    and r["aux"] == aux
                    and r["split"] == sp
                    and r["seed"] == sd
                    and r["encoder"] == "mlp"
                ]
                d_ = [
                    r
                    for r in cells
                    if r["endpoint"] == ep
                    and r["aux"] == aux
                    and r["split"] == sp
                    and r["seed"] == sd
                    and r["encoder"] == "dmpnn"
                ]
                if m and d_:
                    pm.append(-100 * m[0]["delta_mae"] / m[0]["base_mae"])
                    pd.append(-100 * d_[0]["delta_mae"] / d_[0]["base_mae"])
        wins = int(np.sum(np.array(pd) > np.array(pm))) if pm else 0
        pval = float(_st.wilcoxon(pd, pm).pvalue) if len(pm) >= 6 else float("nan")

        rom = _ROMAN[ep]
        out[f"rhoEnc{rom}"] = (f"{rho:+.2f}", "Spearman(MLP, D-MPNN) over the eligible ladder")
        out[f"selPct{rom}Mlp"] = (_fmt(pct["mlp"][0], 1, pct=True), "selected task, MLP only")
        out[f"selPct{rom}Dmpnn"] = (
            _fmt(pct["dmpnn"][0], 1, pct=True),
            "selected task, D-MPNN only",
        )
        rows.append(
            [
                PRETTY_SHORT.get(ep, ep),
                _PRETTY_AUX.get(aux, aux.replace("_", " ")),
                f"{rho:+.2f}" if np.isfinite(rho) else "n/a",
                f"{pct['mlp'][0]:+.2f} [{pct['mlp'][1]:+.2f}, {pct['mlp'][2]:+.2f}]",
                f"{pct['dmpnn'][0]:+.2f} [{pct['dmpnn'][1]:+.2f}, {pct['dmpnn'][2]:+.2f}]",
                f"{wins}/{len(pm)}" + (f", $p$={pval:.3f}" if np.isfinite(pval) else ""),
            ]
        )

    # The ceiling, pooled over endpoints -- it runs the opposite way to the realized benefit and is
    # the cleanest single statement of the paper's thesis, so it is a macro rather than prose.
    for enc, rom in (("mlp", "Mlp"), ("dmpnn", "Dmpnn")):
        g = [r for r in cells if r["aux"] == "oracle_residual" and r["encoder"] == enc]
        if g:
            base = float(np.mean([r["base_mae"] for r in g]))
            e_ = exclusion_bound(g, value_key="delta_mae", n_boot=4000)
            out[f"oraclePct{rom}"] = (
                _fmt(-100 * e_["mean"] / base, 1, pct=True),
                f"oracle ceiling, {enc} only, pooled over endpoints",
            )
    out["nEncAgree"] = (
        str(agree),
        "endpoints whose cross-encoder rank correlation clears the 0.5 bar H4 states",
    )

    tab = _tabular(
        rows,
        [
            "Endpoint",
            "Selected task",
            r"$\rho$(MLP, D-MPNN)",
            r"MLP $\Delta$MAE (\%)",
            r"D-MPNN $\Delta$MAE (\%)",
            "D-MPNN wins",
        ],
        "llrrrr",
        note=(
            r"Cross-encoder agreement on the auxiliary ladder (validation fold, $|\cos|$ over the "
            r"eligible tasks) and realized TTT benefit per architecture on the selected task "
            r"(instance, $K{=}10$, lr $10^{-3}$, shifted splits; positive is improvement, "
            r"trunk-clustered intervals). The body of the paper pools the two encoders; this table "
            r"is what that pooling averages over. H4 sets a $0.5$ bar on $\rho$. "
            r"``D-MPNN wins'' counts folds where the D-MPNN gained more than the MLP on the same "
            r"molecules, with a Wilcoxon signed-rank $p$."
        ),
    )
    (outdir / "tab_encoders.tex").write_text(tab + "\n")
    return ["tab_encoders"], out


def write_auxtask_table(outdir: Path, ttt_path: Path) -> list[str]:
    """The ladder: every candidate auxiliary objective, by tier.

    A null result is only falsifiable if the reader can see what was searched --- "generic
    self-supervised alignment is excluded above |cos| = 0.0023" means little without the four
    self-supervised objectives it was measured over. Built from the registry, so the table cannot
    drift from the tasks the sweeps actually ran.
    """
    sys.path.insert(0, str(REPO / "src"))
    from auxalign.auxtasks import registry

    phase3 = set()
    if ttt_path.exists():
        phase3 = {
            json.loads(x)["aux"]
            for x in open(ttt_path)
            if x.strip() and not json.loads(x).get("skip_reason")
        }

    rows, counts = [], {}
    for tier in _CANDIDATE_TIERS:
        names = sorted(n for n in registry.available() if registry.spec(n).tier == tier)
        counts[tier] = len(names)
        for i, name in enumerate(names):
            spec = registry.spec(name)
            rows.append(
                [
                    _TIER_TEX[tier] if i == 0 else "",
                    f"\\texttt{{{name.replace('_', chr(92) + '_')}}}"
                    + ("$^{a}$" if name == "delaney4" else ""),
                    _AUX_TEX.get(name, ""),
                    {"both": "either", "vector": "FP only", "graph": "graph only"}[spec.modality],
                    "yes" if spec.scalar_mse else "---",
                    "\\textbf{yes}" if name in phase3 else "",
                ]
            )
    note = (
        "$^{a}$ \\texttt{delaney4} predicts the four terms of Delaney's published ESOL equation "
        "jointly --- $\\log S = 0.16 - 0.63\\,$cLogP$\\ -0.0062\\,$MW$\\ +0.066\\,$RotB"
        "$\\ -0.74\\,$AromaticProportion --- rather than one descriptor. It is the ladder's "
        "strongest \\emph{non-oracle} positive control: on \\texttt{esol\\_delaney\\_exact} the label "
        "\\emph{is} that equation evaluated on exactly these four terms, so the main and auxiliary "
        "Jacobians must span overlapping directions by construction, and Phase~0 requires it to be at "
        "least as aligned as \\texttt{clogp}. Unlike the oracles it never reads the label, so it stays "
        "deployable. Its 4-dimensional target is why the $\\hgeom$ split does not apply to it."
    )
    (outdir / "tab_auxtasks.tex").write_text(
        _tabular(
            rows,
            ["Tier", "Task", "Target", "Encoder", "Scalar MSE", "Phase 3"],
            "lllccc",
            note=note,
        )
        + "\n"
    )
    return ["tab_auxtasks"]


def write_dataset_tables(outdir: Path, *, split: str = "scaffold", seed: int = 0) -> list[str]:
    """Endpoint characteristics and the curation accounting, both read off the endpoints.

    These describe the *data*, not a sweep, so they are built by loading each endpoint rather than
    by reading a results file. That is slower than parsing JSONL and it is the point: the table a
    reader uses to understand the datasets is then guaranteed to describe the datasets the models
    were actually trained on.
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors

    from auxalign.data.loaders import load_endpoint

    RDLogger.DisableLog("rdApp.*")
    written = []
    chem_rows, size_rows, cur_rows = [], [], []

    for name, pretty, target, _cite in _DATASET_ROWS:
        ep = load_endpoint(name, split=split, seed=seed)
        y = ep.inverse_y(ep.y)
        st = ep.curation_stats
        mols = [Chem.MolFromSmiles(s) for s in ep.smiles]
        mw = np.array([Descriptors.MolWt(m) for m in mols])
        heavy = np.array([m.GetNumHeavyAtoms() for m in mols])
        by = st["rejected_by_reason"]

        size_rows.append(
            [
                pretty,
                target,
                f"{len(y)}",
                f"{len(ep.train)}/{len(ep.val)}/{len(ep.test)}",
                f"${y.min():.2f}$ to ${y.max():.2f}$",  # math mode: proper minus, not a hyphen
                f"${y.mean():.2f} \\pm {y.std():.2f}$",
                f"{CLOGP_DOMINANCE[name]:.2f}",
            ]
        )
        chem_rows.append(
            [
                pretty,
                f"{np.median(mw):.0f}",
                f"{mw.min():.0f}--{mw.max():.0f}",
                f"{np.median(heavy):.0f}",
                f"{heavy.min()}--{heavy.max()}",
                f"{len(set(ep.scaffolds))}",
                f"{ep.summary()['test_mean_sim']:.2f}",
            ]
        )
        cur_rows.append(
            [
                pretty,
                f"{st['n_raw']}",
                f"{by['no_organic_parent'] + by['metal_or_exotic_counterion']}",
                f"{by['unparseable'] + by['too_small']}",
                f"{st['n_multicomponent']}",
                f"{st['n_duplicate_groups']}",
                f"{st['n_dropped_conflict']}",
                f"\\textbf{{{st['n_out']}}}",
            ]
        )

    (outdir / "tab_datasets.tex").write_text(
        _tabular(
            size_rows,
            [
                "Endpoint",
                "Target (unit)",
                "$n$",
                "train/val/test",
                "Range",
                "Mean $\\pm$ SD",
                "$|r|$",
            ],
            "llrrccc",
        )
        + "\n"
    )
    written.append("tab_datasets")

    (outdir / "tab_chemspace.tex").write_text(
        _tabular(
            chem_rows,
            [
                "Endpoint",
                "MW med.",
                "MW range",
                "HA med.",
                "HA range",
                "Scaffolds",
                "Test sim.",
            ],
            "lrcrcrc",
        )
        + "\n"
    )
    written.append("tab_chemspace")

    (outdir / "tab_curation.tex").write_text(
        _tabular(
            cur_rows,
            [
                "Endpoint",
                "Records",
                "Not organic",
                "Unusable",
                "Desalted",
                "Dup.\\ groups",
                "Conflicts",
                "$n$",
            ],
            "lrrrrrrr",
        )
        + "\n"
    )
    written.append("tab_curation")
    return written


def write_numbers(numbers, out_path: Path, inputs) -> None:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        commit = "unknown"
    lines = [
        "%% GENERATED FILE -- do not edit by hand.",
        "%% Regenerate with: make -C paper artifacts",
        f"%% Built {stamp} from commit {commit}",
        f"%% Input digest: {_hash_inputs(inputs)}  ({', '.join(Path(p).name for p in inputs)})",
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
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ttt", default=str(REPO / "results/phase3_ttt.jsonl"))
    ap.add_argument("--paper", default=str(REPO / "paper"))
    ap.add_argument(
        "--curation",
        default=DEFAULT_CURATION,
        help="curation arm every artifact is built from; the files hold two and pooling them "
        "would describe two molecule sets as one dataset",
    )
    ap.add_argument("--check-numbers", action="store_true", help="fail if numbers.tex is stale")
    args = ap.parse_args()

    paper = Path(args.paper)
    numbers = collect_numbers(Path(args.ttt), args.curation)
    target = paper / "tables/generated/numbers.tex"

    if args.check_numbers:
        if not target.exists():
            print("numbers.tex missing — run `make -C paper artifacts`")
            return 1
        current = target.read_text()
        stale = [
            k for k, (v, _) in numbers.items() if f"\\newcommand{{\\{k}}}{{{v}}}" not in current
        ]
        if stale:
            print(f"numbers.tex is STALE for {len(stale)} macros: {sorted(stale)[:8]}")
            print("the prose is quoting values the records no longer support — rebuild artifacts")
            return 1
        print(f"numbers.tex matches the records ({len(numbers)} macros)")
        return 0

    art = build_all(
        ttt_path=args.ttt, outdir=str(paper / "figures/generated"), curation=args.curation
    )
    tabs = write_tables(
        Path(args.ttt),
        REPO / "results/joint_baseline.jsonl",
        paper / "tables/generated",
        args.curation,
    )
    tabs += write_dataset_tables(paper / "tables/generated")
    tabs += write_auxtask_table(paper / "tables/generated", Path(args.ttt))
    enc_tabs, enc_macros = write_encoder_table(
        Path(args.ttt),
        REPO / "results/phase2_design.jsonl",
        paper / "tables/generated",
        args.curation,
    )
    tabs += enc_tabs
    numbers.update(enc_macros)
    numbers.update(
        _threeway_numbers(Path(args.ttt), REPO / "results/joint_baseline.jsonl", args.curation)
    )
    # Both files feed macros now, so both must feed the digest — otherwise a re-run of the joint
    # sweep would change the numbers without changing the provenance that is supposed to detect it.
    joint = REPO / "results/joint_baseline.jsonl"
    numbers["curationArm"] = (args.curation, "the arm every macro above was built from")
    write_numbers(numbers, target, [args.ttt] + ([str(joint)] if joint.exists() else []))
    print(f"tables: {', '.join(tabs)}")
    print(f"figures: {len(art['ceiling']['paths']) + len(art['overadapt']['paths'])} files")
    print(f"numbers: {len(numbers)} macros -> {target}")
    print(f"divergent cells dropped: {art['ceiling']['n_divergent_dropped']}")
    rep = divergence_report(
        headline_cells(load_arm(args.ttt, args.curation), drop_divergent=False)[0]
    )
    print(f"divergence report: {rep['n_divergent']} of {rep['n_total']} headline cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
