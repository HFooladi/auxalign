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

from auxalign.figures import CLOGP_DOMINANCE, build_all, headline_cells, load  # noqa: E402
from auxalign.stats.pooled import divergence_report, exclusion_bound  # noqa: E402

SHIFTED = ("scaffold", "umap", "mw", "logp")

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


def _joint_numbers(joint_path: Path, cells) -> dict[str, tuple[str, str]]:
    """The multi-task control and its null arm.

    Two contrasts, and the difference between them is the whole point of the section. Each auxiliary
    task against *no* auxiliary loss answers "does multi-task training help"; the descriptor against
    `null_random` answers "does the descriptor help, or would any second objective do". The second is
    the one that separates a chemical signal from a regularizer, and it is why the null arm was run.
    """
    out: dict[str, tuple[str, str]] = {}
    if not joint_path.exists():
        return out
    J = [json.loads(x) for x in open(joint_path) if x.strip()]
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

    for aux, name in (("clogp", "Clogp"), ("atom_count", "Atom"), ("null_random", "Null")):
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


def collect_numbers(ttt_path: Path) -> dict[str, tuple[str, str]]:
    """{macro_name: (value, provenance)} — every statistic the prose is allowed to quote."""
    records = load(ttt_path)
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
    out.update(_joint_numbers(REPO / "results/joint_baseline.jsonl", cells))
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


def write_tables(ttt_path: Path, joint_path: Path, outdir: Path) -> list[str]:
    """The two tables the paper needs, straight from the records."""
    records = load(ttt_path)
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
        J = [json.loads(x) for x in open(joint_path) if x.strip()]
        rows2 = []
        for ep, _ in sorted(CLOGP_DOMINANCE.items(), key=lambda kv: -kv[1]):
            for aux in ("clogp", "atom_count"):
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
                        _TEX_NAME[ep] if aux == "clogp" else "",
                        aux.replace("_", "\\_"),
                        f"{100 * ej['mean'] / jb:+.2f} [{100 * ej['ci_lo'] / jb:+.2f}, {100 * ej['ci_hi'] / jb:+.2f}]{star(ej)}",
                        f"{100 * et['mean'] / tb:+.2f} [{100 * et['ci_lo'] / tb:+.2f}, {100 * et['ci_hi'] / tb:+.2f}]{star(et)}",
                    ]
                )
        t2 = _tabular(
            rows2,
            ["Endpoint", "Aux.", "Multi-task $\\Delta$ (\\%)", "TTT $\\Delta$ (\\%)"],
            "llrr",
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
    ap.add_argument("--check-numbers", action="store_true", help="fail if numbers.tex is stale")
    args = ap.parse_args()

    paper = Path(args.paper)
    numbers = collect_numbers(Path(args.ttt))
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

    art = build_all(ttt_path=args.ttt, outdir=str(paper / "figures/generated"))
    tabs = write_tables(
        Path(args.ttt), REPO / "results/joint_baseline.jsonl", paper / "tables/generated"
    )
    tabs += write_dataset_tables(paper / "tables/generated")
    tabs += write_auxtask_table(paper / "tables/generated", Path(args.ttt))
    # Both files feed macros now, so both must feed the digest — otherwise a re-run of the joint
    # sweep would change the numbers without changing the provenance that is supposed to detect it.
    joint = REPO / "results/joint_baseline.jsonl"
    write_numbers(numbers, target, [args.ttt] + ([str(joint)] if joint.exists() else []))
    print(f"tables: {', '.join(tabs)}")
    print(f"figures: {len(art['ceiling']['paths']) + len(art['overadapt']['paths'])} files")
    print(f"numbers: {len(numbers)} macros -> {target}")
    print(f"divergent cells dropped: {art['ceiling']['n_divergent_dropped']}")
    rep = divergence_report(headline_cells(load(args.ttt), drop_divergent=False)[0])
    print(f"divergence report: {rep['n_divergent']} of {rep['n_total']} headline cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
