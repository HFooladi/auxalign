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


def collect_numbers(ttt_path: Path) -> dict[str, tuple[str, str]]:
    """{macro_name: (value, provenance)} — every statistic the prose is allowed to quote."""
    records = load(ttt_path)
    cells, n_dropped = headline_cells(records)
    out: dict[str, tuple[str, str]] = {}

    out["nCells"] = (str(len(records)), "phase3_ttt.jsonl")
    out["nDivergentDropped"] = (str(n_dropped), "divergence rule")
    out["nEndpoints"] = (str(len({r["endpoint"] for r in cells})), "headline cells")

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

    # The two numbers the safety claim rests on.
    for aux, name in (("null_random", "Null"), ("clogp", "Clogp")):
        v = [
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
        if v:
            out[f"worstCase{name}"] = (
                _fmt(
                    100 * float(np.mean([r["delta_mae"] / r["base_mae"] for r in v])), 1, pct=True
                ),
                "lr 1e-2, K=30",
            )
    return out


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
    write_numbers(numbers, target, [args.ttt])
    print(f"figures: {len(art['ceiling']['paths']) + len(art['overadapt']['paths'])} files")
    print(f"numbers: {len(numbers)} macros -> {target}")
    print(f"divergent cells dropped: {art['ceiling']['n_divergent_dropped']}")
    rep = divergence_report(headline_cells(load(args.ttt), drop_divergent=False)[0])
    print(f"divergence report: {rep['n_divergent']} of {rep['n_total']} headline cells")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
