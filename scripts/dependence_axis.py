#!/usr/bin/env python3
"""Is a low `|r|` hiding a non-linear dependence? Measure it, for every (endpoint, descriptor).

The paper orders its nine endpoints by `|r(cLogP, y)|` (`figures.CLOGP_DOMINANCE`) and reads the
low end as "weakly related to cLogP". Pearson sees only the linear part, and the encoder is not
linear, so that reading needs checking rather than rewording. `stats/dependence.py` defines four
further measures that relax linearity step by step; this script runs them on exactly the molecules
the paper's axis is computed on and writes `results/dependence_axis.json` (`docs/25`).

**Same licence as `CLOGP_DOMINANCE`, and the same limit.** Every number here is taken over ALL
molecules of an endpoint, test labels included. That is allowed because the axis only describes and
orders endpoints -- nothing is fitted, selected or gated on it. It may not be used to choose an
auxiliary task; the train-fold quantity for that is `measure.design.target_stats`.

**It refuses to run on a different axis.** Before writing anything it checks that its own `|r|`
column reproduces `CLOGP_DOMINANCE` for cLogP and `results/descriptor_dominance.json` for the other
seven descriptors. If the molecules, the curation or a descriptor definition has moved, the new
columns would describe a different dataset from the one the paper's x-axis does.

No model, no GPU: a property of the data alone. ~10 minutes on 32 cores at the default 1000
permutations. Run: `uv run python scripts/dependence_axis.py` (`--quick` for 100 while iterating),
then `--report` to print the gain analysis of `docs/25` section 3 from the written file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from descriptor_axis import CANDIDATES  # noqa: E402

from auxalign.auxtasks import registry  # noqa: E402
from auxalign.data.featurize import murcko_scaffolds  # noqa: E402
from auxalign.data.loaders import load_endpoint  # noqa: E402
from auxalign.data.paper_folds import PAPER_CURATION, PAPER_ENDPOINTS, sha_of_smiles  # noqa: E402
from auxalign.figures import CLOGP_DOMINANCE  # noqa: E402
from auxalign.stats.dependence import MEASURES, dependence_row, is_discrete  # noqa: E402

OUT = REPO / "results/dependence_axis.json"
AXIS = REPO / "results/descriptor_dominance.json"
TOL = 1e-4  # CLOGP_DOMINANCE is float64 RDKit; task targets are float32-standardized


GRID = REPO / "results/paper_descriptors_numbers.json"


def report(path: Path) -> int:
    """Does dependence a line cannot see predict the TTT gain? Every number of `docs/25` section 3.

    Joins the written axis to the gains `paper_descriptor_results.py` already computed for the 72
    (endpoint, descriptor) cells -- nothing is re-measured. Intervals resample the nine ENDPOINTS,
    not the cells: eight cells share one endpoint's label, molecules and trained-model seeds.
    """
    from scipy.stats import rankdata, spearmanr

    dep = json.loads(path.read_text())["rows"]
    grid = json.loads(GRID.read_text())["grid"]
    cells = [(e, a) for e in dep for a in dep[e] if f"{e}|{a}" in grid]
    col = {m: np.array([dep[e][a][m] for e, a in cells]) for m in (*MEASURES, "excess")}
    gain = np.array([grid[f"{e}|{a}"]["gain"] for e, a in cells])

    def partial(x, y, z):
        rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
        return float(np.corrcoef(rx - np.polyval(np.polyfit(rz, rx, 1), rz),
                                 ry - np.polyval(np.polyfit(rz, ry, 1), rz))[0, 1])  # fmt: skip

    stats = {f"gain~{m}": lambda i, m=m: spearmanr(col[m][i], gain[i]).statistic for m in MEASURES}
    for m in ("eta_cv", "info_corr"):
        stats[f"(gain~pearson) - (gain~{m})"] = lambda i, m=m: (
            spearmanr(col["pearson"][i], gain[i]).statistic
            - spearmanr(col[m][i], gain[i]).statistic
        )
        stats[f"partial gain~{m} | pearson"] = lambda i, m=m: partial(
            col[m][i], gain[i], col["pearson"][i]
        )
        stats[f"partial gain~pearson | {m}"] = lambda i, m=m: partial(
            col["pearson"][i], gain[i], col[m][i]
        )
    stats["partial gain~excess | pearson"] = lambda i: partial(
        col["excess"][i], gain[i], col["pearson"][i]
    )
    eps = sorted({e for e, _ in cells})
    rows_of = {e: np.array([k for k, (ee, _) in enumerate(cells) if ee == e]) for e in eps}
    rng = np.random.default_rng(42)
    draws = [np.concatenate([rows_of[e] for e in rng.choice(eps, len(eps))]) for _ in range(5000)]
    every = np.arange(len(cells))
    print(f"{len(cells)} cells, {len(eps)} endpoints; 95% CI resamples endpoints (5000 draws)")
    for name, fn in stats.items():
        lo, hi = np.percentile([fn(i) for i in draws], [2.5, 97.5])
        print(f"  {name:38s} {fn(every):+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    low = [(e, a) for e, a in cells if dep[e][a]["pearson"] < 0.1]
    print(f"\n{len(low)} cells with |r| < 0.1, by eta_cv:")
    for e, a in sorted(low, key=lambda k: -dep[k[0]][k[1]]["eta_cv"]):
        d, g = dep[e][a], grid[f"{e}|{a}"]
        print(
            f"  {e:20s} {a:9s} |r|={d['pearson']:.3f} eta={d['eta_cv']:.3f} "
            f"excess={d['excess']:+.3f} (z={d['excess_z']:+.1f}) info={d['info_corr']:.3f} "
            f"(null95 {d['info_corr_null_q95']:.3f})  gain={g['gain']:+.2f} "
            f"[{g['lo']:+.2f}, {g['hi']:+.2f}]"
        )
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true", help="100 permutations, for iterating")
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=32)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--report", action="store_true", help="print docs/25 section 3 from --out")
    a = p.parse_args()
    if a.report:
        return report(Path(a.out))
    n_perm = 100 if a.quick else a.n_perm
    axis = json.loads(AXIS.read_text())["dominance"]

    rows: dict[str, dict[str, dict]] = {}
    digests: dict[str, str] = {}
    for endpoint in PAPER_ENDPOINTS:
        # `random`/seed 0 only decides the row order; the statistics are over every molecule, and
        # all five measures are invariant to the affine train-fold standardization of `ep.y`.
        ep = load_endpoint(
            endpoint, split="random", seed=0, curation=PAPER_CURATION, annotate=False
        )
        y = np.asarray(ep.y, dtype=np.float64).ravel()
        groups = np.asarray(murcko_scaffolds(ep.smiles), dtype=object)
        digests[endpoint] = sha_of_smiles(ep.smiles)
        rows[endpoint] = {}
        for name in CANDIDATES:
            t0 = time.time()
            x = np.asarray(registry.get(name).fit(ep).targets, dtype=np.float64).ravel()
            row = dependence_row(x, y, groups, n_perm=n_perm, n_jobs=a.jobs)
            row["x_discrete"] = bool(is_discrete(x[np.isfinite(x)]))
            want = CLOGP_DOMINANCE[endpoint] if name == "clogp" else axis[endpoint][name]
            tol = 6e-4 if name == "clogp" else TOL  # the pinned dict is rounded to 3 dp
            if abs(row["pearson"] - want) > tol:
                raise AssertionError(
                    f"{endpoint}/{name}: |r| here is {row['pearson']:.6f} but the paper's axis "
                    f"says {want:.6f}; the molecule set or the descriptor has moved"
                )
            rows[endpoint][name] = {
                k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()
            }
            r = rows[endpoint][name]
            print(
                f"  {endpoint:20s} {name:9s} n={r['n']:5d} |r|={r['pearson']:.3f} "
                f"rho={r['spearman']:.3f} lin={r['lin_cv']:.3f} eta={r['eta_cv']:.3f} "
                f"info={r['info_corr']:.3f} (null95 {r['info_corr_null_q95']:.3f}, "
                f"p={r['info_corr_null_p']:.4f})  excess={r['excess']:+.3f} "
                f"z={r['excess_z']:+.1f}  [{time.time() - t0:.0f}s]",
                flush=True,
            )

    out = {
        "meta": {
            "curation": PAPER_CURATION,
            "n_perm": n_perm,
            "molecules": "all molecules of each endpoint (descriptive axis; reads test labels)",
            "groups": "Murcko scaffold",
            "smiles_sha": digests,
        },
        "rows": rows,
    }
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
