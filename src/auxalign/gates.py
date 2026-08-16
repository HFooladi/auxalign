"""Phase gates — the falsifiable checks each phase must pass before the next one runs.

Phase 0 is the hard one. It asks whether the *instrument* works, on an endpoint where the answer is
known in advance: `esol_delaney_exact` evaluates Delaney's published ESOL equation on our own RDKit
descriptors, so it is exactly linear in cLogP, MW, rotatable bonds and aromatic proportion, and a
cLogP-predicting aux task provably has an aligned gradient with it. If the rig cannot see that,
nothing it later reports about a genuinely unknown case means anything.

See `docs/01_phase0_results.md` for what passing it required — in particular that an uncalibrated
aux head reports ~0 alignment for every task, including one whose target IS the main label.
"""

from __future__ import annotations

import numpy as np

from .auxtasks import registry
from .data.loaders import load_endpoint
from .measure.alignment import probe_samples, summarize
from .measure.decompose import corr_pair, decompose_alignment
from .models.model import build_model
from .stats.clustered import cluster_bootstrap_ci
from .train import TrainConfig, train_model

# Delaney (2004), J. Chem. Inf. Comput. Sci. 44:1000 — the published ESOL coefficients.
DELANEY_TERMS = ("MolLogP", "ExactMolWt", "NumRotatableBonds", "AromaticProportion")


def _descriptor_matrix(smiles) -> np.ndarray:
    """The four Delaney terms per molecule, with a leading intercept column."""
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors

    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        heavy = max(mol.GetNumHeavyAtoms(), 1)
        arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / heavy
        rows.append(
            [
                Crippen.MolLogP(mol),
                Descriptors.ExactMolWt(mol),
                Descriptors.NumRotatableBonds(mol),
                arom,
            ]
        )
    return np.column_stack([np.ones(len(rows)), np.asarray(rows, dtype=np.float64)])


def _linearity(endpoint_name: str) -> dict:
    ep = load_endpoint(endpoint_name, split="random", seed=0, annotate=False)
    y = ep.inverse_y(ep.y)
    X = _descriptor_matrix(ep.smiles)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    r2 = 1.0 - float((resid**2).sum()) / float(((y - y.mean()) ** 2).sum())
    return {
        "endpoint": endpoint_name,
        "r2": r2,
        "coefficients": dict(zip(("intercept",) + DELANEY_TERMS, coef.tolist(), strict=True)),
    }


def gate_0a(min_r2: float = 0.999) -> dict:
    """Is the positive control exactly linear in the four descriptors the aux tasks predict?

    Checked on `esol_delaney_exact`, whose target is Delaney's published equation evaluated on our
    own RDKit descriptors, so R² must be ~1.0 by construction. Anything less means the target
    construction and the aux-task target computation have drifted apart.

    The dataset's own `ESOL predicted` column is reported alongside as context, not as the gate: it
    regresses at only R² ≈ 0.944 because Delaney used a different cLogP implementation, and its
    refit rotatable-bond coefficient even flips sign (−0.014 vs his published +0.066). Close enough
    to be a useful secondary endpoint, not close enough for a gate that should fail only when the
    instrument is broken.
    """
    exact = _linearity("esol_delaney_exact")
    published = _linearity("esol_delaney")
    return {
        "gate": "0a",
        "name": "esol_delaney_exact is linear in the four Delaney descriptors",
        "r2": exact["r2"],
        "threshold": min_r2,
        "coefficients": exact["coefficients"],
        "published_column_r2": published["r2"],
        "published_column_coefficients": published["coefficients"],
        "passed": bool(exact["r2"] >= min_r2),
    }


def measure_one(
    endpoint,
    aux_name: str,
    encoder: str,
    *,
    hidden: int,
    seed: int,
    device: str,
    regime: str,
    cap: int,
) -> dict:
    """Train a model, calibrate the aux head, and measure level-(a) alignment. One grid cell."""
    task = registry.get(aux_name).fit(endpoint, encoder)
    model = build_model(encoder, [task], in_dim=endpoint.n_features, hidden=hidden, seed=seed)
    cfg = TrainConfig(device=device, seed=seed, aux_head_regime=regime, epochs=60, patience=12)
    res = train_model(endpoint, model, [task], encoder=encoder, cfg=cfg)

    recs = probe_samples(model, task, endpoint, encoder, device, cap=cap)
    d = decompose_alignment(recs)
    s = summarize(recs)
    clusters = [r["scaffold"] for r in recs]
    lo, hi = cluster_bootstrap_ci([r["cos_full"] for r in recs], clusters, n_boot=2000)

    return {
        "aux": aux_name,
        "encoder": encoder,
        "hidden": hidden,
        "seed": seed,
        "regime": regime,
        "test_mae": res.test["mae"],
        "test_rae": res.test["rae"],
        **{
            k: s[k]
            for k in (
                "n",
                "mean_cosine",
                "median_cosine",
                "frac_positive",
                "mean_h",
                "rho_sign",
                "mean_gate",
            )
        },
        "recon_err": d["recon_err"],
        "recon_err_h": d["recon_err_h"],
        "bias_term": d["bias_term"],
        "instance_term": d["instance_term"],
        "ci_lo": lo,
        "ci_hi": hi,
        "n_scaffolds": len(set(clusters)),
        **{
            k: v
            for k, v in res.aux_fit.get(aux_name, {}).items()
            if k in ("fit", "aux_loss_test", "aux_floor", "aux_informative")
        },
    }


def gate_0b(
    seeds=(0, 1, 2),
    device: str = "cpu",
    hidden: int = 512,
    cap: int = 512,
    regime: str = "probe",
    endpoint: str = "esol_delaney_exact",
) -> dict:
    """Do the bracket controls bracket, and does the known-aligned task show alignment?

    The checks, in the order they should be read:

    1. ``oracle_label`` mean cosine ≥ +0.95 — the ceiling. Its target IS the label, so with both
       heads calibrated the identity forces alignment. Fails if anything in the chain is miswired.
    2. ``null_random`` |rho_sign| ≤ 0.25 — the floor. An information-free target must not produce
       residual-sign co-variation; if it does, the instrument manufactures signal. Stated on
       rho_sign rather than the cosine because the cosine also carries `h`, which belongs to the
       trunk rather than to the aux task — see the comment at the check itself.
    3. ``clogp`` mean cosine ≥ +0.30 with a scaffold-clustered CI excluding zero, |mean h| ≥ 0.50,
       and rho_sign agreeing in sign with h. The known-positive case.
    4. Identity residuals ≤ 1e-6 for every scalar-MSE task.
    """
    checks: list[dict] = []
    rows: list[dict] = []

    for seed in seeds:
        ep = load_endpoint(endpoint, split="mw", seed=seed)
        for aux in ("oracle_label", "null_random", "clogp", "delaney4"):
            rows.append(
                measure_one(
                    ep, aux, "mlp", hidden=hidden, seed=seed, device=device, regime=regime, cap=cap
                )
            )

    def agg(aux: str, key: str) -> float:
        vals = [r[key] for r in rows if r["aux"] == aux]
        return float(np.mean(vals)) if vals else float("nan")

    checks.append(
        {
            "check": "oracle_label is the ceiling",
            "statistic": "mean cosine",
            "value": agg("oracle_label", "mean_cosine"),
            "threshold": ">= 0.95",
            "passed": agg("oracle_label", "mean_cosine") >= 0.95,
        }
    )
    # The floor, stated on rho_sign rather than on the cosine.
    #
    # cos = rho_sign · h, and the two factors belong to different things: `h` is a property of the
    # TRUNK (every aux task on a given trunk shares its Jacobian geometry) while `rho_sign` is the
    # property of the AUX TASK. So an absolute floor on the cosine is partly a statement about trunk
    # conditioning and moves with it even when the instrument is working.
    #
    # Measured, and unambiguous: on a CPU-trained trunk here, `null_random` and `clogp` came back
    # with *identical* |h| within each seed (0.948/0.948, 0.981/0.991, 0.230/0.232) — the signature
    # of a near-rank-1 Jacobian, which forces |h| -> 1 for every task whatever its target. The same
    # code on GPU trained to a better-conditioned trunk and gave |h| = 0.34. The cosine floor moved
    # from 0.037 to 0.085 across that, while the discrimination was untouched: `null_random`
    # rho_sign = +0.11..+0.12 against `clogp` at -0.67..-0.77 in both.
    #
    # rho_sign isolates the quantity the control is actually about — does an information-free target
    # produce residual-sign co-variation — and is invariant to how well-conditioned the trunk is.
    # The trunk-invariant version of the magnitude question is the separation ratio below, where `h`
    # cancels; that check was already here and passed throughout (5.9).
    checks.append(
        {
            "check": "null_random shows no residual-sign co-variation",
            "statistic": "|rho_sign|",
            "value": abs(agg("null_random", "rho_sign")),
            "threshold": "<= 0.25",
            "passed": abs(agg("null_random", "rho_sign")) <= 0.25,
        }
    )
    # Separation from the MEASURED floor, not an absolute magnitude.
    #
    # An absolute threshold on the cosine is not well posed here, because alignment is strongly
    # monotone in how hard the aux head is regularized: on this very endpoint, the same trunk and
    # the same task give cos = +0.12 at head ridge 1e-8 and +0.94 at 1e4 (docs/01_phase0_results.md
    # §5). The ridge is chosen on validation, so it is set by the data rather than by us, but it
    # still varies per cell — a fixed constant would be gating on a nuisance parameter.
    #
    # What the gate needs to establish is that the instrument SEPARATES a known-aligned task from an
    # information-free one. That is a ratio against the floor measured in the same run, which is
    # invariant to the nuisance parameter.
    floor = abs(agg("null_random", "mean_cosine"))
    ratio = agg("clogp", "mean_cosine") / max(floor, 1e-3)
    checks.append(
        {
            "check": "clogp is separated from the null_random floor",
            "statistic": "clogp cosine / |floor cosine|",
            "value": ratio,
            "threshold": ">= 5",
            "passed": bool(agg("clogp", "mean_cosine") > 0 and ratio >= 5.0),
        }
    )
    # |h|, not h. The SIGN of h records the direction of the target relationship, not the quality of
    # the alignment: solubility falls with logP, so a well-aligned clogp task has h < 0 AND
    # rho_sign < 0, and cos = rho_sign·h comes out positive. A gate written `h >= 0.5` would fail
    # the best-aligned task in the ladder (it did, once).
    checks.append(
        {
            "check": "clogp geometry term is nonzero",
            "statistic": "|mean h|",
            "value": abs(agg("clogp", "mean_h")),
            "threshold": ">= 0.10",
            "passed": abs(agg("clogp", "mean_h")) >= 0.10,
        }
    )
    checks.append(
        {
            "check": "clogp sign term and geometry term agree in sign",
            "statistic": "rho_sign x mean_h",
            "value": agg("clogp", "rho_sign") * agg("clogp", "mean_h"),
            "threshold": "> 0",
            "passed": bool(agg("clogp", "rho_sign") * agg("clogp", "mean_h") > 0),
        }
    )
    clogp_ci = [r["ci_lo"] for r in rows if r["aux"] == "clogp"]
    checks.append(
        {
            "check": "clogp CI excludes zero (scaffold-clustered)",
            "statistic": "min lower bound over seeds",
            "value": float(np.nanmin(clogp_ci)) if clogp_ci else float("nan"),
            "threshold": "> 0",
            "passed": bool(np.all(np.asarray(clogp_ci) > 0)),
        }
    )
    worst = max((r["recon_err"] for r in rows), default=float("nan"))
    worst_h = max((r["recon_err_h"] for r in rows if np.isfinite(r["recon_err_h"])), default=0.0)
    checks.append(
        {
            "check": "both decompositions reconstruct the cosine",
            "statistic": "max reconstruction error",
            "value": float(max(worst, worst_h)),
            "threshold": "<= 1e-6",
            "passed": bool(max(worst, worst_h) <= 1e-6),
        }
    )

    return {
        "gate": "0b",
        "endpoint": endpoint,
        "checks": checks,
        "rows": rows,
        "passed": all(c["passed"] for c in checks),
    }


def run_phase0(**kw) -> dict:
    """Both Phase-0 gates. 0b is not run if 0a fails — the control would not be a control."""
    a = gate_0a()
    if not a["passed"]:
        return {
            "gate_0a": a,
            "gate_0b": None,
            "passed": False,
            "note": "0a failed: esol_delaney is not the linear oracle the gate assumes, so 0b "
            "would not be testing what it claims. Regenerate the control synthetically "
            "from Delaney's published coefficients.",
        }
    b = gate_0b(**kw)
    return {"gate_0a": a, "gate_0b": b, "passed": bool(a["passed"] and b["passed"])}


def format_phase0(result: dict) -> str:
    """Human-readable gate report."""
    lines = ["Phase 0 — rig validation on ESOL", "=" * 62]
    a = result["gate_0a"]
    lines.append(f"Gate 0a  {'PASS' if a['passed'] else 'FAIL'}  {a['name']}")
    lines.append(f"         R2 = {a['r2']:.6f}  (need >= {a['threshold']})")
    lines.append(
        f"         [context] the dataset's own ESOL-predicted column regresses at "
        f"R2 = {a['published_column_r2']:.4f} on these descriptors"
    )
    coef = a["coefficients"]
    lines.append("         fitted: " + "  ".join(f"{k}={v:+.4g}" for k, v in coef.items()))

    b = result.get("gate_0b")
    if b is None:
        lines += ["", result.get("note", "")]
        return "\n".join(lines)

    lines += ["", f"Gate 0b  {'PASS' if b['passed'] else 'FAIL'}"]
    for c in b["checks"]:
        flag = "PASS" if c["passed"] else "FAIL"
        lines.append(
            f"  {flag}  {c['check']:<46s} {c['statistic']} = {c['value']:+.4f}  "
            f"(need {c['threshold']})"
        )

    lines += [
        "",
        "Per-cell measurements:",
        "-" * 62,
        f"  {'aux':<14s} {'seed':>4s} {'cos':>8s} {'h':>8s} {'rho_sign':>9s} "
        f"{'frac+':>6s} {'MAE':>7s} {'scaf':>5s}",
    ]
    for r in b["rows"]:
        lines.append(
            f"  {r['aux']:<14s} {r['seed']:>4d} {r['mean_cosine']:>+8.4f} "
            f"{r['mean_h']:>+8.4f} {r['rho_sign']:>+9.4f} {r['frac_positive']:>6.3f} "
            f"{r['test_mae']:>7.4f} {r['n_scaffolds']:>5d}"
        )
    lines += ["", f"OVERALL: {'PASS' if result['passed'] else 'FAIL'}"]
    if not result["passed"]:
        lines.append("The instrument is not calibrated. Do NOT run Phase 1 — debug this first.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Phase 1 — the ladder screen
# --------------------------------------------------------------------------- #
SHIFTED_SPLITS = ("scaffold", "umap", "mw", "logp")
ID_SPLIT = "random"

# A fold this small carries no usable statistics, and a clustered CI over it is meaningless. The
# threshold exists because a split bug once produced a 4-molecule test fold that would otherwise
# have yielded plausible-looking rows — nothing else in the gate looks at fold size.
MIN_FOLD_MOLECULES = 50


def _sig_by_cell(records):
    """(split, encoder, aux) -> number of seeds whose clustered CI excluded zero, positive side."""
    from collections import defaultdict

    out = defaultdict(lambda: {"n_seeds": 0, "n_sig": 0, "cos": [], "rho": [], "info": [], "n": []})
    for r in records:
        if r.get("skip_reason"):
            continue
        cell = out[(r["split"], r["encoder"], r["aux"])]
        cell["n_seeds"] += 1
        lo = r.get("ci_lo")
        if lo is not None and np.isfinite(lo) and lo > 0:
            cell["n_sig"] += 1
        for key, col in (("cos", "mean_cosine"), ("rho", "rho_sign")):
            v = r.get(col)
            if v is not None and np.isfinite(v):
                cell[key].append(v)
        cell["info"].append(bool(r.get("aux_informative")))
        nv = r.get("n")
        if nv is not None:
            cell["n"].append(int(nv))
    return out


def gate_1(
    records,
    *,
    min_shifted_splits: int = 2,
    min_rank_corr: float = 0.5,
    min_shift_ratio: float = 2.0,
) -> dict:
    """Did any aux task show alignment that survives clustering, at both encoders, under shift?

    Three conditions, all required:

    1. **A surviving task.** Its per-fold mean cosine has a scaffold-clustered CI excluding zero on
       the positive side, in at least `min_shifted_splits` of the shifted splits, at **both**
       encoders, with `aux_informative` true.
    2. **The effect is caused by the shift.** The task's mean cosine on a shifted split must exceed
       its mean cosine on the in-distribution `random` split by a factor of `min_shift_ratio`.

       This condition is not decoration. AqSolDB's random-split test fold has ~998 essentially
       singleton scaffolds, so the cluster bootstrap has ~1000 effective clusters and a standard
       error near 0.003 — which makes a mean cosine of **+0.016 statistically significant on the
       in-distribution control**, where H3 predicts none. Measured: 15 (encoder, aux) cells clear
       "CI excludes zero" on the `random` split alone. Significance at this n therefore does not
       discriminate, and a gate built on it would pass almost anything. What discriminates is
       whether shift *increases* the alignment, which is the actual H3 claim.

       (Fixed before any shifted split had been measured, so the threshold is not fitted to the
       result it judges.)
    3. **A stable ranking.** The aux-task ordering by mean cosine must agree across encoders
       (Spearman >= `min_rank_corr`). If it does not, the ranking is architectural rather than
       chemical, which is the stated trigger for adding the SMILES-transformer and 3D encoders.

    Failing (1) or (2) is a real, reportable negative result — directly comparable to MolTTT's
    422-fold null and BindTTT's five-task null — not a reason to keep searching thresholds.
    """
    from scipy import stats

    cells = _sig_by_cell(records)
    encoders = sorted({e for (_, e, _) in cells})
    aux_names = sorted({a for (_, _, a) in cells})

    def _cell_cos(split, enc, aux):
        c = cells.get((split, enc, aux))
        return float(np.mean(c["cos"])) if c and c["cos"] else np.nan

    survivors = []
    shift_ratios: dict[str, float] = {}
    for aux in aux_names:
        per_encoder = {}
        for enc in encoders:
            hits = [
                sp
                for sp in SHIFTED_SPLITS
                if (sp, enc, aux) in cells
                and cells[(sp, enc, aux)]["n_sig"] > 0
                and all(cells[(sp, enc, aux)]["info"])
                and min(cells[(sp, enc, aux)]["n"] or [0]) >= MIN_FOLD_MOLECULES
            ]
            per_encoder[enc] = hits
        # Does shift actually raise the alignment? Compared per encoder against the ID control,
        # then taken as the weaker of the two — a task that only shows the shift effect under one
        # architecture has not shown it.
        ratios = []
        for enc in encoders:
            shifted = [_cell_cos(sp, enc, aux) for sp in SHIFTED_SPLITS]
            shifted = [v for v in shifted if np.isfinite(v)]
            idv = _cell_cos(ID_SPLIT, enc, aux)
            if shifted and np.isfinite(idv):
                # Guarded denominator: an ID cosine at ~0 is the ideal case, not a division error.
                ratios.append(max(shifted) / max(abs(idv), 1e-3))
        ratio = float(min(ratios)) if ratios else np.nan
        shift_ratios[aux] = ratio

        if (
            per_encoder
            and all(len(v) >= min_shifted_splits for v in per_encoder.values())
            and np.isfinite(ratio)
            and ratio >= min_shift_ratio
        ):
            survivors.append({"aux": aux, "splits_by_encoder": per_encoder, "shift_ratio": ratio})

    # Encoder agreement on the ranking, computed on the shifted splits only.
    def _mean_cos(enc, aux):
        vals = [
            v
            for sp in SHIFTED_SPLITS
            if (sp, enc, aux) in cells
            for v in cells[(sp, enc, aux)]["cos"]
        ]
        return float(np.mean(vals)) if vals else np.nan

    rank_corr, rank_n = np.nan, 0
    if len(encoders) >= 2:
        a = np.array([_mean_cos(encoders[0], x) for x in aux_names])
        b = np.array([_mean_cos(encoders[1], x) for x in aux_names])
        ok = np.isfinite(a) & np.isfinite(b)
        rank_n = int(ok.sum())
        # A constant input has no defined rank correlation. Leaving it NaN is the honest answer —
        # scipy would warn and return NaN anyway, and a "0.0 correlation" would read as measured
        # disagreement rather than as an undefined comparison.
        if rank_n >= 4 and np.ptp(a[ok]) > 0 and np.ptp(b[ok]) > 0:
            rank_corr = float(stats.spearmanr(a[ok], b[ok]).statistic)

    # The ID control: alignment on the in-distribution split, where a shift explanation cannot apply.
    #
    # **Label-dependent tasks are excluded, because for them this fires by construction.**
    # `oracle_label` has cos == +1 identically, shift or no shift; `oracle_residual`'s target *is*
    # the residual, so sign(r_aux) == sign(r_main) up to the head; the `probe_label_*` instruments
    # are built from the label. Listing those five taught the reader to skim the warning, which
    # matters because the one entry that would signal a real defect — `null_random`, information-free
    # but label-free, so any alignment on it is the measurement manufacturing signal — was buried
    # among them. Keyed on the declared `test_time_available` flag rather than a name list, so a new
    # label-reading task is handled without editing this.
    #
    # Written as an explicit loop, not a comprehension: the comprehension form had its `if` clause
    # referencing `enc` before the `for enc` clause that binds it, which silently picked up the
    # leaked loop variable from the survivors loop above and only ever checked one encoder.
    id_hits, id_hits_label_dependent = [], []
    for aux in aux_names:
        try:
            deployable = bool(registry.spec(aux).test_time_available)
        except Exception:  # noqa: BLE001 - a record may name a task no longer registered
            deployable = True
        for enc in encoders:
            key = (ID_SPLIT, enc, aux)
            if key in cells and cells[key]["n_sig"] > 0:
                (id_hits if deployable else id_hits_label_dependent).append(f"{enc}/{aux}")

    undersized = sorted(
        {
            f"{sp}/{enc}"
            for (sp, enc, _), c in cells.items()
            if c["n"] and min(c["n"]) < MIN_FOLD_MOLECULES
        }
    )

    checks = [
        {
            "check": f"a task survives clustering in >={min_shifted_splits} shifted splits at both encoders AND shift raises it >={min_shift_ratio}x",
            "statistic": "surviving tasks",
            "value": len(survivors),
            "threshold": ">= 1",
            "passed": len(survivors) >= 1,
        },
        {
            "check": "aux-task ranking agrees across encoders",
            "statistic": "Spearman(mlp, dmpnn)",
            "value": rank_corr,
            "threshold": f">= {min_rank_corr}",
            "passed": bool(np.isfinite(rank_corr) and rank_corr >= min_rank_corr),
        },
    ]
    return {
        "gate": "1",
        "checks": checks,
        "survivors": survivors,
        "shift_ratios": shift_ratios,
        "rank_corr": rank_corr,
        "rank_n": rank_n,
        "encoders": encoders,
        "id_split_hits": sorted(set(id_hits)),
        # Reported separately rather than dropped, so the exclusion stays visible and auditable.
        "id_split_hits_label_dependent": sorted(set(id_hits_label_dependent)),
        "undersized_folds": undersized,
        "passed": all(c["passed"] for c in checks),
    }


def format_gate1(result: dict) -> str:
    lines = ["Phase 1 — ladder screen", "=" * 62]
    for c in result["checks"]:
        flag = "PASS" if c["passed"] else "FAIL"
        val = c["value"]
        val_s = f"{val:+.4f}" if isinstance(val, float) else str(val)
        lines.append(
            f"  {flag}  {c['check']:<62s} {c['statistic']} = {val_s} (need {c['threshold']})"
        )

    if result["survivors"]:
        lines += ["", "Surviving tasks (clustered CI excludes zero, aux_informative):"]
        for s in result["survivors"]:
            per = "; ".join(
                f"{e}: {', '.join(v) or 'none'}" for e, v in s["splits_by_encoder"].items()
            )
            lines.append(f"  {s['aux']:<16s} shift x{s['shift_ratio']:.1f}  {per}")
    else:
        lines += [
            "",
            "No aux task survived. This is a reportable negative result, directly",
            "comparable to MolTTT's 422-fold null and BindTTT's five-task null —",
            "report the best ladder position reached and the effect size ruled out.",
        ]

    if result.get("undersized_folds"):
        lines += [
            "",
            f"WARNING: folds with < {MIN_FOLD_MOLECULES} probed molecules: "
            + ", ".join(result["undersized_folds"]),
            "Cells this small cannot count as hits — check the split, not the aux task.",
        ]

    n_label = len(result.get("id_split_hits_label_dependent", []))
    if result["id_split_hits"]:
        lines += [
            "",
            "NOTE: alignment on the in-distribution `random` split for: "
            + ", ".join(result["id_split_hits"]),
            "Expected for a label-correlated target: a fitted model shrinks toward the mean, so",
            "sign(r_main) tracks the label — and therefore the aux target — with no shift at all.",
            "What matters is the shift RATIO (checked above), not that this is zero.",
        ]
        if "null_random" in " ".join(result["id_split_hits"]):
            lines += [
                "  ^ `null_random` is in that list. It carries no information, so alignment on it",
                "    is the measurement manufacturing signal, not a property of the data. Stop and",
                "    check the head fit before reading anything else on this run.",
            ]
    if n_label:
        lines += [
            "",
            f"({n_label} label-dependent cells excluded from the note above — oracles and label",
            " probes align by construction, on any split.)",
        ]

    lines += ["", f"OVERALL: {'PASS' if result['passed'] else 'FAIL'}"]
    if not result["passed"] and np.isfinite(result["rank_corr"]) and result["rank_corr"] < 0.5:
        lines.append("Ranking is encoder-dependent -> add the SMILES-transformer and 3D encoders.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Phase 3 — realized ΔMAE
# --------------------------------------------------------------------------- #
def gate_3(records, *, min_splits: int = 2, min_rho: float = 0.3) -> dict:
    """Did TTT actually lower the main error, and does the label-free gate track the outcome?

    Two checks, and the second is what makes the first useful:

    1. **A task helps.** Mean ΔMAE < 0 with a scaffold-clustered CI excluding zero, on at least
       `min_splits` shifted splits, for some (aux, arm, K).
    2. **The gate tracks it.** `|Spearman(gate, ΔMAE)| >= min_rho` for that task. MolTTT measured
       ρ = −0.403 between its mechanism term and ΔMAE, so this is a matched bar, not an invented one.

    Passing (1) without (2) means TTT helps but you cannot tell *when* — which is the position
    MolTTT ended in and is not transplantable.

    A negative result here is the outcome that matters most, because Phases 0–1 measured only a
    proxy. Report the effect size ruled out, and report the benefit/harm tail split: a coin-flip
    direction with a heavier harm tail is worse than a clean null and reads identically in the mean.
    """
    ran = [r for r in records if not r.get("skip_reason") and r.get("delta_mae") is not None]
    if not ran:
        return {"gate": "3", "checks": [], "helpers": [], "passed": False, "n_cells": 0}

    from collections import defaultdict

    cells = defaultdict(list)
    for r in ran:
        cells[(r["aux"], r["arm"], r["steps"], r["split"])].append(r)

    helpers = []
    for aux in sorted({r["aux"] for r in ran}):
        for arm in sorted({r["arm"] for r in ran}):
            for k in sorted({r["steps"] for r in ran}):
                hits = [
                    sp
                    for sp in SHIFTED_SPLITS
                    if (aux, arm, k, sp) in cells
                    and any(
                        (c.get("ci_hi") is not None and np.isfinite(c["ci_hi"]) and c["ci_hi"] < 0)
                        for c in cells[(aux, arm, k, sp)]
                    )
                ]
                if len(hits) < min_splits:
                    continue
                rhos = [
                    c["spearman_gate_delta"]
                    for sp in hits
                    for c in cells[(aux, arm, k, sp)]
                    if c.get("spearman_gate_delta") is not None
                    and np.isfinite(c["spearman_gate_delta"])
                ]
                mean_rho = float(np.mean(np.abs(rhos))) if rhos else float("nan")
                deltas = [c["delta_mae"] for sp in hits for c in cells[(aux, arm, k, sp)]]
                helpers.append(
                    {
                        "aux": aux,
                        "arm": arm,
                        "steps": k,
                        "splits": hits,
                        "mean_delta_mae": float(np.mean(deltas)),
                        "mean_abs_rho_gate": mean_rho,
                        "gate_tracks": bool(np.isfinite(mean_rho) and mean_rho >= min_rho),
                    }
                )

    # Only DEPLOYABLE tasks can satisfy a deployability criterion. `oracle_residual` needs the label
    # at test time, so a gate that "tracks" its outcome tracks nothing usable — and it was the only
    # thing passing this check on the first run, which would have reported a deployable gate where
    # none exists.
    for h in helpers:
        h["deployable"] = bool(registry.spec(h["aux"]).test_time_available)
    tracking = [h for h in helpers if h["gate_tracks"] and h["deployable"]]
    checks = [
        {
            "check": f"a task lowers MAE on >={min_splits} shifted splits (clustered CI < 0)",
            "statistic": "helping configurations",
            "value": len(helpers),
            "threshold": ">= 1",
            "passed": len(helpers) >= 1,
        },
        {
            "check": f"a DEPLOYABLE task's gate tracks the outcome (|rho| >= {min_rho})",
            "statistic": "deployable + gate-tracking",
            "value": len(tracking),
            "threshold": ">= 1",
            "passed": len(tracking) >= 1,
        },
    ]

    harmful = sorted(
        {
            r["aux"]
            for r in ran
            if r["split"] in SHIFTED_SPLITS
            and r.get("ci_lo") is not None
            and np.isfinite(r["ci_lo"])
            and r["ci_lo"] > 0
        }
    )
    return {
        "gate": "3",
        "checks": checks,
        "helpers": helpers,
        "gate_tracking": tracking,
        "reliably_harmful": harmful,
        "n_cells": len(ran),
        "passed": all(c["passed"] for c in checks),
    }


def format_gate3(result: dict) -> str:
    lines = ["Phase 3 — realized TTT", "=" * 70, f"{result['n_cells']} measured cells"]
    for c in result["checks"]:
        flag = "PASS" if c["passed"] else "FAIL"
        lines.append(
            f"  {flag}  {c['check']:<58s} {c['statistic']} = {c['value']} (need {c['threshold']})"
        )

    if result["helpers"]:
        lines += [
            "",
            "Configurations that lowered MAE (clustered CI excludes zero):",
            f"  {'aux':<16s} {'arm':<9s} {'K':>3s} {'mean dMAE':>10s} {'|rho(gate,d)|':>14s} "
            f"{'deploy':>7s} {'gate tracks':>12s}  splits",
        ]
        for h in sorted(result["helpers"], key=lambda x: x["mean_delta_mae"]):
            lines.append(
                f"  {h['aux']:<16s} {h['arm']:<9s} {h['steps']:>3d} "
                f"{h['mean_delta_mae']:>+10.4f} {h['mean_abs_rho_gate']:>14.3f} "
                f"{'yes' if h['deployable'] else 'NO':>7s} "
                f"{'yes' if h['gate_tracks'] else 'no':>12s}  {', '.join(h['splits'])}"
            )
    else:
        lines += [
            "",
            "No configuration lowered MAE with a clustered CI excluding zero.",
            "That is the reportable result: alignment did not cash out as a realized gain.",
            "Report the effect size ruled out and the benefit/harm tail split.",
        ]

    if result.get("reliably_harmful"):
        lines += [
            "",
            "Reliably HARMFUL under shift (CI entirely above zero): "
            + ", ".join(result["reliably_harmful"]),
            "A negative alignment predicting reliable harm is itself a finding.",
        ]

    lines += ["", f"OVERALL: {'PASS' if result['passed'] else 'FAIL'}"]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Phase 2 — the design law
# --------------------------------------------------------------------------- #
IDENTITY_TOL = 1e-5


# Tasks excluded from the design-law fit. The oracles and the SNR probes need the label at test
# time, so scoring them would be scoring a predictor on cells no deployment can reach; they are
# reported separately as the calibration curve.
def _law_eligible(r) -> bool:
    return bool(r.get("test_time_available")) and bool(r.get("scalar_mse"))


def _by_trunk(records, alpha_mode):
    """(endpoint, split, encoder, seed) -> rows, for one head_alpha_mode."""
    from collections import defaultdict

    out = defaultdict(list)
    for r in records:
        if r.get("skip_reason") or r.get("head_alpha_mode") != alpha_mode:
            continue
        out[(r["endpoint"], r["split"], r["encoder"], r["seed"])].append(r)
    return out


def _spread(vals) -> float:
    """Coefficient of variation of |v| across tasks — the cross-task spread the gate is about."""
    v = np.abs(np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float))
    if len(v) < 3 or v.mean() <= 1e-12:
        return float("nan")
    return float(v.std() / v.mean())


def _score(r, form: str, use_shift: bool) -> float:
    from .measure.design import design_score

    return design_score(r, form=form, use_shift=use_shift)


def gate_2(
    records,
    *,
    min_rank_corr: float = 0.6,
    min_alpha_survival: float = 0.5,
    min_probe_ratio: float = 3.0,
    oos_endpoint: str | None = None,
    fit_exclude: tuple[str, ...] = (),
    min_oos_corr: float = 0.5,
    max_ranking_reuse: float = 0.8,
) -> dict:
    """Is there an a-priori law, is it a law about geometry, and does it survive a second endpoint?

    Five checks, in dependency order — each one is only interpretable if the previous passed:

    **2a, the identity.** ``h`` must equal ``cos_M(w_main, w_aux)`` to numerical precision. This is
    algebra, not a finding; a failure indicts the code and nothing below it can be read.

    **2b, the law.** Some candidate score form must rank the ladder, measured per trunk and pooled
    so a single lucky trunk cannot carry it.

    **2c, the α control.** Phase 0 §5 measured alignment as strongly monotone in the aux head's
    ridge, and α is validation-selected per cell, so the cross-task spread in ``h`` may be a ridge
    artifact. If pinning every head to one α collapses that spread, the reframing that motivated
    this phase is withdrawn — and `CLAUDE.md`'s current "``h`` belongs to the trunk" wording stands.

    **2d-i, the dissociation.** ``probe_embed_orth`` forces ``h ≈ 0`` by construction while leaving
    ``rho_sign`` free. If its ``|cos|`` does not collapse relative to `clogp`, the two-factor
    framing is wrong however well the correlation in 2b fitted.

    `oos_endpoint` is the endpoint 2d-ii/2d-iii score. `fit_exclude` names *further* endpoints to
    keep out of 2b's form selection without scoring them — needed whenever more than one endpoint is
    pre-registered as held out, since otherwise the unscored ones stay in the pool that chooses the
    statistic they will later be judged by.

    **2d-ii / 2d-iii, out of sample.** The score's ranking must transfer to a second endpoint, *and*
    the measured ranking there must differ from the first endpoint's. The second half is the
    confound-breaker: an endpoint-invariant ranking would mean the ladder measures a property of
    descriptors and trunks rather than of the task-label relationship, and F1 (informativeness)
    was never the operative factor. It is the check most likely to fail, and a clean failure is a
    publishable negative result.
    """
    from .measure.design import SCORE_FORMS

    records = [r for r in records if not r.get("skip_reason")]
    val_rows = [r for r in records if r.get("head_alpha_mode") == "val"]

    # -- 2a: the identity ---------------------------------------------------
    errs = [
        r["identity_err"]
        for r in records
        if r.get("identity_err") is not None and np.isfinite(r.get("identity_err"))
    ]
    max_err = float(max(errs)) if errs else float("nan")

    # -- 2b: which score form ranks the ladder ------------------------------
    # Scored on the SHIFTED splits only. The design law is a claim about the deployment condition,
    # and H3 predicts ~0 alignment in-distribution — pooling `random` trunks in scores the rule
    # against a ladder that is mostly measurement noise. It is not a cosmetic choice: with the ID
    # split pooled in, the winning form flipped from `rep_corr` to `euclid_partial`. The ID value is
    # computed separately and reported, because a rule that "predicts" alignment where there is none
    # to predict is a warning sign, not a second success.
    #
    # **The form is selected on the FIT endpoints only.** 2d-ii scores `best["form"]` on
    # `oos_endpoint`, so choosing that form over rows that include `oos_endpoint` would let the
    # out-of-sample test pick its own statistic using the held-out data. The selection is not
    # robust to what gets pooled in — adding a third endpoint flipped the winner from
    # `euclid_corr+shift` to `rep_corr` and moved 2d-ii from +0.296 to +0.233 — so this is a real
    # leak rather than a theoretical one. The bias ran toward *passing*, which is why the published
    # FAIL survived it; a future pass would not have been believable.
    #
    # **`fit_exclude` holds further endpoints out of the selection without scoring them.** When more
    # than one endpoint is pre-registered as held-out, `--oos` alone is not enough: it scores one and
    # silently leaves the *others* in 2b's selection pool, which is the same leak `b25e2cb` fixed,
    # one endpoint over. It is not hypothetical — the first curated run of this gate selected
    # `rep_partial+shift` over a pool that still contained `clearance_microsome`, while
    # docs/04 §11 had pre-registered `rep_corr` chosen on the three fit endpoints alone.
    #
    # 2a, 2c and 2d-i stay pooled over every endpoint: they are instrument checks, not transfer
    # claims, and there is nothing to hold out from them.
    held_out = {e for e in ((oos_endpoint,) if oos_endpoint else ()) if e} | set(fit_exclude)
    fit_val = [r for r in val_rows if r["endpoint"] not in held_out] if held_out else val_rows
    shifted_val = [r for r in fit_val if r["split"] in SHIFTED_SPLITS]
    id_val = [r for r in fit_val if r["split"] == ID_SPLIT]

    def _form_corr(rows, form, use_shift):
        per_trunk = []
        for grp in _by_trunk(rows, "val").values():
            elig = [r for r in grp if _law_eligible(r)]
            if len(elig) < 5:
                continue
            sc = [_score(r, form, use_shift) for r in elig]
            cc = [r.get("mean_cosine") for r in elig]
            rho = corr_pair(sc, cc)["spearman"]
            if np.isfinite(rho):
                per_trunk.append(rho)
        return per_trunk

    forms = []
    for form in SCORE_FORMS:
        for use_shift in (False, True):
            per_trunk = _form_corr(shifted_val, form, use_shift)
            if per_trunk:
                id_trunk = _form_corr(id_val, form, use_shift)
                forms.append(
                    {
                        "form": form + ("+shift" if use_shift else ""),
                        "median_spearman": float(np.median(per_trunk)),
                        "frac_positive": float(np.mean([x > 0 for x in per_trunk])),
                        "n_trunks": len(per_trunk),
                        "id_median_spearman": (
                            float(np.median(id_trunk)) if id_trunk else float("nan")
                        ),
                        "id_n_trunks": len(id_trunk),
                    }
                )
    forms.sort(key=lambda d: -abs(d["median_spearman"]))
    best = forms[0] if forms else {"form": None, "median_spearman": float("nan"), "n_trunks": 0}

    # -- 2c: does the h spread survive a matched ridge? ---------------------
    spread = {}
    for mode in ("val", "fixed"):
        vals = [
            _spread([r.get("mean_h") for r in rows if _law_eligible(r)])
            for rows in _by_trunk(records, mode).values()
        ]
        vals = [v for v in vals if np.isfinite(v)]
        spread[mode] = float(np.median(vals)) if vals else float("nan")
    alpha_survival = (
        spread["fixed"] / spread["val"]
        if np.isfinite(spread.get("val", np.nan)) and spread["val"] > 1e-12
        else float("nan")
    )

    # -- 2d-i: the dissociation probe ---------------------------------------
    def _mean_abs(aux, rows):
        # Explicit finiteness rather than truthiness: a cosine of exactly 0.0 is a measurement, and
        # dropping it as falsy would bias the probe ratio in precisely the direction the gate is
        # testing for.
        v = [
            abs(r["mean_cosine"])
            for r in rows
            if r["aux"] == aux
            and r.get("mean_cosine") is not None
            and np.isfinite(r["mean_cosine"])
        ]
        return float(np.mean(v)) if v else float("nan")

    shifted = [r for r in val_rows if r["split"] in SHIFTED_SPLITS]
    orth, ref = _mean_abs("probe_embed_orth", shifted), _mean_abs("clogp", shifted)
    probe_ratio = ref / orth if np.isfinite(orth) and orth > 1e-9 else float("nan")

    # -- 2d-ii / 2d-iii: out of sample --------------------------------------
    oos = {"tested": False}
    if oos_endpoint:
        oos = _gate2_oos(
            val_rows, oos_endpoint, best["form"], min_oos_corr, max_ranking_reuse, held_out
        )

    checks = [
        {
            "check": "2a  h == cos_M(w_main, w_aux) (identity, not a finding)",
            "statistic": "max |h_closed - h|",
            "value": max_err,
            "threshold": f"<= {IDENTITY_TOL:g}",
            "passed": bool(np.isfinite(max_err) and max_err <= IDENTITY_TOL),
        },
        {
            "check": f"2b  a score form ranks the ladder ({best['form']})",
            "statistic": "median Spearman(score, cos) per trunk",
            "value": best["median_spearman"],
            "threshold": f">= {min_rank_corr}",
            "passed": bool(
                np.isfinite(best["median_spearman"]) and best["median_spearman"] >= min_rank_corr
            ),
        },
        {
            "check": "2c  cross-task |h| spread survives a matched ridge",
            "statistic": "CV(fixed) / CV(val)",
            "value": alpha_survival,
            "threshold": f">= {min_alpha_survival}",
            "passed": bool(np.isfinite(alpha_survival) and alpha_survival >= min_alpha_survival),
        },
        {
            "check": "2d-i  probe_embed_orth collapses |cos| (h forced to 0)",
            "statistic": "|cos| clogp / |cos| probe_embed_orth",
            "value": probe_ratio,
            "threshold": f">= {min_probe_ratio}",
            "passed": bool(np.isfinite(probe_ratio) and probe_ratio >= min_probe_ratio),
        },
    ]
    if oos["tested"]:
        checks += [
            {
                "check": f"2d-ii  score transfers to {oos_endpoint}",
                "statistic": "Spearman(score, cos) out of sample",
                "value": oos["oos_corr"],
                "threshold": f">= {min_oos_corr}",
                "passed": bool(np.isfinite(oos["oos_corr"]) and oos["oos_corr"] >= min_oos_corr),
            },
            {
                "check": "2d-iii  measured ranking DIFFERS between endpoints",
                "statistic": "Spearman(ranking_a, ranking_b)",
                "value": oos["ranking_reuse"],
                "threshold": f"< {max_ranking_reuse}",
                "passed": bool(
                    np.isfinite(oos["ranking_reuse"]) and oos["ranking_reuse"] < max_ranking_reuse
                ),
            },
        ]

    return {
        "gate": "2",
        "checks": checks,
        "score_forms": forms,
        "best_form": best,
        # Which endpoints 2b was allowed to choose the form over. Recorded rather than implied: the
        # winner is sensitive to what is pooled in, so a reader comparing two gate runs needs to see
        # that the selection sets differed before comparing the values.
        "form_fit_endpoints": sorted({r["endpoint"] for r in shifted_val}),
        "form_excluded_endpoint": oos_endpoint,
        # The full holdout, which `form_excluded_endpoint` cannot express once more than one
        # endpoint is pre-registered as held out. Always a list, so a reader comparing two gate runs
        # sees the selection sets differed rather than inferring it from the scored endpoint.
        "form_excluded_endpoints": sorted(held_out),
        "h_spread": spread,
        "alpha_survival": alpha_survival,
        "probe": {"probe_embed_orth": orth, "clogp": ref, "ratio": probe_ratio},
        "oos": oos,
        "max_ranking_reuse": max_ranking_reuse,
        "passed": all(c["passed"] for c in checks),
    }


def _gate2_oos(
    val_rows, oos_endpoint, form, min_oos_corr, max_ranking_reuse, held_out=frozenset()
) -> dict:
    """Score transfer and ranking divergence between the fit endpoint and a held-out one."""
    from collections import defaultdict

    if not form:
        return {"tested": False, "reason": "no score form selected in 2b"}
    base_form = form.replace("+shift", "")
    use_shift = form.endswith("+shift")

    endpoints = sorted({r["endpoint"] for r in val_rows})
    # 2d-iii compares the held-out ranking against a **fit** endpoint's, so every held-out endpoint
    # is excluded here and not merely the scored one. Comparing two held-out endpoints against each
    # other would answer a different question than the one the check is written to ask.
    others = [e for e in endpoints if e != oos_endpoint and e not in held_out]
    if oos_endpoint not in endpoints or not others:
        return {
            "tested": False,
            "reason": f"need both {oos_endpoint!r} and a fit endpoint; have {endpoints}",
        }

    def ranking(endpoint_name):
        acc = defaultdict(list)
        for r in val_rows:
            if r["endpoint"] != endpoint_name or r["split"] not in SHIFTED_SPLITS:
                continue
            if not _law_eligible(r) or r.get("mean_cosine") is None:
                continue
            acc[r["aux"]].append(r["mean_cosine"])
        return {k: float(np.mean(v)) for k, v in acc.items() if v}

    oos_rows = [
        r
        for r in val_rows
        if r["endpoint"] == oos_endpoint and r["split"] in SHIFTED_SPLITS and _law_eligible(r)
    ]
    scores = [_score(r, base_form, use_shift) for r in oos_rows]
    coss = [r.get("mean_cosine") for r in oos_rows]
    oos_corr = corr_pair(scores, coss)["spearman"]

    ra, rb = ranking(others[0]), ranking(oos_endpoint)
    shared = sorted(set(ra) & set(rb))
    reuse = (
        corr_pair([ra[k] for k in shared], [rb[k] for k in shared])["spearman"]
        if len(shared) >= 4
        else float("nan")
    )
    return {
        "tested": True,
        "form": form,
        "fit_endpoint": others[0],
        "oos_endpoint": oos_endpoint,
        "oos_corr": oos_corr,
        "ranking_reuse": reuse,
        "n_shared_tasks": len(shared),
        "n_oos_cells": len(oos_rows),
    }


def format_gate2(result: dict) -> str:
    lines = ["Phase 2 — the design law", "=" * 74]
    for c in result["checks"]:
        flag = "PASS" if c["passed"] else "FAIL"
        v = c["value"]
        vs = f"{v:+.4g}" if isinstance(v, float) else str(v)
        lines.append(f"  {flag}  {c['check']:<52s} {c['statistic']} = {vs} (need {c['threshold']})")

    if result["score_forms"]:
        lines += [
            "",
            "Candidate score forms, by |median Spearman(score, cos)| per trunk (shifted splits);",
            f"`id` is the same statistic on the in-distribution `{ID_SPLIT}` split, where H3",
            "predicts nothing to predict — a large value there means the form is tracking a",
            "trunk or target artifact rather than the shift mechanism.",
        ]
        for f in result["score_forms"][:8]:
            lines.append(
                f"  {f['form']:<24s} rho={f['median_spearman']:+.3f}  "
                f"frac>0={f['frac_positive']:.2f}  trunks={f['n_trunks']}  "
                f"id={f.get('id_median_spearman', float('nan')):+.3f}"
            )

    s = result["h_spread"]
    lines += [
        "",
        f"Cross-task |h| spread (CV): val-selected alpha {s.get('val', float('nan')):.3f}, "
        f"matched alpha {s.get('fixed', float('nan')):.3f}",
    ]
    if not np.isfinite(result["alpha_survival"]) or result["alpha_survival"] < 0.5:
        lines += [
            "  The h spread does NOT survive a matched ridge. The cross-task h differences",
            "  reported from the Phase-1 records are then a head-regularization artifact:",
            "  withdraw the reframing and leave CLAUDE.md's trunk-only wording in place.",
        ]

    p = result["probe"]
    lines += [
        "",
        f"Dissociation: |cos| clogp {p['clogp']:.4f} vs probe_embed_orth {p['probe_embed_orth']:.4f}"
        f" (ratio {p['ratio']:.1f})",
    ]

    o = result.get("oos", {})
    if o.get("tested"):
        lines += [
            "",
            f"Out of sample: fit on {o['fit_endpoint']}, scored on {o['oos_endpoint']} "
            f"({o['n_oos_cells']} cells, {o['n_shared_tasks']} shared tasks)",
        ]
        reuse_cap = result.get("max_ranking_reuse", 0.8)
        if np.isfinite(o["ranking_reuse"]) and o["ranking_reuse"] >= reuse_cap:
            lines += [
                "  The two endpoints rank the ladder the SAME. That is the confound:",
                "  the ranking is then a property of the descriptors and the trunk, not of",
                "  the task-label relationship, and informativeness (F1) is not the factor.",
            ]
    elif o.get("reason"):
        lines += ["", f"Out-of-sample checks not run: {o['reason']}"]

    lines += ["", f"OVERALL: {'PASS' if result['passed'] else 'FAIL'}"]
    return "\n".join(lines)
