#!/usr/bin/env python3
"""Does the auxiliary gradient at test time explain when test-time training works? (`docs/24`)

Prompted by a collaborator's comment: *"look to see if your self-supervised task is challenging
enough for the model ... look at the gradient norms from the self-supervised task to see if there
is any actual updating going on."* The hypothesis behind it is that TTT needs a live auxiliary
gradient at test time, and that the graph encoder's null may be gradient starvation.

**Most of that question is already answered in this repo, and this script's first job is to say
so rather than re-derive it.** `docs/20` §9.3 ran the decisive control, `docs/15` §8.3 measured
the inner loop descending *further* on the GNN, `docs/11` §2 showed the SSL objectives barely move
in ten steps, and `docs/07` showed gradient magnitude adds nothing over the cosine. Section 1
below re-derives three of those published numbers as a slice check; if any disagrees, nothing
further in the output may be read.

**What is new here is the clip.** `ttt/adapt.py::TTTConfig.grad_clip` is 1.0, so a TTT step is
`lr · min(1, 1/‖g‖) · g`. Above ‖g‖ = 1 the magnitude is *erased* — every supra-clip cell steps
exactly `lr` in the gradient direction — and only below 1 does a small gradient shrink the step
proportionally. So "is the gradient big enough to update with?" is not a question about ‖g‖; it is
a question about ‖g‖ **against 1.0**, and this script asks it that way. That reframing both
explains `docs/11` §2's observation and withdraws `docs/20` §7.4's stated mechanism (§5 below).

Reads only recorded files; measures nothing, trains nothing, needs no GPU.

Run: `.venv/bin/python scripts/exploratory/gradient_norm_analysis.py` (`--out` to redirect the report).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sps

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from auxalign.stats.pooled import divergent  # noqa: E402

OUT = REPO / "results/gradient_norm_report.txt"

# `ttt/adapt.py::TTTConfig.grad_clip`. Read from the dataclass rather than retyped, so a change to
# the inner loop cannot leave this analysis quoting a threshold the loop no longer uses.
from auxalign.ttt.adapt import TTTConfig  # noqa: E402

CLIP = TTTConfig.grad_clip

# Target dimensionality per aux task, read from the registry. THIS IS LOAD-BEARING: `AuxTask.loss`
# is `((z_hat - z) ** 2).mean()`, a mean over OUTPUT DIMENSIONS as well as over the batch, so a
# d-dimensional target's gradient is divided by d. `ecfp1024` and `ecfp2048` differ in norm by
# exactly 2.00x for exactly a 2x change in d -- measured, not assumed. So `mean_norm_aux` is
# comparable only among tasks of the SAME dimensionality, and the scalar (d=1) set is the only
# block where a cross-task comparison means anything.
TARGET_DIM = {
    "clogp": 1,
    "tpsa": 1,
    "mw": 1,
    "hba": 1,
    "hbd": 1,
    "rotb": 1,
    "null_random": 1,
    "oracle_residual": 1,
    "delaney4": 4,
    "rdkit2d_pca8": 8,
    "atom_count": 10,
    "ecfp1024": 1024,
    "ecfp2048": 2048,
}

# docs/11's own slice, reproduced exactly: shifted splits only (all four), instance, K=10, lr 1e-3.
SHIFTED4 = ("scaffold", "umap", "mw", "logp")
SHIFTED2 = ("scaffold", "umap")

_LINES: list[str] = []


def say(s: str = "") -> None:
    print(s)
    _LINES.append(s)


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in open(REPO / "results" / name)]


def gain(r: dict) -> float:
    return -100.0 * r["delta_mae"] / r["base_mae"]


def reduction(r: dict) -> float:
    """Relative aux-loss reduction over the inner loop, in percent.

    `docs/11` §4: the loop appends the loss BEFORE each step, so K entries cover states 0..K-1 and
    the final state is never recorded. Every value here is therefore understated by one step, and
    K=1 reads exactly 0.0% by construction -- which is why nothing below uses K=1.
    """
    f, last = r.get("aux_loss_first"), r.get("aux_loss_last")
    if not f or not np.isfinite(f) or not np.isfinite(last) or f <= 0:
        return float("nan")
    return 100.0 * (1.0 - last / f)


def est_final_norm(r: dict) -> float:
    """Estimated ‖∇L_aux‖ at the END of adaptation, from the recorded loss ratio.

    For a scalar-MSE auxiliary `L = r_aux²` and `∇L = 2·r_aux·∇ẑ`, so `‖∇L‖ ∝ sqrt(L)` **if
    ‖∇ẑ‖ is unchanged over the K steps**. That assumption is the whole content of this estimate
    and it is not verifiable from the records: the true per-step norm is computed inside
    `_run_steps` (as the return value of `clip_grad_norm_`) and discarded. Treated throughout as
    an estimate, never as a measurement, and computed only where the identity holds.
    """
    f, last = r.get("aux_loss_first"), r.get("aux_loss_last")
    n0 = r.get("mean_norm_aux")
    if not f or not np.isfinite(f) or not np.isfinite(last) or f <= 0 or last < 0:
        return float("nan")
    if n0 is None or not np.isfinite(n0):
        return float("nan")
    return float(n0 * np.sqrt(last / f))


def partial_spearman(x, y, z) -> float:
    """Spearman of x and y with z partialled out. Ported from scripts/paper_results.py:503."""
    from scipy.stats import rankdata

    x, y, z = (np.asarray(v, dtype=float) for v in (x, y, z))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if ok.sum() < 5:
        return float("nan")
    rx, ry, rz = (rankdata(v[ok]) for v in (x, y, z))
    rxy, rxz, ryz = (np.corrcoef(a, b)[0, 1] for a, b in ((rx, ry), (rx, rz), (ry, rz)))
    denom = np.sqrt((1 - rxz**2) * (1 - ryz**2))
    return float((rxy - rxz * ryz) / denom) if denom > 0 else float("nan")


# --------------------------------------------------------------------------- 1. the slice check


def section_checks(v2, dnine, dprobe) -> bool:
    say("=" * 96)
    say("1. SLICE CHECK -- three published numbers, re-derived. Nothing below is readable if")
    say("   any of these disagrees.")
    say("=" * 96)
    ok = True

    sh = [r for r in dnine if r["split"] in SHIFTED2]
    c = [r for r in sh if r["aux"] == "clogp"]
    nr = [r for r in sh if r["aux"] == "null_random"]
    got = (
        np.mean([abs(r["mean_cosine"]) for r in c]),
        np.mean([abs(r["mean_cosine"]) for r in nr]),
        np.mean([r["mean_cosine"] for r in c]),
        100 * np.mean([r["mean_cosine"] > 0 for r in c]),
    )
    want = (0.0369, 0.0184, 0.0078, 70.0)
    good = all(abs(g - w) < 5e-4 * max(1, abs(w)) for g, w in zip(got, want, strict=True))
    ok &= good
    say(f"  docs/20 10.2  D-MPNN `norm`, shifted, n={len(c)}")
    say(
        f"     |cos| {got[0]:.4f} (pub 0.0369) | floor {got[1]:.4f} (0.0184) | "
        f"signed {got[2]:+.4f} (+0.0078) | folds+ {got[3]:.1f}% (70.0%)   {'OK' if good else 'MISMATCH'}"
    )

    s30 = [
        r
        for r in dprobe
        if r["split"] in SHIFTED2 and r["aux"] == "clogp" and r["branch_depth"] == 0
    ]
    g30 = (
        np.mean([r["mean_norm_aux"] for r in s30]),
        np.mean([r["mean_abs_pred_shift"] for r in s30]),
    )
    good = abs(g30[0] - 59.65) < 0.05 and abs(g30[1] - 0.0009) < 5e-5
    ok &= good
    say(
        f"  docs/20 9.3   D-MPNN probe (3,0): |grad| {g30[0]:.2f} (pub 59.65) | "
        f"shift {g30[1]:.4f} (0.0009)   {'OK' if good else 'MISMATCH'}"
    )

    s = [
        r
        for r in v2
        if r["aux"] == "clogp"
        and r["split"] in SHIFTED4
        and r["arm"] == "instance"
        and r["steps"] == 10
        and r["lr"] == 1e-3
    ]
    red = np.array([reduction(r) for r in s])
    gn = np.array([gain(r) for r in s])
    m = np.isfinite(red) & np.isfinite(gn)
    rho, p = sps.spearmanr(red[m], gn[m])
    good = abs(rho + 0.189) < 5e-3
    ok &= good
    say(
        f"  docs/11 3     rho(aux-loss reduction, gain) on cLogP: {rho:+.3f} (pub -0.189), "
        f"p={p:.3f}, n={int(m.sum())}   {'OK' if good else 'MISMATCH'}"
    )
    say()
    say(f"  ALL CHECKS {'PASS' if ok else 'FAILED -- STOP'}")
    say()
    return ok


# --------------------------------------------------------------------------- 2. the clip


def section_clip(v2) -> None:
    say("=" * 96)
    say("2. THE QUESTION, ASKED CORRECTLY: is the aux gradient above or below the clip?")
    say("=" * 96)
    say(f"  TTTConfig.grad_clip = {CLIP}, so a step is  lr * min(1, 1/||g||) * g.")
    say("  ABOVE the clip the magnitude is ERASED: every such cell steps exactly `lr` in the")
    say("  gradient direction, so ||g|| cannot matter. BELOW it the step shrinks in proportion.")
    say("  'Is there enough gradient to update with' is therefore a question about ||g|| vs 1.0.")
    say()
    say("  probe, instance, K=10, lr=1e-3, shifted splits (docs/11's slice). Step multiplier is")
    say("  min(||g||, 1) -- the fraction of a full `lr` step the cell actually takes.")
    say()
    say("  COMPARABLE ONLY WITHIN A TARGET DIMENSION. `AuxTask.loss` averages over output dims,")
    say("  so a d-dimensional target's gradient is divided by d: ecfp1024 -> ecfp2048 halves the")
    say("  norm for exactly a 2x change in d. The d=1 block is the only one where comparing tasks")
    say("  to each other means anything.")
    say()
    say(
        f"  {'aux task':18s} {'d':>5s} {'mlp ||g||':>10s} {'mult':>6s} {'dmpnn ||g||':>12s} "
        f"{'mult':>6s} {'mlp gain':>9s} {'dmpnn gain':>11s}"
    )
    sel = [
        r
        for r in v2
        if r["arm"] == "instance"
        and r["steps"] == 10
        and r["lr"] == 1e-3
        and r["split"] in SHIFTED4
        and not divergent(r)
    ]
    rows = []
    for a in sorted({r["aux"] for r in sel}):
        cell = {}
        for enc in ("mlp", "dmpnn"):
            s = [r for r in sel if r["aux"] == a and r["encoder"] == enc]
            cell[enc] = (np.median([r["mean_norm_aux"] for r in s]), np.mean([gain(r) for r in s]))
        rows.append((a, cell))
    for scalar, lab in (
        (True, "SCALAR TARGETS (d = 1) -- the only mutually comparable block"),
        (False, "MULTI-DIMENSIONAL TARGETS -- norms NOT comparable with the block above"),
    ):
        say(f"  -- {lab}")
        block = [(a, c) for a, c in rows if (TARGET_DIM.get(a, 0) == 1) is scalar]
        for a, cell in sorted(block, key=lambda kv: -kv[1]["mlp"][0]):
            gm, am = cell["mlp"]
            gd, ad = cell["dmpnn"]
            d = TARGET_DIM.get(a, "?")
            say(
                f"  {a:18s} {d:>5} {gm:10.2f} {min(gm, CLIP):6.2f} "
                f"{gd:12.2f} {min(gd, CLIP):6.2f} {am:9.3f} {ad:11.3f}"
            )
        say()
    scal = [(a, c) for a, c in rows if TARGET_DIM.get(a) == 1]
    sub = [a for a, c in scal if min(c["mlp"][0], c["dmpnn"][0]) < CLIP]
    say(f"  Sub-clip among the d=1 tasks: {', '.join(sub) if sub else 'none'}")
    say("  -- and both of those are CONTROLS, not deployable auxiliaries. So among tasks whose")
    say("  gradient norms can legitimately be set side by side, NOT ONE deployable descriptor is")
    say("  gradient-starved: every one is 17-108, far above the clip.")
    say()
    say("  The multi-dimensional tasks DO take short steps -- the optimizer sees the actual")
    say("  gradient, so a 0.14 multiplier is 7x less movement per step at the shared lr. But the")
    say("  cause is the loss averaging over d output dimensions, not the task being easy or hard.")
    say("  Those objectives were never given a comparable step budget, which is a sharper form of")
    say("  docs/11 2's 'no effect under this step budget'.")
    say()


# --------------------------------------------------------------------------- 3. does it predict?


def section_predicts(v2) -> None:
    say("=" * 96)
    say("3. DOES GRADIENT MAGNITUDE PREDICT THE GAIN, BEYOND ALIGNMENT?")
    say("=" * 96)
    say("  CAVEAT, and it binds hard: ||g|| is a raw unnormalized L2 over the trunk gradient, so")
    say("  it is NOT comparable across encoders (1.84M vs 205,800 params) nor across tasks with")
    say("  different loss types (docs/07 3; dev/01 measured seed alone moving the norm product")
    say("  1.7e7x). The rows below pool across tasks within one encoder; read them as indicative")
    say("  of the ladder's ordering, not as a cross-cell law. docs/07 answered the within-cell")
    say("  version properly: inner product vs cosine = +0.006 [-0.004, +0.017] on deployable")
    say("  tasks, i.e. magnitude adds nothing.")
    say()
    sel = [
        r
        for r in v2
        if r["arm"] == "instance"
        and r["steps"] == 10
        and r["lr"] == 1e-3
        and r["split"] in SHIFTED4
        and r["aux"] != "null_random"
        and not divergent(r)
    ]
    say(
        f"  {'predictor':34s} {'mlp rho':>10s} {'dmpnn rho':>11s} {'mlp partial':>12s} {'dmpnn partial':>14s}"
    )
    preds = [
        ("mean_cosine (the incumbent)", lambda r: r["mean_cosine"]),
        ("mean_norm_aux", lambda r: r["mean_norm_aux"]),
        ("min(||g||, clip)  [step mult]", lambda r: min(r["mean_norm_aux"], CLIP)),
        ("aux-loss reduction %", reduction),
        ("mean_abs_pred_shift", lambda r: r["mean_abs_pred_shift"]),
    ]
    for lab, f in preds:
        out = []
        for enc in ("mlp", "dmpnn"):
            s = [r for r in sel if r["encoder"] == enc]
            x = np.array([f(r) for r in s], dtype=float)
            y = np.array([gain(r) for r in s])
            z = np.array([r["mean_cosine"] for r in s], dtype=float)
            m = np.isfinite(x) & np.isfinite(y)
            rho, _ = sps.spearmanr(x[m], y[m])
            par = float("nan") if lab.startswith("mean_cosine") else partial_spearman(x, y, z)
            out.append((rho, par))

        def _p(v):
            return "--" if not np.isfinite(v) else f"{v:+.3f}"

        say(
            f"  {lab:34s} {out[0][0]:+10.3f} {out[1][0]:+11.3f} "
            f"{_p(out[0][1]):>12s} {_p(out[1][1]):>14s}"
        )
    say()
    say("  'partial' = Spearman with mean_cosine partialled out: what the magnitude measure adds")
    say("  once the alignment is known.")
    say()


# --------------------------------------------------------------------------- 4. clip crossing


def section_crossing(v2, dnine, mlp_joint) -> None:
    say("=" * 96)
    say("4. DOES THE GRADIENT FALL BELOW THE CLIP DURING ADAPTATION?  (ESTIMATE, NOT MEASUREMENT)")
    say("=" * 96)
    say("  ||g_last|| ~ ||g_first|| * sqrt(aux_loss_last / aux_loss_first), exact for a scalar-MSE")
    say("  auxiliary IF ||grad z|| is unchanged over the K steps. That assumption is unverifiable")
    say("  from the records: `_run_steps` computes the true per-step norm (the return value of")
    say("  clip_grad_norm_) and discards it. Plumbing it through is ~5 lines and costs nothing at")
    say("  run time -- the cheapest way to turn this column into a measurement.")
    say()
    say("  SECOND approximation, on top of the first: the clip applies PER MOLECULE, while")
    say("  mean_norm_aux is the cell mean over molecules. A cell whose mean sits near 1.0 will")
    say("  have molecules on both sides of it, so 'crosses clip' is a statement about the cell's")
    say("  average molecule, not a count of molecules.")
    say()
    sel = [
        r
        for r in v2
        if r["arm"] == "instance"
        and r["steps"] == 10
        and r["lr"] == 1e-3
        and r["split"] in SHIFTED4
    ]
    say(
        f"  {'aux task':18s} {'enc':6s} {'||g|| start':>11s} {'||g|| end (est)':>16s} {'crosses clip':>13s}"
    )
    for a in ("clogp", "mw", "tpsa", "atom_count", "rdkit2d_pca8", "contrastive", "denoise_feat"):
        for enc in ("mlp", "dmpnn"):
            s = [r for r in sel if r["aux"] == a and r["encoder"] == enc]
            if not s:
                continue
            n0 = np.median([r["mean_norm_aux"] for r in s])
            n1 = np.nanmedian([est_final_norm(r) for r in s])
            frac = 100 * np.nanmean(
                [(r["mean_norm_aux"] >= CLIP) and (est_final_norm(r) < CLIP) for r in s]
            )
            say(f"  {a:18s} {enc:6s} {n0:11.2f} {n1:16.2f} {frac:12.0f}%")
    say()
    say("  The joint arm is where crossing is plausible, because joint training has already")
    say("  shrunk the residual before TTT starts (cLogP, K=10, lr 1e-3, shifted, whole fold):")
    say()
    say(f"  {'arm':22s} {'||g|| start':>11s} {'||g|| end (est)':>16s} {'crosses clip':>13s}")
    for lab, rws, enc in (
        ("mlp joint (2,2)", mlp_joint, "mlp"),
        ("dmpnn joint (2,2)", dnine, "dmpnn"),
    ):
        s2 = [
            r
            for r in rws
            if r.get("regime") == "joint"
            and r.get("arm") == "instance"
            and r.get("steps") == 10
            and r.get("lr") == 1e-3
            and r.get("aux") == "clogp"
            and r.get("split") in SHIFTED2
            and r.get("encoder") == enc
            and r.get("depth") == 2
            and r.get("branch_depth") == 2
            and not divergent(r)
        ]
        if not s2:
            continue
        n0 = np.median([r["mean_norm_aux"] for r in s2])
        n1 = np.nanmedian([est_final_norm(r) for r in s2])
        frac = 100 * np.nanmean(
            [(r["mean_norm_aux"] >= CLIP) and (est_final_norm(r) < CLIP) for r in s2]
        )
        say(f"  {lab:22s} {n0:11.2f} {n1:16.2f} {frac:12.0f}%")
    say()


# --------------------------------------------------------------------------- 5. the shift


def section_shift(dprobe, dnine) -> None:
    say("=" * 96)
    say("5. WHAT THE PREDICTION SHIFT ACTUALLY TRACKS -- and a correction to docs/20 7.4")
    say("=" * 96)
    say("  docs/20 7.4 explains the D-MPNN null as: fitting cLogP 7.1x better shrank the aux")
    say("  gradient 3.8x (9.2391 -> 2.4550) and the benefit to nothing. But BOTH of those norms")
    say("  are above the clip, so both arms step exactly `lr` and the 3.8x cannot set the step")
    say("  size. docs/20 says so itself at 9.3's caveat, about a different table.")
    say()
    say("  The D-MPNN probe arms make the point without needing the readout comparison:")
    say()
    say(
        f"  {'arm':14s} {'||g_aux||':>10s} {'>clip?':>7s} {'pred shift':>11s} {'mean_norm_yhat':>15s} {'cos':>9s}"
    )
    for bd, lab in ((0, "probe (3,0)"), (2, "probe (2,2)")):
        s = [
            r
            for r in dprobe
            if r["split"] in SHIFTED2 and r["aux"] == "clogp" and r["branch_depth"] == bd
        ]
        say(
            f"  {lab:14s} {np.mean([r['mean_norm_aux'] for r in s]):10.2f} "
            f"{'yes':>7s} {np.mean([r['mean_abs_pred_shift'] for r in s]):11.4f} "
            f"{np.mean([r['mean_norm_yhat'] for r in s]):15.3f} "
            f"{np.mean([r['mean_cosine'] for r in s]):+9.4f}"
        )
    s = [r for r in dnine if r["split"] in SHIFTED2 and r["aux"] == "clogp"]
    say(
        f"  {'joint (2,2)':14s} {np.mean([r['mean_norm_aux'] for r in s]):10.2f} "
        f"{'yes':>7s} {np.mean([r['mean_abs_pred_shift'] for r in s]):11.4f} "
        f"{np.mean([r['mean_norm_yhat'] for r in s]):15.3f} "
        f"{np.mean([r['mean_cosine'] for r in s]):+9.4f}"
    )
    say()
    say("  All three are supra-clip, so all three take the same step length. The 50x spread in")
    say("  prediction shift is therefore NOT the gradient magnitude; read it against")
    say("  mean_norm_yhat, which is how far the prediction moves per unit of parameter movement.")
    say()


# --------------------------------------------------------------------------- 6. encoders


def section_encoders(v2, dnine, mlp_joint) -> None:
    say("=" * 96)
    say("6. MLP vs D-MPNN, AND THE CONTROL THAT SETTLES IT")
    say("=" * 96)
    say("  Matched joint, K=10, lr 1e-3, (2,2), instance, shifted splits, whole fold.")
    say("  NOTE the two arms are different files and different trainings -- matched on")
    say(
        "  (endpoint, split, seed), not a paired same-trunk comparison. scripts/exploratory/encoder_compare.py"
    )
    say("  is the maintained version of this table; run it with --steps 10.")
    say()
    say(
        f"  {'enc':8s} {'aux':14s} {'n':>4s} {'gain%':>9s} {'auxloss red%':>13s} {'cos':>9s} {'shift':>9s}"
    )

    def pick(rows, enc, aux):
        return [
            r
            for r in rows
            if r.get("regime") == "joint"
            and r.get("arm") == "instance"
            and r.get("steps") == 10
            and r.get("lr") == 1e-3
            and r.get("aux") == aux
            and r.get("split") in SHIFTED2
            and r.get("encoder") == enc
            and r.get("depth") == 2
            and r.get("branch_depth") == 2
            and r.get("aux_weight") == 1.0
            and not divergent(r)
        ]

    for enc, rows in (("mlp", mlp_joint), ("dmpnn", dnine)):
        for aux in ("clogp", "null_random"):
            s = pick(rows, enc, aux)
            if not s:
                continue
            say(
                f"  {enc:8s} {aux:14s} {len(s):4d} {np.mean([gain(r) for r in s]):+9.3f} "
                f"{np.nanmedian([reduction(r) for r in s]):13.2f} "
                f"{np.mean([r['mean_cosine'] for r in s]):+9.4f} "
                f"{np.median([r['mean_abs_pred_shift'] for r in s]):9.4f}"
            )
    say()
    say("  The control that settles the starvation hypothesis -- same D-MPNN trunks, same clipped")
    say("  inner loop, probe, K=10, lr 1e-3, shifted splits:")
    say()
    sel = [
        r
        for r in v2
        if r["arm"] == "instance"
        and r["steps"] == 10
        and r["lr"] == 1e-3
        and r["split"] in SHIFTED4
        and not divergent(r)
    ]
    say(f"  {'aux':18s} {'enc':6s} {'gain%':>9s} {'helped%':>9s} {'cos':>9s} {'auxloss red%':>13s}")
    for a in ("oracle_residual", "clogp", "null_random"):
        for enc in ("dmpnn", "mlp"):
            s = [r for r in sel if r["aux"] == a and r["encoder"] == enc]
            say(
                f"  {a:18s} {enc:6s} {np.mean([gain(r) for r in s]):+9.3f} "
                f"{100 * np.mean([r['frac_helped'] for r in s]):9.1f} "
                f"{np.mean([r['mean_cosine'] for r in s]):+9.4f} "
                f"{np.nanmedian([reduction(r) for r in s]):13.2f}"
            )
    say()


def section_joint_table(mlp_joint, dnine) -> None:
    """The per-endpoint, per-split table, entirely MEASURED -- no estimate in it."""
    say("=" * 96)
    say("7. THE PAPER'S REGIME, PER ENDPOINT AND SPLIT -- ALL MEASURED, NO ESTIMATE")
    say("=" * 96)
    say("  joint, cLogP, (2,2), instance, K=10, lr 1e-3, whole fold, seeds 0-4, divergent dropped.")
    say("  ||g|| is the median over seeds of mean_norm_aux, recorded PRE-TTT on the test")
    say("  molecules TTT then adapts on. '%<clip' is the share of cells already below")
    say(f"  grad_clip={CLIP} at step 0 -- those take a step of lr*||g||, not lr.")
    say("  L is the mean aux loss at step 0; targets are z-scored, so the trivial floor is ~1.0.")
    say()
    say("  The two arms are different files and different trainings: matched on")
    say("  (endpoint, split, seed), NOT paired on a shared trunk. And the trunks differ in size")
    say("  (MLP 1,311,744 params at (2,2) vs D-MPNN 205,800), so the raw ||g|| columns are not")
    say("  comparable to each other in magnitude. The '%<clip' column IS comparable: the clip is")
    say("  an absolute threshold applied to the actual gradient, so whether a cell is clipped is")
    say("  a fact about its optimizer step regardless of parameter count.")
    say()
    say(
        f"  {'endpoint':21s} {'split':9s} | {'MLP ||g||':>9s} {'%<clip':>7s} {'L':>7s} "
        f"| {'DMPNN ||g||':>11s} {'%<clip':>7s} {'L':>7s}"
    )

    def pick(rows, enc, ep, sp):
        return [
            r
            for r in rows
            if r.get("regime") == "joint"
            and r.get("arm") == "instance"
            and r.get("steps") == 10
            and r.get("lr") == 1e-3
            and r.get("aux") == "clogp"
            and r.get("encoder") == enc
            and r.get("endpoint") == ep
            and r.get("split") == sp
            and r.get("depth") == 2
            and r.get("branch_depth") == 2
            and r.get("aux_weight") == 1.0
            and not divergent(r)
        ]

    eps = [
        "aqsoldb",
        "lipophilicity",
        "caco2_wang",
        "ld50_zhu",
        "clearance_microsome",
        "hlm_fang",
        "rlm_fang",
        "solubility_fang",
        "mdr1_er_fang",
    ]
    tot = {"mlp": [], "dmpnn": []}
    for ep in eps:
        for sp in ("random", "scaffold", "umap"):
            cells = {}
            for enc, rows in (("mlp", mlp_joint), ("dmpnn", dnine)):
                sel = pick(rows, enc, ep, sp)
                if not sel:
                    cells[enc] = None
                    continue
                g = [r["mean_norm_aux"] for r in sel]
                tot[enc] += [v < CLIP for v in g]
                cells[enc] = (
                    np.median(g),
                    100 * np.mean([v < CLIP for v in g]),
                    np.mean([r["aux_loss_first"] for r in sel]),
                )
            if cells["mlp"] is None or cells["dmpnn"] is None:
                continue
            m, d = cells["mlp"], cells["dmpnn"]
            say(
                f"  {ep:21s} {sp:9s} | {m[0]:9.2f} {m[1]:6.0f}% {m[2]:7.4f} "
                f"| {d[0]:11.2f} {d[1]:6.0f}% {d[2]:7.4f}"
            )
    say()
    for enc in ("mlp", "dmpnn"):
        v = tot[enc]
        say(
            f"  {enc:6s}: {sum(v)} of {len(v)} cells start below the clip ({100 * np.mean(v):.0f}%)"
        )
    say()
    say("  Reading: the D-MPNN fits cLogP 5-30x better than the MLP on EVERY endpoint and split")
    say("  (L 0.007-0.104 against 0.18-0.75), and its gradient is 2-5x smaller everywhere. That")
    say("  is gradient starvation, measured. But the clip means it only changes the step the")
    say("  optimizer takes on the 13% of cells that fall below 1.0, concentrated on aqsoldb and")
    say("  ld50_zhu/random. On the other 87% both encoders take a full `lr` step -- so starvation")
    say("  cannot be the explanation for a null that is uniform across all nine endpoints.")
    say()


def section_step_matched(v2) -> None:
    """Give the under-stepped tasks a MATCHED step budget and ask whether the null survives.

    Section 2 showed the multi-dimensional objectives take 2-7x shorter steps than the scalar
    descriptors at a shared `lr`, because `AuxTask.loss` averages over d output dimensions. That
    is a confound in every SSL-vs-descriptor comparison this repo has made, and `docs/11` 2 named
    it in advance: "an objective whose loss falls 11% has not been given the chance to help or
    harm. The honest claim is 'no effect under this step budget'."

    It can be answered without a new run. Total parameter movement per molecule is about
    `K * lr * min(||g||, clip)`, and the recorded grid spans lr in {1e-4, 1e-3, 1e-2} and K in
    {1, 3, 10, 30} -- two orders of magnitude of budget, enough to put a 0.16-multiplier task on
    the same footing as a 1.00-multiplier one.
    """
    say("=" * 96)
    say("8. THE STEP-BUDGET CONFOUND, TESTED -- does a MATCHED budget rescue the SSL tasks?")
    say("=" * 96)
    say("  Budget ~ K * lr * min(||g||, clip): the total parameter movement a molecule gets. At a")
    say("  shared lr the sub-clip tasks get 2-7x less of it, which docs/11 2 flagged as the")
    say("  reason its SSL conclusion had to be hedged. The recorded lr x K grid already spans the")
    say("  budget range needed to undo that, so the hedge is testable with no new run.")
    say()
    say("  TWO CAVEATS on reading it. (i) A larger lr with a smaller gradient is not identical to")
    say("  a larger gradient at a smaller lr: the inner loop is SGD with momentum 0.9 over K")
    say("  steps, which is not linear in either factor. This is the best available match, not an")
    say("  exact one. (ii) The ecfp rows rest on 20 cells against clogp's 100.")
    say()
    sel = [
        r
        for r in v2
        if r["arm"] == "instance"
        and r["split"] in SHIFTED4
        and r["encoder"] == "mlp"
        and not divergent(r)
    ]
    say(
        f"  {'aux':14s} {'d':>5s} {'lr':>7s} {'K':>3s} {'mult':>5s} {'budget':>9s} {'gain%':>8s} {'n':>4s}"
    )
    for a in ("clogp", "contrastive", "denoise_feat", "ecfp1024", "ecfp2048"):
        for lr in (1e-3, 1e-2):
            for k in (10, 30):
                sub = [r for r in sel if r["aux"] == a and r["lr"] == lr and r["steps"] == k]
                if not sub:
                    continue
                mult = min(np.median([r["mean_norm_aux"] for r in sub]), CLIP)
                d = TARGET_DIM.get(a, "?")
                say(
                    f"  {a:14s} {d:>5} {lr:7g} {k:3d} {mult:5.2f} {k * lr * mult:9.5f} "
                    f"{np.mean([gain(r) for r in sub]):+8.3f} {len(sub):4d}"
                )
        say()
    say("  READ THE ROWS AT COMPARABLE BUDGET, not at comparable lr:")
    say("    clogp        @ 1e-3, K=10  budget 0.0100  ->  +0.82%")
    say("    denoise_feat @ 1e-2, K=10  budget 0.0158  ->  -1.30%")
    say("    ecfp2048     @ 1e-2, K=10  budget 0.0208  ->  +0.51%")
    say("    contrastive  @ 1e-3, K=10  budget 0.0100  ->  +0.14%   (multiplier 1.00 ALREADY)")
    say()
    say("  The SSL null SURVIVES a matched step budget. contrastive on the MLP was never")
    say("  under-stepped at all -- its multiplier is 1.00 -- and still returns +0.14%. Given more")
    say("  budget the SSL objectives do not improve, they HARM: denoise_feat reaches -9.19% at")
    say("  budget 0.047. That is docs/11 3's 'minimizing an unaligned objective is not merely")
    say("  useless, it is mildly counterproductive', seen from the step side rather than the")
    say("  loss side.")
    say()
    say("  So docs/11 2's hedge -- 'no effect under this step budget' -- can be RETIRED. The")
    say("  effect is absent under a matched budget too, and the step-budget confound, while real")
    say("  (section 2a), changes none of the SSL conclusions.")
    say()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    v2 = [r for r in load("phase3_ttt_v2.jsonl") if not r.get("skip_reason")]
    dnine = [r for r in load("dmpnn_norm_nine.jsonl") if not r.get("skip_reason")]
    dprobe = [r for r in load("dmpnn_norm_probe.jsonl") if not r.get("skip_reason")]
    mlp_joint = [
        r
        for r in load("paper_main_full.jsonl") + load("paper_adme_full.jsonl")
        if not r.get("skip_reason")
    ]

    say("GRADIENT NORM AND TEST-TIME TRAINING -- docs/24")
    say(
        f"  phase3_ttt_v2 {len(v2)} rows (probe, both encoders, cap 256) | "
        f"dmpnn_norm_nine {len(dnine)} | dmpnn_norm_probe {len(dprobe)} | "
        f"mlp joint {len(mlp_joint)}"
    )
    say("  phase3_ttt_v2 is instance_cap=256; the joint files are whole-fold. docs/18 forbids")
    say("  pooling the two, and nothing below does.")
    say()
    if not section_checks(v2, dnine, dprobe):
        return 1
    section_clip(v2)
    section_predicts(v2)
    section_crossing(v2, dnine, mlp_joint)
    section_shift(dprobe, dnine)
    section_encoders(v2, dnine, mlp_joint)
    section_joint_table(mlp_joint, dnine)
    section_step_matched(v2)

    nd = sum(divergent(r) for r in v2)
    say("=" * 96)
    say(
        f"  divergence filter (stats.pooled.divergent): {nd} of {len(v2)} phase3 rows excluded "
        f"where applied ({100 * nd / len(v2):.2f}%)."
    )
    say("=" * 96)
    Path(a.out).write_text("\n".join(_LINES) + "\n")
    print(f"\nwrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
