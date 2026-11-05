# Ported from ../focalign/focalign/data.py::task_from_arrays @ 2026-08-02.
# Divergences: TDC network loaders replaced by on-disk readers (the files are vendored in
# data/raw/, and a network dependency in a measurement rig is a reproducibility hazard); an
# `esol_delaney` endpoint added as the Phase-0 positive control.
"""Endpoint construction and the dataset registry.

Every endpoint is built by one function, :func:`endpoint_from_arrays`, so featurization, splitting,
input scaling and target standardization happen identically regardless of source. Raw files are read
from the vendored, checksummed copies in ``data/raw/``; nothing here downloads.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .curate import CURATION_DEFAULT, curate_arrays, curate_smiles
from .endpoint import Endpoint
from .featurize import UNSCALED_LEADING, featurize
from .splits import DEFAULT_FRAC, Frac, make_split

# The raw data is vendored under <repo>/data/raw/ and git-tracked, so a clone is self-contained.
# It used to be read from the sibling repos (../focalign/data, ../bitdrift/data), where the Biogen
# CSV was never committed; the sha256 pins in data/manifest.py are unchanged by the move.
# .../auxalign/src/auxalign/data/loaders.py -> .../auxalign
_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3))


def _resolve(*candidates: str) -> str:
    for rel in candidates:
        p = os.path.join(_REPO, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"none of {candidates} found under {_REPO}. "
        "Run `auxalign fetch-data` to see which raw files are missing and how to obtain them."
    )


def endpoint_from_arrays(
    name: str,
    smiles_list,
    y_raw,
    *,
    split: str = "random",
    seed: int = 0,
    featurizer: str = "morgan",
    frac: Frac = DEFAULT_FRAC,
    subsample_train: int | None = None,
    annotate: bool = True,
    curation: str = CURATION_DEFAULT,
) -> Endpoint:
    """Featurize, split, scale, and standardize an endpoint from raw SMILES + targets.

    Order matters and is not negotiable, in two places.

    **Curate first.** Splits, scaffolds and scalers must all be computed on the molecule set the
    model actually sees. Two stereoisomers are one input vector to a chirality-blind featurizer, so
    leaving them uncurated puts the same molecule in train and test under a random split — 9% of
    AqSolDB's test fold and 11% of Caco-2's, measured.

    **Then split, then fit every scaler on the train fold only.** Both the input scaler (dense
    featurizers) and the target scaler leak otherwise, and a leaked scaler manufactures exactly the
    systematic-bias effect this repo is trying to measure.
    """
    smiles_list = list(smiles_list)
    # float64 through curation: a group mean over duplicate measurements deserves the wider type.
    y_raw = np.asarray(y_raw, dtype=np.float64)
    cur = curate_arrays(name, smiles_list, y_raw, version=curation)
    smiles_list, y_raw, y_label = cur.smiles, cur.y.astype(np.float32), cur.y

    X, smiles, keep = featurize(name, smiles_list, featurizer)
    if curation != "raw" and len(keep) != len(smiles_list):
        # Curation already guaranteed every SMILES parses. If featurize still drops one, the two
        # RDKit paths disagree about what a molecule is, and that must be loud rather than silent.
        raise RuntimeError(
            f"{name!r}: featurize dropped {len(smiles_list) - len(keep)} curated molecules; "
            "curation and featurization disagree on parseability"
        )
    y = y_raw[keep]
    was_multi = cur.was_multicomponent[keep]

    # The UMAP split always embeds the Morgan bits, whatever the model's input featurizer. A split
    # is a property of the MOLECULES, and the cLogP-as-feature baseline is only paired with the
    # Morgan run if both see the same folds. Before 2026-10-15 this passed `X` and got away with it
    # only because the label cache is keyed on SMILES, so whichever featurizer ran first decided
    # the folds for both.
    X_split = X if featurizer == "morgan" else featurize(name, smiles, "morgan")[0]
    tr, va, te = make_split(split, X=X_split, smiles=smiles, n=len(X), frac=frac, seed=seed)

    if subsample_train is not None and subsample_train < len(tr):
        tr = np.random.default_rng(1000 + seed).permutation(tr)[:subsample_train]

    x_mean = x_std = None
    if featurizer != "morgan":
        # float64 moments: a few descriptors (Ipc especially) overflow float32 when squared.
        Xtr = X[tr].astype(np.float64)
        x_mean = Xtr.mean(axis=0)
        x_std = Xtr.std(axis=0) + 1e-8
        # Leading columns a featurizer wants left as they are (the Morgan bits of
        # `morgan_clogp_rawbits`): mean 0, std 1 makes the transform an exact identity on them.
        n_raw = UNSCALED_LEADING.get(featurizer, 0)
        x_mean[:n_raw], x_std[:n_raw] = 0.0, 1.0
        X = np.clip((X.astype(np.float64) - x_mean) / x_std, -10.0, 10.0).astype(np.float32)
        X[~np.isfinite(X)] = 0.0
        x_mean, x_std = x_mean.astype(np.float32), x_std.astype(np.float32)

    y_mean = float(y[tr].mean())
    y_std = float(y[tr].std() + 1e-8)

    ep = Endpoint(
        name=name,
        X=X,
        y=((y - y_mean) / y_std).astype(np.float32),
        smiles=smiles,
        train=tr,
        val=va,
        test=te,
        y_mean=y_mean,
        y_std=y_std,
        featurizer=featurizer,
        split=split,
        seed=seed,
        curation=curation,
        was_multicomponent=was_multi,
        curation_stats=cur.stats,
        y_label=y_label[keep],
        x_mean=x_mean,
        x_std=x_std,
    )
    return ep.annotate_shift() if annotate else ep


# --------------------------------------------------------------------------- #
# Raw readers
# --------------------------------------------------------------------------- #
def _read_esol() -> pd.DataFrame:
    return pd.read_csv(_resolve("data/raw/delaney-processed.csv"))


def _read_tdc_tab(rel: str) -> pd.DataFrame:
    """TDC `.tab` files are tab-separated with columns Drug_ID / Drug / Y.

    Some of the same-format files in data/raw/ name the SMILES column ``X`` and the
    identifier ``ID`` instead (`ld50_zhu`, the clearance and vdss sets). Normalized here rather than
    at each call site, so a loader cannot silently pick up the wrong column.
    """
    df = pd.read_csv(_resolve(rel), sep="\t")
    if "Drug" not in df.columns and "X" in df.columns:
        df = df.rename(columns={"X": "Drug", "ID": "Drug_ID"})
    if "Drug" not in df.columns or "Y" not in df.columns:
        raise ValueError(f"{rel} has columns {list(df.columns)}; expected Drug/X and Y")
    return df


def esol_measured(**kw) -> Endpoint:
    """Delaney ESOL, *measured* aqueous solubility (log mol/L), n=1113 curated (1128 raw)."""
    df = _read_esol()
    return endpoint_from_arrays(
        "esol_measured",
        df["smiles"].str.strip(),
        df["measured log solubility in mols per litre"],
        **kw,
    )


def esol_delaney(**kw) -> Endpoint:
    """Delaney's *predicted* logS — the Phase-0 positive control.

    This column is the output of Delaney's own published linear model in cLogP, MW, rotatable bonds
    and aromatic proportion. A cLogP-predicting aux task therefore has a *provably* aligned gradient
    with it, which makes this the one endpoint where the instrument can be falsified rather than
    merely exercised: if `clogp` does not show high alignment here, the rig is broken.
    """
    df = _read_esol()
    return endpoint_from_arrays(
        "esol_delaney",
        df["smiles"].str.strip(),
        df["ESOL predicted log solubility in mols per litre"],
        **kw,
    )


# Delaney (2004), J. Chem. Inf. Comput. Sci. 44:1000, eq. 2:
#   logS = 0.16 − 0.63·cLogP − 0.0062·MW + 0.066·RotB − 0.74·AromaticProportion
DELANEY_COEF = {
    "intercept": 0.16,
    "clogp": -0.63,
    "mw": -0.0062,
    "rotb": 0.066,
    "aromprop": -0.74,
}


def esol_delaney_exact(**kw) -> Endpoint:
    """Delaney's equation evaluated on **our** RDKit descriptors. The airtight positive control.

    The dataset's own `ESOL predicted` column regresses on our four descriptors at only R² = 0.944,
    not 1.0 — Delaney used a different cLogP implementation, and the refit rotatable-bond
    coefficient even comes out with the opposite sign (−0.014 vs his +0.066). That is close enough
    to be a good *secondary* control but not close enough for a gate that is supposed to fail only
    when the instrument is broken.

    So the target is recomputed here from the published coefficients applied to the same RDKit
    descriptors the aux tasks predict. The endpoint is then exactly linear in them by construction,
    and `clogp` provably has an aligned gradient with it. If the rig cannot see alignment *here*,
    the problem is the rig.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors

    df = _read_esol()
    # Curate BEFORE computing the target. The target is a function of the structure, so computing it
    # on the raw SMILES and then letting `endpoint_from_arrays` desalt would leave the target
    # describing a molecule that is no longer in the dataset — and Gate 0a would fail for a reason
    # that has nothing to do with the instrument. The second curation pass inside
    # `endpoint_from_arrays` is safe because curation is idempotent (test_idempotent pins that), and
    # it does the remaining useful work of collapsing the duplicate groups this pass exposes.
    raw_smiles = df["smiles"].str.strip().tolist()
    curated, _reasons = curate_smiles(raw_smiles, version=kw.get("curation", CURATION_DEFAULT))
    smiles = [s for s in curated if s is not None]
    y = np.full(len(smiles), np.nan, dtype=np.float64)
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        heavy = max(mol.GetNumHeavyAtoms(), 1)
        arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic()) / heavy
        y[i] = (
            DELANEY_COEF["intercept"]
            + DELANEY_COEF["clogp"] * Crippen.MolLogP(mol)
            + DELANEY_COEF["mw"] * Descriptors.ExactMolWt(mol)
            + DELANEY_COEF["rotb"] * Descriptors.NumRotatableBonds(mol)
            + DELANEY_COEF["aromprop"] * arom
        )
    keep = np.isfinite(y)
    return endpoint_from_arrays(
        "esol_delaney_exact", [s for s, k in zip(smiles, keep, strict=True) if k], y[keep], **kw
    )


def aqsoldb(**kw) -> Endpoint:
    """AqSolDB aqueous solubility via TDC (`Solubility_AqSolDB`), n=8808 curated. The Phase-1 primary.

    The endpoint curation bites hardest on: of 9982 raw rows, 367 have no organic fragment at all
    (`[Cr].[F].[F].[F]`, `O.[K].[Li].[Ti]`, lead and molybdenum salts), 158 are compounds whose
    metal *is* the substance, and 277 fall to duplicate groups disagreeing by more than a log unit.
    515 survivors had a counterion stripped and carry `was_multicomponent`.
    """
    df = _read_tdc_tab("data/raw/solubility_aqsoldb.tab")
    return endpoint_from_arrays("aqsoldb", df["Drug"], df["Y"], **kw)


def lipophilicity(**kw) -> Endpoint:
    """AZ lipophilicity (logD7.4) via TDC, n=4100 curated (4200 raw). Second-endpoint check."""
    df = _read_tdc_tab("data/raw/lipophilicity_astrazeneca.tab")
    return endpoint_from_arrays("lipophilicity", df["Drug"], df["Y"], **kw)


def ld50_zhu(**kw) -> Endpoint:
    """Zhu rat acute oral toxicity, pLD50 = -log10(LD50 in mol/kg), n=7338 curated (7385 raw).

    **The sign is the easy thing to get backwards, so it is checked rather than assumed.** A
    higher label means a MORE toxic compound. Matching molecules in the file against published
    oral-rat LD50 values: ethanol 0.815 (-log10 of 7060 mg/kg = 0.81), glucose 0.844 (0.84),
    acetone 1.001 (1.00), urea 0.851 (0.85), caffeine 3.005 (3.00), nicotine 3.511 (3.51). All
    six agree with -log10(mol/kg) to <=0.03 and have the OPPOSITE sign from log10(mol/kg). TDC
    writes the same unit as log(1/(mol/kg)); the paper's table writes it as -log LD50 (mol/kg).

    The **third-endpoint confound control**. Phases 0-3 ran on AqSolDB and lipophilicity, which are
    the two datasets in the workspace where cLogP is *most* dominant — |corr(clogp, y)| of 0.72 and
    0.42 respectively (curated; 0.61 and 0.42 before curation). Every conclusion about "predict the endpoint's dominant physicochemical
    descriptor" was therefore drawn where that descriptor is unusually strong.

    Here |corr(clogp, y)| = 0.22, roughly a *fifth* of AqSolDB's curated 0.72, on a dataset large enough to keep
    fold sizes and clustered statistics comparable — the smaller candidates (`clearance_hepatocyte`
    at 0.06, `vdss_lombardo` at 0.07) have n≈1100 and would put the per-cell resolution far above
    the effects under study.
    """
    df = _read_tdc_tab("data/raw/ld50_zhu.tab")
    return endpoint_from_arrays("ld50_zhu", df["Drug"], df["Y"], **kw)


# The two below extend the cLogP-dominance axis from three points to five. The headline result is a
# trend in |corr(clogp, y)| — capture of the oracle headroom collapsing while the headroom itself
# stays flat — and three points is thin for a trend. Both are small (n < 1200), which is the price
# of reaching the ends of the axis: no large dataset in the workspace has weak cLogP dominance.
# Their folds hold ~90-110 test molecules against AqSolDB's ~1000, so their clustered intervals are
# visibly wider and must be reported that way rather than averaged in silently.


def caco2_wang(**kw) -> Endpoint:
    """Caco-2 cell permeability (log Papp, cm/s) via TDC, n=820 curated. |corr(clogp, y)| = 0.33.

    Curation costs this endpoint 10% of its rows with **zero** structural rejections — it is all
    deduplication: 61 groups of the same molecule that were previously split across folds.

    Fills the gap between lipophilicity (0.42) and `ld50_zhu` (0.22) on the dominance axis.
    Permeability is partly lipophilicity-driven and partly not, which is exactly the middle of the
    range the trend needs covered.
    """
    df = _read_tdc_tab("data/raw/caco2_wang.tab")
    return endpoint_from_arrays("caco2_wang", df["Drug"], df["Y"], **kw)


def clearance_microsome(**kw) -> Endpoint:
    """AZ human liver microsome intrinsic clearance via TDC, n=1088 curated, **log10-transformed**.

    The log10 is applied *before* `endpoint_from_arrays`, so curation's duplicate-spread threshold
    lands in log10 units — one order of magnitude — and a merged group's label is a geometric mean
    of the raw clearance. That is right for a rate; it is noted here because the transform is here.

    The low end of the dominance axis — cLogP carries almost no information about metabolic
    clearance (|corr(clogp, log10 y)| = 0.09). This is where the capture-vs-correlation trend
    predicts essentially zero benefit, so it is the point that can most cheaply falsify the trend
    rather than confirm it.

    **The log is not optional and not tuning.** TDC ships this target as raw intrinsic clearance in
    µL/min/mg: range 3.0-150.0, std 44.8, skew +1.61 — the only endpoint here that is not already a log
    quantity (logS, logD, log Papp, log(1/LD50) are all std 0.8-2.4 and near-symmetric). Trained on
    the raw scale it produces a baseline MAE of ~34.6 and, decisively, **the `oracle_residual`
    ceiling control fails**: it returns +0.03% against −9 to −12.6% on every other endpoint, because
    an MSE fit to a heavy-tailed target is dominated by a handful of large values. A cell whose
    ceiling control fails is uninterpretable by this repo's own rules, so the endpoint could not
    have been used untransformed. log10 takes the skew to +0.31 and leaves every value positive
    (min 3.0), making it commensurate with the other four rather than shifting it toward any
    particular answer.

    The 1e-3 clip is a guard that never binds — the smallest distributed value is 3.0 — so it
    changes no molecule and is kept only so the log cannot emit -inf if TDC ever ships a zero. It
    is deliberately NOT advertised in the paper's table footnote: a clip that does nothing reads
    as undisclosed manipulation. What is worth knowing about this endpoint is the opposite
    problem, censoring at the assay bounds: 287 of 1102 raw values are exactly 3.0 and 84 are
    exactly 150.0, which no monotone transform affects.
    """
    df = _read_tdc_tab("data/raw/clearance_microsome_az.tab")
    y = np.log10(np.clip(df["Y"].to_numpy(dtype=np.float64), 1e-3, None))
    return endpoint_from_arrays("clearance_microsome", df["Drug"], y, **kw)


# --------------------------------------------------------------------------- #
# Biogen ADME (Fang et al. 2023) — four endpoints on ONE molecule set
# --------------------------------------------------------------------------- #
# The five endpoints above come from five different datasets, so `|corr(clogp, y)|` is confounded
# with dataset size, chemical space, assay provenance and curation. Worse, across those five it is
# collinear with how *learnable* the endpoint is (Spearman +0.90 against the margin over a
# train-mean predictor), so "gain tracks cLogP relatedness" and "gain tracks how well the model
# fits at all" are not separable. These four are measured on the same ~3.5k compounds by one
# company under one protocol, which holds every one of those fixed while the endpoint varies — and
# their |r| and learnability come apart (Spearman -0.26). `docs/14` is the pre-registration.
#
# Source: https://raw.githubusercontent.com/molecularinformatics/Computational-ADME/main/ADME_public_set_3521.csv
# Retrieved 2026-09-23, licence CC-BY-4.0 (Polaris `biogen/adme-fang-v1`), vendored to
# data/raw/ADME_public_set_3521.csv,
# sha256 2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b.
#
# The two plasma-protein-binding columns in the same file are deliberately NOT registered: 194 and
# 168 measurements give a ~17-molecule test fold, far below the resolution floor that already ruled
# out `clearance_hepatocyte` and `vdss_lombardo` at n≈1100.
_ADME_FANG_COLUMNS = {
    "hlm_fang": "LOG HLM_CLint (mL/min/kg)",
    "rlm_fang": "LOG RLM_CLint (mL/min/kg)",
    "solubility_fang": "LOG SOLUBILITY PH 6.8 (ug/mL)",
    "mdr1_er_fang": "LOG MDR1-MDCK ER (B-A/A-B)",
}


def _read_adme_fang() -> pd.DataFrame:
    return pd.read_csv(_resolve("data/raw/ADME_public_set_3521.csv"))


def _adme_fang(name: str, **kw) -> Endpoint:
    """One column of the Biogen ADME set, with unmeasured compounds dropped first.

    **The drop happens here, before `endpoint_from_arrays`, and that is deliberate.** Not every
    compound was run in every assay, so each column carries 2173-3087 of the 3521 rows. That is
    missing data, not a curation judgement, and every other endpoint in this registry arrives with
    a complete label column — dropping first is what puts all of them on identical terms.

    It is also required for correctness: `curate_arrays` filters non-finite labels under `v1`
    (`REASON_NONFINITE_LABEL`) but `curation="raw"` is a pure identity with no finiteness check, so
    a NaN would reach `y[tr].mean()`, make `y_mean`/`y_std` NaN, and train on NaN **without raising**
    — which is exactly how `CLOGP_DOMINANCE_RAW` would have been silently poisoned.
    """
    df = _read_adme_fang()
    y = pd.to_numeric(df[_ADME_FANG_COLUMNS[name]], errors="coerce").to_numpy(dtype=np.float64)
    measured = np.isfinite(y)
    return endpoint_from_arrays(name, df["SMILES"].to_numpy()[measured], y[measured], **kw)


def hlm_fang(**kw) -> Endpoint:
    """Human liver microsomal intrinsic clearance, log10 mL/min/kg. 3087 of 3521 measured.

    Already log-transformed in the source file, so curation's one-log-unit duplicate threshold
    lands in the right units without a transform here (unlike `clearance_microsome`).
    """
    return _adme_fang("hlm_fang", **kw)


def rlm_fang(**kw) -> Endpoint:
    """Rat liver microsomal intrinsic clearance, log10 mL/min/kg. 3054 of 3521 measured.

    The same assay as `hlm_fang` in a different species, which makes the pair a within-set check
    that the measured gain is a property of the endpoint rather than of one assay's noise.
    """
    return _adme_fang("rlm_fang", **kw)


def solubility_fang(**kw) -> Endpoint:
    """Kinetic solubility at pH 6.8, log10 µg/mL. 2173 of 3521 measured.

    Solubility again, but an industrial kinetic assay rather than AqSolDB's compiled thermodynamic
    values — and it lands **lower** on the dominance axis than AqSolDB while being the *least*
    learnable of these four, which is one of the two places the axis and learnability come apart.
    """
    return _adme_fang("solubility_fang", **kw)


def mdr1_er_fang(**kw) -> Endpoint:
    """MDR1-MDCK efflux ratio (B-A/A-B), log10. 2642 of 3521 measured.

    **The endpoint that can falsify the trend.** |corr(clogp, y)| = 0.04 — the weakest cLogP
    relationship anywhere in this registry — while being the *most* learnable endpoint of the four
    (31.1% over a train-mean predictor on a ridge/ECFP4 pre-check, against 18.9-24.6% for the
    others). Every previously measured null sat on a poorly fit endpoint, so "TTT does nothing when
    cLogP is unrelated" and "TTT does nothing when the model is weak" predicted the same thing.
    Here they do not: a clear gain refutes the correlation claim, and a null cannot be blamed on
    model quality.
    """
    return _adme_fang("mdr1_er_fang", **kw)


def synthetic(n: int = 240, seed: int = 0, **kw) -> Endpoint:
    """A tiny offline endpoint for smoke tests and CI — no files, no network.

    Molecules are short deterministic SMILES; the target is a noisy linear function of cLogP and
    heavy-atom count, so the ladder ordering is qualitatively the real one at negligible cost.
    """
    from rdkit import Chem
    from rdkit.Chem import Crippen

    rng = np.random.default_rng(seed)
    heads = ["", "O", "N", "F", "Cl", "Br", "OC", "N(C)C"]
    tails = ["", "O", "C(=O)O", "c1ccccc1", "C#N", "S", "C(F)(F)F", "N1CCOCC1"]
    # Chain length, head and tail must vary on independent indices — cycling them all on `i % 8`
    # makes them perfectly correlated and yields 8 distinct molecules instead of ~1000.
    smiles: list[str] = []
    seen: set[str] = set()
    for i in range(len(heads) * len(tails) * 16):
        chain = "C" * (1 + (i // (len(heads) * len(tails))) % 16)
        cand = f"{heads[i % len(heads)]}{chain}{tails[(i // len(heads)) % len(tails)]}"
        if cand in seen or Chem.MolFromSmiles(cand) is None:
            continue
        seen.add(cand)
        smiles.append(cand)
        if len(smiles) == n:
            break
    if len(smiles) < n:
        raise RuntimeError(f"synthetic template space exhausted at {len(smiles)} < {n} molecules")
    logp = np.array([Crippen.MolLogP(Chem.MolFromSmiles(s)) for s in smiles])
    heavy = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles], dtype=float)
    y = -0.7 * logp - 0.02 * heavy + rng.normal(0, 0.3, size=len(smiles))
    kw.setdefault("seed", seed)
    # Pinned to `raw`, and this is not the no-op it looks like. The templates compose as
    # head + chain + tail, so the generator emits both "OC" and "CO" — one molecule, two rows.
    # Curating collapses 240 -> 235 and rewrites 125 of 240 SMILES strings, which would move every
    # fast-test fixture in the repo. This endpoint's job is to be identical forever; there is also
    # nothing to curate, since these molecules are constructed rather than measured.
    kw.setdefault("curation", "raw")
    return endpoint_from_arrays("synthetic", smiles, y, **kw)


ENDPOINTS = {
    "esol_measured": esol_measured,
    "esol_delaney": esol_delaney,
    "esol_delaney_exact": esol_delaney_exact,
    "aqsoldb": aqsoldb,
    "lipophilicity": lipophilicity,
    "ld50_zhu": ld50_zhu,
    "caco2_wang": caco2_wang,
    "clearance_microsome": clearance_microsome,
    "hlm_fang": hlm_fang,
    "rlm_fang": rlm_fang,
    "solubility_fang": solubility_fang,
    "mdr1_er_fang": mdr1_er_fang,
    "synthetic": synthetic,
}


def load_endpoint(name: str, **kw) -> Endpoint:
    """Load a registered endpoint by name."""
    if name not in ENDPOINTS:
        raise ValueError(f"unknown endpoint {name!r}; have {sorted(ENDPOINTS)}")
    return ENDPOINTS[name](**kw)
