# Ported from ../focalign/focalign/data.py::task_from_arrays @ 2026-08-02.
# Divergences: TDC network loaders replaced by on-disk readers (the files already exist in the
# sibling repos, and a network dependency in a measurement rig is a reproducibility hazard); an
# `esol_delaney` endpoint added as the Phase-0 positive control.
"""Endpoint construction and the dataset registry.

Every endpoint is built by one function, :func:`endpoint_from_arrays`, so featurization, splitting,
input scaling and target standardization happen identically regardless of source. Raw files are read
from the sibling repos; nothing here downloads.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from .endpoint import Endpoint
from .featurize import featurize
from .splits import DEFAULT_FRAC, Frac, make_split

# Sibling repos hold the raw data; auxalign reads it and never writes there.
# .../DomainAdapatation/auxalign/src/auxalign/data/loaders.py -> .../DomainAdapatation
_WORKSPACE = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 4))


def _resolve(*candidates: str) -> str:
    for rel in candidates:
        p = os.path.join(_WORKSPACE, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(
        f"none of {candidates} found under {_WORKSPACE}. "
        "These files live in the sibling repos (bitdrift/, focalign/); check they are present."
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
) -> Endpoint:
    """Featurize, split, scale, and standardize an endpoint from raw SMILES + targets.

    Order matters and is not negotiable: split first, then fit every scaler on the train fold only.
    Both the input scaler (dense featurizers) and the target scaler leak otherwise, and a leaked
    scaler manufactures exactly the systematic-bias effect this repo is trying to measure.
    """
    smiles_list = list(smiles_list)
    y_raw = np.asarray(y_raw, dtype=np.float32)
    X, smiles, keep = featurize(name, smiles_list, featurizer)
    y = y_raw[keep]

    tr, va, te = make_split(split, X=X, smiles=smiles, n=len(X), frac=frac, seed=seed)

    if subsample_train is not None and subsample_train < len(tr):
        tr = np.random.default_rng(1000 + seed).permutation(tr)[:subsample_train]

    x_mean = x_std = None
    if featurizer != "morgan":
        # float64 moments: a few descriptors (Ipc especially) overflow float32 when squared.
        Xtr = X[tr].astype(np.float64)
        x_mean = Xtr.mean(axis=0)
        x_std = Xtr.std(axis=0) + 1e-8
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
        x_mean=x_mean,
        x_std=x_std,
    )
    return ep.annotate_shift() if annotate else ep


# --------------------------------------------------------------------------- #
# Raw readers
# --------------------------------------------------------------------------- #
def _read_esol() -> pd.DataFrame:
    return pd.read_csv(_resolve("bitdrift/data/MoleculeNet/delaney-processed.csv"))


def _read_tdc_tab(rel: str) -> pd.DataFrame:
    """TDC `.tab` files are tab-separated with columns Drug_ID / Drug / Y.

    Some of the same-format files in the sibling data directory name the SMILES column ``X`` and the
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
    """Delaney ESOL, *measured* aqueous solubility (log mol/L), n≈1128."""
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
    smiles = df["smiles"].str.strip().tolist()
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
    """AqSolDB aqueous solubility via TDC (`Solubility_AqSolDB`), n≈9982. The Phase-1 primary."""
    df = _read_tdc_tab("focalign/data/solubility_aqsoldb.tab")
    return endpoint_from_arrays("aqsoldb", df["Drug"], df["Y"], **kw)


def lipophilicity(**kw) -> Endpoint:
    """AstraZeneca lipophilicity (logD7.4) via TDC, n≈4200. Second-endpoint generalization check."""
    df = _read_tdc_tab("focalign/data/lipophilicity_astrazeneca.tab")
    return endpoint_from_arrays("lipophilicity", df["Drug"], df["Y"], **kw)


def ld50_zhu(**kw) -> Endpoint:
    """Zhu acute oral toxicity, LD50 (log(1/(mol/kg))) via TDC, n≈7385.

    The **third-endpoint confound control**. Phases 0-3 ran on AqSolDB and lipophilicity, which are
    the two datasets in the workspace where cLogP is *most* dominant — |corr(clogp, y)| of 0.61 and
    0.42 respectively. Every conclusion about "predict the endpoint's dominant physicochemical
    descriptor" was therefore drawn where that descriptor is unusually strong.

    Here |corr(clogp, y)| = 0.22, roughly a third of AqSolDB's, on a dataset large enough to keep
    fold sizes and clustered statistics comparable — the smaller candidates (`clearance_hepatocyte`
    at 0.06, `vdss_lombardo` at 0.07) have n≈1100 and would put the per-cell resolution far above
    the effects under study.
    """
    df = _read_tdc_tab("focalign/data/ld50_zhu.tab")
    return endpoint_from_arrays("ld50_zhu", df["Drug"], df["Y"], **kw)


# The two below extend the cLogP-dominance axis from three points to five. The headline result is a
# trend in |corr(clogp, y)| — capture of the oracle headroom collapsing while the headroom itself
# stays flat — and three points is thin for a trend. Both are small (n < 1200), which is the price
# of reaching the ends of the axis: no large dataset in the workspace has weak cLogP dominance.
# Their folds hold ~90-110 test molecules against AqSolDB's ~1000, so their clustered intervals are
# visibly wider and must be reported that way rather than averaged in silently.


def caco2_wang(**kw) -> Endpoint:
    """Caco-2 cell permeability (log Papp, cm/s) via TDC, n≈910. |corr(clogp, y)| = 0.35.

    Fills the gap between lipophilicity (0.42) and `ld50_zhu` (0.22) on the dominance axis.
    Permeability is partly lipophilicity-driven and partly not, which is exactly the middle of the
    range the trend needs covered.
    """
    df = _read_tdc_tab("focalign/data/caco2_wang.tab")
    return endpoint_from_arrays("caco2_wang", df["Drug"], df["Y"], **kw)


def clearance_microsome(**kw) -> Endpoint:
    """AZ human liver microsome intrinsic clearance via TDC, n≈1102, **log10-transformed**.

    The low end of the dominance axis — cLogP carries almost no information about metabolic
    clearance (|corr(clogp, log10 y)| = 0.09). This is where the capture-vs-correlation trend
    predicts essentially zero benefit, so it is the point that can most cheaply falsify the trend
    rather than confirm it.

    **The log is not optional and not tuning.** TDC ships this target as raw intrinsic clearance in
    µL/min/mg: range 3-150, std 44.8, skew +1.61 — the only endpoint here that is not already a log
    quantity (logS, logD, log Papp, log(1/LD50) are all std 0.8-2.4 and near-symmetric). Trained on
    the raw scale it produces a baseline MAE of ~34.6 and, decisively, **the `oracle_residual`
    ceiling control fails**: it returns +0.03% against −9 to −12.6% on every other endpoint, because
    an MSE fit to a heavy-tailed target is dominated by a handful of large values. A cell whose
    ceiling control fails is uninterpretable by this repo's own rules, so the endpoint could not
    have been used untransformed. log10 takes the skew to +0.31 and leaves every value positive
    (min 3.0), making it commensurate with the other four rather than shifting it toward any
    particular answer.
    """
    df = _read_tdc_tab("focalign/data/clearance_microsome_az.tab")
    y = np.log10(np.clip(df["Y"].to_numpy(dtype=np.float64), 1e-3, None))
    return endpoint_from_arrays("clearance_microsome", df["Drug"], y, **kw)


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
    "synthetic": synthetic,
}


def load_endpoint(name: str, **kw) -> Endpoint:
    """Load a registered endpoint by name."""
    if name not in ENDPOINTS:
        raise ValueError(f"unknown endpoint {name!r}; have {sorted(ENDPOINTS)}")
    return ENDPOINTS[name](**kw)
