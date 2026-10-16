# Ported from ../focalign/focalign/data.py @ 2026-08-02.
# Divergences: featurizers/cache/scaffold extracted into their own module; the TDC loaders and the
# Task container moved to loaders.py / endpoint.py; `descriptor_names()` added so a Tier-A aux task
# can locate its own target inside the rdkit2d block (the leakage guard needs that index).
"""Input featurization: sparse ECFP bits, dense RDKit 2-D descriptors, and a content-keyed cache.

Two featurizers sit at opposite ends of the representational-entanglement axis focalign mapped:
sparse near-orthogonal Morgan bits (a wide MLP on these keeps tasks almost gradient-disjoint) and a
dense ~200-descriptor block. Which one is in use is a recorded axis, never an implicit default.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import AllChem, Crippen
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")  # RDKit's C++ logger is noisy on parse failures

# Repo-root .cache/, gitignored. Every entry is keyed on content, so deleting it costs only CPU.
CACHE_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))),
    ".cache",
)
os.makedirs(CACHE_DIR, exist_ok=True)

FP_RADIUS = 2
FP_BITS = 2048


def smiles_to_fp(smiles: str, radius: int = FP_RADIUS, n_bits: int = FP_BITS) -> np.ndarray | None:
    """Morgan (ECFP) fingerprint as a float32 bit vector, or None if unparseable."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = AllChem.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)


_DESC_CALC = None
_DESC_NAMES: list[str] | None = None


def _desc_calc():
    """Lazily build the RDKit calculator over all registered 2-D descriptors (~200 features)."""
    global _DESC_CALC, _DESC_NAMES
    if _DESC_CALC is None:
        from rdkit.Chem import Descriptors
        from rdkit.ML.Descriptors import MoleculeDescriptors

        _DESC_NAMES = [n for n, _ in Descriptors._descList]
        _DESC_CALC = MoleculeDescriptors.MolecularDescriptorCalculator(_DESC_NAMES)
    return _DESC_CALC


def descriptor_names() -> list[str]:
    """Names of the rdkit2d block's columns, in order.

    A Tier-A aux task predicting e.g. MolLogP must be able to tell whether that exact quantity is
    already an input column — which is what makes ``forbidden_featurizers`` checkable rather than
    a hand-maintained list.
    """
    _desc_calc()
    assert _DESC_NAMES is not None
    return list(_DESC_NAMES)


def smiles_to_rdkit2d(smiles: str) -> np.ndarray | None:
    """Dense ~200-dim RDKit 2-D physchem descriptor vector (float32), or None if unparseable.

    A few descriptors return inf/nan on some molecules; those entries are zeroed. Per-column
    scaling happens later, on the train fold only.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    arr = np.asarray(_desc_calc().CalcDescriptors(mol), dtype=np.float32)
    arr[~np.isfinite(arr)] = 0.0
    return arr


def smiles_to_morgan_clogp(smiles: str) -> np.ndarray | None:
    """Morgan bits with cLogP appended as one extra column, or None if unparseable.

    The baseline for "why not just give the model the descriptor?". cLogP is computable for any
    test molecule, so a model can simply take it as an input -- and that is the comparison a
    test-time-training claim built on cLogP has to beat.

    Deliberately NOT usable with the `clogp` auxiliary task: the target would literally be an input
    column. `clogp.forbidden_featurizers` names this featurizer, so `registry.compatible` refuses
    the pair loudly rather than measuring a tautology. That exclusivity is the point -- the feature
    baseline and the TTT recipe are alternatives, not a stack.

    The extra column is raw cLogP; `load_endpoint` standardizes every column on the train fold
    whenever the featurizer is not plain `morgan`, which is what keeps it on the same scale as the
    bits.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    gen = AllChem.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)
    fp = np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)
    return np.concatenate([fp, np.asarray([Crippen.MolLogP(mol)], dtype=np.float32)])


FEATURIZERS = {
    "morgan": smiles_to_fp,
    "rdkit2d": smiles_to_rdkit2d,
    "morgan_clogp": smiles_to_morgan_clogp,
    # The same 2049-column vector as `morgan_clogp`, scaled differently: see `UNSCALED_LEADING`.
    "morgan_clogp_rawbits": smiles_to_morgan_clogp,
}

# How many leading columns `endpoint_from_arrays` leaves UNSCALED for a featurizer it otherwise
# z-scores on the train fold. `morgan_clogp` z-scores all 2049 columns, the Morgan bits included,
# so as a baseline it changes two things at once against plain `morgan`: the bits are rescaled (a
# rare bit becomes up to +10 after clipping) AND cLogP is added. On mdr1_er_fang, where cLogP
# carries almost nothing about the label, that baseline improved the model on all 15 folds
# (docs/14 §12.1). `morgan_clogp_rawbits` keeps the bits at 0/1, exactly as the standard model
# sees them, and standardizes only the cLogP column -- the one-change baseline.
UNSCALED_LEADING = {"morgan_clogp_rawbits": FP_BITS}


def murcko_scaffold(smiles: str) -> str:
    """Bemis-Murcko scaffold SMILES, or "" if it cannot be computed.

    The clustering unit for every significance test in this repo. Molecules within an assay or a
    congeneric series share a scaffold, and treating them as independent is badly
    anti-conservative — MolTTT found 30 of 422 folds "significant" per-molecule and zero after
    clustering by this key.
    """
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(smiles=smiles, includeChirality=False)
    except Exception:
        return ""


def murcko_scaffolds(smiles_list) -> list[str]:
    """Vectorized :func:`murcko_scaffold`."""
    return [murcko_scaffold(s) for s in smiles_list]


def _content_key(name: str, smiles_list: list[str], featurizer: str) -> str:
    # Key on content as well as name: reusing a name for different molecules (a re-pulled CSV, a
    # filtered subset) must never return a stale cache, and morgan/rdkit2d must never collide.
    # The RDKit version is in the key too, as it already is for the curation cache: a Morgan bit
    # assignment or a descriptor can change between releases, and a cache that outlives the
    # toolkit that wrote it would silently hand the old features to the new code.
    sig = f"r{FP_RADIUS}b{FP_BITS}" if featurizer == "morgan" else featurizer
    content = hashlib.md5("\x01".join(smiles_list).encode()).hexdigest()[:8]
    return hashlib.md5(f"{name}|{sig}|{content}|rdkit{rdBase.rdkitVersion}".encode()).hexdigest()[
        :12
    ]


def featurize(name: str, smiles_list, featurizer: str = "morgan"):
    """Featurize a SMILES list, cached. Returns ``(X, kept_smiles, keep_idx)``.

    ``keep_idx`` indexes the input list; unparseable SMILES are dropped, so callers must subset
    their targets by it rather than assuming alignment.
    """
    smiles_list = list(smiles_list)
    if featurizer not in FEATURIZERS:
        raise ValueError(f"unknown featurizer {featurizer!r}; have {sorted(FEATURIZERS)}")
    key = _content_key(name, smiles_list, featurizer)
    prefix = "fp" if featurizer == "morgan" else featurizer
    path = os.path.join(CACHE_DIR, f"{prefix}_{name}_{key}.npz")
    if os.path.exists(path):
        d = np.load(path, allow_pickle=True)
        return d["X"], d["smiles"].tolist(), d["keep"]

    feat_fn = FEATURIZERS[featurizer]
    X, kept_smiles, keep = [], [], []
    for i, smi in enumerate(smiles_list):
        v = feat_fn(smi)
        if v is not None:
            X.append(v)
            kept_smiles.append(smi)
            keep.append(i)
    if not X:
        raise ValueError(f"{name!r}: no parseable SMILES out of {len(smiles_list)}")
    X = np.stack(X).astype(np.float32)
    keep = np.asarray(keep)
    # Atomic write: parallel sweeps share this cache directory.
    tmp = f"{path}.tmp{os.getpid()}.npz"
    np.savez_compressed(tmp, X=X, smiles=np.array(kept_smiles, dtype=object), keep=keep)
    os.replace(tmp, path)
    return X, kept_smiles, keep
