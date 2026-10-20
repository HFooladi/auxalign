# Ported from ../focalign/focalign/data.py::Task @ 2026-08-02.
# Divergences: renamed Task -> Endpoint (there is only one task here — the aux objectives are not
# Endpoints); added `scaffolds`, `sim_to_train`, `sim_bin` because every result in this repo is
# reported per similarity bin and every significance test clusters by scaffold.
"""The `Endpoint`: featurized molecules, standardized targets, splits, and shift bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Endpoint:
    """One molecular property-prediction dataset with a fixed split and its shift annotations.

    ``y`` is z-scored on the **train fold only**; ``inverse_y`` maps predictions back to raw units,
    which is where MAE must be computed (a z-scored MAE is not comparable across splits, because
    each split has its own train-fold variance).
    """

    name: str
    X: np.ndarray  # (N, D) float32 — morgan bits or standardized rdkit2d descriptors
    y: np.ndarray  # (N,) float32 — standardized on the train fold
    smiles: list[str]
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    y_mean: float = 0.0
    y_std: float = 1.0
    featurizer: str = "morgan"
    split: str = "random"
    seed: int = 0

    # Which structure-curation pipeline produced `smiles`. "raw" is the pre-2026-08 behaviour (no
    # standardization at all); "v1" desalts, strips stereo and resolves duplicate labels. This is a
    # recorded axis, not a footnote: the molecule set differs between the two, so every split,
    # scaler and result differs with it.
    curation: str = "raw"
    was_multicomponent: np.ndarray | None = None  # (N,) bool — a counterion was stripped
    curation_stats: dict | None = field(default=None, repr=False, compare=False)
    # (N,) float64 — the curated label in its own units, before standardization. `y` is this cast
    # to float32 and z-scored; kept so the deposit can publish the exact labels the model saw.
    y_label: np.ndarray | None = field(default=None, repr=False, compare=False)

    # Per-column input scaler; None for sparse ECFP bits, which need none. Stored so an external
    # evaluation set can be put on the identical scale.
    x_mean: np.ndarray | None = None
    x_std: np.ndarray | None = None

    # Shift bookkeeping, filled by `annotate_shift`.
    scaffolds: list[str] | None = None
    sim_to_train: np.ndarray | None = None  # (N,) mean top-k Tanimoto to the train fold
    sim_bin: np.ndarray | None = None  # (N,) bin index; only test rows are meaningful
    bin_log: dict | None = None

    _graphs: list | None = field(default=None, repr=False, compare=False)

    # ---------------------------------------------------------------- access
    def idx(self, which: str) -> np.ndarray:
        return {"train": self.train, "val": self.val, "test": self.test}[which]

    def split_arrays(self, which: str):
        i = self.idx(which)
        return self.X[i], self.y[i]

    def inverse_y(self, y_std_units: np.ndarray) -> np.ndarray:
        """Map standardized targets/predictions back to the endpoint's original units."""
        return np.asarray(y_std_units) * self.y_std + self.y_mean

    def graphs(self) -> list:
        """Lazily build and memoize per-molecule graphs (the GNN path only)."""
        if self._graphs is None:
            from ..models.graph import smiles_to_graph

            self._graphs = [smiles_to_graph(s) for s in self.smiles]
        return self._graphs

    def fold_sha(self, which: str) -> str:
        """SHA-256 of one fold's SMILES, sorted and newline-joined -- the fold's identity.

        Order-free, so it names the SET of molecules however a splitter happened to order the
        indices, and SMILES rather than indices because an index only means something against one
        curation of one raw file. `scripts/prepare_deposit.py` writes the same digest into every
        deposited fold, which is what lets a result row be matched to the exact fold it was
        measured on rather than to a (split, seed) label that a library upgrade could re-point.
        """
        import hashlib

        smi = sorted(self.smiles[int(i)] for i in self.idx(which))
        return hashlib.sha256("\n".join(smi).encode()).hexdigest()

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    # ------------------------------------------------------------- shift ---
    def annotate_shift(self, k: int = 5, min_bin_size: int = 30) -> Endpoint:
        """Compute Murcko scaffolds and per-molecule distance-to-train, and bin the test fold.

        Similarity is measured against the **train fold only** — including val would understate the
        shift. Bins are assigned on the test rows and back-filled to −1 elsewhere, so an accidental
        aggregation over train rows shows up as a nonsense bin rather than a plausible one.
        """
        from .featurize import murcko_scaffolds
        from .similarity import assign_bins, mean_topk_tanimoto, morgan_bits

        self.scaffolds = murcko_scaffolds(self.smiles)

        train_fps = morgan_bits([self.smiles[i] for i in self.train])
        all_fps = morgan_bits(self.smiles)
        self.sim_to_train = mean_topk_tanimoto(all_fps, train_fps, k=k)
        # A train molecule is in `train_fps`, so the line above scored it against itself at Tanimoto
        # 1.0 and `train_mean_sim` came back ~0.11 too high. Test and val rows are not in `train_fps`
        # and are left exactly as computed — that is what keeps every recorded `test_mean_sim` and
        # `val_mean_sim` bit-identical across this fix, so no existing result moves.
        self.sim_to_train[self.train] = mean_topk_tanimoto(
            train_fps, train_fps, k=k, exclude_self=True
        )

        bins = np.full(len(self.smiles), -1, dtype=int)
        test_bins, log = assign_bins(self.sim_to_train[self.test], min_bin_size=min_bin_size)
        bins[self.test] = test_bins
        self.sim_bin = bins
        self.bin_log = log
        return self

    def summary(self) -> dict:
        """Compact description for a run record — the shift is data, not a footnote."""
        out = {
            "endpoint": self.name,
            "curation": self.curation,
            "featurizer": self.featurizer,
            "split": self.split,
            "seed": self.seed,
            "n": len(self.smiles),
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "y_mean": self.y_mean,
            "y_std": self.y_std,
        }
        if self.sim_to_train is not None:
            out["test_mean_sim"] = float(self.sim_to_train[self.test].mean())
            out["train_mean_sim"] = float(self.sim_to_train[self.train].mean())
            # The val fold's own distance from train, which is NOT interchangeable with the test
            # fold's. `property_split` sorts and cuts, so on `mw`/`logp` the order is train=lowest,
            # val=middle, test=highest: val is shifted in the same direction but less far. Anything
            # that selects on val and scores on test has to be able to quote how much less.
            out["val_mean_sim"] = float(self.sim_to_train[self.val].mean())
        if self.scaffolds is not None:
            out["n_test_scaffolds"] = len({self.scaffolds[i] for i in self.test})
        if self.curation_stats is not None:
            # Five scalars, not the whole stats dict: this feeds record fields and log lines. The
            # per-reason breakdown is a different record shape and goes to its own file.
            st = self.curation_stats
            out["n_raw"] = st["n_raw"]
            out["n_rejected"] = st["n_rejected"]
            out["n_merged_rows"] = st["n_merged_rows"]
            out["n_dropped_conflict"] = st["n_dropped_conflict"]
            out["n_multicomponent"] = st["n_multicomponent"]
        return out
