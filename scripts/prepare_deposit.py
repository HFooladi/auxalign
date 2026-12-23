#!/usr/bin/env python3
"""Assemble everything the paper's data-availability statement promises, ready to upload.

`results/` is not version controlled and is ~270 MB for the files the paper reads, so the
availability statement points at a deposit. This script produces that deposit's contents, its
checksums and its metadata; **it does not upload anything.** Minting a DOI is an account action,
and publishing data to an external service is a decision to take deliberately rather than a step to
automate.

What it writes into `--out` (default `deposit/`):

    MANIFEST.sha256     one line per file, `sha256sum -c` compatible
    README.md           what each file is, how it was produced, how to use it
    zenodo.json         draft deposit metadata (title, creators, licence, keywords)
    folds/              the realized train/val/test assignment per endpoint x split x seed
    datasets/           one curated CSV per endpoint: SMILES, label, scaffold, all 15 fold columns
    raw/                the checksummed raw input files, byte-for-byte (data/raw/ in the repo)
    DATASETS.md         the data card: sources, licences, units, curation, splits, how to cite

The fold export exists because the availability statement makes a narrower claim than the obvious
one: curation and the random and scaffold splits are exactly reproducible, but the UMAP-cluster
split depends on the embedding library's numerics, so a reader is given the realized assignments
rather than asked to recreate them.

    uv run python scripts/prepare_deposit.py              # manifest + metadata, no fold export
    uv run python scripts/prepare_deposit.py --folds      # ...and export the fold assignments
    uv run python scripts/prepare_deposit.py --datasets   # ...and the raw + curated datasets
    uv run python scripts/prepare_deposit.py --archive    # ...and tar.gz the result
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

# Every record file an artifact in the paper reads, plus the SI agreement checks and the screens
# that record how the recipe was chosen. It must cover `INPUTS` in
# scripts/paper_journal/build_artifacts.py -- `tests/test_deposit_covers_inputs.py` fails when it
# does not. Until 2026-12-15 nothing checked that, and nine files the builder read were missing
# here, so the deposit could not have rebuilt the paper.
RECORDS = [
    # Scored on the whole test fold (docs/13 §9, docs/14 §11): what the paper reports.
    ("results/paper_main_full.jsonl", "docs/13 run: five endpoints, 21,000 cells, whole test fold"),
    ("results/paper_main_full_curves.jsonl", "docs/13 per-epoch curves (the training-health gate)"),
    ("results/paper_main_full_bins.jsonl", "docs/13 per-similarity-bin records (fig:failures)"),
    ("results/paper_adme_full.jsonl", "docs/14 run: four Biogen endpoints, 16,800 cells"),
    ("results/paper_adme_full_curves.jsonl", "docs/14 per-epoch curves"),
    ("results/paper_adme_full_bins.jsonl", "docs/14 per-similarity-bin records"),
    ("results/paper_clogp_rawbits_full.jsonl", "cLogP-as-input baseline, nine endpoints"),
    ("results/paper_clogp_rawbits_full_curves.jsonl", "...its per-epoch curves"),
    # The same baseline with the Morgan bits z-scored too: SI, the cost of that rescaling.
    ("results/paper_clogp_feature_full.jsonl", "SI: feature baseline, bits z-scored, five"),
    ("results/paper_clogp_feature_adme_full.jsonl", "SI: feature baseline, bits z-scored, four"),
    # The same trained models scored on at most 256 test molecules per fold: the SI agreement check.
    ("results/paper_main.jsonl", "SI: the docs/13 run scored on <=256 test molecules per fold"),
    ("results/paper_adme.jsonl", "SI: the docs/14 run scored on <=256 test molecules per fold"),
    # The recipe sensitivity on the WHOLE test fold -- what fig:recipe and fig:si:grid report.
    ("results/sun_aqsoldb_recipe_full.jsonl", "recipe sensitivity, whole test fold (fig:recipe)"),
    ("results/sun_aqsoldb_recipe_full_curves.jsonl", "...its per-epoch curves"),
    # The frozen recipe at held-out seeds 5-9, whole test fold -- the replication the text quotes.
    (
        "results/sun_aqsoldb_freshseeds_full.jsonl",
        "frozen recipe at held-out seeds 5-9, whole test fold",
    ),
    ("results/sun_aqsoldb_freshseeds_full_curves.jsonl", "...its per-epoch curves"),
    # The three screens below also ran at instance_cap 256, and the deposit says so on each line:
    # they are the exploratory record of how the recipe was CHOSEN (docs/12), not the source of any
    # number the paper reports. Their per-epoch curves are measured on the train and validation
    # folds, which the cap never touches. Nothing in the paper reads them since tab:si:health was
    # dropped (2026-12-23); they ship as the record of the selection only.
    (
        "results/sun_aqsoldb_max.jsonl",
        "recipe screen, development endpoint, <=256 test molecules per fold (docs/12)",
    ),
    ("results/sun_aqsoldb_max_curves.jsonl", "...its per-epoch curves (train/val, uncapped)"),
    (
        "results/sun_aqsoldb_confirm.jsonl",
        "recipe confirmation at fresh seeds, <=256 test molecules per fold (docs/12)",
    ),
    ("results/sun_aqsoldb_confirm_curves.jsonl", "...its per-epoch curves (train/val, uncapped)"),
    (
        "results/sun_split_mlp.jsonl",
        "split-point study across endpoints, <=256 test molecules per fold",
    ),
    # The descriptor-choice run of docs/17: nine endpoints x eight computable auxiliaries.
    (
        "results/paper_descriptors.jsonl",
        "docs/17 run: nine endpoints x eight auxiliary descriptors",
    ),
    ("results/paper_descriptors_curves.jsonl", "...its per-epoch curves"),
    (
        "results/paper_descriptors_numbers.json",
        "docs/17 statistics, written by scripts/paper_descriptor_results.py",
    ),
    # The gain against the number of adaptation steps, all nine endpoints.
    ("results/paper_steps.jsonl", "adaptation-steps run, K in {1, 3, 10, 30, 100}, nine endpoints"),
    # The AqSolDB models of the recipe files above, adaptation scored on the VALIDATION fold.
    ("results/sun_aqsoldb_val_grid.jsonl", "recipe grid scored on the validation fold (selection)"),
    ("results/sun_aqsoldb_val_recipe.jsonl", "recipe axes scored on the validation fold"),
    # Label-free or descriptive quantities the figures read, precomputed because each costs minutes.
    ("results/split_stats.jsonl", "train/test distance per fold, from `auxalign split-stats`"),
    (
        "results/descriptor_dominance.json",
        "|r(descriptor, label)| per endpoint, from scripts/descriptor_axis.py",
    ),
    (
        "results/invariance_folds.json",
        "per-fold correlation axis and matched nulls, from scripts/invariance_axis.py",
    ),
    # Not an input the builder requires -- it refits the embedding when this is absent -- but with
    # it the chemical-space figure comes out identical instead of as a fresh UMAP layout.
    ("results/fig_split_space.npz", "2-D embedding drawn in the chemical-space figure (a cache)"),
    (
        "results/dependence_axis.json",
        "non-linear dependence per endpoint x descriptor, from scripts/dependence_axis.py",
    ),
]

from auxalign.data.paper_folds import (  # noqa: E402  (after the sys.path insert)
    FOLDS,
    PAPER_ENDPOINTS,
    PAPER_SEEDS,
    PAPER_SPLITS,
    fold_id,
    fold_pin,
    load_pins,
    sha_of_smiles,
)


def sha256_of(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def export_folds(out: Path, *, folds: bool = True, datasets: bool = False) -> list[Path]:
    """Write the realized fold assignment per (endpoint, split, seed), and/or one curated table per
    endpoint. One pass over the 135 folds feeds both, so each fold is loaded and pin-checked once.

    Folds are SMILES rather than row indices on purpose: an index is only meaningful against one
    curation version of one raw file, so it silently rots. A SMILES list is self-describing.

    Every fold is checked against its committed pin (`auxalign/data/paper_folds.json`) before it is
    written, and an existing file is checked rather than skipped: until 2026-10-15 an existing file
    was kept unread, so a stale fold could never be refreshed or even noticed. A mismatch is an
    error, never an overwrite -- the deposit is the authority the paper's numbers point at.

    The dataset table (`datasets/<endpoint>.csv`) is the curated molecule set with its label in the
    endpoint's own units (`Endpoint.y_label`, before standardization), its Murcko scaffold, and one
    column per (split, seed) saying train/val/test. Curation does not depend on the split, so the
    molecule set and labels must be identical across all 15 loads; that is asserted, not assumed.
    """
    import csv

    from auxalign.data.loaders import load_endpoint

    if folds:
        (out / "folds").mkdir(parents=True, exist_ok=True)
    if datasets:
        (out / "datasets").mkdir(parents=True, exist_ok=True)
    pins = load_pins()
    written = []
    for ep_name in PAPER_ENDPOINTS:
        base = None  # (smiles, y_label, scaffolds) from the first load of this endpoint
        membership: dict[str, list[str]] = {}
        for split in PAPER_SPLITS:
            for seed in PAPER_SEEDS:
                fid = fold_id(ep_name, split, seed)
                ep = load_endpoint(ep_name, split=split, seed=seed)
                pin = fold_pin(ep)
                if pin != pins[fid]:
                    raise SystemExit(f"{fid}: the loaded fold does not match its committed pin")
                smi = list(ep.smiles)
                if base is None:
                    base = (smi, ep.y_label, list(ep.scaffolds))
                elif smi != base[0] or not (ep.y_label == base[1]).all():
                    raise SystemExit(f"{fid}: curated molecules or labels differ across splits")
                col = [""] * len(smi)
                for w in FOLDS:
                    for i in ep.idx(w):
                        col[i] = w
                if "" in col:
                    raise SystemExit(f"{fid}: a molecule is in no fold")
                membership[f"{split}_s{seed}"] = col
                if not folds:
                    continue
                dest = out / "folds" / f"{fid}.json"
                record = {
                    "endpoint": ep_name,
                    "split": split,
                    "seed": seed,
                    "curation": ep.curation,
                    "featurizer": ep.featurizer,
                    "y_mean": ep.y_mean,
                    "y_std": ep.y_std,
                    "train": [smi[i] for i in ep.train],
                    "val": [smi[i] for i in ep.val],
                    "test": [smi[i] for i in ep.test],
                    # The digest each result row carries as `test_fold_sha` (sorted SMILES).
                    **{f"sha_{w}": pin[f"sha_{w}"] for w in FOLDS},
                }
                if dest.exists():
                    old = json.loads(dest.read_text())
                    for w in FOLDS:
                        if sha_of_smiles(old[w]) != pin[f"sha_{w}"]:
                            raise SystemExit(f"{dest}: deposited {w} fold differs from the pin")
                    if all(k in old for k in record) and old == json.loads(json.dumps(record)):
                        written.append(dest)
                        continue
                dest.write_text(json.dumps(record, indent=0))
                written.append(dest)
                print(f"  folds: {dest.name} ({len(ep.train)}/{len(ep.val)}/{len(ep.test)})")
        if datasets:
            smi, y, scaf = base
            dest = out / "datasets" / f"{ep_name}.csv"
            with open(dest, "w", newline="") as fh:
                wr = csv.writer(fh)
                wr.writerow(["smiles", "y", "murcko_scaffold", *membership])
                for i in range(len(smi)):
                    # %.10g round-trips the float32 the model trained on, and keeps group means.
                    row = [smi[i], f"{y[i]:.10g}", scaf[i]]
                    wr.writerow(row + [c[i] for c in membership.values()])
            written.append(dest)
            print(f"  datasets: {dest.name} ({len(smi)} molecules, {len(membership)} folds)")
    return written


def copy_raw(out: Path) -> list[Path]:
    """Copy the checksummed raw inputs of the nine paper endpoints, verifying each hash first."""
    import shutil

    from auxalign.data.loaders import _REPO
    from auxalign.data.manifest import RAW_FILES

    (out / "raw").mkdir(parents=True, exist_ok=True)
    written = []
    for key, rf in RAW_FILES.items():
        if key == "esol":  # Phase-0 rig control, not a paper endpoint
            continue
        src = Path(_REPO) / rf.path
        if sha256_of(src) != rf.sha256:
            raise SystemExit(f"{rf.path}: sha256 does not match the manifest; not depositing it")
        dest = out / "raw" / src.name
        shutil.copyfile(src, dest)
        written.append(dest)
    shutil.copyfile(Path(_REPO) / "data/raw/README.md", out / "raw" / "README.md")
    written.append(out / "raw" / "README.md")
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(REPO / "deposit"))
    ap.add_argument("--folds", action="store_true", help="export the realized fold assignments")
    ap.add_argument(
        "--datasets",
        action="store_true",
        help="export the raw inputs, one curated CSV per endpoint, and DATASETS.md",
    )
    ap.add_argument("--archive", action="store_true", help="also write deposit.tar.gz")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, text=True
        ).strip()
    except Exception:
        commit = "unknown"

    missing = [rel for rel, _ in RECORDS if not (REPO / rel).exists()]
    if missing:
        print(f"missing record file(s): {missing}")
        return 1

    extra = []
    if args.folds or args.datasets:
        extra += export_folds(out, folds=args.folds, datasets=args.datasets)
    if args.datasets:
        extra += copy_raw(out)
        card = REPO / "DATASETS.md"
        (out / "DATASETS.md").write_text(card.read_text())
        extra.append(out / "DATASETS.md")

    lines, total, rows = [], 0, []
    for rel, what in RECORDS:
        p = REPO / rel
        digest, size = sha256_of(p), p.stat().st_size
        total += size
        lines.append(f"{digest}  {Path(rel).name}")
        rows.append((Path(rel).name, size, what))
    for p in sorted(extra):
        lines.append(f"{sha256_of(p)}  {p.relative_to(out).as_posix()}")
        total += p.stat().st_size

    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")

    readme = [
        "# Per-cell records for the auxalign test-time-training paper",
        "",
        f"Produced from https://github.com/HFooladi/auxalign at commit `{commit}`.",
        "",
        "Every figure, table and quoted number in the paper is built from these files by",
        "`scripts/paper_journal/build_artifacts.py` in that repository. `DATASETS.md` is the data",
        "card for the nine endpoints: sources, licences, units, curation and splits.",
        "",
        "Verify this archive with `sha256sum -c MANIFEST.sha256`. To rebuild the paper's figures,",
        "tables and numbers, copy the `*.jsonl`, `*.json` and `*.npz` files into the repository's",
        "`results/` directory and run `make artifacts` (REPRODUCING.md in the repository).",
        "",
        "## Files",
        "",
        "| file | size | what it is |",
        "|---|---|---|",
    ]
    readme += [f"| `{n}` | {s / 1e6:.1f} MB | {w} |" for n, s, w in rows]
    n_in = {d: sum(1 for p in extra if p.parent.name == d) for d in ("folds", "datasets", "raw")}
    if n_in["folds"]:
        readme += [
            f"| `folds/` | {n_in['folds']} files | realized train/val/test SMILES per "
            "endpoint x split x seed |",
        ]
    if n_in["datasets"]:
        readme += [
            f"| `datasets/` | {n_in['datasets']} files | curated molecules per endpoint: SMILES, "
            "label, Murcko scaffold, and train/val/test for all 15 split x seed folds |",
        ]
    if n_in["raw"]:
        readme += [
            f"| `raw/` | {n_in['raw']} files | the checksummed raw inputs, byte-for-byte, with "
            "their sources and licences (`raw/README.md`) |",
        ]
    if (out / "DATASETS.md").exists() and args.datasets:
        readme += ["| `DATASETS.md` | | the data card |"]
    from auxalign.data.manifest import RAW_FILES, TDC_PACKAGE

    readme += [
        "",
        "## Raw inputs (in `raw/` when built with `--datasets`; `auxalign fetch-data` verifies)",
        "",
        f"TDC files were exported with {TDC_PACKAGE}.",
        "",
        "| dataset | sha256 | source |",
        "|---|---|---|",
    ]
    readme += [
        f"| `{k}` | `{f.sha256}` | {f.source} |" for k, f in RAW_FILES.items() if k != "esol"
    ]
    readme += [
        "",
        "## Why the fold assignments are included",
        "",
        "Structure curation and the random and scaffold splits are exactly reproducible from the",
        "checksummed raw files at a fixed seed. The UMAP-cluster split depends on the embedding",
        "library's own numerics, so the realized assignments are deposited rather than left for a",
        "reader to recreate.",
        "",
        "## One record per cell",
        "",
        "Each line of a `*.jsonl` is one measurement: an (endpoint, split, seed, architecture,",
        "regime, aux weight, aux task, TTT arm, steps, learning rate) cell with its unadapted and",
        "adapted MAE, the per-sample alignment statistics, the auxiliary-loss floor, and the",
        "clustered interval. The fields are documented in the repository's `docs/record_schema.md`.",
    ]
    (out / "README.md").write_text("\n".join(readme) + "\n")

    (out / "zenodo.json").write_text(
        json.dumps(
            {
                "title": (
                    "Per-cell records for: Test-time training in molecular machine learning: "
                    "insights from molecular property prediction"
                ),
                "upload_type": "dataset",
                "description": (
                    "Per-cell measurement records behind every figure and table of the paper. "
                    f"Produced from github.com/HFooladi/auxalign at commit {commit}. "
                    "Includes the checksummed raw inputs and the curated nine-endpoint datasets "
                    "with their train/val/test assignments."
                ),
                # ShareAlike because two inputs (AZ lipophilicity and microsomal clearance) come
                # from ChEMBL, CC BY-SA 3.0; the rest are CC BY 4.0, which BY-SA may adapt.
                "license": "cc-by-sa-4.0",
                "creators": [{"name": "[AUTHOR PENDING]", "affiliation": "[AFFILIATION PENDING]"}],
                "keywords": [
                    "test-time training",
                    "molecular property prediction",
                    "ADMET",
                    "auxiliary task",
                    "distribution shift",
                    "cheminformatics",
                ],
                "related_identifiers": [
                    {
                        "identifier": "https://github.com/HFooladi/auxalign",
                        "relation": "isSupplementTo",
                        "scheme": "url",
                    }
                ],
            },
            indent=2,
        )
        + "\n"
    )

    if args.archive:
        tgz = out.parent / "deposit.tar.gz"
        print(f"  writing {tgz} ...")
        with tarfile.open(tgz, "w:gz") as tf:
            for rel, _ in RECORDS:
                tf.add(REPO / rel, arcname=Path(rel).name)
            for p in sorted(extra):
                tf.add(p, arcname=p.relative_to(out).as_posix())
            for n in ("MANIFEST.sha256", "README.md"):
                tf.add(out / n, arcname=n)
        print(f"  {tgz} ({tgz.stat().st_size / 1e6:.0f} MB)")

    print(f"\nwrote {out}/MANIFEST.sha256, README.md, zenodo.json")
    print(
        f"  {len(RECORDS)} record files, {total / 1e6:.0f} MB"
        + (f", {len(extra)} dataset/fold files" if extra else "")
    )
    print("\nNEXT (yours, not mine): create the deposit, upload, mint the DOI, then replace")
    print("  \\datadoi in paper_journal/back/declarations.tex and the release tag beside it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
