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
    folds/              the realised train/val/test assignment per endpoint x split x seed

The fold export exists because the availability statement makes a narrower claim than the obvious
one: curation and the random and scaffold splits are exactly reproducible, but the UMAP-cluster
split depends on the embedding library's numerics, so a reader is given the realised assignments
rather than asked to recreate them.

    uv run python scripts/prepare_deposit.py              # manifest + metadata, no fold export
    uv run python scripts/prepare_deposit.py --folds      # ...and export the fold assignments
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

# Every record file an artifact in the paper reads. Kept in step with `INPUTS` in
# scripts/paper_journal/build_artifacts.py, plus the `_bins` files that fig:failures needs.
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
    ("results/sun_aqsoldb_max.jsonl", "recipe screen on the development endpoint (docs/12)"),
    ("results/sun_aqsoldb_max_curves.jsonl", "...its per-epoch curves"),
    ("results/sun_aqsoldb_confirm.jsonl", "recipe confirmation at fresh seeds (docs/12)"),
    ("results/sun_aqsoldb_confirm_curves.jsonl", "...its per-epoch curves"),
    ("results/sun_split_mlp.jsonl", "split-point study across endpoints"),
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


def export_folds(out: Path) -> list[Path]:
    """Write the realised fold assignment per (endpoint, split, seed), as SMILES not indices.

    SMILES rather than row indices on purpose: an index is only meaningful against one curation
    version of one raw file, so it silently rots. A SMILES list is self-describing.

    Every fold is checked against its committed pin (`auxalign/data/paper_folds.json`) before it is
    written, and an existing file is checked rather than skipped: until 2026-10-15 an existing file
    was kept unread, so a stale fold could never be refreshed or even noticed. A mismatch is an
    error, never an overwrite -- the deposit is the authority the paper's numbers point at.
    """
    from auxalign.data.loaders import load_endpoint

    (out / "folds").mkdir(parents=True, exist_ok=True)
    pins = load_pins()
    written = []
    for ep_name in PAPER_ENDPOINTS:
        for split in PAPER_SPLITS:
            for seed in PAPER_SEEDS:
                fid = fold_id(ep_name, split, seed)
                dest = out / "folds" / f"{fid}.json"
                ep = load_endpoint(ep_name, split=split, seed=seed)
                pin = fold_pin(ep)
                if pin != pins[fid]:
                    raise SystemExit(f"{fid}: the loaded fold does not match its committed pin")
                smi = list(ep.smiles)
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
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(REPO / "deposit"))
    ap.add_argument("--folds", action="store_true", help="export the realised fold assignments")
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

    extra = export_folds(out) if args.folds else []

    lines, total, rows = [], 0, []
    for rel, what in RECORDS:
        p = REPO / rel
        digest, size = sha256_of(p), p.stat().st_size
        total += size
        lines.append(f"{digest}  {Path(rel).name}")
        rows.append((Path(rel).name, size, what))
    for p in sorted(extra):
        lines.append(f"{sha256_of(p)}  folds/{p.name}")
        total += p.stat().st_size

    (out / "MANIFEST.sha256").write_text("\n".join(lines) + "\n")

    readme = [
        "# Per-cell records for the auxalign test-time-training paper",
        "",
        f"Produced from https://github.com/HFooladi/auxalign at commit `{commit}`.",
        "",
        "Every figure, table and quoted number in the paper is built from these files by",
        "`scripts/paper_journal/build_artifacts.py` in that repository. The raw input datasets are",
        "NOT here: they are public, and `src/auxalign/data/manifest.py` pins each one's SHA-256,",
        "its source and the command that obtains it (`auxalign fetch-data` verifies them).",
        "",
        "Verify this archive with `sha256sum -c MANIFEST.sha256`.",
        "",
        "## Files",
        "",
        "| file | size | what it is |",
        "|---|---|---|",
    ]
    readme += [f"| `{n}` | {s / 1e6:.1f} MB | {w} |" for n, s, w in rows]
    if extra:
        readme += [
            f"| `folds/` | {len(extra)} files | realised train/val/test SMILES per "
            "endpoint x split x seed |",
        ]
    from auxalign.data.manifest import RAW_FILES, TDC_PACKAGE

    readme += [
        "",
        "## Raw inputs (not redistributed; verify with `auxalign fetch-data`)",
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
        "library's own numerics, so the realised assignments are deposited rather than left for a",
        "reader to recreate.",
        "",
        "## One record per cell",
        "",
        "Each line of a `*.jsonl` is one measurement: an (endpoint, split, seed, architecture,",
        "regime, aux weight, aux task, TTT arm, steps, learning rate) cell with its unadapted and",
        "adapted MAE, the per-sample alignment statistics, the auxiliary-loss floor, and the",
        "clustered interval. The key fields are documented in the repository's `CLAUDE.md`.",
    ]
    (out / "README.md").write_text("\n".join(readme) + "\n")

    (out / "zenodo.json").write_text(
        json.dumps(
            {
                "title": "Per-cell records for: test-time training on a computable auxiliary task",
                "upload_type": "dataset",
                "description": (
                    "Per-cell measurement records behind every figure and table of the paper. "
                    f"Produced from github.com/HFooladi/auxalign at commit {commit}. "
                    "Raw input datasets are public and checksum-pinned in that repository."
                ),
                "license": "cc-by-4.0",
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
                tf.add(p, arcname=f"folds/{p.name}")
            for n in ("MANIFEST.sha256", "README.md"):
                tf.add(out / n, arcname=n)
        print(f"  {tgz} ({tgz.stat().st_size / 1e6:.0f} MB)")

    print(f"\nwrote {out}/MANIFEST.sha256, README.md, zenodo.json")
    print(
        f"  {len(RECORDS)} record files, {total / 1e6:.0f} MB"
        + (f", {len(extra)} folds" if extra else "")
    )
    print("\nNEXT (yours, not mine): create the deposit, upload, mint the DOI, then replace")
    print("  \\datadoi in paper_journal/back/declarations.tex and the release tag beside it.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
