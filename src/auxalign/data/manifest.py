"""Where every raw dataset came from, and what it must hash to.

**Why this file exists.** `.gitignore` said the raw datasets are "Copied in by `auxalign fetch-data`
from sibling repos" — and `auxalign fetch-data` did not exist. A dead reference in the data story is
worse than no reference: a reader following it finds nothing, and nobody on this side notices,
because the loaders read the sibling repos directly and work fine on this host.

Since 2026-10-20 the files are vendored in ``data/raw/`` and git-tracked, so a clone carries its own
inputs. Before that the loaders read the sibling repos, where the Biogen CSV had never been
committed. Moving them changed no byte: every sha256 below is the one recorded on 2026-10-05.

So the manifest records, per file: the path the loaders resolve, the sha256 it must have, the
original public source, and how it was obtained. `auxalign fetch-data` verifies the first two and
prints the last two for anything missing. That is the honest shape of the problem — most of these
are TDC exports, and TDC distributes through the `PyTDC` package rather than stable raw URLs, so for
those the reproducible instruction is a two-line snippet, not a download.

The checksums are of the files this project actually measured, recorded 2026-10-05. A dataset that
is silently revised upstream is the failure this catches: a reader whose `aqsoldb` hashes
differently is not running our experiment, however similar the numbers look.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RawFile:
    path: str  # relative to the repo root, resolved by data.loaders._resolve
    sha256: str
    lines: int  # including the header, as `wc -l` counts it
    source: str  # where it came from, in words
    howto: str  # what a reader runs to obtain it
    url: str | None = None  # only when a stable direct URL exists


# TDC's ADME/Tox groups are fetched through the package, which writes a `.tab` per dataset. The
# snippet is the acquisition instruction; the sha256 pins the revision we measured. The files were
# written 2026-06-05..08 in the sibling project `focalign`, whose uv.lock pins PyTDC 1.1.15. That is
# the best available statement of the package version; a different PyTDC may export a file with
# other column names (ld50_zhu and clearance_microsome carry the older `X`/`ID` headers) and so a
# different hash, which is exactly what the sha256 is here to catch.
TDC_PACKAGE = "PyTDC 1.1.15"


def _tdc(name: str, group: str, path: str, sha: str, lines: int) -> RawFile:
    return RawFile(
        path=path,
        sha256=sha,
        lines=lines,
        source=f"Therapeutics Data Commons, {group} group, dataset {name!r}",
        howto=(
            f'python -c "from tdc.single_pred import {group}; '
            f'{group}(name={name!r}, path={str(Path(path).parent)!r})"'
        ),
    )


RAW_FILES: dict[str, RawFile] = {
    "aqsoldb": _tdc(
        "Solubility_AqSolDB",
        "ADME",
        "data/raw/solubility_aqsoldb.tab",
        "0b593f7b55abbe477ba4284aefd7b5450551f4ed21ac4aed80a097931141c9a4",
        9983,
    ),
    "lipophilicity": _tdc(
        "Lipophilicity_AstraZeneca",
        "ADME",
        "data/raw/lipophilicity_astrazeneca.tab",
        "14add1edb356e62f78256ff964c0cbba03c007be3ff48d6d4c18679f307f1d4c",
        4201,
    ),
    "caco2_wang": _tdc(
        "Caco2_Wang",
        "ADME",
        "data/raw/caco2_wang.tab",
        "447d9f1af487c06b080145a2361dbe45af5b27afc83e1a975dd29b9ea535d6ab",
        911,
    ),
    "clearance_microsome": _tdc(
        "Clearance_Microsome_AZ",
        "ADME",
        "data/raw/clearance_microsome_az.tab",
        "4c9047dc1860cc05d5bdc09aa9cfef86a40740605c2ff06990b1fceb6085db9d",
        1103,
    ),
    "ld50_zhu": _tdc(
        "LD50_Zhu",
        "Tox",
        "data/raw/ld50_zhu.tab",
        "fdae7cfe7840fcca3341be0126cb6cbf1b16a4fcde42865f98cb9ca607f5ff16",
        7386,
    ),
    # MoleculeNet's Delaney, used by the three `esol_*` endpoints (Phase-0 rig controls, not paper
    # endpoints). DeepChem serves it directly, so this one has a real URL.
    "esol": RawFile(
        path="data/raw/delaney-processed.csv",
        sha256="8c06a76f0c6487d29ab0f903e6a7a7139f189ab3c1178f159c8be8964602f189",
        lines=1129,
        source="MoleculeNet / Delaney (ESOL), via DeepChem",
        howto="curl -fsSLO https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv",
        url="https://deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv",
    ),
    # The four Biogen ADME endpoints. One public CSV, CC-BY-4.0, with a stable raw URL -- the only
    # dataset here a reader can obtain in one command with no package involved.
    "adme_fang": RawFile(
        path="data/raw/ADME_public_set_3521.csv",
        sha256="2cfabc2667740c224487876c33b23124159ef43294e0f9e4d926cb6276c95a3b",
        lines=3521,
        source="Fang et al. 2023, Biogen public ADME set (CC-BY-4.0); Polaris `biogen/adme-fang-v1`",
        howto=(
            "curl -fsSL -o ADME_public_set_3521.csv https://raw.githubusercontent.com/"
            "molecularinformatics/Computational-ADME/main/ADME_public_set_3521.csv"
        ),
        url=(
            "https://raw.githubusercontent.com/molecularinformatics/"
            "Computational-ADME/main/ADME_public_set_3521.csv"
        ),
    ),
}


def sha256_of(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def check(root: str | Path) -> list[tuple[str, RawFile, str]]:
    """Verify every manifest entry under `root` (the repo).

    Returns one `(status, entry, detail)` per file, status in {"ok", "missing", "mismatch"}.
    Never raises: a reader running this wants the whole report, not the first failure.
    """
    out = []
    for key, rf in RAW_FILES.items():
        p = Path(root) / rf.path
        if not p.exists():
            out.append(("missing", rf, f"{key}: not found at {rf.path}"))
            continue
        got = sha256_of(p)
        if got != rf.sha256:
            out.append(("mismatch", rf, f"{key}: sha256 {got[:12]}… expected {rf.sha256[:12]}…"))
        else:
            out.append(("ok", rf, f"{key}: {rf.path}"))
    return out
