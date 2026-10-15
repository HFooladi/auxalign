"""Settings that change the numbers but are not part of a dedup key.

A checkpoint key answers "have I computed this cell?". It deliberately excludes things like the
training budget, because they are properties of the *sweep* rather than of the cell — so two runs
that differ on one of them produce different numbers under identical keys, and a resume or a merge
interleaves them without a word.

That is not hypothetical here. The main-head ordering fix in `models/model.py` changes every trained
trunk and no key field, so resuming a file written before it would keep every stale row and report
the sweep as complete — indistinguishable from a clean resume.

The repair is not to grow the key (that invalidates every historical row, which `CLAUDE.md` explains
at length) but to record the settings and refuse the mix.
"""

from __future__ import annotations


def device_kind(device) -> str:
    """`cuda:2` and `cuda:3` are the same numerics; cpu and cuda are not.

    `CLAUDE.md` records the same code and seeds giving `null_random` cosines of 0.085 on CPU against
    0.037 on GPU, so the accelerator is part of a row's provenance and the card index is not.
    """
    d = str(device)
    return "cuda" if d.startswith("cuda") else d


def guard(records, want: dict, *, path: str = "checkpoint", fields=None) -> None:
    """Raise if any completed row was produced under settings other than `want`.

    A row missing the fields entirely counts as a mismatch: it predates provenance recording, which
    means it predates the ordering fix, which means it is not comparable with anything written now.
    """
    fields = list(fields or want)
    bad: dict[tuple, int] = {}
    for r in records:
        if r.get("skip_reason"):
            continue
        # A sentinel, not `.get(k)`: since `instance_cap: null` became a legal setting, a row
        # MISSING the field would otherwise read as None and pass as a match.
        got = tuple((k, r.get(k, "<missing>")) for k in fields)
        if dict(got) != {k: want[k] for k in fields}:
            bad[got] = bad.get(got, 0) + 1
    if not bad:
        return
    lines = [f"    {n} row(s): " + ", ".join(f"{k}={v!r}" for k, v in g) for g, n in bad.items()]
    raise ValueError(
        f"{path} holds rows produced under different settings from this run, at keys this run "
        f"would treat as already done:\n"
        + "\n".join(lines)
        + "\n    this run: "
        + ", ".join(f"{k}={want[k]!r}" for k in fields)
        + "\n  Rows with no provenance predate the main-head ordering fix and are not comparable "
        "with rows written after it.\n  Write to a fresh results directory, or backfill the old "
        "file if you are certain the settings match."
    )
