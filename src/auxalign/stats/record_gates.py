"""Two gates on *which record files may be read together*, both for bugs that are silent.

Neither condition is expressible in a `key_fields` tuple, which is why both were documented in
CLAUDE.md as things to remember rather than checks. They are checkable, and this module is the
check: `scripts/paper_journal/build_artifacts.py` calls both before it writes an artifact, so a
capped or incomparable file reaching the paper is a build failure instead of a wrong number.

**Gate 1 -- `assert_whole_fold`.** `instance_cap` caps how many test molecules each TTT cell
scores. It does *not* move the trunk: over the 1,008 joint cells `paper_main_full` (cap `null`) and
`sun_aqsoldb_max` (cap 256) share, `val_mae` agrees to EXACTLY 0.0 and `best_epoch` in 1008/1008,
while `base_mae` differs by a median 3.04% and up to 8.69%. `clearance_microsome` is the natural
control: its 110-molecule fold is under the cap, so there the two files agree bitwise. So a capped
row is the same model measured on a subsample -- fine as a screen, not a number the paper prints.
The paper reports whole-fold measurements only (2026-11-08).

**Gate 2 -- `assert_joint_comparable`.** Under `regime="joint"` the trunk is trained *through* one
aux head, and `sun.py` builds aux heads in ALPHABETICAL order, so an aux head's initialisation
depends on which other tasks the config lists. CLAUDE.md states the rule conservatively -- "never
compare a joint cell across two files whose configs list different aux tasks" -- and that is
STRICTER THAN THE REAL INVARIANT. Only the heads built *before* the objective's head consume RNG
ahead of it; heads built after it are inert, and the main head is built before all of them. So the
quantity that must match is the sorted head list UP TO AND INCLUDING the objective:

    prefix(objective) = sorted(h for h in head_names if h <= objective)

Measured, and this formula reproduces every case:

    aux          file A                     file B                      prefix equal?  trunks
    clogp        [clogp, null_random]       [clogp, null_random,        yes            identical
                                            oracle_label]                             (0.0, 63 cells)
    clogp        [clogp, null_random]       the nine of paper_          no             differ
                                            descriptors                                (val_mae 6.4e-2)
    null_random  [clogp, null_random]       -- ditto --                 no             differ

which is what makes `sun_split_mlp`'s three-task list usable beside the two-task runs, and what
keeps `paper_descriptors` out of them.
"""

from __future__ import annotations

import collections
import json
from pathlib import Path

# A row carries a test-fold measurement if it has one of these. Curve and split-stat records have
# none, so they are cap-irrelevant by construction rather than by exemption -- they are measured on
# the train and validation folds, which `instance_cap` never touches.
_MEASURED = ("base_mae", "ttt_mae", "delta_mae")


def _rows(path: str | Path):
    with open(path) as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def whole_fold_report(paths) -> dict[str, dict]:
    """`{path: {"measured": bool, "caps": {cap: n_rows}}}` -- the evidence, uninterpreted."""
    out: dict[str, dict] = {}
    for p in paths:
        p = Path(p)
        if not p.exists() or p.suffix != ".jsonl":
            continue
        caps: collections.Counter = collections.Counter()
        measured = False
        for r in _rows(p):
            if any(r.get(k) is not None for k in _MEASURED):
                measured = True
                caps[r.get("instance_cap")] += 1
        out[p.name] = {"measured": measured, "caps": dict(caps)}
    return out


def assert_whole_fold(paths, *, training_only: dict[str, str] | None = None) -> dict[str, dict]:
    """Raise unless every test-fold measurement in `paths` scored the whole fold.

    Only files that actually carry a measurement are judged; a curves or split-stats file has no
    test-fold quantity and is reported as such rather than skipped silently.

    `training_only` names files the reader takes ONLY train/validation fields from, mapped to the
    reason -- a capped file is perfectly usable for training health, since `instance_cap` never
    touches the train or validation folds. The exemption is a declaration, not a detection: the
    gate cannot see which fields a caller reads, so each entry carries its justification and every
    one is echoed by `whole_fold_summary` on each build, where a wrong exemption is visible instead
    of silent. Keep the set as small as the readers require.
    """
    training_only = training_only or {}
    rep = whole_fold_report(paths)
    for name, why in training_only.items():
        if name in rep:
            rep[name] = {**rep[name], "training_only": why}
    bad = {
        name: info["caps"]
        for name, info in rep.items()
        if info["measured"] and set(info["caps"]) != {None} and name not in training_only
    }
    if bad:
        lines = [
            "the paper reports whole-fold numbers only, but these inputs were scored on a "
            "capped subsample of the test fold:"
        ]
        for name, caps in sorted(bad.items()):
            shown = ", ".join(
                f"instance_cap={k!r}: {v:,} rows" for k, v in sorted(caps.items(), key=str)
            )
            lines.append(f"  {name}: {shown}")
        lines.append(
            "A capped row is the SAME trained model measured on fewer molecules (val_mae agrees "
            "to 0.0), so the fix is to re-measure those cells with `instance_cap: null`, never to "
            "rescale them. If the paper reads only train/validation fields out of one of these "
            "files, declare it in `training_only` with the reason instead."
        )
        raise AssertionError("\n".join(lines))
    return rep


def whole_fold_summary(rep: dict[str, dict]) -> str:
    """One line per judged file, so an exemption is visible in the build log."""
    lines = []
    for name, info in sorted(rep.items()):
        if not info["measured"]:
            lines.append(f"  {name}: no test-fold measurement (cap-irrelevant)")
            continue
        caps = "/".join(str(k) for k in sorted(info["caps"], key=str))
        why = info.get("training_only")
        if why:
            verdict = f"EXEMPT, train/val fields only -- {why}"
        elif set(info["caps"]) == {None}:
            verdict = "whole fold"
        else:
            # Unreachable through `assert_whole_fold`, which raises first; reachable when the
            # summary is printed off a bare `whole_fold_report`, as the audit scripts do.
            verdict = "CAPPED -- not usable for a reported number"
        lines.append(f"  {name}: instance_cap={caps}  {verdict}")
    return "\n".join(lines)


def assert_main_head_fit(
    paths, want: str = "sgd", *, training_only: dict[str, str] | None = None
) -> dict[str, dict]:
    """Raise unless every test-fold measurement in `paths` came from a `want`-fitted main head.

    **Gate 3.** Until 2026-11-15 every sweep refit the main head's output layer by ridge regression
    on the frozen trunk after training (`train.fit_main_head`), because the alignment rig needs
    both heads at their optimum. That step is not part of test-time training as published, so the
    paper reports models whose main head is left as training put it (`main_head_fit == "sgd"`).
    The two are the SAME trained trunk -- `best_epoch` and `aux_loss_val` agree exactly -- read
    through a different output layer, so `base_mae` and `ttt_mae` differ by ~1% at an unchanged
    key: silent in the numbers, which is why it is checked here. A row with no `main_head_fit`
    predates the field and was ridge-refit; it counts as "ridge", never as a match.

    `training_only` is the same declaration `assert_whole_fold` takes: the refit runs after the
    curves are written and never touches the aux head, so train/validation fields are unaffected.
    """
    training_only = training_only or {}
    rep: dict[str, dict] = {}
    for p in paths:
        p = Path(p)
        if not p.exists() or p.suffix != ".jsonl":
            continue
        fits: collections.Counter = collections.Counter()
        for r in _rows(p):
            if any(r.get(k) is not None for k in _MEASURED):
                fits[r.get("main_head_fit", "ridge")] += 1
        if fits:
            rep[p.name] = dict(fits)
    bad = {n: f for n, f in rep.items() if set(f) != {want} and n not in training_only}
    if bad:
        lines = [f"the paper reports main_head_fit={want!r} only, but these inputs hold:"]
        for name, fits in sorted(bad.items()):
            lines.append(
                f"  {name}: " + ", ".join(f"{k}: {v:,} rows" for k, v in sorted(fits.items()))
            )
        lines.append(
            "Re-run the config with `refit_main_head: false` into a fresh results directory; the "
            "ridge rows cannot be converted, because the trained model is not kept."
        )
        raise AssertionError("\n".join(lines))
    return rep


def dedup_cells(records, key_fields, *, rtol: float = 1e-6, compare=("base_mae", "ttt_mae")):
    """Pool records from several files, keeping one row per cell and CHECKING the overlap.

    Two files may legitimately hold the same cell -- `sun_aqsoldb_recipe_full` re-measures the
    frozen point that `paper_main_full` already holds, deliberately, as a reproduction check. Just
    concatenating them double-counts every shared cell in a mean; just taking one silently discards
    the check. So: one row per key, and any disagreement beyond `rtol` on the compared fields is an
    error, because identical trunks measured on the identical whole fold must agree to float noise.
    """
    out: dict[tuple, dict] = {}
    disagree = []
    for r in records:
        k = tuple(r.get(f) for f in key_fields)
        prev = out.get(k)
        if prev is None:
            out[k] = r
            continue
        for f in compare:
            a, b = prev.get(f), r.get(f)
            if a is None or b is None:
                continue
            if abs(a - b) > rtol * max(abs(a), abs(b), 1e-12):
                disagree.append((k, f, a, b))
    if disagree:
        lines = [
            f"{len(disagree)} cell(s) measured twice with different values -- the two files do not "
            "hold the same models, or one of them was capped:"
        ]
        for k, f, a, b in disagree[:8]:
            lines.append(f"  {f}: {a!r} vs {b!r}  at {k}")
        raise AssertionError("\n".join(lines))
    return list(out.values()), len(records) - len(out)


def head_lists(path: str | Path) -> dict[tuple, list[str]]:
    """`{(endpoint, encoder): sorted aux heads built for that cell}`, recovered from the records.

    `sun.py` builds a head for every aux task COMPATIBLE with the encoder, whether or not that task
    can be a joint objective, and the records do not separate "incompatible, no head" from
    "compatible but not a joint objective". The union of `aux` over the rows that actually ran is
    the recoverable approximation: it is exact whenever every compatible task ran under at least one
    regime, which holds for every file the paper reads.
    """
    out: dict[tuple, set] = collections.defaultdict(set)
    for r in _rows(path):
        if r.get("skip_reason"):
            continue
        # The curve writer records `aux: ""` under probe, because one trunk serves every task and
        # it saw no aux loss. That is not a head and must not sort ahead of every real one.
        if not r.get("aux"):
            continue
        out[(r.get("endpoint"), r.get("encoder"))].add(r["aux"])
    return {k: sorted(v) for k, v in out.items()}


def joint_prefix(heads: list[str], objective: str) -> list[str]:
    """The heads built at or before `objective` -- the only ones that move its initialisation."""
    return [h for h in heads if h <= objective]


def joint_comparable_report(paths) -> dict:
    """Per (endpoint, encoder, objective), the prefix each file would build. Uninterpreted."""
    per_file = {Path(p).name: head_lists(p) for p in paths if Path(p).exists()}
    objectives: dict[tuple, dict[str, list[str]]] = collections.defaultdict(dict)
    for name, hl in per_file.items():
        for (ep, enc), heads in hl.items():
            for obj in heads:
                objectives[(ep, enc, obj)][name] = joint_prefix(heads, obj)
    return {"heads": per_file, "prefixes": dict(objectives)}


def assert_joint_comparable(paths, *, aux: str | None = None) -> dict:
    """Raise if two of `paths` would build a different head prefix for the same joint objective.

    `aux` restricts the check to one objective -- the usual case, where a figure reads a single
    auxiliary task out of each file and the others are irrelevant to it.
    """
    rep = joint_comparable_report(paths)
    bad = []
    for (ep, enc, obj), byfile in sorted(rep["prefixes"].items()):
        if aux is not None and obj != aux:
            continue
        if len(byfile) < 2:
            continue
        distinct = {tuple(v) for v in byfile.values()}
        if len(distinct) > 1:
            bad.append((ep, enc, obj, byfile))
    if bad:
        lines = [
            "these files would train DIFFERENT trunks for the same joint cell, because an aux "
            "head's initialisation depends on the heads built alphabetically before it:"
        ]
        for ep, enc, obj, byfile in bad:
            lines.append(f"  {ep}/{enc}, objective {obj!r}:")
            for name, pre in sorted(byfile.items()):
                lines.append(f"      {name}: builds {pre}")
        lines.append(
            "Their `joint` rows are not comparable and must not be pooled or paired. A run that "
            "needs a baseline re-runs it inside its own config (CLAUDE.md; docs/17 3.1)."
        )
        raise AssertionError("\n".join(lines))
    return rep
