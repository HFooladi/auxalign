"""`auxalign` command line.

Subcommands:
    smoke        offline synthetic end-to-end health check — no data files, no network, no GPU
    list-tasks   the aux-task ladder, with each task's declarations
    phase0       the rig-validation gate (see gates.py); exits nonzero if it fails
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# A leaf module (stdlib only), so the CLI keeps deferring every heavy import.
from .harness.records import AUX_HEAD_REGIMES


def _cmd_list_tasks(args) -> int:
    from .auxtasks import registry

    names = registry.available(tier=args.tier, modality=args.modality)
    print(f"{len(names)} aux tasks")
    print(
        f"  {'name':<16s} {'tier':<14s} {'modality':<8s} {'target_kind':<14s} "
        f"{'scalar':<7s} {'head':<5s} {'test-time'}"
    )
    for n in names:
        c = registry.spec(n)
        print(
            f"  {n:<16s} {c.tier:<14s} {c.modality:<8s} {c.target_kind:<14s} "
            f"{str(c.scalar_mse):<7s} {str(c.needs_head):<5s} {c.test_time_available}"
        )
    return 0


def _cmd_split_stats(args) -> int:
    """Measure how far each test fold sits from its training fold, and cache it.

    A data-level command, not a sweep reader: it trains nothing and reads no result file, which is
    why it sits next to `fetch-data` rather than next to `summarize`.
    """
    from .data.paper_folds import PAPER_CURATION
    from .data.split_stats import (
        SIMPD_GF_WINDOW,
        SIMPD_SUM_G_MIN,
        SPLIT_STATS_PATH,
        aggregate_by_split,
        build_split_stats,
        simpd_counts,
    )

    args.out = args.out or SPLIT_STATS_PATH
    args.curation = args.curation or PAPER_CURATION
    out = args.out
    if args.rebuild:
        # Append-only is a hard rule, so --rebuild writes beside the file instead of truncating it.
        out = f"{out}.rebuild"
        print(f"--rebuild: writing to {out} rather than truncating {args.out}")
    ck = build_split_stats(
        out,
        endpoints=args.endpoints,
        splits=args.splits,
        seeds=args.seeds,
        curation=args.curation,
        check_pins=not args.no_pin_check,
    )
    rows = [r for r in ck.records if not r.get("skip_reason")]
    print(f"\n{len(ck.records)} rows in {out} ({len(rows)} with complete measures)")

    agg = aggregate_by_split(rows)
    splits = sorted({sp for _, sp in agg}, key=lambda sp: [r["split"] for r in rows].index(sp))
    print(f"\n{'split':9s} {'top5':>6s} {'close':>6s} {'sumF2':>7s} {'sumG':>6s} {'G-F2':>7s}")

    def _mean(cells, key):
        return sum(c[key] for c in cells) / len(cells)

    for sp in splits:
        cells = [v for (_, s2), v in agg.items() if s2 == sp]
        print(
            f"{sp:9s} {_mean(cells, 'sim_topk_mean'):6.3f} "
            f"{_mean(cells, 'frac_nn_close_mean'):6.2f} "
            f"{_mean(cells, 'sum_f_prime_mean'):7.1f} {_mean(cells, 'sum_g_mean'):6.1f} "
            f"{-_mean(cells, 'sum_s_prime_mean'):+7.1f}"
        )
    c = simpd_counts(rows)
    print(
        f"\nSIMPD time-split reference (G-F' in {SIMPD_GF_WINDOW}, sumG >= {SIMPD_SUM_G_MIN:g}): "
        f"{c['n_window']}/{c['n_folds']} folds in the window "
        f"({', '.join(c['window_splits']) or 'none'}), {c['n_sum_g']}/{c['n_folds']} clear the "
        f"sumG floor, {c['n_both']}/{c['n_folds']} do both."
    )
    return 0


def _cmd_smoke(args) -> int:
    """A full train -> calibrate -> measure cycle on the synthetic endpoint."""
    from .auxtasks import registry
    from .data.loaders import synthetic
    from .measure.alignment import batch_alignment, probe_samples, summarize
    from .measure.decompose import decompose_alignment
    from .models.model import build_model
    from .train import TrainConfig, train_model

    ep = synthetic(n=160, seed=0, split="mw")
    print(f"endpoint: {ep.summary()}")

    for aux in ("clogp", "null_random", "ecfp1024"):
        task = registry.get(aux).fit(ep, "mlp")
        model = build_model("mlp", [task], in_dim=ep.n_features, hidden=64, seed=0)
        res = train_model(
            ep, model, [task], encoder="mlp", cfg=TrainConfig(epochs=8, device="cpu", patience=8)
        )
        recs = probe_samples(model, task, ep, "mlp", "cpu", cap=32)
        s = summarize(recs)
        d = decompose_alignment(recs)
        agg = batch_alignment(model, task, ep, ep.test, "mlp", "cpu")
        print(
            f"  {aux:<12s} mae={res.test['mae']:.3f}  cos={s['mean_cosine']:+.4f}  "
            f"h={s['mean_h']:+.4f}  cos_batch={agg['cos_batch']:+.4f}  "
            f"recon_err={d['recon_err']:.2e}"
        )
        if d["recon_err"] > 1e-6:
            print(f"    FAIL: decomposition did not reconstruct ({d['recon_err']:.2e})")
            return 1
    print("smoke OK")
    return 0


def _cmd_phase0(args) -> int:
    from .gates import format_phase0, run_phase0

    result = run_phase0(
        seeds=tuple(args.seeds),
        device=args.device,
        hidden=args.hidden,
        cap=args.cap,
        regime=args.regime,
    )
    print(format_phase0(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0 if result["passed"] else 1


def _cmd_run(args) -> int:
    from .runner import run, spec_from_yaml

    spec = spec_from_yaml(args.config)
    for name in ("device", "results_dir"):
        if getattr(args, name) is not None:
            setattr(spec, name, getattr(args, name))
    for name in ("seeds", "splits", "encoders", "aux_tasks"):
        if getattr(args, name):
            setattr(spec, name, getattr(args, name))
    if args.smoke:
        spec.smoke = True

    records = run(spec)
    _print_ladder(records, args.metric)
    return 0


def _load_arm(args) -> list:
    """Load records for exactly one curation arm.

    Both arms share a results file by design — the dedup key separates them — so every *reader* has
    to pick one. Pooling `raw` and `v1` rows describes two different molecule sets as though they
    were one dataset, and nothing about the output would say so.

    Passing `--curation` selects an arm. Omitting it is only allowed when the file holds a single
    arm; a mixed file without the flag is an error rather than a default, because the wrong default
    here is silent and the right one is not knowable from the file.
    """
    from .harness import load_records

    records = load_records(args.path)
    want = getattr(args, "curation", None)
    if want:
        records = [r for r in records if r.get("curation") == want]
        if not records:
            present = sorted({str(r.get("curation")) for r in load_records(args.path)})
            print(f"no rows with curation={want!r} in {args.path}; present: {present}")
            raise SystemExit(2)
        return records

    present = {r.get("curation") for r in records}
    if len(present) > 1:
        print(
            f"{args.path} holds {len(present)} curation arms ({sorted(map(str, present))}) and "
            "pooling them would describe two different molecule sets as one dataset.\n"
            "Pass --curation to pick one."
        )
        raise SystemExit(2)
    return records


def _cmd_summarize(args) -> int:
    records = _load_arm(args)
    if not records:
        print(f"no records in {args.path}")
        return 1
    print(f"{len(records)} records from {args.path}")
    _print_ladder(records, args.metric)
    return 0


def _cmd_invalidate(args) -> int:
    """Drop rows matching a filter so the checkpoint refills exactly those cells.

    Needed whenever a fix changes what a cell *would* have measured — a corrected aux loss, a
    changed split. Deleting the whole file and re-running is the alternative, and it throws away
    hours of unaffected cells; hand-filtering is the other, and it has no backup and no dry run.
    """
    import json
    import shutil
    from collections import Counter

    rows = [json.loads(line) for line in open(args.path) if line.strip()]
    filters = {
        k: set(v)
        for k, v in (
            ("aux", args.aux),
            ("split", args.split),
            ("encoder", args.encoder),
            ("curation", args.curation),
        )
        if v
    }

    def matches(r) -> bool:
        # All supplied filters must match — so `--aux contrastive --split random` drops the
        # intersection, not the union. The union is almost never what you want and would silently
        # discard far more than intended.
        return all(r.get(k) in vals for k, vals in filters.items())

    if not filters:
        print("refusing to invalidate with no filter; pass --aux/--split/--encoder/--curation")
        return 1

    doomed = [r for r in rows if matches(r)]
    keep = [r for r in rows if not matches(r)]
    print(f"{len(rows)} rows -> dropping {len(doomed)}, keeping {len(keep)}")
    for key in ("split", "aux", "encoder"):
        c = Counter(r.get(key) for r in doomed)
        if len(c) > 1 or (c and key in filters):
            print(f"  by {key}: {dict(c)}")
    if args.dry_run:
        print("(dry run — nothing written)")
        return 0

    shutil.copy(args.path, args.path + ".bak")
    with open(args.path, "w") as f:
        for r in keep:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.path} (backup at {args.path}.bak)")
    print("re-run the sweep to refill; the checkpoint will skip everything else.")
    return 0


def _cmd_backfill(args) -> int:
    """Add a missing dimension to an existing JSONL so it survives a key-schema change.

    Written for the 2026-08-15 curation axis. `Checkpoint._key` indexes with a bare `r[f]`, so
    adding a field to `KEY_FIELDS` makes every pre-existing row raise `KeyError` on load — which is
    the correct behaviour, not a bug to soften. Softening it to `.get()` would give a legacy row the
    key `(..., None, ...)` and a fresh one `(..., "raw", ...)`: two keys for the same cell, so a
    re-run would silently duplicate every historical row instead of resuming past it.

    Backfilling `curation=raw` is truthful — every row written before that date was measured with no
    structure curation at all — and it turns the historical corpus into the raw arm of the
    raw-vs-curated comparison for free.

    **The backup is named after the field**, not after `curation`. It used to be a hardcoded
    `.pre_curation.bak` left over from that first migration, so the *second* backfill ever run
    (`probe_which`, 2026-08-16) silently overwrote the first one's backup — the one file that held
    the pre-curation state. No measurements were lost that time, because those rows are all still
    live in the current file, but the next collision would not be so lucky: two backfills of the
    same field would leave a "backup" taken *after* the change. Refusing to clobber an existing
    backup is the other half; a migration that cannot prove what it is overwriting should stop.
    """
    import json
    import os
    import shutil

    rows = [json.loads(line) for line in open(args.path) if line.strip()]
    missing = [r for r in rows if args.field not in r]
    print(f"{len(rows)} rows; {len(missing)} missing {args.field!r}")
    if not missing:
        print("nothing to do")
        return 0
    backup = f"{args.path}.pre_{args.field}.bak"
    if args.dry_run:
        print(f"(dry run — would set {args.field}={args.value!r} on {len(missing)} rows)")
        print(f"(dry run — backup would go to {backup})")
        return 0
    if os.path.exists(backup):
        print(
            f"{backup} already exists; refusing to overwrite it.\n"
            "A backup taken after a previous run of this same migration is not a backup. "
            "Move or delete it deliberately, then re-run."
        )
        return 1

    shutil.copy(args.path, backup)
    with open(args.path, "w") as f:
        for r in rows:
            r.setdefault(args.field, args.value)
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.path} (backup at {backup})")
    return 0


def _cmd_phase3(args) -> int:
    from .phase3 import run_phase3, spec_from_yaml

    spec = spec_from_yaml(args.config)
    for name in ("device", "results_dir"):
        if getattr(args, name) is not None:
            setattr(spec, name, getattr(args, name))
    for name in ("seeds", "splits", "encoders", "aux_tasks"):
        if getattr(args, name):
            setattr(spec, name, getattr(args, name))
    if args.smoke:
        spec.smoke = True
    run_phase3(spec)
    return 0


def _cmd_phase2(args) -> int:
    from .phase2 import run_phase2, spec_from_yaml

    spec = spec_from_yaml(args.config)
    for name in ("device", "results_dir"):
        if getattr(args, name) is not None:
            setattr(spec, name, getattr(args, name))
    # `endpoints` is here so a sweep can be sharded across GPUs by flag rather than by copying the
    # config. Shards must write to separate `--results-dir` files and be folded back with
    # `auxalign merge --schema phase2`: two processes appending to one JSONL interleave writes, and
    # neither sees the other's rows for dedup.
    for name in ("seeds", "splits", "encoders", "aux_tasks", "alpha_modes", "endpoints"):
        if getattr(args, name):
            setattr(spec, name, getattr(args, name))
    if args.smoke:
        spec.smoke = True
    run_phase2(spec)
    return 0


def _cmd_gate2(args) -> int:
    from .gates import format_gate2, gate_2

    records = _load_arm(args)
    if not records:
        print(f"no records in {args.path}")
        return 1
    result = gate_2(records, oos_endpoint=args.oos, fit_exclude=tuple(args.exclude_from_fit or ()))
    print(format_gate2(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0 if result["passed"] else 1


def _cmd_sun(args) -> int:
    from .sun import run_sun, spec_from_yaml

    spec = spec_from_yaml(args.config)
    for name in ("device", "results_dir"):
        if getattr(args, name) is not None:
            setattr(spec, name, getattr(args, name))
    for name in ("seeds", "splits", "encoders", "aux_tasks", "endpoints", "regimes"):
        if getattr(args, name):
            setattr(spec, name, getattr(args, name))
    if args.record_curves is not None:
        spec.record_curves = args.record_curves
    if args.smoke:
        spec.smoke = True
    spec.__post_init__()  # re-validate after the overrides

    records = run_sun(spec)
    print(f"{len(records)} rows -> {spec.checkpoint_path()}")
    return 0


def _cmd_merge(args) -> int:
    """Fold parallel sweep shards back into one file, deduplicating on the record key.

    Concurrent sweeps must write to separate files — two processes appending to one JSONL interleave
    writes and neither sees the other's rows for dedup — so they are run with `--results-dir` and
    merged here. Conflicts (same key, different measurements) are REPORTED, never silently resolved:
    on the graph encoders `index_select`/`index_add_` are CUDA-nondeterministic, so a shard that
    recomputed a cell will legitimately disagree with the original, and which copy is kept has to be
    a visible decision rather than a function of file order.
    """
    import json

    from .phase2 import PHASE2_KEY_FIELDS

    # The conflict metric is per schema: two shards that recomputed a cell disagree in whatever that
    # schema's headline measurement is, and comparing `delta_mae` on a Phase-2 file would compare
    # None to None and report agreement on every row.
    from .phase3 import BIN_KEY_FIELDS, TTT_KEY_FIELDS
    from .sun import SUN_BIN_KEY_FIELDS, SUN_CURVE_KEY_FIELDS, SUN_KEY_FIELDS

    # A `*_bins.jsonl` keys on `<cell key> + dist_bin`: merging one under the plain cell key folds
    # all seven of a cell's bin rows onto one key and drops six as duplicates -- silently, because
    # the conflict metric `delta_mae` is absent from bin rows so `.get()` returns None on both
    # sides and nothing is reported. Hence the explicit bins schemas.
    key_fields, metric = {
        "phase2": (PHASE2_KEY_FIELDS, "mean_cosine"),
        "phase3": (TTT_KEY_FIELDS, "delta_mae"),
        "phase3_bins": (BIN_KEY_FIELDS, "mean_delta"),
        "sun": (SUN_KEY_FIELDS, "delta_mae"),
        "sun_bins": (SUN_BIN_KEY_FIELDS, "mean_delta"),
        "sun_curves": (SUN_CURVE_KEY_FIELDS, "train_loss"),
    }[args.schema]
    seen, out, conflicts, dupes = {}, [], [], 0
    for path in args.inputs:
        for line in open(path):
            if not line.strip():
                continue
            r = json.loads(line)
            k = tuple(r.get(f) for f in key_fields)
            if k in seen:
                dupes += 1
                prev = seen[k]
                if prev.get(metric) != r.get(metric):
                    conflicts.append((k, prev.get(metric), r.get(metric)))
                continue
            seen[k] = r
            out.append(r)

    print(f"{len(args.inputs)} inputs -> {len(out)} unique rows ({dupes} duplicate keys skipped)")
    if conflicts:
        print(f"  {len(conflicts)} keys disagree between shards; keeping the FIRST occurrence:")
        for k, a, b in conflicts[:5]:
            print(f"    {k}: {a} vs {b}")
        graph = sum(1 for k, _, _ in conflicts if "dmpnn" in [str(x) for x in k])
        print(f"    ({graph} of them on a graph encoder, where nondeterminism is expected)")
    if args.dry_run:
        print("(dry run — nothing written)")
        return 0
    with open(args.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {args.out}")
    return 0


def _cmd_joint(args) -> int:
    from .joint import consistency_report, run_joint, spec_from_yaml

    spec = spec_from_yaml(args.config)
    for name in ("device", "results_dir"):
        if getattr(args, name) is not None:
            setattr(spec, name, getattr(args, name))
    for name in ("seeds", "splits", "encoders", "aux_tasks", "endpoints"):
        if getattr(args, name):
            setattr(spec, name, getattr(args, name))
    if args.smoke:
        spec.smoke = True
    records = run_joint(spec)

    if args.check_against:
        from .harness import load_records

        rep = consistency_report(records, load_records(args.check_against))
        print(
            f"\nprobe_mae vs base_mae: {rep['matched']} matched, "
            f"{len(rep['mismatched_mlp'])} MLP mismatches, "
            f"{rep['mismatched_graph']} graph mismatches (CUDA-nondeterministic, expected), "
            f"{rep['unmatched']} without a counterpart"
        )
        for k, a, b in rep["mismatched_mlp"][:5]:
            print(f"  MISMATCH {k}: base_mae={a:.6f} probe_mae={b:.6f}")
        if rep["mismatched_mlp"]:
            print("  MLP cells must agree exactly; the two files describe different molecule sets.")
            return 1
    return 0


def _cmd_select_aux(args) -> int:
    """Rank aux tasks per endpoint on the blind arm, and emit the list Phase 3 will run.

    Prints the val/test rank agreement alongside. That number is the protocol's own check — if the
    blind ranking does not reproduce the informed one, "pickable without test labels" is false, and
    it should be visible in the same output as the selection rather than looked up later.
    """
    from .select import format_selection, rank_agreement, select_aux

    records = _load_arm(args)
    try:
        result = select_aux(
            records,
            curation=args.curation,
            probe_which=args.probe_which,
            top_n=args.top,
            value_key=args.metric,
            min_informative_frac=args.min_informative_frac,
            always_include=tuple(args.always_include or ()),
        )
    except ValueError as exc:
        print(exc)
        return 1

    print(format_selection(result))
    agree = rank_agreement(
        records,
        curation=args.curation,
        value_key=args.metric,
        top_n=args.top,
        min_informative_frac=args.min_informative_frac,
        always_include=tuple(args.always_include or ()),
    )
    print("Spearman(val ranking, test ranking) — is the blind ranking the informed one?")
    for ep, d in agree.items():
        rho = d["spearman"]
        rho_s = "n/a" if not (rho == rho) else f"{rho:+.3f}"
        print(f"  {ep:<22s} {rho_s:>7s}  over {d['n_tasks']} tasks")
    result["rank_agreement"] = agree

    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0


def _cmd_pooled(args) -> int:
    from .stats.pooled import by_group, format_pooled, resolution

    records = _load_arm(args)
    ok = [r for r in records if not r.get("skip_reason")]
    if args.endpoint:
        ok = [r for r in ok if r.get("endpoint") == args.endpoint]
    if args.shifted:
        ok = [r for r in ok if r.get("split") != "random"]
    if args.alpha_mode:
        ok = [r for r in ok if r.get("head_alpha_mode", args.alpha_mode) == args.alpha_mode]
    if not ok:
        print(f"no matching records in {args.path}")
        return 1

    res = resolution(ok)
    print(f"{len(ok)} cells  |  endpoints: {sorted({r.get('endpoint') for r in ok})}")
    print(
        f"per-cell resolution: median clustered CI half-width {res['median_half_width']:.4f} "
        f"(p90 {res['p90_half_width']:.4f}, n={res['n']})"
    )
    print("an effect below that is not resolvable from a single cell, whatever its p-value.\n")
    rows = by_group(ok, args.by, value_key=args.metric, n_boot=args.n_boot)
    print(format_pooled(rows, args.by))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({"resolution": res, "groups": rows}, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0


def _cmd_gate3(args) -> int:
    from .gates import format_gate3, gate_3

    records = _load_arm(args)
    if not records:
        print(f"no records in {args.path}")
        return 1
    result = gate_3(records)
    print(format_gate3(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0 if result["passed"] else 1


def _cmd_gate1(args) -> int:
    from .gates import format_gate1, gate_1

    records = _load_arm(args)
    if not records:
        print(f"no records in {args.path}")
        return 1
    result = gate_1(records)
    print(format_gate1(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump({k: v for k, v in result.items()}, f, indent=2)
        print(f"\nwrote {args.json}")
    return 0 if result["passed"] else 1


def _print_ladder(records, metric: str) -> None:
    from .harness import (
        format_ladder,
        format_tier_summary,
        ladder_table,
        skipped_summary,
        tier_summary,
    )

    print()
    print(skipped_summary(records))
    # Tier level first: H1 (ordering across tiers) and H2 (Tier C at ~0) are claims about tiers,
    # and reading the 100-row per-task ladder before the 6-row summary buries them.
    print("\nBy tier — in-distribution vs under shift:")
    print(format_tier_summary(tier_summary(records, metric=metric), metric=metric))
    print("\nBy task:")
    print(format_ladder(ladder_table(records, metric=metric), metric=metric))


def _cmd_fetch_data(args) -> int:
    """Verify the raw datasets, and say exactly how to obtain any that are missing.

    `.gitignore` has named this command since the first commit; it did not exist, so the documented
    acquisition path was a dead reference. It verifies rather than downloads by default because the
    loaders deliberately never touch the network (`data/loaders.py`) and because most of these files
    are TDC exports, which come from a package rather than a stable URL -- for those the
    reproducible instruction is a snippet, not a fetch.
    """
    from .data.loaders import _REPO
    from .data.manifest import check

    rows = check(_REPO)
    bad = [(st, rf, detail) for st, rf, detail in rows if st != "ok"]
    print(f"{len(rows)} raw datasets, under {_REPO}")
    for st, _rf, detail in rows:
        print(f"  {'OK  ' if st == 'ok' else st.upper():<9s} {detail}")

    if args.download:
        import urllib.request

        for _st, rf, _d in bad:
            if not rf.url:
                continue
            dest = Path(_REPO) / rf.path
            dest.parent.mkdir(parents=True, exist_ok=True)
            print(f"  downloading {rf.path} <- {rf.url}")
            urllib.request.urlretrieve(rf.url, dest)  # noqa: S310  (manifest-pinned URL)
        rows = check(_REPO)
        bad = [(st, rf, d) for st, rf, d in rows if st != "ok"]

    if not bad:
        print("every dataset present and matching its recorded sha256")
        return 0

    print(f"\n{len(bad)} dataset(s) need attention:")
    for _st, rf, _d in bad:
        print(f"\n  {rf.path}\n    source: {rf.source}\n    obtain: {rf.howto}")
    if any(rf.url for _s, rf, _d in bad) and not args.download:
        print("\n  (--download fetches the ones with a direct URL)")
    print(
        "\n  A mismatch is not a warning to dismiss: a dataset revised upstream means you are not"
        "\n  running these experiments, however close the numbers look."
    )
    return 1


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="auxalign", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("list-tasks", help="show the aux-task ladder")
    s.add_argument("--tier", default=None)
    s.add_argument("--modality", default=None, choices=["vector", "graph"])
    s.set_defaults(fn=_cmd_list_tasks)

    s = sub.add_parser(
        "fetch-data", help="verify the raw datasets against their recorded checksums"
    )
    s.add_argument(
        "--download",
        action="store_true",
        help="fetch the missing files that have a direct URL (TDC exports have none)",
    )
    s.set_defaults(fn=_cmd_fetch_data)

    s = sub.add_parser(
        "split-stats", help="measure train/test chemical-space distance for every pinned fold"
    )
    s.add_argument(
        "--out", default=None, help="JSONL to append to (default results/split_stats.jsonl)"
    )
    s.add_argument("--endpoints", nargs="+", default=None, help="default: the nine paper endpoints")
    s.add_argument("--splits", nargs="+", default=None, help="default: random scaffold umap")
    s.add_argument("--seeds", nargs="+", type=int, default=None, help="default: 0 1 2 3 4")
    s.add_argument("--curation", default=None, help="default: the paper's curation setting")
    s.add_argument(
        "--rebuild",
        action="store_true",
        help="write to <out>.rebuild instead of appending, for when the pins have moved",
    )
    s.add_argument(
        "--no-pin-check",
        action="store_true",
        help="skip the fold-sha check against paper_folds.json (for non-paper folds)",
    )
    s.set_defaults(fn=_cmd_split_stats)

    s = sub.add_parser("smoke", help="offline end-to-end health check")
    s.set_defaults(fn=_cmd_smoke)

    s = sub.add_parser("phase0", help="rig-validation gate on ESOL")
    s.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    s.add_argument("--device", default="cpu")
    s.add_argument("--hidden", type=int, default=512)
    s.add_argument("--cap", type=int, default=512)
    s.add_argument("--regime", default="probe", choices=list(AUX_HEAD_REGIMES))
    s.add_argument("--json", default=None, help="also write the full result here")
    s.set_defaults(fn=_cmd_phase0)

    s = sub.add_parser("run", help="run a sweep from a YAML config (resumable)")
    s.add_argument("config")
    s.add_argument("--smoke", action="store_true", help="shrink to a fast check, separate file")
    s.add_argument("--device", default=None)
    s.add_argument("--results-dir", dest="results_dir", default=None)
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--splits", nargs="+", default=None)
    s.add_argument("--encoders", nargs="+", default=None)
    s.add_argument("--aux-tasks", dest="aux_tasks", nargs="+", default=None)
    s.add_argument("--metric", default="mean_cosine")
    s.set_defaults(fn=_cmd_run)

    s = sub.add_parser("summarize", help="ladder table from a results .jsonl")
    s.add_argument("path")
    s.add_argument("--curation", default=None, help="select one curation arm (e.g. v1)")
    s.add_argument("--metric", default="mean_cosine")
    s.set_defaults(fn=_cmd_summarize)

    s = sub.add_parser("gate1", help="evaluate the Phase-1 gate on a results .jsonl")
    s.add_argument("path")
    s.add_argument("--curation", default=None, help="select one curation arm (e.g. v1)")
    s.add_argument("--json", default=None)
    s.set_defaults(fn=_cmd_gate1)

    s = sub.add_parser("phase2", help="run the design-law sweep from a YAML config")
    s.add_argument("config")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--device", default=None)
    s.add_argument("--results-dir", dest="results_dir", default=None)
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--splits", nargs="+", default=None)
    s.add_argument("--encoders", nargs="+", default=None)
    s.add_argument("--aux-tasks", dest="aux_tasks", nargs="+", default=None)
    s.add_argument("--alpha-modes", dest="alpha_modes", nargs="+", default=None)
    s.add_argument(
        "--endpoints",
        nargs="+",
        default=None,
        help="shard a sweep by endpoint; pair with --results-dir and fold back with `merge`",
    )
    s.set_defaults(fn=_cmd_phase2)

    s = sub.add_parser("gate2", help="evaluate the Phase-2 gate on a results .jsonl")
    s.add_argument("path")
    s.add_argument("--curation", default=None, help="select one curation arm (e.g. v1)")
    s.add_argument("--json", default=None)
    s.add_argument(
        "--oos",
        default=None,
        help="endpoint held out of the design-law fit; enables checks 2d-ii and 2d-iii",
    )
    s.add_argument(
        "--exclude-from-fit",
        dest="exclude_from_fit",
        nargs="+",
        default=None,
        help=(
            "further endpoints kept out of 2b's form selection but not scored. Pass the OTHER "
            "pre-registered held-out endpoints here, or they help choose the statistic they will "
            "later be judged by"
        ),
    )
    s.set_defaults(fn=_cmd_gate2)

    s = sub.add_parser("phase3", help="run the realized-TTT sweep from a YAML config")
    s.add_argument("config")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--device", default=None)
    s.add_argument("--results-dir", dest="results_dir", default=None)
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--splits", nargs="+", default=None)
    s.add_argument("--encoders", nargs="+", default=None)
    s.add_argument("--aux-tasks", dest="aux_tasks", nargs="+", default=None)
    s.set_defaults(fn=_cmd_phase3)

    s = sub.add_parser("merge", help="fold parallel sweep shards into one file, deduplicated")
    s.add_argument("out")
    s.add_argument("inputs", nargs="+")
    s.add_argument(
        "--schema",
        default="phase3",
        choices=["phase2", "phase3", "phase3_bins", "sun", "sun_bins", "sun_curves"],
    )
    s.add_argument("--dry-run", dest="dry_run", action="store_true")
    s.set_defaults(fn=_cmd_merge)

    s = sub.add_parser(
        "sun",
        help="Sun et al.'s TTT setting: probe+joint x split point x aux weight, with training curves",
    )
    s.add_argument("config")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--device", default=None)
    s.add_argument("--results-dir", dest="results_dir", default=None)
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--splits", nargs="+", default=None)
    s.add_argument("--encoders", nargs="+", default=None)
    # This sweep is big enough that GPU sharding is the normal way to run it.
    s.add_argument("--endpoints", nargs="+", default=None)
    s.add_argument("--aux-tasks", dest="aux_tasks", nargs="+", default=None)
    s.add_argument("--regimes", nargs="+", default=None, choices=list(AUX_HEAD_REGIMES))
    s.add_argument(
        "--no-curves",
        dest="record_curves",
        action="store_false",
        default=None,
        help="skip the per-epoch curve file (it is ~40 rows per trunk)",
    )
    s.set_defaults(fn=_cmd_sun)

    s = sub.add_parser("joint", help="multi-task training baseline (its own record shape)")
    s.add_argument("config")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--device", default=None)
    s.add_argument("--results-dir", dest="results_dir", default=None)
    s.add_argument("--seeds", type=int, nargs="+", default=None)
    s.add_argument("--splits", nargs="+", default=None)
    s.add_argument("--endpoints", nargs="+", default=None)
    s.add_argument("--encoders", nargs="+", default=None)
    s.add_argument("--aux-tasks", dest="aux_tasks", nargs="+", default=None)
    s.add_argument(
        "--check-against",
        dest="check_against",
        default=None,
        help="Phase-3 jsonl; verifies probe_mae == base_mae so the two files are comparable",
    )
    s.set_defaults(fn=_cmd_joint)

    s = sub.add_parser(
        "select-aux", help="rank aux tasks per endpoint on the blind (val) arm for Phase 3"
    )
    s.add_argument("path")
    s.add_argument("--curation", required=True, help="curation arm (e.g. v1)")
    s.add_argument(
        "--probe-which",
        dest="probe_which",
        default="val",
        help="fold the ranking reads. 'val' keeps the selection blind to the fold TTT is scored on",
    )
    s.add_argument("--top", type=int, default=3)
    s.add_argument(
        "--metric",
        default="mean_cosine",
        help="mean_cosine governs instance-TTT; cos_batch governs batch-TTT (different measurements)",
    )
    s.add_argument(
        "--min-informative-frac",
        dest="min_informative_frac",
        type=float,
        default=0.5,
        help="fraction of val cells on which the task must beat its trivial-predictor floor",
    )
    s.add_argument(
        "--always-include",
        dest="always_include",
        nargs="+",
        default=["clogp"],
        help="tasks appended regardless of rank, so every endpoint has a common reference column",
    )
    s.add_argument("--json", default=None)
    s.set_defaults(fn=_cmd_select_aux)

    s = sub.add_parser(
        "pooled", help="pooled effect sizes, exclusion bounds and BH-controlled counts"
    )
    s.add_argument("path")
    s.add_argument("--by", default="tier", help="group column (tier, aux, split, encoder)")
    s.add_argument("--metric", default="mean_cosine")
    s.add_argument("--endpoint", default=None)
    s.add_argument("--curation", default=None, help="select one curation arm (e.g. v1)")
    s.add_argument("--alpha-mode", dest="alpha_mode", default="val")
    s.add_argument("--shifted", action="store_true", help="drop the in-distribution split")
    s.add_argument("--n-boot", dest="n_boot", type=int, default=5000)
    s.add_argument("--json", default=None)
    s.set_defaults(fn=_cmd_pooled)

    s = sub.add_parser("gate3", help="evaluate the Phase-3 gate on a results .jsonl")
    s.add_argument("path")
    s.add_argument("--curation", default=None, help="select one curation arm (e.g. v1)")
    s.add_argument("--json", default=None)
    s.set_defaults(fn=_cmd_gate3)

    s = sub.add_parser("backfill", help="add a missing dimension to an existing results JSONL")
    s.add_argument("path")
    s.add_argument("--field", default="curation")
    s.add_argument("--value", default="raw")
    s.add_argument("--dry-run", dest="dry_run", action="store_true")
    s.set_defaults(fn=_cmd_backfill)

    s = sub.add_parser("invalidate", help="drop rows so a re-run refills exactly those cells")
    s.add_argument("path")
    s.add_argument("--aux", nargs="+", default=None)
    s.add_argument("--split", nargs="+", default=None)
    s.add_argument("--encoder", nargs="+", default=None)
    s.add_argument("--curation", nargs="+", default=None)
    s.add_argument("--dry-run", dest="dry_run", action="store_true")
    s.set_defaults(fn=_cmd_invalidate)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
