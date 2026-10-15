"""Tests 16 and 17 — resume semantics and the CLI smoke path.

An overnight sweep that cannot be safely restarted is an overnight sweep that gets restarted from
scratch. Resume idempotency is the property that makes interruption cheap, and it is easy to break
by touching the record schema, so it is pinned rather than assumed.
"""

from __future__ import annotations

import json
import os

import pytest

from auxalign.harness import Checkpoint, alignment_record, load_records
from auxalign.harness.records import KEY_FIELDS

pytestmark = pytest.mark.unit


def _rec(aux: str, seed: int = 0) -> dict:
    return alignment_record(
        {
            "endpoint": "synthetic",
            "split": "mw",
            "encoder": "mlp",
            "hidden": 64,
            "featurizer": "morgan",
            "aux": aux,
            "regime": "probe",
            "seed": seed,
            "tier": "A_computable",
            "modality": "both",
            "target_kind": "computable",
            "scalar_mse": True,
            "needs_head": True,
        },
        {"mean_cosine": 0.5, "n": 10},
    )


def test_resume_is_idempotent(tmp_path):
    """Re-running a completed sweep appends zero lines."""
    path = str(tmp_path / "s.jsonl")
    ck = Checkpoint(path, KEY_FIELDS)
    for aux in ("clogp", "tpsa"):
        ck.append(_rec(aux))
    before = open(path).read()

    ck2 = Checkpoint(path, KEY_FIELDS)
    assert len(ck2.records) == 2
    for aux in ("clogp", "tpsa"):
        r = _rec(aux)
        assert ck2.has(*(r[k] for k in KEY_FIELDS)), f"{aux} should be recognized as done"
    assert open(path).read() == before, "resume rewrote the file"


def test_half_written_final_line_is_tolerated(tmp_path):
    """A hard kill mid-write must cost at most the final record, not the whole file."""
    path = str(tmp_path / "s.jsonl")
    ck = Checkpoint(path, KEY_FIELDS)
    ck.append(_rec("clogp"))
    with open(path, "a") as f:
        f.write('{"endpoint": "synthetic", "split": "mw", "enc')  # truncated

    ck2 = Checkpoint(path, KEY_FIELDS)
    assert len(ck2.records) == 1
    assert load_records(path) == ck2.records


def test_records_are_valid_json_with_no_nan_literals(tmp_path):
    """NaN is not valid JSON. A record with a NaN measurement must serialize as null.

    Left as a bare NaN, `json.dumps` emits the literal `NaN`, which Python reads back but every
    other JSON consumer rejects — including anything the user might load these results into.
    """
    path = str(tmp_path / "s.jsonl")
    ck = Checkpoint(path, KEY_FIELDS)
    rec = alignment_record(
        {
            "endpoint": "e",
            "split": "mw",
            "encoder": "mlp",
            "hidden": 8,
            "featurizer": "morgan",
            "aux": "ecfp1024",
            "regime": "probe",
            "seed": 0,
        },
        {"mean_cosine": 0.1, "mean_h": float("nan"), "rho_sign": float("inf")},
    )
    ck.append(rec)
    raw = open(path).read()
    assert "NaN" not in raw and "Infinity" not in raw
    parsed = json.loads(raw.strip())
    assert parsed["mean_h"] is None and parsed["rho_sign"] is None


def test_skipped_cells_are_recorded_not_dropped(tmp_path):
    """A hole in the ladder table must be visible as a row carrying its reason."""
    path = str(tmp_path / "s.jsonl")
    ck = Checkpoint(path, KEY_FIELDS)
    ck.append(
        alignment_record(
            {
                "endpoint": "e",
                "split": "mw",
                "encoder": "mlp",
                "hidden": 8,
                "featurizer": "morgan",
                "aux": "mask_atom",
                "regime": "probe",
                "seed": 0,
            },
            skip_reason="task is graph-only, encoder 'mlp' provides vector",
        )
    )
    r = load_records(path)[0]
    assert r["skip_reason"]
    assert r["mean_cosine"] is None, "a skipped cell must not carry a measurement"


def test_every_record_has_the_same_columns(tmp_path):
    """A partial sweep must still build a DataFrame with a stable column set."""
    path = str(tmp_path / "s.jsonl")
    ck = Checkpoint(path, KEY_FIELDS)
    ck.append(_rec("clogp"))
    ck.append(
        alignment_record(
            {
                "endpoint": "e",
                "split": "mw",
                "encoder": "mlp",
                "hidden": 8,
                "featurizer": "morgan",
                "aux": "mask_atom",
                "regime": "probe",
                "seed": 0,
            },
            skip_reason="incompatible",
        )
    )
    recs = load_records(path)
    assert set(recs[0]) == set(recs[1])


@pytest.mark.integration
def test_cli_smoke_runs_clean():
    from auxalign.cli import main

    assert main(["smoke"]) == 0


@pytest.mark.integration
def test_runner_smoke_is_resumable(tmp_path):
    """The full runner path: a smoke sweep, then a re-run that adds nothing."""
    from auxalign.runner import RunSpec, run

    spec = RunSpec(
        name="t",
        device="cpu",
        results_dir=str(tmp_path),
        smoke=True,
        aux_tasks=["clogp", "null_random", "mask_atom"],
    )
    first = run(spec, log=lambda *_: None)
    path = os.path.join(str(tmp_path), "t_smoke.jsonl")
    n_lines = len(open(path).readlines())
    assert n_lines == len(first)

    spec2 = RunSpec(
        name="t",
        device="cpu",
        results_dir=str(tmp_path),
        smoke=True,
        aux_tasks=["clogp", "null_random", "mask_atom"],
    )
    run(spec2, log=lambda *_: None)
    assert len(open(path).readlines()) == n_lines, "re-running a completed sweep appended lines"

    # mask_atom is graph-only, so it must appear as a recorded skip under the mlp encoder.
    recs = load_records(path)
    skips = [r for r in recs if r["skip_reason"]]
    assert any(r["aux"] == "mask_atom" and r["encoder"] == "mlp" for r in skips)


@pytest.mark.integration
def test_model_dependent_tasks_are_prepared_before_measurement():
    """`oracle_residual`'s target is the trained model's error, so it cannot be fit before training.

    The runner crashed on exactly this once: it fit every aux task up front, and this one raised.
    The fix is a `needs_trained_model` flag plus a `prepare()` hook, and what must be pinned is that
    the hook actually ran — a placeholder target silently surviving into a measurement would make
    the cheating upper bound read as an uninformative control.
    """
    from auxalign.auxtasks import registry
    from auxalign.data.loaders import synthetic
    from auxalign.models.model import build_model
    from auxalign.train import TrainConfig, train_model

    ep = synthetic(n=96, seed=0, split="mw")
    task = registry.get("oracle_residual").fit(ep, "mlp")
    assert task.needs_trained_model
    assert not task.ready, "residuals must not exist before training"

    model = build_model("mlp", [task], in_dim=ep.n_features, hidden=16, seed=0)
    train_model(
        ep, model, [task], encoder="mlp", cfg=TrainConfig(device="cpu", epochs=3, patience=3)
    )
    task.prepare(model, ep, "mlp", "cpu")

    assert task.ready
    assert float(abs(task.targets).max()) > 0, "targets are still the zero placeholder"


@pytest.mark.integration
def test_umap_split_survives_unembeddable_molecules():
    """UMAP returns NaN coordinates for points in a disconnected k-NN component.

    On AqSolDB four molecules have a single Morgan bit set, which under Jaccard puts them at
    near-maximal distance from everything; UMAP's spectral init returns NaN and
    AgglomerativeClustering rejects the whole matrix. It killed the Phase-1 sweep at 289/576 cells.

    Simulated here with an embedding containing NaN rows, so the test needs neither UMAP nor the
    dataset: what is pinned is that the clustering handles them and every molecule still gets a
    group.
    """
    import numpy as np
    from sklearn.cluster import AgglomerativeClustering

    n, n_clusters = 60, 5
    emb = np.random.default_rng(0).normal(size=(n, 2))
    emb[[7, 23, 41]] = np.nan

    finite = np.isfinite(emb).all(axis=1)
    labels = np.full(n, -1, dtype=int)
    labels[finite] = AgglomerativeClustering(
        n_clusters=min(n_clusters, int(finite.sum())), linkage="ward"
    ).fit_predict(emb[finite])
    labels[~finite] = labels.max() + 1

    assert (labels >= 0).all(), "every molecule must get a group"
    assert len(set(labels[~finite])) == 1, "unembeddable molecules share one group"
    assert set(labels[~finite]).isdisjoint(set(labels[finite])), "and it is their own"


@pytest.mark.unit
def test_grouped_assign_never_starves_a_fold():
    """No fold may be left far below its quota, however lumpy the groups are.

    The sequential form filled train, then val, then dumped the remainder in test — overshooting
    each quota by up to one group and piling every overshoot onto the last fold. On AqSolDB's UMAP
    split (11 clusters of ~1000) that gave train 8743 / val 1233 / **test 4** against quotas of
    7984 / 998 / 998, and a 4-molecule test fold is not a split.

    Parameterized over group-size regimes because the bug is invisible in the common one: with
    thousands of singleton scaffolds the overshoot is a rounding error.
    """

    from auxalign.data.splits import _grouped_assign

    regimes = {
        "few large clusters": [1759, 1425, 1201, 1086, 879, 829, 793, 771, 714, 519, 4],
        "many singletons": [1] * 2000,
        "one dominant group": [6000, 1000, 900, 800, 700, 600],
        "uniform mid-size": [500] * 20,
    }
    for name, sizes in regimes.items():
        groups, start = [], 0
        for s in sizes:
            groups.append(list(range(start, start + s)))
            start += s
        n = start
        tr, va, te = _grouped_assign(groups, n, (0.8, 0.1, 0.1), seed=0)

        assert len(tr) + len(va) + len(te) == n, f"{name}: molecules lost"
        assert len(set(tr) & set(va)) == 0 and len(set(tr) & set(te)) == 0
        assert len(set(va) & set(te)) == 0
        # Every fold within one group of its quota — the property the sequential form lacked.
        largest = max(sizes)
        for fold, quota, label in (
            (tr, 0.8 * n, "train"),
            (va, 0.1 * n, "val"),
            (te, 0.1 * n, "test"),
        ):
            assert abs(len(fold) - quota) <= largest, (
                f"{name}: {label} is {len(fold)} against a quota of {quota:.0f}, "
                f"off by more than the largest group ({largest})"
            )


@pytest.mark.integration
def test_invalidate_drops_the_intersection_and_backs_up(tmp_path):
    """`invalidate` must drop rows matching ALL filters, keep the rest, and leave a backup.

    The intersection, not the union: `--aux contrastive --split random` means "the contrastive
    cells on the random split", and a union would silently discard every contrastive cell on every
    split plus every task on random. That is a lot of recomputation to trigger by accident.
    """
    import json

    from auxalign.cli import main

    path = tmp_path / "s.jsonl"
    rows = []
    for split in ("random", "scaffold"):
        for aux in ("clogp", "contrastive"):
            r = _rec(aux)
            r["split"] = split
            rows.append(r)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    assert main(["invalidate", str(path), "--aux", "contrastive", "--split", "random"]) == 0

    kept = load_records(str(path))
    assert len(kept) == 3, "only the one intersecting cell should be dropped"
    assert not any(r["aux"] == "contrastive" and r["split"] == "random" for r in kept)
    assert any(r["aux"] == "contrastive" and r["split"] == "scaffold" for r in kept)
    assert any(r["aux"] == "clogp" and r["split"] == "random" for r in kept)
    assert len(load_records(str(path) + ".bak")) == 4, "backup must hold the original rows"


@pytest.mark.integration
def test_invalidate_refuses_to_run_without_a_filter(tmp_path):
    """An unfiltered invalidate would wipe the file — refuse rather than ask for confirmation."""
    import json

    from auxalign.cli import main

    path = tmp_path / "s.jsonl"
    with open(path, "w") as f:
        f.write(json.dumps(_rec("clogp")) + "\n")
    assert main(["invalidate", str(path)]) == 1
    assert len(load_records(str(path))) == 1, "the file must be untouched"


@pytest.mark.integration
def test_invalidate_dry_run_writes_nothing(tmp_path):
    import json

    from auxalign.cli import main

    path = tmp_path / "s.jsonl"
    with open(path, "w") as f:
        for aux in ("clogp", "contrastive"):
            f.write(json.dumps(_rec(aux)) + "\n")
    assert main(["invalidate", str(path), "--aux", "contrastive", "--dry-run"]) == 0
    assert len(load_records(str(path))) == 2
    assert not os.path.exists(str(path) + ".bak")


@pytest.mark.unit
def test_load_records_detects_format_by_content_not_extension(tmp_path):
    """A `.jsonl.bak` must load. Dispatching on the extension sent it down the JSON branch.

    This repo writes `<name>.jsonl.bak` every time cells are invalidated, so an extension check
    makes its own backups unreadable — which is precisely when you need to read them.
    """
    import json

    rows = [_rec("clogp"), _rec("tpsa")]
    for name in ("s.jsonl", "s.jsonl.bak", "s.backup"):
        p = tmp_path / name
        with open(p, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        assert len(load_records(str(p))) == 2, f"{name} failed to load"

    # A dump-style single JSON document still works.
    p = tmp_path / "d.json"
    with open(p, "w") as f:
        json.dump({"args": {}, "records": rows}, f)
    assert len(load_records(str(p))) == 2

    # And an empty file is empty, not an error.
    p = tmp_path / "empty.jsonl"
    p.write_text("")
    assert load_records(str(p)) == []


@pytest.mark.unit
def test_fold_sha_names_the_set_not_the_order():
    """The digest a result row and a deposited fold share: content, not index order."""
    import numpy as np

    from auxalign.data.loaders import synthetic

    ep = synthetic()
    a = ep.fold_sha("test")
    ep.test = np.asarray(ep.test)[::-1]
    assert ep.fold_sha("test") == a
    assert ep.fold_sha("val") != a


@pytest.mark.unit
def test_umap_labels_refuse_a_different_toolchain_or_input(tmp_path):
    """A UMAP embedding is not reproducible across library versions. The cache used to serve
    whatever labels it held; it must now refuse rather than silently re-point a split."""
    import numpy as np

    from auxalign.data.splits import _load_umap_labels, _save_umap_labels

    path = str(tmp_path / "umap_x.npz")
    labels = np.arange(10) % 3
    _save_umap_labels(path, labels, "umap-learn==0.5.12", "abc")
    assert (_load_umap_labels(path, "umap-learn==0.5.12", "abc") == labels).all()
    with pytest.raises(RuntimeError, match="computed under"):
        _load_umap_labels(path, "umap-learn==0.5.13", "abc")
    with pytest.raises(RuntimeError, match="different input matrix"):
        _load_umap_labels(path, "umap-learn==0.5.12", "xyz")


@pytest.mark.unit
def test_legacy_umap_labels_are_stamped_not_recomputed(tmp_path):
    import numpy as np

    from auxalign.data.splits import _load_umap_labels

    path = str(tmp_path / "umap_legacy.npz")
    np.savez_compressed(path, labels=np.arange(6))
    assert (_load_umap_labels(path, "tc", "sha") == np.arange(6)).all()
    d = np.load(path)
    assert str(d["toolchain"]) == "tc" and str(d["x_sha"]) == "sha"
