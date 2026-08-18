"""The trunk and the main head must not depend on which auxiliary tasks are in the config.

`build_model` seeded, built the trunk, built one head per auxiliary task, and only then let
`AuxAlignModel` build the main head -- so the aux heads consumed RNG in between and the main head's
initialisation moved with the length of the task list. The trunk is trained by backprop through that
head, so two configs listing different aux tasks trained different trunks for the same
(endpoint, split, encoder, seed).

That is invisible in any single run and fatal across runs: the selection control compared auxiliary
tasks measured on trunks that differed by up to 0.18 in baseline MAE while reporting them as paired.
"""

from __future__ import annotations

import torch

from auxalign.models.model import build_model


class _FakeTask:
    """Minimal stand-in: `build_model` only asks a task for its head."""

    def __init__(self, name: str):
        self.name = name

    def create_head(self, hidden: int):
        return torch.nn.Linear(hidden, 1)


def _checksums(n_tasks: int, encoder: str = "mlp"):
    kw = {"in_dim": 2048} if encoder == "mlp" else {}
    m = build_model(encoder, [_FakeTask(f"t{i}") for i in range(n_tasks)], seed=0, **kw)
    trunk = torch.cat([p.flatten() for p in m.trunk.parameters()])
    head = torch.cat([p.flatten() for p in m.main_head.parameters()])
    return float(trunk.sum()), float(head.sum())


def test_trunk_init_is_independent_of_the_aux_task_list():
    assert _checksums(0)[0] == _checksums(6)[0] == _checksums(11)[0]


def test_main_head_init_is_independent_of_the_aux_task_list():
    """The one that was broken. 0.110 with six tasks, 0.985 with eleven."""
    assert _checksums(0)[1] == _checksums(6)[1] == _checksums(11)[1]


def test_holds_on_the_graph_encoder_too():
    for i in (0, 1):
        assert _checksums(3, "dmpnn")[i] == _checksums(9, "dmpnn")[i]


def test_build_is_reproducible_at_a_fixed_seed():
    assert _checksums(6) == _checksums(6)


def test_different_seeds_still_differ():
    """The fix must not accidentally pin every seed to the same initialisation."""
    a = build_model("mlp", [], in_dim=2048, seed=0)
    b = build_model("mlp", [], in_dim=2048, seed=1)
    ta = torch.cat([p.flatten() for p in a.trunk.parameters()]).sum()
    tb = torch.cat([p.flatten() for p in b.trunk.parameters()]).sum()
    ha = torch.cat([p.flatten() for p in a.main_head.parameters()]).sum()
    hb = torch.cat([p.flatten() for p in b.main_head.parameters()]).sum()
    assert float(ta) != float(tb) and float(ha) != float(hb)


def test_main_head_is_not_a_copy_of_the_trunk_stream():
    """A lazy fix -- re-seeding to the same value before the main head -- would make the head's
    weights the opening slice of the trunk's own random stream. Harmless in practice and still a
    smell, so the fix derives a separate stream instead."""
    m = build_model("mlp", [], in_dim=2048, seed=0)
    first_trunk_layer = next(iter(m.trunk.parameters())).flatten()[:512]
    head_w = m.main_head.weight.flatten()[:512]
    assert not torch.allclose(first_trunk_layer, head_w)


def test_provenance_guard_refuses_to_resume_rows_from_different_settings(tmp_path):
    """The ordering fix changes every trained trunk and no KEY field, so a resume into a file
    written before it would keep every stale row and report the run complete."""
    import pytest

    from auxalign.harness.checkpoint import Checkpoint
    from auxalign.phase3 import TTT_KEY_FIELDS, Phase3Spec, _provenance, _provenance_guard

    spec = Phase3Spec()
    ck = Checkpoint(str(tmp_path / "c.jsonl"), TTT_KEY_FIELDS)

    def row(**over):
        r = {k: "x" for k in TTT_KEY_FIELDS}
        r.update(_provenance(spec))
        r.update(skip_reason="", **over)
        return r

    ck.append(row())
    _provenance_guard(ck, spec, log=lambda *_: None)  # matching settings: no complaint

    ck.append(row(aux="other", patience=spec.patience + 1))
    with pytest.raises(ValueError, match="different settings"):
        _provenance_guard(ck, spec, log=lambda *_: None)


def test_provenance_guard_treats_legacy_rows_as_a_mismatch(tmp_path):
    """A row with no provenance predates the fix, so it is not comparable and must not be reused."""
    import pytest

    from auxalign.harness.checkpoint import Checkpoint
    from auxalign.phase3 import TTT_KEY_FIELDS, Phase3Spec, _provenance_guard

    spec = Phase3Spec()
    ck = Checkpoint(str(tmp_path / "legacy.jsonl"), TTT_KEY_FIELDS)
    ck.append({k: "x" for k in TTT_KEY_FIELDS} | {"skip_reason": ""})
    with pytest.raises(ValueError, match="different settings"):
        _provenance_guard(ck, spec, log=lambda *_: None)
