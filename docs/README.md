# Research record

These documents are the lab notebook behind the paper, in the order the work was done. Each one
states a question, what was decided before the run, and what the run returned. They are kept as
written: a later document sometimes corrects an earlier one, and says so where it does.

**If you want to reproduce the paper, start with [`REPRODUCING.md`](../REPRODUCING.md), not here.**
Numbers in the exploratory documents come from earlier stages of the project, some of them scored
on a capped test fold or through a main head refit after training, and are not the numbers the
paper reports. The paper's
numbers are the macros in [`artifacts/tables/numbers.tex`](../artifacts/tables/numbers.tex), built
from the record files by `make artifacts`.

Older documents name two paths that are not part of the repository: `paper/` and
`scripts/paper/`, an earlier workshop manuscript and its builder. What replaced them is
`scripts/paper_journal/build_artifacts.py` and `artifacts/`.

## Reference

| document | what it is |
|---|---|
| [`record_schema.md`](record_schema.md) | the fields of a result record |
| [`extending.md`](extending.md) | how to add an auxiliary task, a control, an encoder or an endpoint, and run your own experiment |
| [`../DATASETS.md`](../DATASETS.md) | the data card: sources, licenses, units, curation, splits |
| [`../CLAUDE.md`](../CLAUDE.md) | the invariants and pitfalls of the codebase, written for whoever changes it next |

## The paper's protocols and checks

The protocol documents were committed before the runs they describe, so the order of commits in
the history is what makes "the recipe was fixed before the test folds were read" checkable.

| document | what it is |
|---|---|
| [`08_curation.md`](08_curation.md) | structure curation (v1): what it does, what it cost, what it fixed |
| [`12_max_ttt_gain_aqsoldb.md`](12_max_ttt_gain_aqsoldb.md) | how the recipe was chosen on the development endpoint |
| [`13_paper_protocol.md`](13_paper_protocol.md) | protocol and results of the cross-endpoint run (five TDC endpoints) |
| [`14_adme_protocol.md`](14_adme_protocol.md) | protocol and results of the Biogen ADME run, and the cLogP-as-a-feature baseline |
| [`16_paper_data.md`](16_paper_data.md) | the nine endpoints: why these, and what was excluded |
| [`17_descriptor_choice_protocol.md`](17_descriptor_choice_protocol.md) | protocol and results of the descriptor-choice run |
| [`18_whole_fold_audit.md`](18_whole_fold_audit.md) | which result files the paper may read: the whole-fold rule and the joint-head prefix rule |
| [`23_invariance.md`](23_invariance.md) | is the auxiliary-label relation invariant across groupings of the data? |
| [`25_nonlinear_dependence.md`](25_nonlinear_dependence.md) | does a low Pearson correlation hide a non-linear dependence? |

## Exploration that led to the design

| document | what it is |
|---|---|
| [`01_phase0_results.md`](01_phase0_results.md) | Phase 0: validating the alignment instrument on ESOL |
| [`02_phase1_results.md`](02_phase1_results.md) | Phase 1: the auxiliary-task ladder screened on AqSolDB |
| [`04_phase2_results.md`](04_phase2_results.md) | Phase 2: what makes an auxiliary task align, and whether it can be scored in advance |
| [`03_phase3_results.md`](03_phase3_results.md) | Phase 3: first realized test-time training, two endpoints |
| [`05_tier3_results.md`](05_tier3_results.md) | a third endpoint and the step-size axis |
| [`06_joint_baseline.md`](06_joint_baseline.md) | the multi-task control |
| [`07_inner_product.md`](07_inner_product.md) | gradient inner product against cosine: measured, not adopted |
| [`09_ttt_selection.md`](09_ttt_selection.md) | pre-registered auxiliary-task selection for the five-endpoint run |
| [`10_ttt_five_endpoints.md`](10_ttt_five_endpoints.md) | realized test-time training on five endpoints, task selected on validation |
| [`11_aux_loss_reduction.md`](11_aux_loss_reduction.md) | is test-time training actually minimizing the auxiliary loss? |
| [`24_gradient_norm.md`](24_gradient_norm.md) | does the auxiliary gradient at test time explain when adaptation works? |

## Other encoders and training regimes

| document | what it is |
|---|---|
| [`15_dmpnn_protocol.md`](15_dmpnn_protocol.md) | D-MPNN: its own recipe and the transport protocol |
| [`19_dmpnn_architecture.md`](19_dmpnn_architecture.md) | D-MPNN split point, re-selected on validation |
| [`20_graph_readout.md`](20_graph_readout.md) | the graph readout |
| [`21_meta_training.md`](21_meta_training.md) | a third training regime, `meta` |
| [`22_meta_ttt_literature.md`](22_meta_ttt_literature.md) | how published work applies meta-training to test-time training |

## Where each phase ended

The project began as a search for an auxiliary task whose gradient aligns with the main task under
chemical-space shift. The alignment hypotheses and how each phase resolved them:

| Phase | Milestone | State |
|---|---|---|
| 0 | Rig validation on ESOL | passed — [`01`](01_phase0_results.md) |
| 1 | Ladder screen on AqSolDB (576 cells) | passed — [`02`](02_phase1_results.md) |
| 2 | The design law: what makes an auxiliary task align, and can it be scored in advance? | split: mechanism yes, rule no — [`04`](04_phase2_results.md) |
| 3 | Realized ΔMAE from actual adaptation steps (2 endpoints, 2160 cells) | split: adaptation helps but weakens 3.6× on a second endpoint; the label-free gate does not predict — [`03`](03_phase3_results.md) |
| 4 | The label-free gate | answered by Phase 3: gate AUC 0.461, below chance |
| T3 | Third endpoint and step-size axis | principle confirmed, a blanket `clogp` recommendation refuted — [`05`](05_tier3_results.md) |

The configurations behind these studies are under
[`experiments/configs/exploratory/`](../experiments/configs/README.md) and their launchers under
`scripts/exploratory/`.
