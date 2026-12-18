"""The figures, drawn from the record files. No number is typed by hand.

Each figure is a pair: a `*_rows` function that turns records into exactly the values drawn, and a
`fig_*` function that draws them. `scripts/paper_journal/build_artifacts.py` calls both and quotes
the same rows in the text, so a figure and the sentence beside it cannot disagree.

    common          names, the endpoint ordering `CLOGP_DOMINANCE`, record selectors
    chemical_space  fig:shift -- what each split does to chemical space
    headline        the gain per endpoint, alignment, shift response, per-split breakdown
    analysis        descriptor choice, training health, recipe sensitivity, the confound check
    supplementary   the full recipe grid, the split point, leave-one-endpoint-out selection
    diagnostics     figures of the earlier alignment and oracle-ceiling studies (docs/01 to 12)

Everything is re-exported here, so `from auxalign.figures import fig_recipe` is the import to use.

Conventions, from `auxalign.viz`: the Okabe-Ito palette, `NEUTRAL` for reference lines (a
zero-chroma gray reads as "not a series"), figures drawn at their printed width so LaTeX includes
them at natural size, and Type-42 fonts.
"""

from ..stats.pooled import divergent
from ..viz import NEUTRAL
from .analysis import (
    ADAPTED_SET_LABEL,
    AUX_SHORT,
    DESCRIPTOR_CANDIDATES,
    DESCRIPTOR_FROZEN,
    EP_SHORT,
    RECIPE_AXES,
    RECIPE_FROZEN,
    descriptor_choice_rows,
    fig_confound,
    fig_descriptor_choice,
    fig_health,
    fig_recipe,
    health_rows,
    recipe_rows,
)
from .chemical_space import (
    SPACE_CACHE,
    SPLIT_COLOR,
    SPLIT_LABEL,
    fig_split_separation,
    split_examples,
    split_space,
)
from .common import (
    C_ALT,
    C_AUX,
    C_NULL,
    CLOGP_DOMINANCE,
    CLOGP_DOMINANCE_RAW,
    HEADLINE_ENDPOINT,
    ID_SPLIT,
    PRETTY,
    PRETTY_AUX,
    PRETTY_SHORT,
    SHIFTED,
    _endpoint_baseline,
    compute_clogp_dominance,
    headline_cells,
    load,
    select_arm,
)
from .diagnostics import (
    OVERADAPT_TITLES,
    ceiling_rows,
    fig_ceiling,
    fig_overadapt,
    fig_overview_panels,
    fig_task_spread,
    gate_cells,
    shift_distances,
    task_spread_rows,
)
from .headline import (
    ALL_SPLITS,
    BREAKDOWN_N_BOOT,
    HEADLINE_ANCHOR,
    HEADLINE_AUX,
    HEADLINE_FLOOR,
    HEADLINE_FROZEN,
    HEADLINE_SPLITS,
    STAGE_COLOR,
    alignment_rows,
    fig_alignment_predicts,
    fig_headline_compare,
    fig_shift_response,
    fig_split_breakdown,
    headline_compare_rows,
    shift_response_rows,
    split_breakdown_rows,
)
from .supplementary import (
    LOEO_PANELS,
    SPLITPOINT_HOLD,
    fig_loeo,
    fig_si_grid,
    fig_si_splitpoint,
    si_grid_rows,
    si_splitpoint_rows,
)

__all__ = [
    "C_ALT",
    "C_AUX",
    "C_NULL",
    "ADAPTED_SET_LABEL",
    "ALL_SPLITS",
    "AUX_SHORT",
    "BREAKDOWN_N_BOOT",
    "CLOGP_DOMINANCE",
    "CLOGP_DOMINANCE_RAW",
    "DESCRIPTOR_CANDIDATES",
    "DESCRIPTOR_FROZEN",
    "EP_SHORT",
    "HEADLINE_ANCHOR",
    "HEADLINE_AUX",
    "HEADLINE_ENDPOINT",
    "HEADLINE_FLOOR",
    "HEADLINE_FROZEN",
    "HEADLINE_SPLITS",
    "ID_SPLIT",
    "LOEO_PANELS",
    "NEUTRAL",
    "OVERADAPT_TITLES",
    "PRETTY",
    "PRETTY_AUX",
    "PRETTY_SHORT",
    "RECIPE_AXES",
    "RECIPE_FROZEN",
    "SHIFTED",
    "SPACE_CACHE",
    "SPLITPOINT_HOLD",
    "SPLIT_COLOR",
    "SPLIT_LABEL",
    "STAGE_COLOR",
    "_endpoint_baseline",
    "alignment_rows",
    "ceiling_rows",
    "compute_clogp_dominance",
    "descriptor_choice_rows",
    "divergent",
    "fig_alignment_predicts",
    "fig_ceiling",
    "fig_confound",
    "fig_descriptor_choice",
    "fig_headline_compare",
    "fig_health",
    "fig_loeo",
    "fig_overadapt",
    "fig_overview_panels",
    "fig_recipe",
    "fig_shift_response",
    "fig_si_grid",
    "fig_si_splitpoint",
    "fig_split_breakdown",
    "fig_split_separation",
    "fig_task_spread",
    "gate_cells",
    "headline_cells",
    "headline_compare_rows",
    "health_rows",
    "load",
    "recipe_rows",
    "select_arm",
    "shift_distances",
    "shift_response_rows",
    "si_grid_rows",
    "si_splitpoint_rows",
    "split_breakdown_rows",
    "split_examples",
    "split_space",
    "task_spread_rows",
]
