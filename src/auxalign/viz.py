# Ported from ../MolTTT/molttt/utils/visualization.py
# @ 2026-08-10. Divergences: dropped `visualize_molecules` (rdkit/IPython viewer, unrelated to
# figures) and the deprecated Set2 palette and its accessor; renamed the diverging colormap.
# Everything that decides how a figure LOOKS — the Okabe-Ito palette, the diverging/neutral
# semantics, the venue geometry, the rcParams — is carried over unchanged and deliberately so: these
# two papers are submitted to the same workshop from the same work, and a figure that does not match
# its sibling reads as a different project.
#
# The palette was re-validated here against the data-viz skill's checker rather than trusted:
# slots 1-2 (all-pairs) and 1-3 (all-pairs) both PASS every gate, and the full six-slot set
# reproduces this module's own documented numbers exactly (worst adjacent CVD dE 11.0 deutan,
# normal-vision 18.4). The three low-contrast slots carry the documented relief requirement —
# visible direct labels — which the figures below satisfy.
"""Publication-quality plot styling utilities for MolTTT.

One place defines how every figure in the repo looks, so notebooks and scripts
stay visually consistent and a paper's figures need no per-figure fiddling. Call
:func:`apply_publication_style` once at the top of a notebook and then take
colors from :data:`CATEGORICAL_COLORS` / :data:`DIVERGING` / :data:`NEUTRAL`
rather than naming colors inline.

**Why not Set2.** The repo previously used ColorBrewer Set2. It is a pastel
palette meant for large filled areas and it is *not* colorblind-safe: under a
six-slot check its pink and blue-purple sit at CVD ΔE 1.5 for protanopia (~8% of
men see them as the same color), two further slots collide even in normal vision
(ΔE 10.2), and every slot falls below 3:1 contrast on white. The default palette
here is instead derived from **Okabe-Ito**, the standard colorblind-safe
qualitative set for scientific figures, re-ordered so the weakest adjacent pair
is as far apart as possible. It passes all of: lightness band, chroma floor,
CVD separation (worst adjacent ΔE 11.0, deutan), and normal-vision separation
(worst adjacent ΔE 18.4).

``SET2_COLORS`` and :func:`get_set2_colors` are kept so existing code keeps
working, but they are deprecated — prefer :data:`CATEGORICAL_COLORS`.

The palette targets **light/print**, which is what paper figures are. It is not
tuned for a dark chart surface.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.axes import Axes
from matplotlib.figure import Figure

# Validated categorical palette (Okabe-Ito derived), in assignment order.
# Assign these in fixed order and never cycle past the end: a 7th series should
# become "other", a facet, or a second encoding rather than an invented hue.
CATEGORICAL_COLORS: list[str] = [
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # green
    "#56B4E9",  # sky blue
    "#E69F00",  # orange
    "#CC79A7",  # reddish purple
]

# Neutral ink for reference lines, baselines, annotations and an "other" bucket.
# Deliberately NOT part of the categorical set - a zero-chroma gray reads as
# "no category" and must never stand in for a series.
NEUTRAL = "#666666"

# Signed quantities (e.g. dMAE, where negative = TTT helped). Two hues plus a
# neutral midpoint - never a hue at the middle.
DIVERGING = {
    "negative": "#0072B2",  # blue   - improvement / below zero
    "mid": "#CCCCCC",  # neutral gray midpoint
    "positive": "#D55E00",  # vermillion - regression / above zero
}

# Single-hue ramp for magnitude. Sequential encodes "how much", so it must be one
# hue running light to dark, not a rainbow.
SEQUENTIAL_CMAP = "Blues"


# ---------------------------------------------------------------------------
# Venue geometry
# ---------------------------------------------------------------------------
# A figure must be drawn at the width it will be printed at, then included at
# natural size (\includegraphics with NO width= key). Scaling in LaTeX rescales
# the fonts baked into the PDF, which is exactly what these contexts exist to
# control. So every width below has to be the real measured value.

#: NeurIPS text block, from the official formatting instructions: 5.5in x 9in.
NEURIPS_TEXT_WIDTH_IN = 5.5
NEURIPS_TEXT_HEIGHT_IN = 9.0

#: Springer ``sn-jnl`` text width, MEASURED on 2026-07-29 by
#: ``make -C paper textwidth`` against the vendored ``paper/sn-jnl.cls``
#: (December 2024 template): 372.0pt / 72.27 = 5.1474in. Single-column class, so
#: \columnwidth is the same value. Re-run that target and update this if the
#: class or its options ever change.
SN_JNL_TEXT_WIDTH_IN = 5.1474
SN_JNL_WIDTH_IS_MEASURED = True


# Venue-independent rcParams. Everything here is a house-style decision that
# holds regardless of where the figure is printed: palette, color semantics,
# recessive grid, spines, tick direction. A venue context must never override
# a key in this dict — ``test_contexts_differ_only_in_geometry_and_typography``
# enforces that, because a palette that varies by venue is a bug, not a feature.
_BASE_RC: dict[str, Any] = {
    "axes.formatter.use_mathtext": True,
    # Validated categorical palette as the default cycle.
    "axes.prop_cycle": cycler(color=CATEGORICAL_COLORS),
    "image.cmap": SEQUENTIAL_CMAP,
    # Recessive grid and axes: the data should carry the ink.
    "axes.grid": True,
    "grid.alpha": 0.3,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.framealpha": 0.8,
    "legend.edgecolor": "0.8",
    "savefig.pad_inches": 0.05,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    # TrueType, not Type 3. Matplotlib defaults both of these to 3, and NeurIPS
    # (and most ACM/IEEE checkers) reject Type 3 fonts outright. The failure is
    # silent until an automated submission check bounces the PDF, so it is set
    # in the base rather than left to the venue contexts.
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# Font sizes as integer point OFFSETS from the context's base size, so one knob
# rescales the whole figure coherently. Integers, not ratios: 11 * (13/11) is
# 12.999999999999998, while 11 + 2 is 13, and the notebook context has to
# reproduce today's sizes exactly.
_FONT_OFFSETS: dict[str, int] = {
    "axes.titlesize": +2,
    "axes.labelsize": +1,
    "xtick.labelsize": -1,
    "ytick.labelsize": -1,
    "legend.fontsize": -1,
}


@dataclass(frozen=True)
class StyleContext:
    """Where a figure is going to be printed, and therefore how big its type is.

    A context owns **only geometry and typography** — page widths, font sizes,
    font family, stroke weights, output cropping. Color is deliberately absent:
    the Okabe-Ito palette and the diverging/neutral semantics are correct at
    every venue, so varying them would only make the two papers inconsistent
    with each other for no gain.

    Attributes:
        name: Context key, as registered in :data:`STYLE_CONTEXTS`.
        base_font_pt: Body size for figure text. Every other size derives from
            it via :data:`_FONT_OFFSETS`. Keep it at or below the document's
            caption size so figure text never outshouts the prose around it.
        text_width_in: Full text-block width of the target page, in inches.
        column_width_in: Single-column width. Equal to ``text_width_in`` for the
            single-column layouts both target venues use.
        rc_overrides: Extra rcParams layered over :data:`_BASE_RC`.
    """

    name: str
    base_font_pt: float
    text_width_in: float
    column_width_in: float
    rc_overrides: Mapping[str, Any] = field(default_factory=dict)

    def rc(self, use_tex: bool = False) -> dict[str, Any]:
        """Full rcParams dict for this context: base + derived sizes + overrides."""
        rc: dict[str, Any] = dict(_BASE_RC)
        rc["font.size"] = self.base_font_pt
        for key, offset in _FONT_OFFSETS.items():
            rc[key] = self.base_font_pt + offset
        rc.update(self.rc_overrides)
        rc["text.usetex"] = use_tex
        if use_tex:
            rc["text.latex.preamble"] = r"\usepackage{amsmath}"
            rc["font.serif"] = ["Computer Modern Roman"]
        return rc


STYLE_CONTEXTS: dict[str, StyleContext] = {
    # Screen-sized, for reading a notebook. This is the historical behavior and
    # must stay that way: 22 committed notebook figures are calibrated to it.
    "notebook": StyleContext(
        name="notebook",
        base_font_pt=11,
        text_width_in=6.4,
        column_width_in=6.4,
        rc_overrides={
            "font.family": "serif",
            # CMU Serif is Computer Modern as a system font, so mathtext output
            # matches the usetex path closely; the rest are graceful fallbacks.
            "font.serif": [
                "CMU Serif",
                "Computer Modern Roman",
                "DejaVu Serif",
                "serif",
            ],
            "mathtext.fontset": "cm",
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.linewidth": 1.2,
            "grid.linewidth": 0.6,
            "xtick.major.size": 5.0,
            "ytick.major.size": 5.0,
            # Notebooks call fig.tight_layout() and never save, so cropping to
            # content is the right default here (and only here).
            "savefig.bbox": "tight",
        },
    ),
    # Springer Nature journal (sn-jnl, sn-mathphys-num).
    "journal": StyleContext(
        name="journal",
        base_font_pt=9,
        text_width_in=SN_JNL_TEXT_WIDTH_IN,
        column_width_in=SN_JNL_TEXT_WIDTH_IN,
        rc_overrides={
            "font.family": "serif",
            "font.serif": [
                "CMU Serif",
                "Computer Modern Roman",
                "DejaVu Serif",
                "serif",
            ],
            "mathtext.fontset": "cm",
            "axes.titleweight": "bold",
            "axes.labelweight": "bold",
            "axes.linewidth": 0.9,
            "grid.linewidth": 0.5,
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "lines.linewidth": 1.2,
            "savefig.bbox": "standard",
            # A negative tick label used to print as a currency sign. CMU Serif carries no
            # U+2212 MINUS SIGN, and BOTH of these are needed to avoid it: `unicode_minus` stops
            # matplotlib emitting U+2212, and `use_mathtext` stops the formatter wrapping the
            # label in `$\mathdefault{...}$`, which turns the ASCII hyphen back into U+2212 on
            # the way to the renderer. With either one alone the label is a dummy glyph.
            "axes.unicode_minus": False,
            "axes.formatter.use_mathtext": False,
        },
    ),
    # NeurIPS workshop: 5.5in x 9in text block, 10pt Times body, ~9pt captions.
    "workshop": StyleContext(
        name="workshop",
        base_font_pt=8,
        text_width_in=NEURIPS_TEXT_WIDTH_IN,
        column_width_in=NEURIPS_TEXT_WIDTH_IN,
        rc_overrides={
            "font.family": "serif",
            # Nimbus Roman is URW's metric-compatible Times clone and ships with
            # most TeX installs, so figure text matches the Times body text
            # without needing the proprietary font. Computer Modern would be
            # visibly wrong next to it.
            "font.serif": ["Nimbus Roman", "Times New Roman", "Times", "DejaVu Serif"],
            # STIX is the Times-metric math fontset, for the same reason.
            "mathtext.fontset": "stix",
            # Bold axis labels at 9pt in a NeurIPS column read as muddy rather
            # than emphatic, and the class does not use bold for captions.
            "axes.titleweight": "normal",
            "axes.labelweight": "normal",
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.4,
            "grid.alpha": 0.4,
            "xtick.major.size": 3.0,
            "ytick.major.size": 3.0,
            "lines.linewidth": 1.0,
            "savefig.bbox": "standard",
        },
    ),
}


def resolve_context(context: str | StyleContext | None = None) -> StyleContext:
    """Coerce a context name (or ``None`` for ``"notebook"``) to a StyleContext."""
    if context is None:
        return STYLE_CONTEXTS["notebook"]
    if isinstance(context, StyleContext):
        return context
    try:
        return STYLE_CONTEXTS[context]
    except KeyError:
        raise ValueError(
            f"unknown style context {context!r}; expected one of {sorted(STYLE_CONTEXTS)}"
        ) from None


def figure_size(
    context: str | StyleContext | None = None,
    width: float | str = "text",
    aspect: float = 0.618,
    height: float | None = None,
) -> tuple[float, float]:
    """Figure size in inches, derived from the target page rather than guessed.

    Replaces hand-tuned ``figsize=(11, 4.2)`` tuples. Because the figure is
    built at its printed width, the LaTeX side can include it at natural size
    and the font sizes survive the trip.

    Args:
        context: Context name or instance; ``None`` means ``"notebook"``.
        width: ``"text"`` / ``"column"`` for the full width, ``"half"`` /
            ``"third"`` for a fraction of it, a fraction in ``(0, 1]``, or an
            explicit width in inches (any value greater than 1).
        aspect: Height as a fraction of width. Ignored if ``height`` is given.
        height: Explicit height in inches.

    Returns:
        An ``(width_in, height_in)`` tuple for ``plt.subplots(figsize=...)``.
    """
    ctx = resolve_context(context)
    named = {
        "text": ctx.text_width_in,
        "full": ctx.text_width_in,
        "column": ctx.column_width_in,
        "half": ctx.column_width_in / 2,
        "third": ctx.column_width_in / 3,
        "two-thirds": ctx.column_width_in * 2 / 3,
    }
    if isinstance(width, str):
        try:
            w = named[width]
        except KeyError:
            raise ValueError(
                f"unknown width {width!r}; expected one of {sorted(named)}, "
                "a fraction in (0, 1], or inches > 1"
            ) from None
    elif width <= 0:
        raise ValueError(f"width must be positive, got {width}")
    elif width <= 1:
        w = ctx.text_width_in * width
    else:
        w = float(width)
    return (w, float(height) if height is not None else w * aspect)


@contextmanager
def style_context(
    context: str | StyleContext,
    use_tex: bool = False,
) -> Iterator[StyleContext]:
    """Apply a venue style for the duration of a ``with`` block, then restore it.

    matplotlib's rcParams are process-global, so a driver that renders the
    journal and the workshop figures in one run would otherwise leak the first
    venue's typography into the second. Always build figures inside this rather
    than calling :func:`apply_publication_style` twice.

    Example:
        >>> with style_context("workshop") as ctx:  # doctest: +SKIP
        ...     fig, ax = plt.subplots(figsize=figure_size(ctx, "text"))
    """
    ctx = resolve_context(context)
    with mpl.rc_context(ctx.rc(use_tex=use_tex)):
        yield ctx


def get_categorical_colors(n: int = 6) -> list[str]:
    """First *n* colors of the validated categorical palette, in fixed order.

    Args:
        n: How many series colors are needed.

    Returns:
        Hex strings, always the same colors in the same order for a given ``n``
        so that a series keeps its color across figures.

    Raises:
        ValueError: If ``n`` exceeds the palette. More than six categories on
            one chart is a design problem, not a palette problem: group the tail
            into "other", facet into small multiples, or add a second encoding.
    """
    if n > len(CATEGORICAL_COLORS):
        raise ValueError(
            f"requested {n} categorical colors but the validated palette has "
            f"{len(CATEGORICAL_COLORS)}. Fold the tail into an 'other' bucket "
            "(NEUTRAL), facet the chart, or encode the extra dimension another way."
        )
    return CATEGORICAL_COLORS[:n]


def diverging_cmap(name: str = "auxalign_diverging") -> mcolors.LinearSegmentedColormap:
    """Colormap for signed data, built from :data:`DIVERGING`.

    Blue (negative) -> neutral gray (zero) -> vermillion (positive), so it is
    readable under red-green color vision deficiency, unlike the usual red-green
    pairing. Use with a symmetric ``vmin``/``vmax`` so zero lands on the gray.
    """
    return mcolors.LinearSegmentedColormap.from_list(
        name, [DIVERGING["negative"], DIVERGING["mid"], DIVERGING["positive"]]
    )


# The Computer Modern Unicode package (`CMU Serif` and siblings) ships OS/2 metadata that matplotlib
# cannot resolve the way the filenames suggest: the *regular* face declares usWeightClass 500
# (Medium) rather than 400, and the *bold* face declares width `expanded` rather than normal.
#
# matplotlib's findfont penalizes a stretch mismatch more heavily than a weight mismatch, so a
# request for bold scored the regular face at 0.24 against the real bold face at 0.25 — and returned
# the regular one. The visible symptom was a log line ("Failed to find font weight bold, now using
# 500"), but the consequence was silent: every bold title and axis label in the serif contexts
# rendered unbolded while `axes.titleweight` claimed otherwise.
#
# Correcting the two fields is a metadata fix, not a substitution: the same four font FILES stay
# selected, they just become addressable by the weight they actually are.
_CMU_FAMILY_PREFIX = "CMU "


def _normalize_cmu_font_metadata(entries=None) -> int:
    """Rewrite mis-declared weight/stretch on Computer Modern faces. Returns the number changed.

    Scoped to the one package that has the defect. A weight-500 face in another family is a genuine
    Medium and must keep its weight, or a caller asking for Medium would silently get Regular.

    Idempotent, and a no-op on machines without the package — which includes CI, where the serif
    stack falls through to DejaVu and the problem never existed.
    """
    import dataclasses

    from matplotlib import font_manager

    if entries is None:  # pragma: no cover - exercised via apply_publication_style
        entries = font_manager.fontManager.ttflist

    changed = 0
    for i, entry in enumerate(entries):
        if not str(entry.name).startswith(_CMU_FAMILY_PREFIX):
            continue
        # 500 is Medium; these files are the Regular cut and matplotlib's "normal" is 400.
        weight = 400 if entry.weight == 500 else entry.weight
        if weight == entry.weight and entry.stretch == "normal":
            continue
        # FontEntry is a frozen dataclass — assigning in place raises FrozenInstanceError, and it
        # would only raise on a machine that has the font, so never in CI.
        entries[i] = dataclasses.replace(entry, weight=weight, stretch="normal")
        changed += 1
    return changed


def latex_available() -> bool:
    """Whether a LaTeX toolchain usable by matplotlib's usetex is installed."""
    return all(shutil.which(binary) for binary in ("latex", "dvipng"))


def apply_publication_style(
    use_tex: bool | None = False,
    context: str | StyleContext | None = None,
) -> list[str]:
    """Set matplotlib rcParams for publication-quality figures.

    Call once per notebook, before plotting. Sets the validated categorical
    palette as the default color cycle, so even code that does not name colors
    explicitly stays on-palette.

    Args:
        use_tex: Render text with a real LaTeX toolchain. Defaults to ``False``:
            matplotlib's built-in mathtext already draws a matching serif, so
            figures look the same without depending on a TeX install — which
            keeps output identical across machines and avoids usetex's hard
            failure on non-ASCII labels. Pass ``True`` for a real LaTeX pass, or
            ``None`` to auto-detect (not recommended for a shared figure set: it
            makes the rendering path machine-dependent).
        context: Which venue the figures are for — ``"notebook"`` (default),
            ``"journal"`` (Springer ``sn-jnl``) or ``"workshop"`` (NeurIPS).
            Contexts differ only in geometry and typography; the palette and
            color semantics are identical across all of them.

    Returns:
        A copy of :data:`CATEGORICAL_COLORS`, for convenient unpacking at the
        call site. It is a copy so a caller that mutates the returned list
        cannot corrupt the palette for the rest of the process.

    Note:
        This mutates global rcParams and does not restore them. A build that
        renders more than one venue in a single process must use
        :func:`style_context` instead, or the second venue silently inherits
        the first one's typography.

        Under ``use_tex=True`` a raw non-ASCII character in a label (``ΔMAE``,
        ``—``, ``×``) raises ``RuntimeError`` at draw time; the default mathtext
        path renders it fine. Writing math as ``r"$\\Delta$MAE"`` works in both
        and is preferred.
    """
    if use_tex is None:  # explicit opt-in to machine-dependent detection
        use_tex = latex_available()

    # Before the rcParams land: the serif contexts ask for a bold title, and on a machine with
    # Computer Modern installed that request resolves to the *regular* face unless the package's
    # metadata is corrected first. Idempotent, and a no-op without the package.
    _normalize_cmu_font_metadata()
    plt.rcParams.update(resolve_context(context).rc(use_tex=use_tex))
    return list(CATEGORICAL_COLORS)


def tilt_xticklabels(
    ax: Axes,
    labels: Sequence[str] | None = None,
    rotation: float = 45,
    fontsize: float | str | None = None,
) -> None:
    """Tilt x tick labels so long category names stay readable.

    Vertical (90 degree) labels force the reader to turn their head and are hard
    to scan; a 45 degree tilt anchored at the right-hand end keeps each label
    next to its tick without colliding with its neighbours. Use this instead of
    ``rotation=90`` anywhere category names are longer than a few characters.

    Args:
        ax: Axes whose x tick labels should be tilted.
        labels: Optional labels to set first. Ticks are fixed to
            ``range(len(labels))``, which is what a categorical bar chart wants.
        rotation: Degrees counter-clockwise. 45 is the default because it reads
            well for long names; drop toward 15-30 for short ones.
        fontsize: Optional override, for charts with many categories.
    """
    if labels is not None:
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(list(labels))
    # Tilted category names mean the x axis is categorical, where the global
    # minor ticks are meaningless clutter between and past the bars.
    ax.tick_params(axis="x", which="minor", bottom=False, top=False)
    for label in ax.get_xticklabels():
        label.set_rotation(rotation)
        label.set_horizontalalignment("right")
        # Anchor mode rotates about the label's right end, so the text stays
        # pinned to its tick instead of drifting away as the angle grows.
        label.set_rotation_mode("anchor")
        if fontsize is not None:
            label.set_fontsize(fontsize)


def save_publication_figure(
    fig: Figure,
    path: str | Path,
    formats: Sequence[str] = ("png", "pdf"),
) -> list[Path]:
    """Save a figure in several formats, honouring the active style context.

    Args:
        fig: Matplotlib figure to save.
        path: Base path *without* extension (e.g. ``output/my_plot``).
        formats: File formats to write.

    Returns:
        The paths written, in the order requested.

    Note:
        dpi and cropping come from rcParams, i.e. from whichever
        :class:`StyleContext` is active — they are deliberately not hardcoded
        here. A venue context sets ``savefig.bbox`` to ``"standard"`` so the
        saved figure is exactly ``figsize`` wide and LaTeX can include it at
        natural size; forcing ``bbox_inches="tight"`` here would crop to content
        and silently break that.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    written = []
    for fmt in formats:
        # Not with_suffix(): a stem containing a dot ("fig_dmae_0.5") would have
        # its tail eaten. Append instead.
        out = path.with_name(f"{path.name}.{fmt}")
        # No creation date in a PDF: with one, every rebuild rewrites every figure, and
        # `git status artifacts/` after `make artifacts` can no longer say "nothing moved".
        fig.savefig(out, **({"metadata": {"CreationDate": None}} if fmt == "pdf" else {}))
        written.append(out)
    return written
