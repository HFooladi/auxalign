"""fig:shift -- what each split does to chemical space."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from ..viz import (
    CATEGORICAL_COLORS,
    NEUTRAL,
    figure_size,
    panel_label,
    save_publication_figure,
    style_context,
)
from .common import (
    CLOGP_DOMINANCE,
    PRETTY_SHORT,
)

# --------------------------------------------------------------------------- #
# fig:shift -- what each split does to chemical space
# --------------------------------------------------------------------------- #

# One colour per split, used in EVERY panel of the figure. The reader learns the mapping once from
# the maps and then reads the distributions and the summary without consulting a legend again.
SPLIT_COLOR = {
    "random": CATEGORICAL_COLORS[0],  # blue
    "scaffold": CATEGORICAL_COLORS[4],  # orange
    "umap": CATEGORICAL_COLORS[1],  # vermillion
}
SPLIT_LABEL = {"random": "Random", "scaffold": "Scaffold", "umap": "UMAP-cluster"}
SPACE_CACHE = "results/fig_split_space.npz"


def split_space(
    cache_path: str | Path = SPACE_CACHE,
    *,
    endpoint: str = "aqsoldb",
    seed: int = 0,
    splits: Sequence[str] = ("random", "scaffold", "umap"),
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    rebuild: bool = False,
) -> dict:
    """Coordinates and per-molecule distances behind fig:shift, cached.

    Two things are needed that no results file carries: a two-dimensional map of one endpoint's
    chemical space, and every test molecule's similarity to its training fold.

    **The map is the UMAP split's own embedding**, recomputed with the same parameters and seed, so
    panels (a)-(c) share one coordinate system and differ only in which molecules are held out.
    That the UMAP split looks clustered on it is therefore true by construction, not evidence -- the
    caption says so, and the honest content of the panels is the *contrast* at identical
    coordinates. To be sure the recomputed map really is the one the split was built from, the
    embedding is re-clustered and each cluster is checked to fall almost entirely inside one fold
    (`cluster_purity` below); a drifted UMAP version would break that and is refused rather than
    drawn.

    Costs a UMAP fit plus ~15 endpoint loads, so it is cached like `shift_distances`: delete the
    file or pass `rebuild=True` to recompute.
    """
    cache_path = Path(cache_path)
    if cache_path.exists() and not rebuild:
        z = np.load(cache_path, allow_pickle=False)
        if str(z["endpoint"]) == endpoint and int(z["seed"]) == seed:
            return {k: z[k] for k in z.files}

    from sklearn.cluster import AgglomerativeClustering
    from umap import UMAP

    from ..data.loaders import load_endpoint

    base = load_endpoint(endpoint, split="random", seed=seed, annotate=False)
    X = base.X
    n = len(X)
    emb = UMAP(
        n_components=2,
        n_neighbors=min(100, n - 1),
        min_dist=0.1,
        metric="jaccard",
        random_state=seed,
    ).fit_transform(X)
    finite = np.isfinite(emb).all(axis=1)

    out: dict = {
        "endpoint": np.array(endpoint),
        "seed": np.array(seed),
        "emb": emb.astype(np.float32),
        "finite": finite,
    }
    for sp in splits:
        ep = load_endpoint(endpoint, split=sp, seed=seed, annotate=False)
        mask = np.zeros(n, dtype=bool)
        mask[ep.test] = True
        out[f"test_{sp}"] = mask
        # Pooled over seeds: one fold's distances would be a sample of size one.
        dists = [
            load_endpoint(endpoint, split=sp, seed=sd).sim_to_train[
                load_endpoint(endpoint, split=sp, seed=sd).test
            ]
            for sd in seeds
        ]
        out[f"sim_{sp}"] = np.concatenate(dists).astype(np.float32)

    # The check that makes the map honest: Ward clusters of this embedding must nest inside the
    # UMAP split's folds. If they do, the coordinates are the ones the split was cut in.
    labels = AgglomerativeClustering(n_clusters=10, linkage="ward").fit_predict(emb[finite])
    fold = np.where(out["test_umap"][finite], 2, 0)
    val = np.zeros(n, dtype=bool)
    val[load_endpoint(endpoint, split="umap", seed=seed, annotate=False).val] = True
    fold[val[finite]] = 1
    purity = float(
        np.mean(
            [
                np.bincount(fold[labels == k], minlength=3).max() / max((labels == k).sum(), 1)
                for k in np.unique(labels)
            ]
        )
    )
    if purity < 0.95:
        raise RuntimeError(
            f"the recomputed UMAP embedding does not reproduce the folds the split was cut in "
            f"(cluster purity {purity:.3f} < 0.95). The umap-learn stack has moved, so this map "
            f"would misrepresent panel (c); regenerate the split or restore the locked environment."
        )
    out["cluster_purity"] = np.array(purity)

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **out)
    return out


def split_examples(space: dict, *, n: int = 3, max_atoms: int = 24) -> dict:
    """Representative molecules from the held-out cluster and from the training pool.

    Chosen rather than picked: the `n` molecules nearest each group's centroid in the same
    embedding the maps are drawn on, so they are typical of the region rather than a flattering
    selection, with a heavy-atom cap because a 46-atom structure is unreadable at the size a panel
    of six can give it. The cap is a legibility constraint and is reported in the caption.
    """
    from ..data.loaders import load_endpoint

    endpoint, seed = str(space["endpoint"]), int(space["seed"])
    ep = load_endpoint(endpoint, split="umap", seed=seed, curation="v1", annotate=False)
    smiles = list(ep.smiles)
    emb, finite, test = space["emb"], space["finite"], space["test_umap"]

    from rdkit import Chem

    def pick(mask):
        idx = np.flatnonzero(mask & finite)
        centre = emb[idx].mean(axis=0)
        order = idx[np.argsort(np.linalg.norm(emb[idx] - centre, axis=1))]
        out = []
        for i in order:
            m = Chem.MolFromSmiles(smiles[i])
            if m is not None and m.GetNumHeavyAtoms() <= max_atoms:
                out.append(smiles[i])
            if len(out) == n:
                break
        return out

    return {"held_out": pick(test), "training": pick(~test)}


def _crop_to_ink(img, *, pad: int = 6, white: int = 250):
    """Trim the white margin RDKit leaves around a depiction, so the structure fills its panel.

    `Draw.MolToImage` fits the molecule into the requested canvas with generous padding, and in a
    row of panels this thin the padding is most of the height. Cropping to the ink bounding box and
    letting `imshow` scale what is left makes the structures visibly larger at an unchanged -- in
    fact slightly reduced -- row height. A blank depiction is returned untouched rather than
    cropped to an empty array.
    """
    a = np.asarray(img)
    ink = (a[..., :3] < white).any(axis=-1) if a.ndim == 3 else a < white
    if not ink.any():
        return a
    ys, xs = np.where(ink)
    y0, y1 = max(int(ys.min()) - pad, 0), min(int(ys.max()) + pad + 1, a.shape[0])
    x0, x1 = max(int(xs.min()) - pad, 0), min(int(xs.max()) + pad + 1, a.shape[1])
    return a[y0:y1, x0:x1]


def _shift_direction_cue(ax):
    """Say that lower means more shifted, under an axis plotting train--test similarity.

    The quantity runs opposite to the thing it measures, which is the one reading a reader will
    invert. Drawn as a cue below the axis label rather than folded into it: it is an instruction
    for reading the axis, not the name of the quantity, and it is set smaller and in NEUTRAL so it
    reads as one.

    Anchored to the label ARTIST, not to an axes fraction. The two panels this is used on have
    different label line counts and different tick label heights, so a fixed axes-fraction offset
    lands on the label in one of them -- which is what it did on the first attempt.
    """
    ax.annotate(
        "$\\leftarrow$ larger distribution shift",
        xy=(0.5, 0.0),
        xycoords=ax.xaxis.label,
        xytext=(0, -3.0),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=6.0,
        color=NEUTRAL,
        annotation_clip=False,
    )


def fig_split_separation(
    space: dict,
    stats_rows,
    outdir: str | Path,
    *,
    examples: dict | None = None,
    context: str = "journal",
):
    """fig:shift -- the chemical-space separation each split produces.

    SIX panels, three readings, and the letters below are the ones actually drawn -- the lettering
    loop at the end of this function assigns a-f to [maps, maps, maps, first molecule axis, axd,
    axe], so `axd` is panel (e) and `axe` is panel (f). The variable names predate the molecule
    row and are off by one from the letters; the caption in 03-results.tex must follow the letters,
    not the names. (This docstring said "Five panels" and lettered axd/axe as (d)/(e) until
    2026-11-11, and the caption had copied that error.)

    (a)-(c) are the picture: one endpoint's chemical space under one embedding, with the held-out
    molecules coloured, so the reader sees a random split scatter its test set through the training
    data, a scaffold split take small structural clumps, and a UMAP split take whole regions.
    (d) is what the UMAP split removed as chemistry rather than as coordinates. (e) is the same
    thing as a number for that endpoint -- the distribution of train--test similarity over every
    test molecule -- and (f) shows it is not a property of the chosen endpoint by repeating the
    summary across all nine.

    The quantity in (e) and (f) is the one Methods names: the mean Tanimoto from a test molecule to
    its five nearest training neighbours. It is a SIMILARITY, so low means strongly shifted, which
    is the one thing a reader will invert -- hence the direction cue under both axes.

    The exact per-endpoint values live in the SI table; this figure is for reading at a glance, so
    it carries no error bars in (a)-(e) and only the seed spread in (f).
    """
    import matplotlib.lines as mlines
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtransforms
    from matplotlib.gridspec import GridSpec

    endpoint = str(space["endpoint"])
    splits = ("random", "scaffold", "umap")
    emb, finite = space["emb"], space["finite"]

    with style_context(context):
        fig = plt.figure(figsize=figure_size(context, width="text", height=4.6))
        outer = GridSpec(
            3,
            1,
            figure=fig,
            # The structure row is thin on purpose: six depictions at panel width are legible at
            # about this height, and anything taller steals from the maps that give them meaning.
            # 0.46 rather than 0.52 since the depictions are cropped to their ink (_crop_to_ink):
            # the drawn structures got bigger while the row got shorter, and the difference pays
            # for the direction cue under (e) and (f).
            height_ratios=[1.3, 0.46, 1.0],
            hspace=0.30,
            left=0.085,
            # Not 0.985: (f) carries its source-group labels outside its right spine.
            right=0.935,
            top=0.925,
            # Not 0.105: (f)'s x-label gained the direction cue, which is a second line.
            bottom=0.145,
        )
        gs_top = outer[0].subgridspec(1, 3, wspace=0.10)
        # The wide gutter is load-bearing: (e)'s y tick labels are endpoint names and they grow
        # leftwards out of its axes, over (d) unless the gap is reserved for them.
        gs_mol = outer[1].subgridspec(1, 6, wspace=0.06)
        gs_bot = outer[2].subgridspec(1, 2, width_ratios=[1.0, 1.5], wspace=0.52)

        # (a)-(c) one map per split, identical coordinates.
        lo, hi = emb[finite].min(axis=0), emb[finite].max(axis=0)
        pad = 0.04 * (hi - lo)
        map_axes = []
        for i, sp in enumerate(splits):
            ax = fig.add_subplot(gs_top[0, i])
            test = space[f"test_{sp}"] & finite
            # Rasterized: three panels of ~9k points would otherwise put 27k vector circles in
            # the PDF. The raster resolution is the context's savefig.dpi, raised to 600 for this
            # figure at the save below -- at the venue default of 300 the 0.7pt dots are a little
            # over two pixels across and visibly soften.
            ax.scatter(
                emb[finite & ~test, 0],
                emb[finite & ~test, 1],
                s=0.7,
                c="#D9D9D9",
                linewidths=0,
                rasterized=True,
                zorder=1,
            )
            ax.scatter(
                emb[test, 0],
                emb[test, 1],
                s=0.9,
                c=SPLIT_COLOR[sp],
                linewidths=0,
                rasterized=True,
                zorder=2,
            )
            ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
            ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])
            # No frame at all. These panels have no scale to read, and the journal context hides
            # the top and right spines, so styling all four leaves a half-box that reads as a
            # cropped axis rather than a deliberate border.
            for sp_ in ax.spines.values():
                sp_.set_visible(False)
            ax.set_title(SPLIT_LABEL[sp], fontsize=7.5, pad=2.5, color=SPLIT_COLOR[sp])
            map_axes.append(ax)
        map_axes[0].set_ylabel(
            f"{PRETTY_SHORT.get(endpoint, endpoint)} chemical space\n(UMAP of Morgan bits)",
            fontsize=6.0,
            labelpad=2,
        )

        # (d) what the UMAP split actually removed, as chemistry rather than as coordinates. A
        # reader who cannot tell what "a region of chemical space" means from panel (c) alone can
        # read it here: the held-out cluster is nitroaromatics, its nearest training neighbours
        # are aryl phosphates.
        from rdkit import Chem
        from rdkit.Chem import Draw

        ex = examples or {"training": [], "held_out": []}
        groups = [
            ("training", "From the training pool"),
            ("held_out", "Held out by the UMAP-cluster split"),
        ]
        mol_axes = []
        for gi, (key, title) in enumerate(groups):
            for j, smi in enumerate(ex.get(key, [])[:3]):
                ax = fig.add_subplot(gs_mol[0, gi * 3 + j])
                art = _crop_to_ink(Draw.MolToImage(Chem.MolFromSmiles(smi), size=(420, 300)))
                ax.imshow(art)
                # A sliver of headroom so the tallest depiction does not touch the group rule
                # drawn above the row. It is small because the headings are figure-level artists
                # and no longer need clearance inside the panel.
                ax.set_ylim(art.shape[0] - 0.5, -0.5 - 0.06 * art.shape[0])
                ax.set_xticks([])
                ax.set_yticks([])
                for sp_ in ax.spines.values():
                    sp_.set_visible(False)
                # No background patch. imshow sets aspect="equal" with adjustable="box", so each
                # axes box shrinks to its own image's aspect and a tall depiction ends up with a
                # box taller than its neighbour's. An opaque patch then covers whatever the
                # neighbour drew above its own box -- which silently ate the last word of "Held
                # out by the UMAP split", leaving only the ascenders showing above the patch.
                ax.patch.set_visible(False)
                mol_axes.append((ax, gi, title))

        # (e) the distribution behind those pictures, pooled over the five seeds.
        axd = fig.add_subplot(gs_bot[0, 0])
        bins = np.linspace(0.0, 1.0, 46)
        centers = 0.5 * (bins[1:] + bins[:-1])
        for sp in splits:
            v = space[f"sim_{sp}"]
            dens, _ = np.histogram(v, bins=bins, density=True)
            axd.fill_between(
                centers, dens, color=SPLIT_COLOR[sp], alpha=0.30, linewidth=0, zorder=1
            )
            axd.plot(centers, dens, color=SPLIT_COLOR[sp], linewidth=1.0, zorder=2)
            axd.axvline(
                float(np.median(v)),
                color=SPLIT_COLOR[sp],
                linewidth=0.7,
                linestyle=(0, (2.5, 1.5)),
                zorder=3,
            )
        # The three names stacked in the empty upper right, each in its curve's colour and in the
        # order the curves peak from left to right. They used to sit on the peaks themselves,
        # where two of the three were crossed by a median line and by a neighbouring curve; no
        # halo rescues a label from a line of its own colour. No frame and no swatch: the colour
        # of the word is the key, as in (f).
        peak = {
            sp: float(centers[int(np.argmax(np.histogram(space[f"sim_{sp}"], bins)[0]))])
            for sp in splits
        }
        for i, sp in enumerate(sorted(splits, key=peak.__getitem__)):
            axd.annotate(
                SPLIT_LABEL[sp],
                xy=(0.985, 0.97),
                xycoords="axes fraction",
                xytext=(0, -7.6 * i),
                textcoords="offset points",
                fontsize=6.0,
                color=SPLIT_COLOR[sp],
                ha="right",
                va="top",
            )
        axd.set_xlim(0.08, 0.88)
        axd.margins(y=0.06)
        axd.set_title(
            f"{PRETTY_SHORT.get(endpoint, endpoint)}, five seeds pooled", fontsize=6.4, pad=3
        )
        # The term Methods defines, verbatim. "Similarity of a test molecule to its training fold"
        # described the same number but left the reader to work out that it was the same number.
        axd.set_xlabel("Train–test similarity", fontsize=6.2)
        _shift_direction_cue(axd)
        axd.set_ylabel("Test molecules (density)", fontsize=6.2)
        axd.tick_params(labelsize=6.0)
        axd.tick_params(axis="y", which="both", length=0)
        axd.set_yticks([])
        # The journal context turns the grid on at alpha 0.3 for every axes; (f) overrides it to a
        # flat #E8E8E8 and this panel did not, so the two bottom panels were ruled differently.
        axd.grid(axis="x", linewidth=0.4, color="#E8E8E8", alpha=1.0, zorder=0)
        axd.grid(axis="y", visible=False)
        axd.set_axisbelow(True)
        axd.spines[["top", "right", "left"]].set_visible(False)

        # (e) the same summary for every endpoint, so the picture is not one endpoint's accident.
        axe = fig.add_subplot(gs_bot[0, 1])
        by = {(r["endpoint"], r["split"]): r for r in stats_rows}
        # Grouped by source, then by |r| inside each group -- the same row order as tab:endpoints
        # and tab:si:splits, so a reader moving between them finds the endpoints in one place.
        # NOT ordered by |r| alone: the Biogen endpoints are interleaved on that axis (HLM and RLM
        # rank second and third), which would make the group divider below a lie.
        from ..data.paper_folds import PAPER_ADME_ENDPOINTS, PAPER_MAIN_ENDPOINTS

        groups = [
            ("TDC", sorted(PAPER_MAIN_ENDPOINTS, key=lambda e: -CLOGP_DOMINANCE[e])),
            ("Biogen", sorted(PAPER_ADME_ENDPOINTS, key=lambda e: -CLOGP_DOMINANCE[e])),
        ]
        groups = [(g, [e for e in names if (e, "random") in by]) for g, names in groups]
        order = [e for _, names in groups for e in names]
        ys = np.arange(len(order))[::-1]
        for y, e in zip(ys, order, strict=True):
            vals = [by[(e, sp)]["sim_topk_mean"] for sp in splits]
            axe.plot(vals, [y, y, y], color="#CCCCCC", linewidth=0.8, zorder=1)
            for sp, v in zip(splits, vals, strict=True):
                axe.errorbar(
                    v,
                    y,
                    xerr=by[(e, sp)]["sim_topk_sd"],
                    fmt="o",
                    ms=3.0,
                    mfc=SPLIT_COLOR[sp],
                    mec="white",
                    mew=0.4,
                    ecolor=SPLIT_COLOR[sp],
                    elinewidth=0.8,
                    capsize=0,
                    zorder=2,
                )
        axe.set_yticks(ys)
        axe.set_yticklabels([PRETTY_SHORT.get(e, e) for e in order], fontsize=6.0)
        # Headroom at the top for the split labels on the first row, which would otherwise be set
        # into the title. The bottom pad is unchanged.
        axe.set_ylim(-0.8, len(order) + 0.45)
        axe.set_title("All nine endpoints", fontsize=6.4, pad=3)
        axe.set_xlabel("Train–test similarity (mean over five seeds)", fontsize=6.2)
        _shift_direction_cue(axe)
        axe.tick_params(axis="x", labelsize=6.0)
        axe.tick_params(axis="y", which="both", length=0)
        axe.grid(axis="x", linewidth=0.4, color="#E8E8E8", zorder=0)
        axe.set_axisbelow(True)
        axe.spines[["top", "right", "left"]].set_visible(False)
        # Which split each colour is, without a legend box. The three markers of the TOP row are
        # labelled in their own colour with a white halo -- the idiom (e) already uses on its
        # curves. A legend would have to go inside the axes, where it would sit on the data, or
        # above it, where it would displace the title.
        top = order[0]
        # The leftmost label ends just past its marker instead of being centred on it: centred,
        # it ran into the next label wherever two splits' means are close (they are, on AqSolDB).
        leftmost = min(splits, key=lambda sp: by[(top, sp)]["sim_topk_mean"])
        for sp in splits:
            axe.annotate(
                SPLIT_LABEL[sp],
                xy=(by[(top, sp)]["sim_topk_mean"], ys[0]),
                xytext=(9 if sp == leftmost else 0, 5.5),
                textcoords="offset points",
                fontsize=6.0,
                color=SPLIT_COLOR[sp],
                ha="right" if sp == leftmost else "center",
                va="bottom",
                path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
            )
        # The nine endpoints come from two sources, and the Biogen four share a single compound
        # set, so they move together. Both the divider and a bracket per group, read off the row
        # positions actually drawn rather than assumed. The brackets sit OUTSIDE the right spine
        # (hence right=0.935 on the outer grid): an earlier version put rotated labels beside the
        # endpoint names on the left, where they overprinted them.
        if all(len(names) for _, names in groups) and len(groups) == 2:
            pos = {e: y for y, e in zip(ys, order, strict=True)}
            axe.axhline(
                min(pos[n] for n in groups[0][1]) - 0.5,
                color="#CCCCCC",
                linewidth=0.5,
                linestyle=(0, (2, 2)),
            )
            blend = mtransforms.blended_transform_factory(axe.transAxes, axe.transData)
            for label, names in groups:
                hi_y = max(pos[n] for n in names)
                lo_y = min(pos[n] for n in names)
                axe.plot(
                    [1.015, 1.015],
                    [lo_y - 0.28, hi_y + 0.28],
                    transform=blend,
                    color="#CCCCCC",
                    linewidth=0.7,
                    clip_on=False,
                    solid_capstyle="butt",
                )
                axe.text(
                    1.045,
                    0.5 * (lo_y + hi_y),
                    label,
                    transform=blend,
                    fontsize=6.0,
                    color=NEUTRAL,
                    ha="center",
                    va="center",
                    rotation=90,
                    clip_on=False,
                )

        # Draw once before reading the panel boxes: set_aspect("equal", adjustable="box")
        # shrinks the map axes to the data's shape, and that only happens at draw time. Querying
        # get_position() first returns the pre-shrink box and leaves the letters floating left of
        # the panels they label.
        fig.canvas.draw()

        # (d)'s two group headings, drawn at FIGURE level over the span of each group's three
        # panels rather than as a title on the middle one. Two reasons, both visible in the
        # rendered page: a title centred on one panel overflows into its neighbours and is
        # occluded by them (see the patch note above), and -- worse -- it leaves the boundary
        # between the groups unreadable, since "From the training pool" centred over panel 2 gives
        # the reader no way to tell whether panel 3 is a training molecule or a held-out one. The
        # rule under each heading spans exactly the panels it covers, so the split is explicit.
        for gi, title in dict((g, t) for _, g, t in mol_axes).items():
            boxes = [a.get_position() for a, g, _ in mol_axes if g == gi]
            x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
            # ONE height for both headings, the top of the tallest depiction in the whole row.
            # Taken per group, the two rules sat at different heights (the held-out structures
            # are flatter), which read as a misprint.
            ytop = max(a.get_position().y1 for a, _, _ in mol_axes)
            colour = SPLIT_COLOR["umap"] if gi else NEUTRAL
            fig.add_artist(
                mlines.Line2D([x0, x1], [ytop + 0.012] * 2, color=colour, linewidth=0.6, alpha=0.55)
            )
            fig.text(
                0.5 * (x0 + x1),
                ytop + 0.020,
                title,
                fontsize=6.0,
                color=colour,
                ha="center",
                va="bottom",
            )

        lettered = [*map_axes]
        first_mol = [a for a, g, _ in mol_axes if g == 0][:1]
        lettered += [*first_mol, axd, axe]
        for ax, letter in zip(lettered, "abcdef"[: len(lettered)], strict=True):
            panel_label(ax, letter, dx=-10.0, dy=9.0)

        # The one place this figure departs from the venue context, and only for the rasterized
        # scatter: vector text and lines are unaffected, the physical size is unchanged, and
        # Springer asks at least 300 dpi for halftone content, which these panels are.
        with plt.rc_context({"savefig.dpi": 600}):
            paths = save_publication_figure(fig, Path(outdir) / "fig_split_separation")
        plt.close(fig)
    return {"paths": paths, "endpoint": endpoint, "purity": float(space["cluster_purity"])}
