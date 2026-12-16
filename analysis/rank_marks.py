"""
rank_marks.py

Monochrome rank marks for the heat-map tables.

The top-3 values of a column are marked by a line drawn under the value text
(solid = 1st, dashed = 2nd, dotted = 3rd). The line takes the colour of the
cell text itself (white on dark cells, black on light cells), so no extra
colour is used and the mark stays readable for colour-blind readers and in
grayscale print.

Usage inside a plotting script:

    cell_txt, cell_val = {}, {}
    ...
    cell_val[(i, j)] = fmt(v)                      # value part only
    cell_txt[(i, j)] = ax.text(j, i, full_text, ...)
    # or, for a value with its CI on a second line:
    cell_txt[(i, j)] = put_cell_text(fig, ax, j, i, value_text, ci_text, newline=True, ...)
    ...
    ranked = [(i, j, rank), ...]                   # rank: 0, 1, 2
    underline_ranks(fig, ax, cell_txt, ranked, cell_val)
    ...
    handles = rank_legend_handles(RANK_LABELS)
"""
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation

# 1st: solid, 2nd: dashed, 3rd: dotted (patterns in units of the line width)
RANK_STYLES = ["-", (0, (2.6, 1.3)), (0, (0.9, 1.1))]
RANK_LW = 1.0          # line width [pt]
GAP_PT = 0.3           # distance between the value text and the line [pt]

# Two-line cells: value above the cell centre, CI below it, with a gap
# between them that holds the underline.
VALUE_RAISE_PT = 0.9   # bottom of the value text sits this far above the centre
CI_DROP_PT = 1.1       # top of the CI text sits this far below the centre


def put_cell_text(fig, ax, x, y, value, ci=None, newline=False, **kw):
    """Draws a cell's text and returns the artist that holds the value.

    newline=False : one text "value [ci]" (or just "value"), centred.
    newline=True  : value and CI as two separate texts, one above the other,
                    so that the underline can sit in the gap between them.
    """
    kw.setdefault("ha", "center")
    if ci is None or not newline:
        text = value if ci is None else f"{value} {ci}"
        return ax.text(x, y, text, va="center", **kw)

    up = ax.transData + ScaledTranslation(0, VALUE_RAISE_PT / 72, fig.dpi_scale_trans)
    down = ax.transData + ScaledTranslation(0, -CI_DROP_PT / 72, fig.dpi_scale_trans)
    ax.text(x, y, ci, va="top", transform=down, **kw)
    return ax.text(x, y, value, va="bottom", transform=up, **kw)


def underline_ranks(fig, ax, texts, ranked, values, lw=RANK_LW, gap_pt=GAP_PT):
    """Draws the rank underlines.

    texts  : {(i, j): Text} artists that hold the value (single line)
    ranked : [(i, j, rank)] with rank 0 (best), 1, 2
    values : {(i, j): str} the value part of each text (e.g. "0.79");
             the line spans only this part, not the dagger or a CI that
             follows on the same line.
    """
    if not ranked:
        return
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    fig.canvas.draw()                        # text extents need a renderer
    renderer = fig.canvas.get_renderer()
    to_data = ax.transData.inverted()
    px_per_pt = fig.dpi / 72.0

    for i, j, rank in ranked:
        t = texts.get((i, j))
        if t is None:
            continue
        full = t.get_window_extent(renderer)
        probe = ax.text(0, 0, values[(i, j)], fontproperties=t.get_fontproperties())
        w = probe.get_window_extent(renderer).width
        probe.remove()

        ha = t.get_horizontalalignment()
        if ha == "center" and t.get_text() == values[(i, j)]:
            x0, x1 = full.x0, full.x1
        else:                                # value is the leading part of the line
            x0, x1 = full.x0, full.x0 + w
        y = full.y0 - gap_pt * px_per_pt

        (dx0, dy), (dx1, _) = to_data.transform([(x0, y), (x1, y)])
        ax.add_line(Line2D([dx0, dx1], [dy, dy], color=t.get_color(), lw=lw,
                           ls=RANK_STYLES[rank], solid_capstyle="butt",
                           dash_capstyle="butt", zorder=7, clip_on=False))

    ax.set_xlim(xlim)                        # adding lines must not change the view
    ax.set_ylim(ylim)


def rank_legend_handles(labels, lw=RANK_LW):
    """Legend entries matching the underlines (black on the white legend)."""
    return [Line2D([0], [0], color="black", lw=lw, ls=s, label=l)
            for s, l in zip(RANK_STYLES, labels)]
