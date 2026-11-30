"""Map of the grid cells with your stars on it. Needs matplotlib."""

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from . import assign_cells, load_grid

STAR_COLOUR = "#6D8FB5"
MAX_NAMED = 5  # names are written when 5 or fewer stars are plotted


def plot_stars(teff=None, logg=None, names=None, grid=None, ax=None):
    """Outlines of the grid cells, with your stars and the cells they fall in.

    Stars with no cell are not plotted (see the `note` column of the returned table).
    Returns (ax, table), where table is assign_cells(teff, logg, names), or None
    when no stars are given.
    """
    grid = load_grid() if grid is None else grid
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4.5))

    for c in grid.itertuples():
        ax.add_patch(
            Rectangle(
                (c.T_lo, c.g_lo),
                c.T_hi - c.T_lo,
                c.g_hi - c.g_lo,
                fill=False,
                edgecolor="0.75",
                lw=0.6,
            )
        )

    table = None
    if teff is not None:
        table = assign_cells(teff, logg, names, grid)
        hit = table[table.in_grid]
        for c in hit.drop_duplicates(["T_lo", "g_lo"]).itertuples():
            ax.add_patch(
                Rectangle(
                    (c.T_lo, c.g_lo),
                    c.T_hi - c.T_lo,
                    c.g_hi - c.g_lo,
                    fill=False,
                    edgecolor="black",
                    lw=1.2,
                    zorder=2,
                )
            )
        ax.scatter(
            hit.teff,
            hit.logg,
            s=30,
            color=STAR_COLOUR,
            edgecolor="black",
            lw=0.6,
            zorder=3,
        )
        if len(hit) <= MAX_NAMED:
            for s in hit.itertuples():
                ax.annotate(
                    str(s.name),
                    (s.teff, s.logg),
                    xytext=(5, 4),
                    textcoords="offset points",
                    fontsize=9,
                    zorder=4,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1),
                )

    ax.set(
        xlim=(grid.T_hi.max(), grid.T_lo.min()),
        ylim=(grid.g_hi.max(), grid.g_lo.min()),
        xlabel=r"$T_\mathrm{eff}$ [K]",
        ylabel=r"$\log g$",
    )
    return ax, table
