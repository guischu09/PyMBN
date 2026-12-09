"""Minimal circular connectivity plot (replaces mne_connectivity.viz.plot_connectivity_circle)."""

from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PathCollection
from matplotlib.path import Path

# Same geometry as MNE: nodes form a ring between radius 9 and 10, edges bend at radius 5.
NODE_RADIUS = 9.0
NODE_HEIGHT = 1.0
LABEL_PAD = 0.4
EDGE_BEND_RADIUS = 5.0
# Fraction of a node's width over which the end points of its edges are spread.
EDGE_SPREAD = 0.6


def plot_connectivity_circle(
    con: np.ndarray,
    node_names: List[str],
    colormap: str = "turbo",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    colorbar: bool = True,
    facecolor: str = "black",
    textcolor: str = "white",
    node_edgecolor: str = "black",
    linewidth: float = 1.5,
    fontsize_names: float = 8,
    figsize: Tuple[float, float] = (8, 8),
    show: bool = False,
):
    """Draw the upper-triangle non-zero entries of ``con`` as Bezier curves between nodes on a circle.

    Returns ``(fig, ax)`` like the MNE function it replaces.
    """
    con = np.asarray(con, dtype=float)
    n_nodes = con.shape[0]
    if con.shape != (n_nodes, n_nodes) or len(node_names) != n_nodes:
        raise ValueError("con must be square and match the number of node names")

    angles = np.linspace(0, 2 * np.pi, n_nodes, endpoint=False)
    node_width = 2 * np.pi / n_nodes

    iu, ju = np.triu_indices(n_nodes, k=1)
    values = con[iu, ju]
    keep = values != 0
    iu, ju, values = iu[keep], ju[keep], values[keep]

    if vmin is None:
        vmin = values.min() if values.size else 0.0
    if vmax is None:
        vmax = values.max() if values.size else 1.0
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap(colormap)

    fig = plt.figure(figsize=figsize, facecolor=facecolor)
    ax = fig.add_axes([0.05, 0.05, 0.85, 0.9], projection="polar", facecolor=facecolor)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.spines["polar"].set_visible(False)

    # Spread the end points of the edges of each node across its width, ordered by where the
    # other end lies on the circle, so edges leaving the same node do not cross near it.
    ends = np.concatenate([iu, ju])
    partners = np.concatenate([ju, iu])
    offset = np.zeros(ends.size)
    for node in range(n_nodes):
        idx = np.flatnonzero(ends == node)
        if idx.size > 1:
            rel_angle = (angles[partners[idx]] - angles[node]) % (2 * np.pi)
            spread = np.linspace(0.5, -0.5, idx.size) * EDGE_SPREAD * node_width
            offset[idx[np.argsort(rel_angle)]] = spread
    start = angles[iu] + offset[: iu.size]
    end = angles[ju] + offset[iu.size :]

    # Weakest edges first, so the strongest are drawn on top.
    order = np.argsort(np.abs(values))
    codes = [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.LINETO]
    paths = [
        Path(
            [(start[k], NODE_RADIUS), (start[k], EDGE_BEND_RADIUS), (end[k], EDGE_BEND_RADIUS), (end[k], NODE_RADIUS)],
            codes,
        )
        for k in order
    ]
    edges = PathCollection(
        paths, facecolors="none", edgecolors=cmap(norm(values[order])), linewidths=linewidth, zorder=1
    )
    ax.add_collection(edges)

    node_colors = plt.get_cmap("Spectral")(np.arange(n_nodes) / n_nodes)
    ax.bar(
        angles,
        NODE_HEIGHT,
        width=node_width,
        bottom=NODE_RADIUS,
        color=node_colors,
        edgecolor=node_edgecolor,
        linewidth=2,
        zorder=2,
    )

    # Set after ax.bar, which would otherwise autoscale the radial limits.
    ax.set_ylim(0, NODE_RADIUS + NODE_HEIGHT + 4)

    for name, angle in zip(node_names, angles):
        deg = np.degrees(angle)
        flip = 90 <= deg < 270
        ax.text(
            angle,
            NODE_RADIUS + NODE_HEIGHT + LABEL_PAD,
            name,
            rotation=deg + 180 if flip else deg,
            rotation_mode="anchor",
            ha="right" if flip else "left",
            va="center",
            size=fontsize_names,
            color=textcolor,
        )

    if colorbar:
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        cax = fig.add_axes([0.9, 0.08, 0.02, 0.22])
        cb = fig.colorbar(sm, cax=cax)
        cb.ax.tick_params(labelcolor=textcolor, color=textcolor, labelsize=8)
        cb.outline.set_edgecolor(textcolor)

    if show:
        plt.show()

    return fig, ax
