"""Publication figures of the graph analysis (see mbn_graph_analysis.run_graph_analysis)."""

import logging
import os
import textwrap
from typing import List, Optional

import matplotlib
import matplotlib.transforms
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from .mbn_measures import MEASURES, density_curve_measures, global_measures, nodal_measures

logger = logging.getLogger(__name__)

# Okabe-Ito: distinguishable with the common forms of colour blindness.
PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 7,
    "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,  # editable text in Illustrator/Inkscape
    "svg.fonttype": "none",
}


def stars(q: float, alpha: float = 0.05) -> str:
    if not np.isfinite(q) or q >= alpha:
        return "n.s."
    return "***" if q < 0.001 else "**" if q < 0.01 else "*"


def _colors(groups: List[str]) -> dict:
    return {g: PALETTE[i % len(PALETTE)] for i, g in enumerate(groups)}


def _save(fig, out_dir: str, name: str, formats) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for fmt in formats:
        fig.savefig(os.path.join(out_dir, f"{name}.{fmt}"))
    plt.close(fig)
    logger.debug(f"Figure saved: {os.path.join(out_dir, name)}.{{{','.join(formats)}}}")


def _figure(**kwargs):
    """A figure whose layout engine reserves room for titles, labels, legends and colorbars (no overlaps)."""
    fig, axes = plt.subplots(layout="constrained", **kwargs)
    fig.get_layout_engine().set(w_pad=0.04, h_pad=0.04, wspace=0.06, hspace=0.08)
    return fig, axes


def _grid(n_panels: int, ncols: int, panel_w: float, panel_h: float):
    ncols = min(ncols, n_panels)
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = _figure(nrows=nrows, ncols=ncols, figsize=(panel_w * ncols, panel_h * nrows), squeeze=False)
    for ax in axes.ravel()[n_panels:]:
        ax.set_visible(False)
    return fig, axes.ravel()[:n_panels]


def _title(ax, title: str, subtitle: Optional[str] = None, width: int = 22) -> None:
    """Panel title wrapped to the panel width, with an optional smaller line (e.g. a test result) below it."""
    title = textwrap.fill(title, width=width, break_long_words=False)
    if subtitle is None:
        ax.set_title(title)
        return
    ax.set_title(title, pad=12)
    ax.annotate(subtitle, xy=(0.5, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=6, color="0.3")


def plot_graph_analysis(result) -> None:
    out_dir = os.path.join(result.config.output_dir, "figures")
    with plt.rc_context(STYLE):
        plot_global_measures(result, out_dir)
        plot_density_curves(result, out_dir)
        plot_permutation_nulls(result, out_dir)
        plot_nodal_differences(result, out_dir)
        plot_nodal_profiles(result, out_dir)
    logger.info(f"Graph measure figures written to {out_dir}")


# --------------------------------------------------------------------------------------------------------------------
def _brackets(ax, comparisons: pd.DataFrame, groups: List[str], top: float, step: float, alpha: float) -> float:
    """Significance brackets between groups; returns the new top of the data area."""
    for _, row in comparisons.iterrows():
        x1, x2 = groups.index(row["group_a"]), groups.index(row["group_b"])
        top += step
        ax.plot([x1, x1, x2, x2], [top - step * 0.3, top, top, top - step * 0.3], color="0.2", lw=0.6)
        label = stars(row["q_value"], alpha)
        ax.text((x1 + x2) / 2, top, label, ha="center", va="bottom", fontsize=6.5 if label == "n.s." else 8)
        top += step * 0.6
    return top


def _group_panel(ax, groups, colors, observed: dict, samples: dict, ci: dict, comparisons, alpha, title):
    finite_vals = []
    for x, g in enumerate(groups):
        s = np.asarray(samples.get(g, []), dtype=float)
        s = s[np.isfinite(s)]
        if s.size > 1 and np.ptp(s) > 0:
            parts = ax.violinplot(s, positions=[x], widths=0.7, showextrema=False)
            for body in parts["bodies"]:
                body.set_facecolor(colors[g])
                body.set_edgecolor("none")
                body.set_alpha(0.25)
        if s.size:
            finite_vals.extend(s.tolist())
        lo, hi = ci.get(g, (np.nan, np.nan))
        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([x, x], [lo, hi], color=colors[g], lw=1.6, solid_capstyle="round")
        v = observed.get(g, np.nan)
        if np.isfinite(v):
            ax.scatter([x], [v], s=22, color=colors[g], edgecolor="white", linewidth=0.7, zorder=3)
            finite_vals.append(v)

    ax.set_xticks(range(len(groups)), groups)
    ax.set_xlim(-0.6, len(groups) - 0.4)
    _title(ax, title)
    if not finite_vals:
        ax.text(0.5, 0.5, "not defined", transform=ax.transAxes, ha="center", va="center", color="0.5")
        return
    lo, hi = min(finite_vals), max(finite_vals)
    span = (hi - lo) or (abs(hi) or 1.0)
    top = _brackets(ax, comparisons, groups, hi, 0.12 * span, alpha)
    ax.set_ylim(lo - 0.08 * span, top + 0.05 * span)


def plot_global_measures(result, out_dir: str) -> None:
    """One panel per global measure: sampling distribution (violin), CI (bar), group network value (dot),
    and FDR-corrected permutation-test result between groups."""
    t_glob = result.tables["global_measures"]
    t_cmp = result.tables["group_comparisons_global"]
    samples = result.tables["measure_samples"]
    colors = _colors(result.groups)

    for family, name, items in [
        ("global", "global_measures", [m.name for m in global_measures()]),
        ("density_auc", "density_auc", [m.name for m in density_curve_measures()]),
    ]:
        fig, axes = _grid(len(items), 6 if family == "global" else 3, 1.6, 1.75)
        for ax, measure in zip(axes, items):
            sel = (t_glob["family"] == family) & (t_glob["measure"] == measure)
            rows = t_glob[sel].set_index("group")
            s_sel = samples[(samples["family"] == family) & (samples["measure"] == measure)]
            cmp_rows = t_cmp[(t_cmp["family"] == family) & (t_cmp["measure"] == measure)] if not t_cmp.empty else t_cmp
            title = MEASURES[measure].label + (" AUC" if family == "density_auc" else "")
            _group_panel(
                ax,
                result.groups,
                colors,
                rows["value"].to_dict(),
                {g: s_sel[s_sel["group"] == g]["value"].to_numpy() for g in result.groups},
                {g: (rows.loc[g, "ci_low"], rows.loc[g, "ci_high"]) for g in rows.index},
                cmp_rows,
                result.config.alpha,
                title,
            )
        _footnote(fig, result)
        _save(fig, out_dir, name, result.config.figure_formats)


def _footnote(fig, result) -> None:
    c = result.config
    text = (
        f"Dot: group network. Bar: {int(c.ci_level * 100)}% interval and violin: distribution over "
        f"{c.n_distribution_samples} sampled networks. Brackets: permutation test ({c.n_permutations} permutations), "
        f"{c.correction_type.replace('_', '-').upper()} corrected; * q<{c.alpha}, ** q<0.01, *** q<0.001."
    )
    chars_per_line = int(fig.get_figwidth() * 72 / (5.5 * 0.55))  # 5.5 pt text is about 0.55 em per character
    fig.text(
        0.0,
        0.0,
        textwrap.fill(text, width=chars_per_line),
        fontsize=5.5,
        color="0.35",
        ha="left",
        va="top",
        # a few points below the bottom edge, clear of the x tick labels
        transform=fig.transFigure + matplotlib.transforms.ScaledTranslation(0, -6 / 72, fig.dpi_scale_trans),
    )


def plot_density_curves(result, out_dir: str) -> None:
    curves = result.tables["density_curves"]
    if curves.empty:
        return
    t_cmp = result.tables["group_comparisons_global"]
    colors = _colors(result.groups)
    items = [m.name for m in density_curve_measures()]
    fig, axes = _grid(len(items), 3, 2.0, 1.8)
    for ax, measure in zip(axes, items):
        for g in result.groups:
            c = curves[(curves["measure"] == measure) & (curves["group"] == g)].sort_values("density")
            ax.fill_between(c["density"], c["ci_low"], c["ci_high"], color=colors[g], alpha=0.18, lw=0)
            ax.plot(c["density"], c["value"], color=colors[g], lw=1.2, marker="o", ms=2.2, label=g)
        ax.set_xlabel("Density")
        subtitle = None
        if not t_cmp.empty:
            cmp_rows = t_cmp[(t_cmp["family"] == "density_auc") & (t_cmp["measure"] == measure)]
            pairs = [f"{r.group_a}–{r.group_b} " if len(cmp_rows) > 1 else "" for r in cmp_rows.itertuples()]
            subtitle = "AUC: " + ", ".join(
                f"{p}{stars(r.q_value, result.config.alpha)}" for p, r in zip(pairs, cmp_rows.itertuples())
            )
        _title(ax, MEASURES[measure].label.replace(" (bin)", ""), subtitle, width=30)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(result.groups))
    _save(fig, out_dir, "density_curves", result.config.figure_formats)


def plot_permutation_nulls(result, out_dir: str) -> None:
    null = result.tables["permutation_null"]
    t_cmp = result.tables["group_comparisons_global"]
    if null.empty:
        return
    for (a, b), _ in result.nulls.items():
        rows = t_cmp[(t_cmp["group_a"] == a) & (t_cmp["group_b"] == b)]
        fig, axes = _grid(len(rows), 6, 1.5, 1.45)
        for ax, r in zip(axes, rows.itertuples()):
            d = null[(null["group_a"] == a) & (null["group_b"] == b) & (null["family"] == r.family)
                     & (null["measure"] == r.measure)]["difference"].to_numpy(dtype=float)
            d = d[np.isfinite(d)]
            if d.size:
                ax.hist(d, bins=30, color="0.75", edgecolor="none")
            if np.isfinite(r.difference):
                ax.axvline(r.difference, color=PALETTE[1] if r.significant else "0.2", lw=1.2)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            label = r.label + (" AUC" if r.family == "density_auc" else "")
            _title(ax, label, f"p = {r.p_value:.3f}   q = {r.q_value:.3f}")
        fig.suptitle(f"Permutation null of the difference {b} − {a}", fontsize=8, fontweight="bold")
        fig.supxlabel(f"Difference {b} − {a} (grey: shuffled groups; line: observed)", fontsize=7)
        _save(fig, out_dir, f"permutation_null_{_safe(a)}_vs_{_safe(b)}", result.config.figure_formats)


def plot_nodal_differences(result, out_dir: str) -> None:
    """Heatmap of z-scores (regions x nodal measures) of each group comparison, significant cells starred."""
    t = result.tables["group_comparisons_nodal"]
    if t.empty:
        return
    measures = [m.name for m in nodal_measures()]
    for (a, b), _ in result.nulls.items():
        sub = t[(t["group_a"] == a) & (t["group_b"] == b)]
        z = sub.pivot(index="region", columns="measure", values="z").reindex(index=result.regions, columns=measures)
        q = sub.pivot(index="region", columns="measure", values="q_value").reindex(index=result.regions,
                                                                                   columns=measures)
        zmax = np.nanmax(np.abs(z.to_numpy())) if np.isfinite(z.to_numpy()).any() else 1.0
        fig, ax = _figure(figsize=(0.42 * len(measures) + 1.8, 0.2 * len(result.regions) + 1.4))
        im = ax.imshow(z.to_numpy(), cmap="RdBu_r", norm=TwoSlopeNorm(0, -zmax, zmax), aspect="auto")
        for (i, j), qv in np.ndenumerate(q.to_numpy()):
            if np.isfinite(qv) and qv < result.config.alpha:
                ax.text(j, i, stars(qv, result.config.alpha), ha="center", va="center", fontsize=6)
        ax.set_xticks(range(len(measures)), [MEASURES[m].label for m in measures], rotation=45, ha="right")
        ax.set_yticks(range(len(result.regions)), result.regions)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
        cb.set_label(f"z ({b} − {a}) vs permutation null")
        cb.outline.set_visible(False)
        ax.set_title(f"Nodal differences, {b} vs {a}")
        _save(fig, out_dir, f"nodal_differences_{_safe(a)}_vs_{_safe(b)}", result.config.figure_formats)


def plot_nodal_profiles(result, out_dir: str) -> None:
    """Per nodal measure: each region's value in every group with its interval; regions with a significant
    difference (any group pair) marked."""
    t_nod = result.tables["nodal_measures"]
    t_cmp = result.tables["group_comparisons_nodal"]
    colors = _colors(result.groups)
    measures = [m.name for m in nodal_measures()]
    n_g = len(result.groups)
    offsets = (np.arange(n_g) - (n_g - 1) / 2) * 0.22

    fig, axes = _grid(len(measures), 5, 1.6, 0.17 * len(result.regions) + 0.9)
    y = np.arange(len(result.regions))
    for k, (ax, measure) in enumerate(zip(axes, measures)):
        for gi, g in enumerate(result.groups):
            rows = t_nod[(t_nod["measure"] == measure) & (t_nod["group"] == g)].set_index("region").reindex(
                result.regions)
            ax.hlines(y + offsets[gi], rows["ci_low"], rows["ci_high"], color=colors[g], lw=0.9, alpha=0.6)
            ax.scatter(rows["value"], y + offsets[gi], s=9, color=colors[g], edgecolor="white", linewidth=0.4,
                       zorder=3, label=g)
        sig = set()
        if not t_cmp.empty:
            sel = t_cmp[(t_cmp["measure"] == measure) & t_cmp["significant"]]
            sig = set(sel["region"])
        ax.set_yticks(y, result.regions if k % 5 == 0 else [""] * len(y))
        for lbl, region in zip(ax.get_yticklabels(), result.regions):
            if region in sig:
                lbl.set_fontweight("bold")
        for i, region in enumerate(result.regions):
            if region in sig:
                ax.text(1.0, i, "*", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8)
        ax.set_ylim(len(y) - 0.5, -0.5)
        _title(ax, MEASURES[measure].label)
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=n_g, handletextpad=0.2, columnspacing=1.2)
    _save(fig, out_dir, "nodal_profiles", result.config.figure_formats)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name))
