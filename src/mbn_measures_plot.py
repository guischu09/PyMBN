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


def ptext(p: float, short: bool = False) -> str:
    """A (corrected) p-value for a figure: 'p = 0.004', 'p < 0.001', 'p = 0.25'; short: '.004', '<.001'."""
    if not np.isfinite(p):
        return "n/a" if short else "p = n/a"
    if p < 0.001:
        return "<.001" if short else "p < 0.001"
    value = f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    return value.lstrip("0") if short else f"p = {value}"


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
    ax.set_title(title, pad=12 + 7 * subtitle.count("\n"))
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
BRACKET_LEVEL = 0.24  # fraction of the axes height per bracket: the bracket and its two text lines


def _brackets(ax, comparisons: pd.DataFrame, groups: List[str], data_top: float, data_range: float,
              alpha: float) -> None:
    """Significance brackets between groups: stars (or n.s.) centred above the FDR-corrected p-value.

    Each bracket gets a fixed fraction of the axes height above the data, so the text never overlaps the data or
    the next bracket whatever the scale of the measure.
    """
    comparisons = comparisons[comparisons["q_value"] < alpha] if len(comparisons) else comparisons
    n = len(comparisons)
    if n == 0:
        return
    data_fraction = max(0.35, 1.0 - 0.04 - n * BRACKET_LEVEL)
    bottom = data_top - data_range
    total = data_range / data_fraction  # y range of the whole axes
    for k, (_, row) in enumerate(comparisons.iterrows()):
        x1, x2 = groups.index(row["group_a"]), groups.index(row["group_b"])
        y = data_top + (0.03 + k * BRACKET_LEVEL) * total
        tick = 0.025 * total
        ax.plot([x1, x1, x2, x2], [y - tick, y, y, y - tick], color="0.2", lw=0.6)
        q = row["q_value"]
        mid = (x1 + x2) / 2
        ax.annotate(ptext(q), xy=(mid, y), xytext=(0, 1.5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=5.5)
        label = stars(q, alpha)
        ax.annotate(label, xy=(mid, y), xytext=(0, 7.5 if label != "n.s." else 8), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8 if label != "n.s." else 5.5)
    ax.set_ylim(bottom, bottom + total)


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

    ax.set_xticks(range(len(groups)), groups, rotation=45, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(groups) - 0.4)
    _title(ax, title)
    if not finite_vals:
        ax.text(0.5, 0.5, "not defined", transform=ax.transAxes, ha="center", va="center", color="0.5")
        return
    lo, hi = min(finite_vals), max(finite_vals)
    span = (hi - lo) or (abs(hi) or 1.0)
    _brackets(ax, comparisons, groups, hi + 0.04 * span, 1.12 * span, alpha)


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
        fig, axes = _grid(len(items), 6 if family == "global" else 3, 1.7, 2.1)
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


def _footnote(fig, result, text: Optional[str] = None) -> None:
    c = result.config
    text = text or (
        f"Dot: group network. Bar: {int(c.ci_level * 100)}% interval and violin: distribution over "
        f"{c.n_distribution_samples} bootstrap resamples of the subjects (network rebuilt each time). "
        f"Brackets: significant group differences only (permutation test, {c.n_permutations} permutations); no bracket "
        f"means not significant. p-values are corrected for multiple "
        f"comparisons ({c.correction_type.replace('_', '-').upper()}); * p<{c.alpha}, ** p<0.01, *** p<0.001."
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
    fig, axes = _grid(len(items), 3, 2.6, 2.1)
    for ax, measure in zip(axes, items):
        for g in result.groups:
            c = curves[(curves["measure"] == measure) & (curves["group"] == g)].sort_values("density")
            ax.fill_between(c["density"], c["ci_low"], c["ci_high"], color=colors[g], alpha=0.18, lw=0)
            ax.plot(c["density"], c["value"], color=colors[g], lw=1.2, marker="o", ms=2.2, label=g)
        ax.set_xlabel("Density")
        subtitle = None
        if not t_cmp.empty:
            cmp_rows = t_cmp[(t_cmp["family"] == "density_auc") & (t_cmp["measure"] == measure)]
            sig = cmp_rows[cmp_rows["q_value"] < result.config.alpha]
            subtitle = ("AUC: " + "; ".join(f"{r.group_a} vs {r.group_b} {ptext(r.q_value)}" for r in sig.itertuples())
                        if len(sig) else "AUC: n.s.")
            subtitle = textwrap.fill(subtitle, width=56)
        _title(ax, MEASURES[measure].label.replace(" (bin)", ""), subtitle, width=30)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(result.groups))
    c = result.config
    _footnote(fig, result, (
        f"Line: group network at each density; band: {int(c.ci_level * 100)}% bootstrap interval. AUC: area under the "
        f"curve, compared with a permutation test ({c.n_permutations} permutations); p-values corrected for multiple "
        f"comparisons ({c.correction_type.replace('_', '-').upper()})."
    ))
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
            _title(ax, label, f"p = {r.p_value:.3f} (corrected {r.q_value:.3f})")
        fig.suptitle(f"Permutation null of the difference {b} − {a}", fontsize=8, fontweight="bold")
        fig.supxlabel(f"Difference {b} − {a} (grey: shuffled groups; line: observed). p: permutation p-value; "
                      f"corrected: {result.config.correction_type.replace('_', '-').upper()}-corrected for multiple "
                      f"comparisons", fontsize=7)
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
        zabs = np.abs(z.to_numpy())
        zmax = float(np.nanpercentile(zabs, 98)) if np.isfinite(zabs).any() else 1.0  # outliers saturate, not dominate
        zmax = zmax or 1.0
        fig, ax = _figure(figsize=(0.5 * len(measures) + 2.4, 0.2 * len(result.regions) + 1.6))
        im = ax.imshow(z.to_numpy(), cmap="RdBu_r", norm=TwoSlopeNorm(0, -zmax, zmax), aspect="auto")
        for (i, j), qv in np.ndenumerate(q.to_numpy()):
            if np.isfinite(qv) and qv < result.config.alpha:
                # q-value of the significant cells; a light or dark label depending on the cell colour
                ax.text(j, i, f"{stars(qv, result.config.alpha)}\n{ptext(qv, short=True)}", ha="center",
                        va="center", fontsize=4.5, fontweight="bold", linespacing=0.8,
                        color="white" if abs(z.to_numpy()[i, j]) > 0.6 * zmax else "black")
        ax.set_xticks(range(len(measures)), [MEASURES[m].label for m in measures], rotation=45, ha="right")
        ax.set_yticks(range(len(result.regions)), result.regions)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, shrink=0.25, pad=0.02, extend="both")
        cb.set_label(f"z ({b} − {a}); colour clipped at 98th pct.")
        cb.outline.set_visible(False)
        ax.set_title(f"Nodal differences, {b} vs {a}")
        _footnote(fig, result, f"Stars and numbers: corrected p-value ({result.config.correction_type.replace('_', '-').upper()}), "
                  f"shown where p < {result.config.alpha}.")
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

    all_regions = list(result.regions)
    page = 42  # regions per figure; keeps each figure a readable size
    pages = [all_regions[k:k + page] for k in range(0, len(all_regions), page)]
    # avoid a tiny last page
    if len(pages) > 1 and len(pages[-1]) < page // 3:
        pages[-2] += pages.pop()
    for pi, regions in enumerate(pages, 1):
        _nodal_profile_page(result, regions, measures, t_nod, t_cmp, colors, offsets, n_g,
                            "nodal_profiles" if len(pages) == 1 else f"nodal_profiles_part{pi}", out_dir)


def _nodal_profile_page(result, regions, measures, t_nod, t_cmp, colors, offsets, n_g, name, out_dir) -> None:
    fig, axes = _grid(len(measures), 5, 2.2, 0.17 * len(regions) + 0.8)
    y = np.arange(len(regions))
    for k, (ax, measure) in enumerate(zip(axes, measures)):
        for gi, g in enumerate(result.groups):
            rows = t_nod[(t_nod["measure"] == measure) & (t_nod["group"] == g)].set_index("region").reindex(regions)
            ax.hlines(y + offsets[gi], rows["ci_low"], rows["ci_high"], color=colors[g], lw=0.9, alpha=0.6)
            ax.scatter(rows["value"], y + offsets[gi], s=9, color=colors[g], edgecolor="white", linewidth=0.4,
                       zorder=3, label=g)
        sig = {}
        if not t_cmp.empty:
            sel = t_cmp[(t_cmp["measure"] == measure) & t_cmp["significant"]]
            sig = sel.groupby("region")["q_value"].min().to_dict()
        ax.set_yticks(y, regions if k % 5 == 0 else [""] * len(y))
        for lbl, region in zip(ax.get_yticklabels(), regions):
            if region in sig:
                lbl.set_fontweight("bold")
        for i, region in enumerate(regions):
            if region in sig:
                q = sig[region]
                ax.text(1.02, i, f"{stars(q, result.config.alpha)} {ptext(q, short=True)}", ha="left",
                        va="center", fontsize=4.5, transform=ax.get_yaxis_transform())
        ax.set_ylim(len(y) - 0.5, -0.5)
        _title(ax, MEASURES[measure].label)
        ax.grid(axis="y", color="0.92", lw=0.5)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", labelsize=5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=n_g, handletextpad=0.2, columnspacing=1.2)
    c = result.config
    _footnote(fig, result, (
        f"Dot: group network; line: {int(c.ci_level * 100)}% bootstrap interval. Bold regions: significant difference, "
        f"with stars and the permutation p-value at the right, corrected for multiple comparisons "
        f"({c.correction_type.replace('_', '-').upper()}; smallest over the group pairs); * p<{c.alpha}, ** p<0.01, "
        f"*** p<0.001."
    ))
    _save(fig, out_dir, name, result.config.figure_formats)


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in str(name))
