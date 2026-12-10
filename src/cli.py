"""Command-line interface: ``python main.py --help``."""

import os
import time
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import typer
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from typing_extensions import Annotated

from .base_classes import (
    BrainType,
    CorrectionType,
    DataBalance,
    EdgeSign,
    MBNMethod,
    MeasuresConfig,
    OutputFormat,
    Representative,
    SamplingType,
    Setup,
    WeightType,
)
from .console import configure_logging, console

app = typer.Typer(
    help="[bold]PyMBN[/bold]: stable metabolic brain networks with the multiple sampling scheme.",
    rich_markup_mode="rich",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

INPUTS = "Inputs"
NETWORK = "Network construction"
FIGURES = "Network figures"
MEASURES = "Graph measures"
GENERAL = "General"

ExistingFile = dict(exists=True, dir_okay=False, readable=True, resolve_path=True)


@app.command()
def run(
    data: Annotated[Path, typer.Option(help="CSV: first column the group, then one column per region.",
                                       rich_help_panel=INPUTS, **ExistingFile)] = Path("input/dummy_mice_data.csv"),
    labels: Annotated[Path, typer.Option(help="CSV with one region label per line.",
                                         rich_help_panel=INPUTS, **ExistingFile)] = Path("input/mice_labels.csv"),
    coords: Annotated[Path, typer.Option(help="CSV of region coordinates (label, x, y, z), for the 3D figure.",
                                         rich_help_panel=INPUTS, **ExistingFile)] = Path("input/mice_coords.csv"),
    atlas: Annotated[Path, typer.Option(help="Atlas image (MINC), for the 3D figure.",
                                        rich_help_panel=INPUTS, **ExistingFile)] = Path("input/mice_atlas.mnc"),
    method: Annotated[MBNMethod, typer.Option(help="Network construction method.",
                                              rich_help_panel=NETWORK)] = MBNMethod.MS_SCHEME,
    alpha: Annotated[float, typer.Option(min=0, max=1, help="Significance level of the edge correction.",
                                         rich_help_panel=NETWORK)] = 0.05,
    theta: Annotated[float, typer.Option(min=0, max=1, help="Probability-map threshold (paper: 1 - alpha).",
                                         rich_help_panel=NETWORK)] = 0.95,
    threshold: Annotated[float, typer.Option(min=0, max=1, help="Minimum absolute edge weight kept.",
                                             rich_help_panel=NETWORK)] = 0.3,
    correction: Annotated[CorrectionType, typer.Option(help="Multiple-comparison correction of the edges.",
                                                       rich_help_panel=NETWORK)] = CorrectionType.FDR_BH,
    representative: Annotated[Representative, typer.Option(help="Criterion to pick the representative network.",
                                                           rich_help_panel=NETWORK)] = Representative.MEAN,
    sampling: Annotated[SamplingType, typer.Option(help="How subjects are resampled in the MS scheme.",
                                                   rich_help_panel=NETWORK)] = SamplingType.BOOTSTRAP,
    n_samples: Annotated[int, typer.Option(min=1, help="Sampled networks per group (MS scheme).",
                                           rich_help_panel=NETWORK)] = 100,
    figures: Annotated[bool, typer.Option(help="Heatmaps, circle plots and 3D brains of the networks.",
                                          rich_help_panel=FIGURES)] = True,
    brain_3d: Annotated[bool, typer.Option("--brain-3d/--no-brain-3d", help="Include the 3D brain figure.",
                                           rich_help_panel=FIGURES)] = True,
    brain_type: Annotated[BrainType, typer.Option(help="Species, for the 3D figure.",
                                                  rich_help_panel=FIGURES)] = BrainType.MICE_RAT,
    formats: Annotated[List[OutputFormat], typer.Option(
        "--format", help="Figure format; repeat for several. The 3D brain is always PNG.",
        rich_help_panel=FIGURES)] = [OutputFormat.PNG, OutputFormat.PDF, OutputFormat.SVG],
    measures: Annotated[bool, typer.Option(help="Graph measures, group statistics and their figures.",
                                           rich_help_panel=MEASURES)] = True,
    n_permutations: Annotated[int, typer.Option(min=0, help="Permutations per group comparison.",
                                                rich_help_panel=MEASURES)] = 1000,
    n_distribution_samples: Annotated[int, typer.Option(min=2, help="Bootstrap replicates per group for the confidence intervals.",
                                                        rich_help_panel=MEASURES)] = 100,
    n_null: Annotated[int, typer.Option(min=0, help="Random/lattice networks for the normalized measures.",
                                        rich_help_panel=MEASURES)] = 20,
    edge_sign: Annotated[EdgeSign, typer.Option(help="How negative correlations enter the graph measures.",
                                                rich_help_panel=MEASURES)] = EdgeSign.ABSOLUTE,
    stats_alpha: Annotated[float, typer.Option(min=0, max=1, help="Significance level of the group comparisons.",
                                               rich_help_panel=MEASURES)] = 0.05,
    output_dir: Annotated[Path, typer.Option(help="Where results are written.", rich_help_panel=GENERAL)] = Path(
        "results"),
    seed: Annotated[int, typer.Option(help="Random seed.", rich_help_panel=GENERAL)] = 13,
    workers: Annotated[int, typer.Option(help="Parallel workers (-1: all cores).", rich_help_panel=GENERAL)] = -1,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.", rich_help_panel=GENERAL)] = False,
):
    """Build the group networks, draw them and compute and compare their graph measures."""
    configure_logging(verbose)

    if measures:  # fail now, not after building the networks
        from .native import NativeBuildError, library

        try:
            library()
        except NativeBuildError as e:
            console.print(f"[red]{e}[/red]")
            raise typer.Exit(1)

    from .data_importer import process_data
    from .mbn_builder import build_network_details

    setup = Setup(
        alpha=alpha,
        theta=theta,
        threshold=threshold,
        weights=WeightType.PEARSON,
        correction_type=correction,
        criteria_representation=representative,
        data_balance=DataBalance.IMBALANCED,
        n_samples_measures=n_distribution_samples,
        plot_3d=brain_3d,
        brain_type=brain_type,
        which_plot="all",
        output_format=formats[0],
        mbn_method=method,
        n_samples=n_samples,
        random_type=sampling,
        interactive=False,
        seed=seed,
        n_workers=workers,
    )
    config = MeasuresConfig(
        edge_sign=edge_sign,
        n_permutations=n_permutations,
        n_distribution_samples=n_distribution_samples,
        n_null_networks=n_null,
        alpha=stats_alpha,
        correction_type=correction,
        output_dir=str(output_dir / "graph_measures"),
        figure_formats=tuple(str(f) for f in formats),
        seed=seed,
        n_workers=workers,
    )

    pet_data = process_data(str(data), setup)
    regions = list(pd.read_csv(labels, header=None)[0])
    _print_summary(setup, config, pet_data, data, measures)

    start = time.perf_counter()
    np.random.seed(seed)
    with console.status("Building the group networks..."):
        build = build_network_details(pet_data, setup)
    _log_networks(pet_data, build)

    if figures:
        _draw_networks(pet_data, build, labels, coords, atlas, setup, formats, output_dir)

    if measures:
        from .mbn_graph_analysis import run_graph_analysis

        result = run_graph_analysis(pet_data, build, regions, setup, config)
        _print_comparisons(result, config)

    console.print(
        Panel.fit(
            f"Done in {time.perf_counter() - start:.0f} s. Results in [bold]{output_dir}[/bold]",
            border_style="green",
        )
    )


@app.command("measures")
def list_measures(
    name: Annotated[Optional[str], typer.Argument(help="Show the full documentation of this measure.")] = None,
):
    """List the graph measures, or document one of them."""
    from .mbn_measures import MEASURES as REGISTRY

    if name is not None:
        if name not in REGISTRY:
            console.print(f"[red]Unknown measure {name!r}.[/red] Run [bold]measures[/bold] to list them.")
            raise typer.Exit(1)
        m = REGISTRY[name]
        tags = f"{m.level} · {m.kind}" + (" · density curve" if m.density_curve else "")
        body = f"{m.description}\n\n**Formula:** `{m.formula}`\n\n**References:**\n\n" + "\n".join(
            f"- {r}" for r in m.references
        )
        console.print(Panel(Markdown(body), title=f"[bold]{m.label}[/bold] ({m.name})", subtitle=tags))
        return

    table = Table(title="Graph measures", title_style="bold", header_style="bold cyan", show_lines=False)
    for col in ("Name", "Level", "Type", "What it measures"):
        table.add_column(col, overflow="fold")
    for m in REGISTRY.values():
        first_sentence = m.description.split("\n\n")[0].replace("\n", " ")
        kind = m.kind + (" [dim](+density curve)[/dim]" if m.density_curve else "")
        table.add_row(f"[bold]{m.name}[/bold]", m.level, kind, first_sentence)
    console.print(table)
    console.print("[dim]Full documentation: docs/graph_measures.md, or[/dim] measures NAME")


@app.command()
def docs(
    path: Annotated[Optional[Path], typer.Option(help="Output file (default: docs/graph_measures.md).")] = None,
):
    """Regenerate the graph measures documentation from the measure definitions."""
    from .mbn_measures import DOC_PATH, write_measures_documentation

    written = write_measures_documentation(str(path) if path else DOC_PATH)
    console.print(f"[green]Wrote[/green] {written}", soft_wrap=True)


# --------------------------------------------------------------------------------------------------------------------
def _print_summary(setup: Setup, config: MeasuresConfig, pet_data, data_path: Path, measures: bool) -> None:
    groups = Table.grid(padding=(0, 2))
    groups.add_column(style="bold")
    groups.add_column()
    groups.add_row("Data", str(data_path))
    groups.add_row("Groups", ", ".join(f"{name} (n={x.shape[0]})" for x, name in pet_data))
    groups.add_row("Regions", str(pet_data[0][0].shape[1]))
    method = f"{setup.mbn_method}"
    if setup.mbn_method == MBNMethod.MS_SCHEME:
        method += f" · {setup.n_samples} {setup.random_type} samples · {setup.criteria_representation} representative"
    groups.add_row("Method", method)
    groups.add_row("Edges", f"{setup.correction_type} α={setup.alpha} · |r| ≥ {setup.threshold}"
                   + (f" · θ={setup.theta}" if setup.mbn_method == MBNMethod.MS_SCHEME else ""))
    if measures:
        groups.add_row("Statistics", f"{config.n_permutations} permutations · {config.correction_type} "
                       f"α={config.alpha} · {config.edge_sign} weights")
    groups.add_row("Workers", "all cores" if setup.n_workers == -1 else str(setup.n_workers))
    console.print(Panel(groups, title="[bold]PyMBN[/bold]", border_style="cyan", expand=False))


def _log_networks(pet_data, build) -> None:
    import logging

    log = logging.getLogger(__name__)
    n = build.networks.shape[0]
    for g, (_, name) in enumerate(pet_data):
        net = build.networks[:, :, g]
        n_edges = int(np.count_nonzero(np.triu(net, 1)))
        log.info(f"Network of {name}: {n_edges} edges (density {2 * n_edges / (n * (n - 1)):.2f})")


def _draw_networks(pet_data, build, labels, coords, atlas, setup, formats, output_dir: Path) -> None:
    from .mbn_plot import plot_networks_2d, plot_networks_3d, plot_networks_heatmaps

    out = str(output_dir)
    os.makedirs(out, exist_ok=True)
    with console.status("Drawing the networks..."):
        for fmt in dict.fromkeys(formats):  # unique, in order
            plot_networks_heatmaps(pet_data, build.networks, str(labels), output_format=fmt, results_dir=out)
            plot_networks_2d(pet_data, build.networks, str(labels), output_format=fmt, results_dir=out)
        if setup.plot_3d:
            plot_networks_3d(pet_data, build.networks, str(labels), str(atlas), str(coords),
                             brain_type=setup.brain_type, output_format=OutputFormat.PNG, results_dir=out)
    import logging

    logging.getLogger(__name__).info(
        f"Network figures written to {out} ({', '.join(str(f) for f in dict.fromkeys(formats))}"
        + (", 3D brain as png)" if setup.plot_3d else ")")
    )


def _num(x: float, sign: str = "") -> str:
    """3 significant digits; floating-point noise around zero (e.g. -2e-16) shown as 0."""
    return f"{0.0 if abs(x) < 1e-12 else x:{sign}.3g}"


def _print_comparisons(result, config: MeasuresConfig) -> None:
    t = result.tables["group_comparisons_global"]
    if t.empty:
        return
    table = Table(title="Group comparisons of the global measures", title_style="bold", header_style="bold cyan")
    for col, justify in [("Measure", "left"), ("Groups", "left"), ("A", "right"), ("B", "right"),
                         ("B − A", "right"), ("z", "right"), ("p uncorr.", "right"), ("p FDR", "right")]:
        table.add_column(col, justify=justify)
    for r in t.itertuples():
        label = r.label + (" AUC" if r.family == "density_auc" else "")
        style = "bold green" if r.significant else None
        table.add_row(label, f"{r.group_a} vs {r.group_b}", _num(r.value_a), _num(r.value_b),
                      _num(r.difference, "+"), f"{r.z:.2f}", f"{r.p_value:.3f}", f"{r.q_value:.3f}", style=style)
    console.print(table)

    nodal = result.tables["group_comparisons_nodal"]
    n_sig = int(nodal["significant"].sum()) if not nodal.empty else 0
    console.print(f"[bold]{int(t['significant'].sum())}[/bold] global and [bold]{n_sig}[/bold] nodal differences "
                  f"significant at q < {config.alpha} ({config.correction_type}).")
