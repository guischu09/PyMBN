"""Command-line interface: ``python main.py --help``."""

import logging
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import typer
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from typing_extensions import Annotated

from .config_ui import (
    ConfigError,
    MethodConfig,
    confirm_save,
    edit_config,
    load_config,
    save_config,
    settings_table,
    to_dict,
)
from .console import add_log_file, configure_logging, console
from .figure_config import BrainType, OutputFormat
from .graph_measures_config import MeasuresConfig
from .inputs import InputError
from .ms_config import MBNMethod, MSConfig

app = typer.Typer(
    help="[bold]PyMBN[/bold]: stable metabolic brain networks with the multiple sampling scheme.",
    rich_markup_mode="rich",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)

INPUTS = "Inputs"
METHOD = "Method"
OUTPUTS = "Outputs"
GENERAL = "General"

ExistingFile = dict(exists=True, dir_okay=False, readable=True, resolve_path=True)

DEMO_DIR = Path(__file__).resolve().parent.parent / "input"
DEMO_PERMUTATIONS = 100  # the demo uses fewer permutations than the paper's 1,000, to finish quickly
DEMO = dict(
    data=DEMO_DIR / "dummy_mice_data.csv", coords=DEMO_DIR / "mice_coords.csv", atlas=DEMO_DIR / "mice_atlas.mnc"
)

USAGE = """[bold red]No data given.[/bold red] PyMBN needs:

  [bold]--data FILE[/bold]   CSV with one row per subject: the [bold]group[/bold] in the first column, then one \
column per [bold]region[/bold] with its PET measure (e.g. SUVR). The header holds the region names.

                  [dim]group,LH_HIPPOCAMPUS,RH_HIPPOCAMPUS,...
                  CU,1.21,1.19,...
                  CI,1.05,1.02,...[/dim]

Optional, both needed for the 3D brain figures:

  [bold]--coords FILE[/bold] CSV with region, x, y, z; the same regions as the data file.
  [bold]--atlas FILE[/bold]  atlas image (e.g. MINC) the coordinates refer to.

Examples:

  python main.py run --data my_study.csv
  python main.py run --data my_study.csv --coords coords.csv --atlas atlas.mnc --brain-type human
  python main.py run --demo        [dim]# the bundled mouse example[/dim]"""


@dataclass
class Plan:
    """What this run can and will produce, given the inputs."""

    network_figures: bool
    brain_3d: bool
    measures: bool
    notes: List[str]


def _plan(coords: Optional[Path], atlas: Optional[Path], figures: bool, brain_3d: bool, measures: bool) -> Plan:
    notes = []
    draw_3d = figures and brain_3d and coords is not None and atlas is not None
    if figures and brain_3d and not draw_3d:
        if coords is None and atlas is None:
            notes.append("No 3D brain figures: they need --coords and --atlas.")
        else:
            missing = "--atlas" if atlas is None else "--coords"
            notes.append(f"No 3D brain figures: {missing} is missing (they need both --coords and --atlas).")
    return Plan(network_figures=figures, brain_3d=draw_3d, measures=measures, notes=notes)


DEFAULT_WORKERS = max(1, (os.cpu_count() or 1) - 4)  # leave some cores free for the rest of the machine


@app.command()
def run(
    data: Annotated[
        Optional[Path],
        typer.Option(
            help="CSV: the group in the first column, then one column per region (header: region names).",
            rich_help_panel=INPUTS,
            **ExistingFile,
        ),
    ] = None,
    coords: Annotated[
        Optional[Path],
        typer.Option(
            help="CSV of region coordinates (region, x, y, z). With --atlas, enables the 3D brain figures.",
            rich_help_panel=INPUTS,
            **ExistingFile,
        ),
    ] = None,
    atlas: Annotated[
        Optional[Path],
        typer.Option(
            help="Atlas image the coordinates refer to (e.g. MINC). With --coords, enables the 3D brain figures.",
            rich_help_panel=INPUTS,
            **ExistingFile,
        ),
    ] = None,
    demo: Annotated[
        bool,
        typer.Option(
            "--demo", help="Run on the bundled mouse example (data, coordinates, atlas).", rich_help_panel=INPUTS
        ),
    ] = False,
    set_config: Annotated[
        bool,
        typer.Option(
            "--set-config",
            help="Review and change the method's settings interactively before running.",
            rich_help_panel=METHOD,
        ),
    ] = False,
    config_file: Annotated[
        Optional[Path],
        typer.Option(
            "--config",
            help="JSON settings saved from --set-config (or a previous run's config.json). "
            "Default: the paper's settings.",
            rich_help_panel=METHOD,
            **ExistingFile,
        ),
    ] = None,
    output_dir: Annotated[
        Optional[Path],
        typer.Option(
            help="Where results are written (default: results/, or results/demo with --demo).",
            rich_help_panel=OUTPUTS,
        ),
    ] = None,
    figures: Annotated[
        bool, typer.Option(help="Heatmaps, circle plots and 3D brains of the networks.", rich_help_panel=OUTPUTS)
    ] = True,
    brain_3d: Annotated[
        bool,
        typer.Option(
            "--brain-3d/--no-brain-3d",
            help="Draw the 3D brains when --coords and --atlas are given.",
            rich_help_panel=OUTPUTS,
        ),
    ] = True,
    brain_type: Annotated[
        BrainType, typer.Option(help="Species, for the 3D brain view.", rich_help_panel=OUTPUTS)
    ] = BrainType.MICE_RAT,
    formats: Annotated[
        List[OutputFormat],
        typer.Option(
            "--format", help="Figure format; repeat for several. The 3D brain is always PNG.", rich_help_panel=OUTPUTS
        ),
    ] = [OutputFormat.PNG, OutputFormat.PDF, OutputFormat.SVG],
    measures: Annotated[
        bool, typer.Option(help="Graph measures, group statistics and their figures.", rich_help_panel=OUTPUTS)
    ] = True,
    workers: Annotated[
        int,
        typer.Option(help="Parallel workers (-1: all cores). Default: all cores but 4.", rich_help_panel=GENERAL),
    ] = DEFAULT_WORKERS,
    gpu: Annotated[
        bool,
        typer.Option(
            "--gpu",
            help="Build the MS networks on the NVIDIA GPU (about 15x faster; needs nvcc, see requirements_gpu.txt).",
            rich_help_panel=GENERAL,
        ),
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.", rich_help_panel=GENERAL)] = False,
):
    """Build the group networks, draw them, and compute and compare their graph measures.

    The method's settings default to the published ones (Schu et al., 2025); change them with --set-config or
    --config FILE.
    """
    configure_logging(verbose)

    if demo:
        if any(v is not None for v in (data, coords, atlas)):
            _fail("--demo uses the bundled example; do not combine it with --data, --coords or --atlas.")
        data, coords, atlas, brain_type = DEMO["data"], DEMO["coords"], DEMO["atlas"], BrainType.MICE_RAT
    if output_dir is None:
        output_dir = Path("results") / "demo" if demo else Path("results")
    if data is None:
        console.print(Panel(USAGE, title="[bold]python main.py run[/bold]", border_style="red", expand=False))
        raise typer.Exit(2)

    # Read and check every input before any computation.
    from .inputs import load_coords, load_data

    try:
        dataset = load_data(str(data))
        coords_xyz = load_coords(str(coords), dataset.regions, data.name) if coords is not None else None
        cfg = load_config(str(config_file)) if config_file is not None else MethodConfig.paper()
        if demo and config_file is None:
            cfg = replace(cfg, measures=replace(cfg.measures, n_permutations=DEMO_PERMUTATIONS))
    except (InputError, ConfigError) as e:
        _fail(str(e))
    plan = _plan(coords, atlas, figures, brain_3d, measures)

    if set_config:
        try:
            cfg = edit_config(cfg, console)
            confirm_save(cfg, console)
        except ConfigError as e:
            _fail(str(e))
        except (EOFError, KeyboardInterrupt):
            console.print("\n[yellow]Cancelled.[/yellow]")
            raise typer.Exit(1)

    if gpu:  # fail now rather than silently running for hours on the CPU
        from . import gpu as gpu_module

        os.environ["PYMBN_GPU"] = "1"  # also read by the worker processes
        if not gpu_module.available():
            _fail("--gpu needs the CUDA compiler and an NVIDIA driver (see requirements_gpu.txt).")

    if plan.measures:  # fail now, not after building the networks
        from .native import NativeBuildError, library

        try:
            library()
        except NativeBuildError as e:
            _fail(str(e))

    setup = replace(cfg.network, n_workers=workers)
    config = replace(
        cfg.measures,
        output_dir=str(output_dir / "graph_measures"),
        figure_formats=tuple(str(f) for f in formats),
        n_workers=workers,
    )
    pet_data = dataset.groups
    _print_summary(setup, config, cfg, dataset, data, plan, output_dir)

    os.makedirs(output_dir, exist_ok=True)
    save_config(cfg, str(output_dir / "config.json"))
    add_log_file(str(output_dir / "run.log"))
    log = logging.getLogger(__name__)
    log.info(
        f"Run started: data={data}, groups={[f'{n} (n={x.shape[0]})' for x, n in dataset.groups]}, "
        f"regions={len(dataset.regions)}, workers={workers}, output={output_dir}"
    )
    log.debug(f"Settings: {to_dict(cfg)}")
    if gpu:
        log.info(gpu_module.describe())
    else:
        log.info("Networks are built on the CPU (add --gpu to use the NVIDIA GPU).")

    from .mbn_builder import build_network_details

    start = time.perf_counter()
    np.random.seed(setup.seed)
    with console.status("Building the group networks..."):
        build = build_network_details(pet_data, setup)
    log.info(f"Networks built in {time.perf_counter() - start:.1f} s")
    _log_networks(pet_data, build)
    _save_networks(pet_data, build, dataset.regions, output_dir / "networks")

    if plan.network_figures:
        _draw_networks(
            pet_data, build, dataset.regions, coords_xyz, atlas, plan, brain_type, formats, output_dir / "networks"
        )

    if plan.measures:
        from .mbn_graph_analysis import run_graph_analysis

        log.info("Graph analysis started")
        result = run_graph_analysis(pet_data, build, dataset.regions, setup, config)
        _print_comparisons(result, config)
        _save_analysis(result, cfg, dataset, data, output_dir / "analysis.json")

    log.info(f"Run finished in {time.perf_counter() - start:.1f} s")
    console.print(
        Panel.fit(
            f"Done in {time.perf_counter() - start:.0f} s. Results in [bold]{output_dir}[/bold]",
            border_style="green",
        )
    )


@app.command("config")
def show_config(
    config_file: Annotated[
        Optional[Path], typer.Argument(help="Settings file to show (default: the paper's).", **ExistingFile)
    ] = None,
):
    """Show the method's settings: the paper's defaults, or those in a settings file."""
    try:
        cfg = load_config(str(config_file)) if config_file else MethodConfig.paper()
    except ConfigError as e:
        _fail(str(e))
    title = str(config_file) if config_file else "Paper defaults"
    console.print(
        Panel(
            settings_table(cfg, numbered=False),
            title=f"[bold]{title}[/bold]",
            border_style="cyan",
            expand=False,
            padding=(1, 2),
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
def _fail(message: str) -> None:
    console.print(Panel(message, title="[bold red]Error[/bold red]", border_style="red", expand=False))
    raise typer.Exit(1)


def _print_summary(
    setup: MSConfig, config: MeasuresConfig, cfg: MethodConfig, dataset, data_path: Path, plan: Plan, output_dir: Path
) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold")
    grid.add_column()
    grid.add_row("Data", str(data_path))
    grid.add_row("Groups", ", ".join(f"{name} (n={x.shape[0]})" for x, name in dataset.groups))
    grid.add_row("Regions", str(len(dataset.regions)))
    paper = to_dict(cfg) == to_dict(MethodConfig.paper())
    method = f"{setup.mbn_method}"
    if setup.mbn_method == MBNMethod.MS_SCHEME:
        method += f" · {setup.n_samples:,} {setup.random_type} samples · {setup.criteria_representation} representative"
    grid.add_row(
        "Method", method + ("  [dim](paper settings)[/dim]" if paper else "  [yellow](custom settings)[/yellow]")
    )
    edges = f"{setup.correction_type} α={setup.alpha:g}"
    if setup.mbn_method == MBNMethod.MS_SCHEME:
        edges += f" · θ={setup.theta:g}"
    if setup.threshold > 0:
        edges += f" · |r| ≥ {setup.threshold:g}"
    grid.add_row("Edges", edges)
    outputs = ["networks (csv)"]
    if plan.network_figures:
        outputs.append("heatmaps, circle plots" + (", 3D brains" if plan.brain_3d else ""))
    if plan.measures:
        outputs.append(
            f"graph measures + statistics ({config.n_permutations:,} permutations, "
            f"{config.correction_type} α={config.alpha:g})"
        )
    grid.add_row("Outputs", "\n".join(outputs))
    grid.add_row("Folder", str(output_dir))
    grid.add_row("Workers", "all cores" if setup.n_workers == -1 else str(setup.n_workers))
    for note in plan.notes:
        grid.add_row("", f"[yellow]{note}[/yellow]")
    console.print(Panel(grid, title="[bold]PyMBN[/bold]", border_style="cyan", expand=False))


def _log_networks(pet_data, build) -> None:
    import logging

    log = logging.getLogger(__name__)
    n = build.networks.shape[0]
    for g, (_, name) in enumerate(pet_data):
        net = build.networks[:, :, g]
        n_edges = int(np.count_nonzero(np.triu(net, 1)))
        log.info(f"Network of {name}: {n_edges} edges (density {2 * n_edges / (n * (n - 1)):.2f})")


def _save_networks(pet_data, build, regions, out: Path) -> None:
    os.makedirs(out, exist_ok=True)
    for g, (_, name) in enumerate(pet_data):
        pd.DataFrame(build.networks[:, :, g], index=regions, columns=regions).to_csv(out / f"{name}_network.csv")


def _draw_networks(pet_data, build, regions, coords_xyz, atlas, plan: Plan, brain_type, formats, out: Path) -> None:
    from .mbn_plot import plot_networks_2d, plot_networks_3d, plot_networks_heatmaps

    os.makedirs(out, exist_ok=True)
    with console.status("Drawing the networks..."):
        for fmt in dict.fromkeys(formats):  # unique, in order
            plot_networks_heatmaps(pet_data, build.networks, regions, str(out), output_format=fmt)
            plot_networks_2d(pet_data, build.networks, regions, str(out), output_format=fmt)
        if plan.brain_3d:
            plot_networks_3d(
                pet_data, build.networks, regions, str(atlas), coords_xyz, brain_type=brain_type, results_dir=str(out)
            )
    import logging

    logging.getLogger(__name__).info(
        f"Network figures written to {out} ({', '.join(str(f) for f in dict.fromkeys(formats))}"
        + (", 3D brain as png)" if plan.brain_3d else ")")
    )


def _save_analysis(result, cfg: MethodConfig, dataset, data_path: Path, path: Path) -> None:
    """One JSON with the settings used and the group comparisons, so a result always carries its configuration."""
    import json

    def records(name: str):
        # round-trip through pandas' JSON writer so numpy types and NaN (-> null) are handled
        return json.loads(result.tables[name].to_json(orient="records"))

    doc = {
        "config": to_dict(cfg),  # reloadable with --config
        "data": str(data_path),
        "groups": {name: int(x.shape[0]) for x, name in dataset.groups},
        "regions": list(dataset.regions),
        "group_comparisons_global": records("group_comparisons_global"),
        "group_comparisons_nodal": records("group_comparisons_nodal"),
    }
    with open(path, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    console.print(f"[green]Wrote[/green] {path}", soft_wrap=True)


def _num(x: float, sign: str = "") -> str:
    """3 significant digits; floating-point noise around zero (e.g. -2e-16) shown as 0."""
    return f"{0.0 if abs(x) < 1e-12 else x:{sign}.3g}"


def _print_comparisons(result, config: MeasuresConfig) -> None:
    t = result.tables["group_comparisons_global"]
    if t.empty:
        return
    table = Table(title="Group comparisons of the global measures", title_style="bold", header_style="bold cyan")
    for col, justify in [
        ("Measure", "left"),
        ("Groups", "left"),
        ("A", "right"),
        ("B", "right"),
        ("B − A", "right"),
        ("z", "right"),
        ("p uncorr.", "right"),
        ("p FDR", "right"),
    ]:
        table.add_column(col, justify=justify)
    for r in t.itertuples():
        label = r.label + (" AUC" if r.family == "density_auc" else "")
        style = "bold green" if r.significant else None
        table.add_row(
            label,
            f"{r.group_a} vs {r.group_b}",
            _num(r.value_a),
            _num(r.value_b),
            _num(r.difference, "+"),
            f"{r.z:.2f}",
            f"{r.p_value:.3f}",
            f"{r.q_value:.3f}",
            style=style,
        )
    console.print(table)

    nodal = result.tables["group_comparisons_nodal"]
    n_sig = int(nodal["significant"].sum()) if not nodal.empty else 0
    console.print(
        f"[bold]{int(t['significant'].sum())}[/bold] global and [bold]{n_sig}[/bold] nodal differences "
        f"significant at q < {config.alpha} ({config.correction_type})."
    )
