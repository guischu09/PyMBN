"""The method's settings: an interactive editor (``run --set-config``) and JSON files (``run --config FILE``).

Only the settings a user is expected to choose are exposed here; the rest keep the defaults of MSConfig and
MeasuresConfig.
"""

import json
import os
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional

from rich.console import Console, Group
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table
from rich.text import Text

from .graph_measures_config import EdgeSign, MeasuresConfig
from .ms_config import CorrectionType, MBNMethod, MSConfig, Representative, SamplingType, StrEnum

NETWORK, MEASURES, GENERAL = "Network construction", "Graph measures and statistics", "General"
AUTO = "auto"


class ConfigError(ValueError):
    """A setting has an invalid value, or a configuration file is malformed."""


@dataclass(frozen=True)
class Setting:
    key: str  # name in the configuration file: "<section>.<attribute>"
    label: str
    help: str
    kind: Any  # int, float or an enum class
    check: Callable[[Any], Optional[str]] = lambda v: None  # returns an error message, or None when valid
    ms_only: bool = False  # only meaningful for the MS scheme

    @property
    def section(self) -> str:
        return self.key.split(".")[0]

    @property
    def attribute(self) -> str:
        return self.key.split(".")[1]


def _between(lo: float, hi: float, lo_open: bool = True, hi_open: bool = True) -> Callable[[Any], Optional[str]]:
    def check(v):
        ok = (v > lo if lo_open else v >= lo) and (v < hi if hi_open else v <= hi)
        return None if ok else f"must be {'>' if lo_open else '≥'} {lo:g} and {'<' if hi_open else '≤'} {hi:g}"
    return check


def _at_least(lo: int) -> Callable[[Any], Optional[str]]:
    return lambda v: None if v >= lo else f"must be at least {lo}"


SETTINGS: List[Setting] = [
    Setting("network.mbn_method", "Method",
            "ms_scheme: the multiple sampling scheme of the paper (bootstrap samples, probability map, "
            "representative network). conventional: one correlation network per group, from all its subjects.",
            MBNMethod),
    Setting("network.n_samples", "Samples per group (n)",
            "Number of resampled networks per group. The paper uses 9,300, where the degree distribution stops "
            "changing. Fewer samples run faster; the time of the permutation tests grows with n.",
            int, _at_least(1), ms_only=True),
    Setting("network.random_type", "Resampling",
            "bootstrap: subjects drawn with replacement (paper). subsampling: 0.5-10% of the subjects left out "
            "per sample.", SamplingType, ms_only=True),
    Setting("network.criteria_representation", "Representative network",
            "Which sampled network represents the group: the one closest to the mean (paper), the median, or "
            "the mode of the samples. geodesic is experimental.", Representative, ms_only=True),
    Setting("network.alpha", "Edge significance (α)",
            "Significance level of the correction applied to the correlations (paper: 0.0001).",
            float, _between(0, 1)),
    Setting("network.theta", "Probability-map threshold (θ)",
            "An edge is kept only if it is significant in more than this fraction of the samples. "
            "'auto' follows the paper: θ = 1 − α.", float, _between(0, 1, lo_open=False), ms_only=True),
    Setting("network.threshold", "Minimum |r|",
            "Edges with a smaller absolute correlation are removed after the statistical tests "
            "(paper: 0, no such threshold).", float, _between(0, 1, lo_open=False)),
    Setting("network.correction_type", "Edge correction",
            "Multiple-comparison correction of the edges: fdr_bh (Benjamini-Hochberg, paper), fdr_by "
            "(Benjamini-Yekutieli) or bonferroni.", CorrectionType),
    Setting("measures.n_permutations", "Permutations",
            "Shuffles of the group labels used to test each group difference. 1,000 gives p-values down to "
            "0.001; 0 skips the tests.", int, _at_least(0)),
    Setting("measures.n_distribution_samples", "Bootstrap replicates",
            "Per group, for the confidence intervals and violins: subjects resampled and the network rebuilt "
            "each time.", int, _at_least(2)),
    Setting("measures.n_null_networks", "Null networks",
            "Random and lattice networks per group used to normalize clustering and path length "
            "(small-worldness). 0 skips those measures.", int, _at_least(0)),
    Setting("measures.edge_sign", "Negative correlations",
            "How they enter the graph measures: absolute uses |r|, positive drops them.", EdgeSign),
    Setting("measures.alpha", "Group-comparison significance",
            "Significance level of the group comparisons, after correction.", float, _between(0, 1)),
    Setting("measures.correction_type", "Group-comparison correction",
            "Multiple-comparison correction of the group comparisons.", CorrectionType),
    Setting("general.seed", "Random seed", "Makes the resampling, permutations and null networks reproducible.",
            int),
]
BY_KEY = {s.key: s for s in SETTINGS}


@dataclass
class MethodConfig:
    network: MSConfig
    measures: MeasuresConfig

    @classmethod
    def paper(cls) -> "MethodConfig":
        return cls(MSConfig(), MeasuresConfig())

    def get(self, s: Setting) -> Any:
        if s.section == "general":
            return getattr(self.network, s.attribute)
        return getattr(getattr(self, s.section), s.attribute)

    def set(self, s: Setting, value: Any) -> "MethodConfig":
        if s.section == "general":  # shared by both parts
            return MethodConfig(replace(self.network, **{s.attribute: value}),
                                replace(self.measures, **{s.attribute: value}))
        if s.key == "network.alpha" and self.network.theta_follows_alpha:  # θ stays 1 − α
            return MethodConfig(replace(self.network, alpha=value, theta=None), self.measures)
        part = replace(getattr(self, s.section), **{s.attribute: value})
        return MethodConfig(part, self.measures) if s.section == "network" else MethodConfig(self.network, part)

    def visible(self) -> List[Setting]:
        ms = self.network.mbn_method == MBNMethod.MS_SCHEME
        return [s for s in SETTINGS if ms or not s.ms_only]


def parse_value(s: Setting, raw: Any) -> Any:
    """Convert a typed-in or file value to the setting's type, or raise ConfigError."""
    if s.key == "network.theta" and (raw is None or str(raw).strip().lower() == AUTO):
        return None
    try:
        if isinstance(s.kind, type) and issubclass(s.kind, StrEnum):
            value = s.kind(str(raw).strip())
        elif s.kind is int:
            if isinstance(raw, float) and not raw.is_integer():
                raise ValueError
            value = int(str(raw).strip().replace("_", "").replace(",", ""))
        else:
            value = float(str(raw).strip())
    except ValueError:
        if isinstance(s.kind, type) and issubclass(s.kind, StrEnum):
            raise ConfigError(f"{s.label}: {raw!r} is not one of {', '.join(m.value for m in s.kind)}")
        raise ConfigError(f"{s.label}: {raw!r} is not {'an integer' if s.kind is int else 'a number'}")
    problem = s.check(value)
    if problem:
        raise ConfigError(f"{s.label} {problem} (got {raw})")
    return value


def _display(cfg: MethodConfig, s: Setting) -> str:
    v = cfg.get(s)
    if s.key == "network.theta" and cfg.network.theta_follows_alpha:
        return f"auto (1 − α = {v:g})"
    if isinstance(v, StrEnum):
        return v.value
    if isinstance(v, int):
        return f"{v:,}"
    return f"{v:g}"


# ---------------------------------------------------------------------------------------------------- files
def to_dict(cfg: MethodConfig) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for s in SETTINGS:
        v = cfg.get(s)
        if s.key == "network.theta" and cfg.network.theta_follows_alpha:
            v = AUTO
        out.setdefault(s.section, {})[s.attribute] = v.value if isinstance(v, StrEnum) else v
    return out


def from_dict(data: Dict[str, Any], base: Optional[MethodConfig] = None) -> MethodConfig:
    """Settings missing from ``data`` keep the values of ``base`` (the paper's by default)."""
    cfg = base or MethodConfig.paper()
    if not isinstance(data, dict):
        raise ConfigError("The configuration must be a JSON object with the sections "
                          f"{', '.join(sorted({s.section for s in SETTINGS}))}.")
    unknown = []
    for section, values in data.items():
        if not isinstance(values, dict):
            unknown.append(section)
            continue
        for attribute, raw in values.items():
            s = BY_KEY.get(f"{section}.{attribute}")
            if s is None:
                unknown.append(f"{section}.{attribute}")
                continue
            cfg = cfg.set(s, parse_value(s, raw))
    if unknown:
        raise ConfigError(f"Unknown settings: {', '.join(unknown)}. Known settings: "
                          f"{', '.join(s.key for s in SETTINGS)}")
    return cfg


def load_config(path: str) -> MethodConfig:
    try:
        with open(path) as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ConfigError(f"{path} is not valid JSON: {e}") from e
    return from_dict(data)


def save_config(cfg: MethodConfig, path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(to_dict(cfg), f, indent=2)
        f.write("\n")
    return path


# ---------------------------------------------------------------------------------------------------- editor
def settings_table(cfg: MethodConfig, numbered: bool = True) -> Table:
    paper = MethodConfig.paper()
    table = Table(box=None, pad_edge=False, show_header=True, header_style="bold dim", expand=False)
    if numbered:
        table.add_column("#", justify="right", style="bold cyan")
    table.add_column("Setting")
    table.add_column("Value", style="bold")
    table.add_column("", style="dim")
    section = None
    visible = cfg.visible()
    for k, s in enumerate(visible, 1):
        title = {"network": NETWORK, "measures": MEASURES, "general": GENERAL}[s.section]
        if title != section:
            if section is not None:
                table.add_row(*([""] * len(table.columns)))
            table.add_row(*([""] if numbered else []), Text(title, style="bold underline"), "", "")
            section = title
        value = _display(cfg, s)
        is_default = value == _display(paper, s)
        source = "paper" if s.section == "network" else "default"  # the paper defines only the network part
        note = f"{source}" if is_default else f"{source}: {_display(paper, s)}"
        row = [Text(value, style="bold" if is_default else "bold yellow")]
        table.add_row(*([str(k)] if numbered else []), s.label, *row, note)
    return table


def edit_config(cfg: MethodConfig, console: Console) -> MethodConfig:
    """Show the settings and let the user change them; returns the configuration to run with."""
    if not console.is_interactive:
        raise ConfigError("--set-config needs an interactive terminal. Use --config FILE instead.")
    while True:
        visible = cfg.visible()
        console.print()
        console.print(Panel(
            Group(settings_table(cfg), Text(""),
                  Text.from_markup("[bold cyan]number[/] change a setting   [bold cyan]p[/] paper defaults   "
                                   "[bold cyan]s[/] save to a file   [bold cyan]Enter[/] run")),
            title="[bold]PyMBN · method configuration[/bold]", border_style="cyan", expand=False, padding=(1, 2)))
        choice = Prompt.ask("Choice", default="", show_default=False, console=console).strip().lower()
        if choice == "":
            return cfg
        if choice == "p":
            cfg = MethodConfig.paper()
            continue
        if choice == "s":
            path = Prompt.ask("Save to", default="pymbn_config.json", console=console)
            console.print(f"[green]Saved[/green] {save_config(cfg, path)}. "
                          f"Reuse it with [bold]--config {path}[/bold].")
            continue
        if not choice.isdigit() or not 1 <= int(choice) <= len(visible):
            console.print(f"[red]Type a number from 1 to {len(visible)}, p, s, or press Enter.[/red]")
            continue
        cfg = _edit_one(cfg, visible[int(choice) - 1], console)


def _edit_one(cfg: MethodConfig, s: Setting, console: Console) -> MethodConfig:
    console.print(Panel(s.help, title=f"[bold]{s.label}[/bold]", border_style="dim", expand=False))
    is_enum = isinstance(s.kind, type) and issubclass(s.kind, StrEnum)
    current = _display(cfg, s).split(" ")[0] if s.key == "network.theta" else str(
        cfg.get(s).value if is_enum else cfg.get(s))
    hint = " (a number, or auto)" if s.key == "network.theta" else ""
    while True:
        raw = Prompt.ask(f"{s.label}{hint}", default=current, console=console,
                         choices=[m.value for m in s.kind] if is_enum else None)
        try:
            return cfg.set(s, parse_value(s, raw))
        except ConfigError as e:
            console.print(f"[red]{e}[/red]")


def confirm_save(cfg: MethodConfig, console: Console) -> None:
    """After editing, offer to keep the settings for later runs."""
    if to_dict(cfg) == to_dict(MethodConfig.paper()):
        return
    if Confirm.ask("Save these settings to reuse them later?", default=False, console=console):
        path = Prompt.ask("Save to", default="pymbn_config.json", console=console)
        console.print(f"[green]Saved[/green] {save_config(cfg, path)}. Reuse it with [bold]--config {path}[/bold].")
