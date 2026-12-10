"""Configuration of the graph-measure analysis (see docs/graph_measures.md)."""

from dataclasses import dataclass, field
from typing import Sequence

from .ms_config import CorrectionType, StrEnum


class EdgeSign(StrEnum):
    """How signed correlations become the non-negative weights graph measures need."""

    ABSOLUTE = "absolute"  # |w|
    POSITIVE = "positive"  # negative correlations dropped


@dataclass
class MeasuresConfig:
    """Parameters of the graph-measure analysis and of the group comparisons."""

    # How signed edge weights are turned into the non-negative weights graph measures need:
    # "absolute" uses |w|, "positive" drops negative edges.
    edge_sign: EdgeSign = EdgeSign.ABSOLUTE
    # Permutations of the group labels used to test group differences.
    n_permutations: int = 1000
    # Bootstrap replicates per group for the confidence intervals: subjects resampled with replacement and the
    # group network rebuilt with the full pipeline each time.
    n_distribution_samples: int = 100
    # Degree-preserving random (and lattice) networks used to normalize clustering and path length.
    n_null_networks: int = 20
    # Rewiring iterations per edge when generating each null network.
    n_rewire: int = 10
    # Louvain runs per network; the partition with the highest modularity is kept.
    n_louvain: int = 20
    # Densities (fraction of possible edges) of the proportional-threshold analysis.
    densities: Sequence[float] = field(default_factory=lambda: [round(0.10 + 0.05 * k, 2) for k in range(9)])
    # Fraction of nodes counted as top (or bottom) for each hub criterion.
    hub_fraction: float = 0.20
    alpha: float = 0.05  # significance level of the group comparisons (after correction)
    correction_type: CorrectionType = CorrectionType.FDR_BH
    ci_level: float = 0.95
    output_dir: str = "results/graph_measures"
    figure_formats: Sequence[str] = ("png", "pdf", "svg")
    seed: int = 13
    n_workers: int = 1
