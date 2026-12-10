from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Sequence

import numpy as np


class StrEnum(str, Enum):
    """Enum whose members are also plain strings: ``MBNMethod.MS_SCHEME == "ms_scheme"`` is True."""

    def __str__(self) -> str:
        return self.value


class MBNMethod(StrEnum):
    MS_SCHEME = "ms_scheme"  # multiple sampling scheme (the paper's method)
    CONVENTIONAL = "conventional"  # one correlation network per group


class SamplingType(StrEnum):
    BOOTSTRAP = "bootstrap"
    SUBSAMPLING = "subsampling"


class Representative(StrEnum):
    """Criterion to pick the representative network among the MS samples."""

    MEAN = "mean"
    MEDIAN = "median"
    MODE = "mode"
    GEODESIC = "geodesic"  # experimental, not part of the published method


class CorrectionType(StrEnum):
    FDR_BH = "fdr_bh"  # Benjamini-Hochberg
    FDR_BY = "fdr_by"  # Benjamini-Yekutieli
    BONFERRONI = "bonferroni"


class WeightType(StrEnum):
    PEARSON = "pearson_correlation"


class DataBalance(StrEnum):
    IMBALANCED = "imbalanced"


class EdgeSign(StrEnum):
    """How signed correlations become the non-negative weights graph measures need."""

    ABSOLUTE = "absolute"  # |w|
    POSITIVE = "positive"  # negative correlations dropped


class BrainType(StrEnum):
    MICE_RAT = "mice/rat"
    HUMAN = "human"


class OutputFormat(StrEnum):
    PNG = "png"
    PDF = "pdf"
    SVG = "svg"


class InputHelper(ABC):
    @abstractmethod
    def get_data_filepath(self) -> str:
        pass

    @abstractmethod
    def get_coords_filepath(self) -> str:
        pass

    @abstractmethod
    def get_atlas_filepath(self) -> str:
        pass

    @abstractmethod
    def get_labels_filepath(self) -> str:
        pass


@dataclass
class Setup:
    alpha: float  # significance level for the multiple comparison correction
    theta: float  # probability map threshold (paper: theta = 1 - alpha)
    threshold: float  # minimum absolute edge weight retained
    weights: WeightType
    correction_type: CorrectionType
    criteria_representation: Representative
    data_balance: DataBalance
    n_samples_measures: int
    plot_3d: bool
    brain_type: BrainType
    which_plot: str
    output_format: OutputFormat
    mbn_method: MBNMethod
    n_samples: int  # number of sampled networks (n in the paper)
    random_type: SamplingType
    interactive: bool
    seed: int
    # Subsampling scheme only: fraction of subjects removed per sample is drawn
    # uniformly in [min_remov, max_remov] (paper: S_min = 0.5%, S_max = 10%).
    min_remov: float = 0.005
    max_remov: float = 0.10
    n_workers: int = 1


class SetupHelper(ABC):
    @abstractmethod
    def get_parameters(self) -> Setup:
        pass


@dataclass
class MSComputations:
    weights_corrected: np.ndarray
    pval_corrected: np.ndarray
    weights_noncorrected: np.ndarray
    pval_noncorrected: np.ndarray


@dataclass
class NetworkBuild:
    """Everything the network builder produces, as needed by the graph analysis.

    networks / raw_networks: (n_vois, n_vois, n_groups) representative corrected network and the
    uncorrected correlation matrix it comes from. samples / raw_samples: (n_vois**2, n_samples, n_groups)
    MS sampled networks (None for the conventional method).
    """

    networks: np.ndarray
    raw_networks: np.ndarray
    samples: Optional[np.ndarray] = None
    raw_samples: Optional[np.ndarray] = None


@dataclass
class MeasuresConfig:
    """Parameters of the graph-measure analysis (see docs/graph_measures.md)."""

    # How signed edge weights are turned into the non-negative weights graph measures need:
    # "absolute" uses |w|, "positive" drops negative edges.
    edge_sign: EdgeSign = EdgeSign.ABSOLUTE
    # Permutations of the group labels used to test group differences.
    n_permutations: int = 1000
    # Networks per group used to estimate the within-group sampling distribution (confidence intervals).
    # MS scheme: a random subset of the MS sampled networks. Conventional: subject bootstrap replicates.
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
