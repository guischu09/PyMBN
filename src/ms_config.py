"""Configuration of the network construction: the multiple sampling (MS) scheme and the conventional method.

The defaults are the parameters of the published method (Schu et al., 2025, Network Neuroscience 9(3):1087):
alpha = 0.0001, theta = 1 - alpha, n = 9,300 bootstrap samples, the mean criterion for the representative network
and FDR (Benjamini-Hochberg) correction of the edges, with no extra threshold on the edge weights.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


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


PAPER_ALPHA = 1e-3
PAPER_N_SAMPLES = 9300

DEFAULT_ALPHA = 5e-2
DEFAULT_N_SAMPLES = 1000


@dataclass
class MSConfig:
    """How each group's network is built. The defaults reproduce the published method."""

    mbn_method: MBNMethod = MBNMethod.MS_SCHEME
    # Significance level of the edge correction.
    alpha: float = DEFAULT_ALPHA
    # Pmap threshold: an edge is kept only if it is significant in more than this fraction of the samples.
    # None means 1 - alpha, as in the paper.
    theta: Optional[float] = None
    # Minimum absolute correlation kept (0: no threshold besides the statistical ones, as in the paper).
    threshold: float = 0.3
    correction_type: CorrectionType = CorrectionType.FDR_BH
    weights: WeightType = WeightType.PEARSON
    # MS scheme only: number of sampled networks per group (n in the paper), how subjects are resampled, and the
    # criterion that picks the representative network among the samples.
    n_samples: int = DEFAULT_N_SAMPLES
    random_type: SamplingType = SamplingType.BOOTSTRAP
    criteria_representation: Representative = Representative.MEAN
    # Subsampling only: the fraction of subjects removed per sample is drawn uniformly in [min_remov, max_remov]
    # (paper: S_min = 0.5%, S_max = 10%).
    min_remov: float = 0.005
    max_remov: float = 0.10
    seed: int = 13
    n_workers: int = 1

    def __post_init__(self) -> None:
        if self.theta is None:
            self.theta = round(1 - self.alpha, 12)

    @property
    def theta_follows_alpha(self) -> bool:
        return abs(self.theta - (1 - self.alpha)) < 1e-12
