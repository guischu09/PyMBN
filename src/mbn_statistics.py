from typing import Optional, Tuple

import numpy as np
from scipy import special

from .ms_config import CorrectionType, MSConfig, WeightType


def multiple_comparison_correction(weights, pvalue, setup) -> Tuple[np.ndarray, np.ndarray]:
    """Correct the edge p-values for multiple comparisons and zero non-significant edges.

    Works on one (n, n) network or a stack (..., n, n). Allowed corrections: see CorrectionType.
    """
    weights = np.asarray(weights, dtype=float)
    pvalue = np.asarray(pvalue, dtype=float)
    n = weights.shape[-1]
    iu = np.triu_indices(n, k=1)

    qvalue_corrected = np.zeros(pvalue.shape)
    qvalue_corrected[..., iu[0], iu[1]] = adjust_pvalues(pvalue[..., iu[0], iu[1]], setup.correction_type)
    qvalue_corrected = qvalue_corrected + np.swapaxes(qvalue_corrected, -1, -2)

    off_diag = ~np.eye(n, dtype=bool)
    significant = (qvalue_corrected < setup.alpha) & off_diag

    weights_corrected = np.where(significant, weights, 0.0) + np.eye(n)

    return weights_corrected, qvalue_corrected


def adjust_pvalues(pvalues: np.ndarray, method: str) -> np.ndarray:
    """Adjusted p-values (q-values) along the last axis.

    Same computation as scipy.stats.false_discovery_control for "fdr_bh" and "fdr_by", vectorized over leading
    axes. NaN p-values get a NaN q-value and are ranked last (they still count in the number of tests).
    """
    pvalues = np.asarray(pvalues, dtype=float)
    m = pvalues.shape[-1]
    if m == 0:
        return pvalues.copy()
    if method == CorrectionType.BONFERRONI:
        return np.minimum(pvalues * m, 1.0)
    if method not in (CorrectionType.FDR_BH, CorrectionType.FDR_BY):
        raise ValueError(f"Unknown correction type: {method}")

    nan = np.isnan(pvalues)
    ps = np.where(nan, np.inf, pvalues)
    order = np.argsort(ps, axis=-1, kind="stable")
    ps = np.take_along_axis(ps, order, axis=-1)
    i = np.arange(1, m + 1)
    ps = ps * (m / i)
    if method == CorrectionType.FDR_BY:
        ps = ps * np.sum(1 / i)
    ps = np.minimum.accumulate(ps[..., ::-1], axis=-1)[..., ::-1]

    q = np.empty_like(ps)
    np.put_along_axis(q, order, ps, axis=-1)
    q = np.clip(q, 0, 1)
    q[nan] = np.nan
    return q


def threshold_correction(
    weights_corrected: np.ndarray, pvalue_corrected: np.ndarray, setup: MSConfig
) -> Tuple[np.ndarray, np.ndarray]:
    """Remove edges whose absolute weight is below setup.threshold. Works on (n, n) or (..., n, n)."""
    weights_corrected = np.array(weights_corrected, dtype=float, copy=True)
    pvalue_corrected = np.array(pvalue_corrected, dtype=float, copy=True)

    n = weights_corrected.shape[-1]
    logic_mat = (np.abs(weights_corrected) < setup.threshold) & ~np.eye(n, dtype=bool)

    weights_corrected[logic_mat] = 0
    pvalue_corrected[logic_mat] = 1
    return weights_corrected, pvalue_corrected


def compute_network_weights(
    data: np.ndarray, setup: MSConfig, exact_below: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Edge weights and their p-values. See pearson_correlation for ``exact_below``."""
    if setup.weights == WeightType.PEARSON:
        coeff, pvalue = pearson_correlation(data, exact_below)
    else:
        raise ValueError("Invalid weight type")

    return coeff, pvalue


def pearson_correlation(array: np.ndarray, exact_below: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Pearson correlation between columns, with two-sided t-test p-values.

    ``array`` is (subjects, regions), or a stack (..., subjects, regions) of equally sized samples.

    p-values are the expensive part. With ``exact_below`` (e.g. the significance level), only p-values that may be
    at most ``exact_below`` are computed and all the others are reported as 1. This is for callers that only use
    which edges are significant: an edge with p > alpha is never significant (FDR and Bonferroni q-values are at
    least p) and its exact p-value cannot change the q-value of a significant edge, so the significant edges are
    exactly the same. The cut-off keeps a factor-2 margin so that rounding cannot exclude a p-value near the limit.
    """
    array = np.asarray(array, dtype=float)
    n_rows, n_cols = array.shape[-2:]

    # Standardize the data
    standardized = (array - array.mean(axis=-2, keepdims=True)) / array.std(axis=-2, ddof=1, keepdims=True)

    # Compute correlation matrix
    correlations = (np.swapaxes(standardized, -1, -2) @ standardized) / (n_rows - 1)
    correlations = np.clip(correlations, -1.0, 1.0)

    # The matrix is symmetric: compute the t-statistic and p-values on the upper triangle and mirror them.
    iu = np.triu_indices(n_cols, k=1)
    r = correlations[..., iu[0], iu[1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        t_stat = r * np.sqrt((n_rows - 2) / (1 - r**2))
    if exact_below is None:
        p_upper = 2 * special.stdtr(n_rows - 2, -np.abs(t_stat))  # = 2 * scipy.stats.t.sf(|t|)
    else:
        # |t| at which p = 2 * exact_below; smaller |t| means larger p.
        t_cut = -special.stdtrit(n_rows - 2, min(1.0, 2 * exact_below) / 2)
        candidate = ~(np.abs(t_stat) < t_cut)  # NaN t (constant region) stays a candidate, as without the cut
        p_upper = np.ones(t_stat.shape)
        p_upper[candidate] = 2 * special.stdtr(n_rows - 2, -np.abs(t_stat[candidate]))
    pvalues = np.ones(correlations.shape)
    pvalues[..., iu[0], iu[1]] = p_upper
    pvalues[..., iu[1], iu[0]] = p_upper

    # Fix diagonal values
    diag = np.eye(n_cols, dtype=bool)
    correlations[..., diag] = 1.0
    pvalues[..., diag] = 1.0

    return correlations, pvalues
