"""Choice of the representative network among the MS samples (Eq. 2 and Supporting Information)."""

import numpy as np
from scipy import linalg
from scipy.special import logsumexp

from .ms_config import Representative


def representative_index(samples: np.ndarray, criterion: Representative, n_regions: int, upper: bool) -> int:
    """Index of the representative among the sampled raw correlation matrices.

    ``samples`` is (n_features, n_samples): each column one sample, either the whole matrix flattened
    (``upper=False``) or only its upper triangle (``upper=True``, the memory-light form). The choice is the same in
    both forms: the matrices are symmetric with a unit diagonal, so every squared Frobenius distance of the whole
    matrices is twice the one of their upper triangles.
    """
    if criterion in (Representative.MEAN, Representative.MEDIAN):
        center = (np.nanmean if criterion == Representative.MEAN else np.nanmedian)(samples, axis=1)
        return int(np.argmin(np.sum((samples - center[:, None]) ** 2, axis=0)))
    if criterion == Representative.MODE:
        return _mode_index(samples, pair_weight=2.0 if upper else 1.0)
    if criterion == Representative.GEODESIC:
        return _geodesic_index(samples, n_regions, upper)
    raise ValueError(f"Unknown representative criterion: {criterion!r} (expected one of "
                     f"{', '.join(m.value for m in Representative)})")


def _mode_index(samples: np.ndarray, pair_weight: float, chunk_size: int = 512) -> int:
    """Mode criterion (Supporting Information, Eqs. S1-S4).

    The posterior p(M^k | Phi) is a mixture of isotropic Gaussians (U x V = I) centered at every sampled network with
    uniform weights Pi_t = 1/n. The representative is the maximum a posteriori sample, i.e. the one maximizing
    sum_t exp(-0.5 ||M^k - M^t||_F^2). The sum is evaluated in log-space (logsumexp) in chunks to bound memory.
    """
    vecs = np.ascontiguousarray(samples.T)  # (n_samples, n_features)
    n_samples = vecs.shape[0]
    sq_norms = np.sum(vecs**2, axis=1)
    log_post = np.empty(n_samples)
    for start in range(0, n_samples, chunk_size):
        stop = min(start + chunk_size, n_samples)
        sq_dist = sq_norms[start:stop, None] + sq_norms[None, :] - 2.0 * (vecs[start:stop] @ vecs.T)
        np.maximum(sq_dist, 0.0, out=sq_dist)
        log_post[start:stop] = logsumexp(-0.5 * pair_weight * sq_dist, axis=1)
    return int(np.argmax(log_post))


def _as_matrix(column: np.ndarray, n: int, upper: bool) -> np.ndarray:
    if not upper:
        return column.reshape(n, n)
    m = np.eye(n)
    iu = np.triu_indices(n, 1)
    m[iu] = column
    m.T[iu] = column
    return m


def _geodesic_index(samples: np.ndarray, n: int, upper: bool) -> int:
    """Experimental: the sample closest to the mean matrix under the affine-invariant (geodesic) distance between
    symmetric positive definite matrices. Not part of the published method."""
    mean = _as_matrix(np.nanmean(samples, axis=1), n, upper)
    dists = np.zeros(samples.shape[1])
    for k in range(samples.shape[1]):
        reg, _ = regularize_matrices([mean, _as_matrix(samples[:, k], n, upper)])
        dists[k] = f_dist_geodesic(reg[0], reg[1])
    return int(np.argmin(dists))


def _is_spd(mat: np.ndarray, eps: float = 1e-6) -> bool:
    """True if the (symmetric) matrix is positive definite with a numerical margin."""
    return bool(np.linalg.eigvalsh(mat).min() > eps)


def regularize_matrices(mats_list, step: float = 0.1):
    """Add the same tau * I to every matrix until all of them are symmetric positive definite."""
    dim = mats_list[0].shape[0]
    mats_list = [0.5 * (m + m.T) for m in mats_list]  # enforce symmetry
    tau = 0.0
    while not all(_is_spd(m + tau * np.eye(dim)) for m in mats_list):
        tau += step
    return [m + tau * np.eye(dim) for m in mats_list], tau


def f_dist_geodesic(Q1, Q2):
    """Affine-invariant geodesic distance between two SPD matrices:
    sqrt(sum(log(lambda_i)^2)) with lambda_i the generalized eigenvalues of (Q2, Q1)."""
    e = linalg.eigh(Q2, Q1, eigvals_only=True)
    return np.sqrt(np.sum(np.log(e) ** 2))
