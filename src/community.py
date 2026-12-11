"""Louvain community detection (Blondel et al. 2008), as in the Brain Connectivity Toolbox's community_louvain.

Runs in C (``louvain`` in native/kernels.c, see src/native.py). tests/reference_kernels.py has a pure-Python version
of it that the tests check it against.
"""

from typing import Tuple

import numpy as np

from . import native


def modularity_matrix(W: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """B = W - gamma * s s' / sum(W), with s the node strengths (Newman 2006)."""
    s = W.sum(axis=1)
    return W - gamma * np.outer(s, s) / W.sum()


def modularity(W: np.ndarray, ci: np.ndarray, gamma: float = 1.0) -> float:
    """Modularity Q of partition ``ci``: sum of B within modules over the total weight."""
    same = ci[:, None] == ci[None, :]
    return float(np.sum(modularity_matrix(W, gamma)[same]) / W.sum())


def louvain(W: np.ndarray, seed: int = 0, gamma: float = 1.0) -> Tuple[np.ndarray, float]:
    """One Louvain run on a non-negative symmetric weight matrix: (module of each node, modularity Q)."""
    W = np.asarray(W, dtype=float)
    n = W.shape[0]
    if W.sum() <= 0:
        return np.arange(n), np.nan
    B = np.ascontiguousarray(modularity_matrix(W, gamma))
    ci = np.zeros(n, dtype=np.int64)
    if native.library().louvain(n, B, ci, seed & native.MASK64) != 0:
        raise MemoryError("louvain: could not allocate memory")
    return ci, modularity(W, ci, gamma)
