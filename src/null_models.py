"""Null networks for normalizing graph measures: degree-preserving random networks and lattices.

Same algorithms and parameters as the Brain Connectivity Toolbox's ``randmio_und`` (Maslov & Sneppen 2002) and
``latmio_und`` (Sporns & Zwi 2004), which are too slow in bctpy for permutation testing.

The swapping loop runs in C (``rewire`` in native/kernels.c, see src/native.py). tests/reference_kernels.py has a
pure-Python version of it that the tests check it against.
"""

import ctypes
from typing import Optional, Tuple

import numpy as np

from . import native

# Cap on random edge-pair draws while looking for two edges with four distinct end points. Such a pair exists
# (callers check it), so this only guards against looping forever on a degenerate input.
MAX_DRAWS = 100_000


# --------------------------------------------------------------------------------------------------------------------
def _rewire(B: np.ndarray, n_rewire: int, max_attempts: int, dist: Optional[np.ndarray], seed: int) -> np.ndarray:
    n = B.shape[0]
    adj = np.ascontiguousarray(B != 0, dtype=np.uint8)
    ei, ej = (np.ascontiguousarray(x, dtype=np.int64) for x in np.nonzero(np.tril(adj)))
    k = ei.size
    if k < 2:
        return adj.astype(float)
    n_iterations = n_rewire * k
    d = None if dist is None else np.ascontiguousarray(dist, dtype=np.int64)
    native.library().rewire(
        n, adj, ei, ej, k, n_iterations, max_attempts, MAX_DRAWS,
        None if d is None else d.ctypes.data_as(ctypes.c_void_p), seed & native.MASK64,
    )
    return adj.astype(float)


def ring_distances(n: int) -> np.ndarray:
    """Distance between positions on a ring of n nodes: the lattice target of latmio_und."""
    idx = np.arange(n)
    diff = np.abs(idx[:, None] - idx[None, :])
    return np.minimum(diff, n - diff)


def random_network(B: np.ndarray, n_rewire: int = 10, seed: int = 0) -> np.ndarray:
    """Random network with the same degree sequence (each edge swapped about ``n_rewire`` times)."""
    n = B.shape[0]
    k = int(np.count_nonzero(np.tril(B)))
    max_attempts = int(round(n * k / (n * (n - 1))))  # as in randmio_und
    return _rewire(B, n_rewire, max_attempts, None, seed)


def lattice_network(B: np.ndarray, n_rewire: int = 10, seed: int = 0) -> np.ndarray:
    """Lattice-like network with the same degree sequence: edges are pushed towards a ring arrangement of the nodes,
    after a random relabelling. Returned in the relabelled node order (clustering does not depend on it)."""
    n = B.shape[0]
    k = int(np.count_nonzero(np.tril(B)))
    perm = np.random.default_rng(seed).permutation(n)
    max_attempts = int(round(n * k / (n * (n - 1) / 2)))  # as in latmio_und
    return _rewire(B[np.ix_(perm, perm)], n_rewire, max_attempts, ring_distances(n), seed + 1)


def null_pair(B: np.ndarray, n_rewire: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    """A random network and a lattice for one null-model draw."""
    return random_network(B, n_rewire, seed), lattice_network(B, n_rewire, seed + 7919)
