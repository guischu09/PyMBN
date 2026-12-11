"""Pure-Python reference implementations of the C kernels in src/native/kernels.c.

They are not used by PyMBN: they exist to check, in tests/test_fast_paths.py, that the C code does exactly what
this readable version does. They mirror the C code operation by operation, so both return identical results for
the same seed. Keep each pair in sync.
"""

import numpy as np

MASK64 = (1 << 64) - 1
LOUVAIN_MAX_PASSES = 1000  # LOUVAIN_MAX_PASSES in kernels.c


class SplitMix64:
    """The random generator of kernels.c, for the Python reference implementations."""

    def __init__(self, seed: int):
        self.state = seed & MASK64

    def next(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)


def rewire_python(n, adj, ei, ej, n_iterations, max_attempts, max_draws, dist, seed) -> int:
    """Edge swapping, modifying ``adj`` (n x n uint8), ``ei`` and ``ej`` in place. Mirrors rewire() in kernels.c."""
    rng = SplitMix64(seed)
    k = len(ei)
    eff = 0
    for _ in range(n_iterations):
        for _ in range(max_attempts + 1):
            found = False
            draws = 0
            while draws < max_draws:
                draws += 1
                e1 = rng.next() % k
                e2 = rng.next() % k
                if e1 == e2:
                    continue
                a, b, c, d = ei[e1], ej[e1], ei[e2], ej[e2]
                if a != c and a != d and b != c and b != d:
                    found = True
                    break
            if not found:
                return eff  # no two edges with distinct end points: no swap is possible

            if rng.next() >> 63:
                ei[e2], ej[e2] = d, c
                c, d = d, c

            if not adj[a, d] and not adj[c, b]:
                if dist is None or dist[a, b] + dist[c, d] >= dist[a, d] + dist[c, b]:
                    adj[a, b] = adj[b, a] = 0
                    adj[c, d] = adj[d, c] = 0
                    adj[a, d] = adj[d, a] = 1
                    adj[c, b] = adj[b, c] = 1
                    ej[e1] = d
                    ej[e2] = b
                    eff += 1
                    break
    return eff


def louvain_python(B: np.ndarray, seed: int) -> np.ndarray:
    """Reference implementation of louvain() in kernels.c; same operations in the same order."""
    rng = SplitMix64(seed)
    n = B.shape[0]
    Bk = np.array(B, dtype=float, copy=True)
    ci = np.arange(n)
    N = n

    q = sum(float(Bk[i, i]) for i in range(N))
    q0 = -np.inf
    while q - q0 > 1e-10:
        Hnm = Bk.copy()
        Mb = np.arange(N)

        flag = True
        passes = 0
        while flag and passes < LOUVAIN_MAX_PASSES:
            passes += 1
            flag = False
            perm = list(range(N))
            for i in range(N - 1, 0, -1):  # Fisher-Yates
                j = rng.next() % (i + 1)
                perm[i], perm[j] = perm[j], perm[i]
            for u in perm:
                ma = Mb[u]
                dQ = Hnm[u, :] - Hnm[u, ma] + Bk[u, u]
                dQ[ma] = 0.0
                mb = int(np.argmax(dQ))  # first maximum, like the strict > in C
                if dQ[mb] > 1e-10:
                    flag = True
                    Hnm[:, mb] += Bk[:, u]
                    Hnm[:, ma] -= Bk[:, u]
                    Mb[u] = mb

        _, Mb = np.unique(Mb, return_inverse=True)  # relabel 0..K-1 in increasing order of the old label
        ci = Mb[ci]
        K = int(Mb.max()) + 1

        Bn = np.zeros((K, K))
        np.add.at(Bn, (Mb[:, None], Mb[None, :]), Bk)  # i-major order, as the C loop
        N = K
        Bk = Bn

        q0 = q
        q = sum(float(Bk[i, i]) for i in range(N))
    return ci
