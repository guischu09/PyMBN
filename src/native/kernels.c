/*
 * Native kernels for the graph analysis. Compiled on first use by src/native.py (a C compiler is required).
 *
 * Each function is checked against a reference implementation in tests/test_fast_paths.py. Keep each pair in sync:
 *
 *   rewire()                <->  tests/reference_kernels.py:rewire_python      (identical results for a seed)
 *   louvain()               <->  tests/reference_kernels.py:louvain_python     (identical results for a seed)
 *   betweenness_wei()       <->  bct.betweenness_wei (bctpy)                   (equal to rounding)
 *   local_efficiency_bin()  <->  bct.efficiency_bin(local=True) (bctpy)        (equal to rounding)
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* splitmix64: small, fast, and trivially reproducible in Python (tests/reference_kernels.py:SplitMix64). */
static uint64_t next_random(uint64_t *state) {
    uint64_t z = (*state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

/* ------------------------------------------------------------------------------------------------------------------
 * Degree-preserving edge swapping for undirected binary graphs (Maslov & Sneppen 2002), and its lattice variant
 * (Sporns & Zwi 2004), as in the Brain Connectivity Toolbox's randmio_und / latmio_und.
 *
 * adj:  n*n row-major 0/1 adjacency, modified in place.
 * ei, ej: the k edges (ei[e], ej[e]), modified in place.
 * dist: n*n lattice distances, or NULL for plain randomization.
 * Returns the number of successful swaps.
 * ---------------------------------------------------------------------------------------------------------------- */
int64_t rewire(int64_t n, uint8_t *adj, int64_t *ei, int64_t *ej, int64_t k, int64_t n_iterations,
               int64_t max_attempts, int64_t max_draws, const int64_t *dist, uint64_t seed) {
    uint64_t state = seed;
    int64_t eff = 0;

    for (int64_t it = 0; it < n_iterations; it++) {
        for (int64_t att = 0; att <= max_attempts; att++) {
            int64_t e1 = 0, e2 = 0, a = 0, b = 0, c = 0, d = 0;
            int64_t draws = 0;
            int found = 0;
            while (draws < max_draws) {
                draws++;
                e1 = (int64_t)(next_random(&state) % (uint64_t)k);
                e2 = (int64_t)(next_random(&state) % (uint64_t)k);
                if (e1 == e2) continue;
                a = ei[e1]; b = ej[e1]; c = ei[e2]; d = ej[e2];
                if (a != c && a != d && b != c && b != d) { found = 1; break; }
            }
            if (!found) return eff; /* no two edges with distinct end points: no swap is possible */

            if (next_random(&state) >> 63) { /* flip edge c-d half of the time, to explore all rewirings */
                ei[e2] = d; ej[e2] = c;
                int64_t t = c; c = d; d = t;
            }

            if (!adj[a * n + d] && !adj[c * n + b]) {
                if (!dist || dist[a * n + b] + dist[c * n + d] >= dist[a * n + d] + dist[c * n + b]) {
                    adj[a * n + b] = adj[b * n + a] = 0;
                    adj[c * n + d] = adj[d * n + c] = 0;
                    adj[a * n + d] = adj[d * n + a] = 1;
                    adj[c * n + b] = adj[b * n + c] = 1;
                    ej[e1] = d;
                    ej[e2] = b;
                    eff++;
                    break;
                }
            }
        }
    }
    return eff;
}

/* ------------------------------------------------------------------------------------------------------------------
 * Louvain community detection (Blondel et al. 2008) on a dense modularity matrix, as in the Brain Connectivity
 * Toolbox's community_louvain: repeated passes of single-node moves to the module with the largest gain, then
 * aggregation of modules into nodes, until modularity stops increasing.
 *
 * B:  n*n row-major modularity matrix (W - gamma s s' / sum(W)), not modified.
 * ci: output, module of every node, labelled 0..K-1.
 * Returns 0, or -1 if memory could not be allocated.
 * ---------------------------------------------------------------------------------------------------------------- */
#define LOUVAIN_MAX_PASSES 1000

int64_t louvain(int64_t n, const double *B, int64_t *ci, uint64_t seed) {
    uint64_t state = seed;
    double *Bk = malloc(sizeof(double) * n * n);
    double *Bn = malloc(sizeof(double) * n * n);
    double *Hnm = malloc(sizeof(double) * n * n);
    double *dQ = malloc(sizeof(double) * n);
    int64_t *Mb = malloc(sizeof(int64_t) * n);
    int64_t *perm = malloc(sizeof(int64_t) * n);
    int64_t *label = malloc(sizeof(int64_t) * n);
    if (!Bk || !Bn || !Hnm || !dQ || !Mb || !perm || !label) {
        free(Bk); free(Bn); free(Hnm); free(dQ); free(Mb); free(perm); free(label);
        return -1;
    }

    int64_t N = n;
    memcpy(Bk, B, sizeof(double) * n * n);
    for (int64_t i = 0; i < n; i++) ci[i] = i;

    double q = 0.0;
    for (int64_t i = 0; i < N; i++) q += Bk[i * N + i];
    double q0 = -1.0 / 0.0;

    while (q - q0 > 1e-10) {
        /* Every (super)node starts in its own module. */
        memcpy(Hnm, Bk, sizeof(double) * N * N);
        for (int64_t i = 0; i < N; i++) Mb[i] = i;

        int flag = 1;
        for (int64_t pass = 0; flag && pass < LOUVAIN_MAX_PASSES; pass++) {
            flag = 0;
            for (int64_t i = 0; i < N; i++) perm[i] = i;
            for (int64_t i = N - 1; i > 0; i--) { /* Fisher-Yates */
                int64_t j = (int64_t)(next_random(&state) % (uint64_t)(i + 1));
                int64_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
            }
            for (int64_t p = 0; p < N; p++) {
                int64_t u = perm[p];
                int64_t ma = Mb[u];
                for (int64_t c = 0; c < N; c++) dQ[c] = Hnm[u * N + c] - Hnm[u * N + ma] + Bk[u * N + u];
                dQ[ma] = 0.0;
                int64_t mb = 0;
                for (int64_t c = 1; c < N; c++)
                    if (dQ[c] > dQ[mb]) mb = c;
                if (dQ[mb] > 1e-10) {
                    flag = 1;
                    for (int64_t j = 0; j < N; j++) {
                        Hnm[j * N + mb] += Bk[j * N + u];
                        Hnm[j * N + ma] -= Bk[j * N + u];
                    }
                    Mb[u] = mb;
                }
            }
        }

        /* Relabel the modules 0..K-1 in increasing order of their current label. */
        for (int64_t i = 0; i < N; i++) label[i] = -1;
        for (int64_t i = 0; i < N; i++) label[Mb[i]] = 0;
        int64_t K = 0;
        for (int64_t i = 0; i < N; i++)
            if (label[i] == 0) label[i] = K++;
        for (int64_t i = 0; i < N; i++) Mb[i] = label[Mb[i]];
        for (int64_t i = 0; i < n; i++) ci[i] = Mb[ci[i]];

        /* Aggregate: modules become the nodes of the next level. */
        for (int64_t i = 0; i < K * K; i++) Bn[i] = 0.0;
        for (int64_t i = 0; i < N; i++)
            for (int64_t j = 0; j < N; j++) Bn[Mb[i] * K + Mb[j]] += Bk[i * N + j];
        N = K;
        memcpy(Bk, Bn, sizeof(double) * N * N);

        q0 = q;
        q = 0.0;
        for (int64_t i = 0; i < N; i++) q += Bk[i * N + i];
    }

    free(Bk); free(Bn); free(Hnm); free(dQ); free(Mb); free(perm); free(label);
    return 0;
}

/* ------------------------------------------------------------------------------------------------------------------
 * Weighted betweenness centrality (Brandes 2001), a translation of the Brain Connectivity Toolbox's betweenness_wei
 * (bctpy), which is the reference: same Dijkstra (nodes at equal distance are settled together, in increasing index
 * order), same accumulation order, so the results agree to rounding.
 *
 * L:  n*n row-major connection lengths (0 = no connection).
 * BC: output, unnormalized betweenness of every node.
 * Returns 0, or -1 if memory could not be allocated.
 * ---------------------------------------------------------------------------------------------------------------- */
int64_t betweenness_wei(int64_t n, const double *L, double *BC) {
    double *D = malloc(sizeof(double) * n);
    double *NP = malloc(sizeof(double) * n);
    double *DP = malloc(sizeof(double) * n);
    uint8_t *P = malloc(sizeof(uint8_t) * n * n);     /* P[w*n+v]: v is a predecessor of w */
    uint8_t *S = malloc(sizeof(uint8_t) * n);         /* 1 while the distance is temporary */
    uint8_t *removed = malloc(sizeof(uint8_t) * n);   /* column removed from G1 */
    int64_t *Q = malloc(sizeof(int64_t) * n);
    int64_t *V = malloc(sizeof(int64_t) * n);
    if (!D || !NP || !DP || !P || !S || !removed || !Q || !V) {
        free(D); free(NP); free(DP); free(P); free(S); free(removed); free(Q); free(V);
        return -1;
    }
    const double inf = 1.0 / 0.0;
    for (int64_t i = 0; i < n; i++) BC[i] = 0.0;

    for (int64_t u = 0; u < n; u++) {
        for (int64_t i = 0; i < n; i++) {
            D[i] = inf; NP[i] = 0.0; S[i] = 1; removed[i] = 0; Q[i] = 0;
        }
        memset(P, 0, sizeof(uint8_t) * n * n);
        D[u] = 0.0;
        NP[u] = 1.0;
        int64_t q = n - 1;
        int64_t nV = 1;
        V[0] = u;

        for (;;) {
            for (int64_t a = 0; a < nV; a++) { S[V[a]] = 0; removed[V[a]] = 1; }
            for (int64_t a = 0; a < nV; a++) {
                int64_t v = V[a];
                Q[q--] = v;
                for (int64_t w = 0; w < n; w++) {
                    double len = L[v * n + w];
                    if (len == 0.0 || removed[w]) continue;
                    double Duw = D[v] + len;
                    if (Duw < D[w]) {
                        D[w] = Duw;
                        NP[w] = NP[v];
                        memset(P + w * n, 0, sizeof(uint8_t) * n);
                        P[w * n + v] = 1;
                    } else if (Duw == D[w]) {
                        NP[w] += NP[v];
                        P[w * n + v] = 1;
                    }
                }
            }
            double minD = inf;
            int any_temporary = 0;
            for (int64_t i = 0; i < n; i++)
                if (S[i]) { any_temporary = 1; if (D[i] < minD) minD = D[i]; }
            if (!any_temporary) break; /* all nodes reached */
            if (minD == inf) {         /* some nodes cannot be reached: they go first in line */
                int64_t slot = 0;
                for (int64_t i = 0; i < n && slot <= q; i++)
                    if (D[i] == inf) Q[slot++] = i;
                break;
            }
            nV = 0;
            for (int64_t i = 0; i < n; i++)
                if (D[i] == minD) V[nV++] = i;
        }

        for (int64_t i = 0; i < n; i++) DP[i] = 0.0;
        for (int64_t a = 0; a < n - 1; a++) {
            int64_t w = Q[a];
            BC[w] += DP[w];
            for (int64_t v = 0; v < n; v++)
                if (P[w * n + v]) DP[v] += (1.0 + DP[w]) * NP[v] / NP[w];
        }
    }

    free(D); free(NP); free(DP); free(P); free(S); free(removed); free(Q); free(V);
    return 0;
}

/* ------------------------------------------------------------------------------------------------------------------
 * Binary local efficiency (Latora & Marchiori 2001) of every node, as the Brain Connectivity Toolbox's
 * efficiency_bin(local=True) (bctpy), which is the reference: the global efficiency of the subgraph of the node's
 * neighbours, sum over ordered pairs of 1/d divided by k(k-1); 0 for nodes with fewer than two neighbours.
 *
 * A: n*n row-major symmetric 0/1 adjacency.  E: output.  Returns 0, or -1 if memory could not be allocated.
 * ---------------------------------------------------------------------------------------------------------------- */
int64_t local_efficiency_bin(int64_t n, const uint8_t *A, double *E) {
    int64_t *nb = malloc(sizeof(int64_t) * n);    /* neighbours of u */
    int64_t *pos = malloc(sizeof(int64_t) * n);   /* index of a node among them, -1 if not a neighbour */
    int64_t *dist = malloc(sizeof(int64_t) * n);  /* BFS distance, indexed by neighbour position */
    int64_t *queue = malloc(sizeof(int64_t) * n);
    if (!nb || !pos || !dist || !queue) {
        free(nb); free(pos); free(dist); free(queue);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) pos[i] = -1;

    for (int64_t u = 0; u < n; u++) {
        int64_t k = 0;
        for (int64_t v = 0; v < n; v++)
            if (A[u * n + v] && v != u) { pos[v] = k; nb[k++] = v; }
        E[u] = 0.0;
        if (k >= 2) {
            double total = 0.0;
            for (int64_t s = 0; s < k; s++) {
                for (int64_t i = 0; i < k; i++) dist[i] = -1;
                dist[s] = 0;
                int64_t head = 0, tail = 0;
                queue[tail++] = s;
                while (head < tail) {
                    int64_t a = queue[head++];
                    for (int64_t b = 0; b < k; b++) {
                        if (dist[b] < 0 && A[nb[a] * n + nb[b]]) {
                            dist[b] = dist[a] + 1;
                            queue[tail++] = b;
                        }
                    }
                }
                for (int64_t i = 0; i < k; i++)
                    if (i != s && dist[i] > 0) total += 1.0 / (double)dist[i];
            }
            E[u] = total / (double)(k * (k - 1));
        }
        for (int64_t i = 0; i < k; i++) pos[nb[i]] = -1;
    }
    free(nb); free(pos); free(dist); free(queue);
    return 0;
}
