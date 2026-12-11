// CUDA kernel of the MS scheme build (src/gpu.py compiles it with nvcc on first use).
//
// One group's network from `K` bootstrap samples, the same computation as ms_scheme.ms_group_network on the CPU:
// for every sample (one thread block each) the Pearson correlation of the resampled subjects, the two-sided t-test
// p-values, the multiple-comparison correction and the |r| threshold, accumulating how many samples keep each edge
// (the probability map). The representative sample ("mean" criterion) is then the one closest to the mean raw
// correlation matrix. Everything is double precision, so the edges agree with the numpy code.
//
// Like the CPU code (pearson_correlation with exact_below), p-values that cannot be significant are reported as 1:
// they are only ranked behind every significant one.

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#define THREADS 512
#define TS 16        // subjects per shared-memory tile
#define MAXACC 16    // edges per thread: n(n-1)/2 <= THREADS * MAXACC
#define MAXN 128     // regions

enum { BH = 0, BY = 1, BONFERRONI = 2 };

// --------------------------------------------------------------------------------------------------------------------
// Regularized incomplete beta function (continued fraction, Numerical Recipes 6.4), for the Student t distribution
// --------------------------------------------------------------------------------------------------------------------
static __device__ double betacf(double a, double b, double x) {
    const double tiny = 1e-300, eps = 1e-16;
    double qab = a + b, qap = a + 1.0, qam = a - 1.0;
    double c = 1.0, d = 1.0 - qab * x / qap;
    if (fabs(d) < tiny) d = tiny;
    d = 1.0 / d;
    double h = d;
    for (int m = 1; m <= 1000; m++) {
        int m2 = 2 * m;
        double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d; if (fabs(d) < tiny) d = tiny;
        c = 1.0 + aa / c; if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d; if (fabs(d) < tiny) d = tiny;
        c = 1.0 + aa / c; if (fabs(c) < tiny) c = tiny;
        d = 1.0 / d;
        double del = d * c;
        h *= del;
        if (fabs(del - 1.0) < eps) break;
    }
    return h;
}

// I_x(a, b) with y = 1 - x passed too, so that neither is computed by a cancelling subtraction.
static __device__ double ibeta(double a, double b, double x, double y) {
    if (x <= 0.0) return 0.0;
    if (y <= 0.0) return 1.0;
    double lbt = lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(y);
    double bt = exp(lbt);
    if (x < (a + 1.0) / (a + b + 2.0)) return bt * betacf(a, b, x) / a;
    return 1.0 - bt * betacf(b, a, y) / b;
}

// Two-sided p-value of a t statistic with df degrees of freedom: 2 * stdtr(df, -|t|) = I_{df/(df+t^2)}(df/2, 1/2).
static __device__ double t_pvalue(double df, double abs_t) {
    if (isinf(abs_t)) return 0.0;
    double t2 = abs_t * abs_t;
    return ibeta(0.5 * df, 0.5, df / (df + t2), t2 / (df + t2));
}

// --------------------------------------------------------------------------------------------------------------------
// One block per bootstrap sample
// --------------------------------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(THREADS) sample_kernel(int S, int n, int F, const double *x, const int32_t *rows, const uint32_t *pairs,
                              double alpha, double t_cut, int method, double by_c, double thr, int32_t *counts,
                              double *raw, int *nan_flag) {
    extern __shared__ double dyn[];  // tile of standardized data, then the sorted candidate p-values
    __shared__ double mean[MAXN], sd[MAXN], red[THREADS];
    __shared__ int cand_count;

    const int tid = threadIdx.x;
    const int32_t *rw = rows + (size_t)blockIdx.x * S;

    // Column means and standard deviations (ddof = 1) of the resampled data.
    if (tid < n) {
        double s = 0.0;
        for (int i = 0; i < S; i++) s += x[(size_t)rw[i] * n + tid];
        double m = s / S, ss = 0.0;
        for (int i = 0; i < S; i++) {
            double d = x[(size_t)rw[i] * n + tid] - m;
            ss += d * d;
        }
        mean[tid] = m;
        sd[tid] = sqrt(ss / (S - 1));
    }
    __syncthreads();

    // Correlation of every pair: thread `tid` handles the edges tid, tid + THREADS, ...
    uint32_t pk[MAXACC];
    double acc[MAXACC];
#pragma unroll
    for (int a = 0; a < MAXACC; a++) {
        int f = tid + a * THREADS;
        pk[a] = f < F ? pairs[f] : 0u;
        acc[a] = 0.0;
    }
    for (int s0 = 0; s0 < S; s0 += TS) {
        int ts = min(TS, S - s0);
        for (int e = tid; e < ts * n; e += THREADS) {
            int s = e / n, c = e - s * n;
            dyn[e] = (x[(size_t)rw[s0 + s] * n + c] - mean[c]) / sd[c];
        }
        __syncthreads();
        for (int s = 0; s < ts; s++) {
            const double *row = dyn + s * n;
#pragma unroll
            for (int a = 0; a < MAXACC; a++) acc[a] += row[pk[a] >> 16] * row[pk[a] & 0xffffu];
        }
        __syncthreads();
    }

    // Correlations, t statistics and p-values.
    const double df = (double)(S - 2);
    double p[MAXACC];  // acc[] now holds the correlations
#pragma unroll
    for (int a = 0; a < MAXACC; a++) {
        int f = tid + a * THREADS;
        p[a] = 1.0;
        if (f >= F) { acc[a] = 0.0; continue; }
        double v = acc[a] / (S - 1);
        v = fmin(fmax(v, -1.0), 1.0);
        acc[a] = v;
        raw[(size_t)blockIdx.x * F + f] = v;
        double t = v * sqrt(df / (1.0 - v * v));
        double at = fabs(t);
        if (!(at == at)) {
            *nan_flag = 1;  // constant region: the CPU path handles it
            p[a] = 1.0;
        } else if (!(at < t_cut)) {
            p[a] = t_pvalue(df, at);
        }
    }

    // Significant edges after the correction (q < alpha): p <= p_star, or p * m < alpha for Bonferroni.
    double p_star = -1.0;
    if (method != BONFERRONI) {
        // Benjamini-Hochberg(-Yekutieli): with the p-values sorted, the q-value of rank i is the smallest
        // p_(k) * m / k over k >= i, so an edge is significant exactly when p <= p_(k*), k* being the largest rank
        // with p_(k) * m / k < alpha. Only p-values below alpha can qualify (m / k >= 1), so only those are sorted.
        if (tid == 0) cand_count = 0;
        __syncthreads();
#pragma unroll
        for (int a = 0; a < MAXACC; a++) {
            int f = tid + a * THREADS;
            if (f < F && p[a] < alpha) dyn[atomicAdd(&cand_count, 1)] = p[a];
        }
        __syncthreads();
        const int c = cand_count;
        int size = 2;
        while (size < c) size <<= 1;
        for (int i = c + tid; i < size; i += THREADS) dyn[i] = INFINITY;
        __syncthreads();
        for (int k = 2; k <= size; k <<= 1) {  // bitonic sort, ascending
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < size; i += THREADS) {
                    int ixj = i ^ j;
                    if (ixj > i) {
                        double u = dyn[i], v = dyn[ixj];
                        bool up = (i & k) == 0;
                        if ((u > v) == up) {
                            dyn[i] = v;
                            dyn[ixj] = u;
                        }
                    }
                }
                __syncthreads();
            }
        }
        double best = -1.0;
        for (int i = tid; i < c; i += THREADS) {
            double q = dyn[i] * ((double)F / (double)(i + 1));
            if (method == BY) q *= by_c;
            if (q < alpha && dyn[i] > best) best = dyn[i];
        }
        red[tid] = best;
        __syncthreads();
        for (int w = THREADS >> 1; w > 0; w >>= 1) {
            if (tid < w && red[tid + w] > red[tid]) red[tid] = red[tid + w];
            __syncthreads();
        }
        p_star = red[0];
    }

    // Edges that stay in the network (|r| threshold) vote in the probability map.
#pragma unroll
    for (int a = 0; a < MAXACC; a++) {
        int f = tid + a * THREADS;
        if (f >= F) continue;
        bool sig = method == BONFERRONI ? fmin(p[a] * F, 1.0) < alpha : (p_star >= 0.0 && p[a] <= p_star);
        if (sig && fabs(acc[a]) >= thr && acc[a] != 0.0) atomicAdd(&counts[f], 1);
    }
}

// --------------------------------------------------------------------------------------------------------------------
// Representative sample: the one closest (Frobenius) to the mean raw correlation matrix
// --------------------------------------------------------------------------------------------------------------------
__global__ void center_kernel(int K, int F, const double *raw, double *center) {
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;
    double s = 0.0;
    for (int k = 0; k < K; k++) s += raw[(size_t)k * F + f];
    center[f] = s / K;
}

__global__ void distance_kernel(int F, const double *raw, const double *center, double *dist) {
    __shared__ double red[THREADS];
    const double *row = raw + (size_t)blockIdx.x * F;
    double s = 0.0;
    for (int f = threadIdx.x; f < F; f += THREADS) {
        double d = row[f] - center[f];
        s += d * d;
    }
    red[threadIdx.x] = s;
    __syncthreads();
    for (int w = THREADS >> 1; w > 0; w >>= 1) {
        if (threadIdx.x < w) red[threadIdx.x] += red[threadIdx.x + w];
        __syncthreads();
    }
    if (threadIdx.x == 0) dist[blockIdx.x] = red[0];
}

#define CHECK(call)                                  \
    do {                                             \
        cudaError_t e_ = (call);                     \
        if (e_ != cudaSuccess) { err = (int)e_; goto done; } \
    } while (0)

extern "C" {

// Returns 0 on success, -1 if the problem is outside what the kernel supports, a CUDA error code otherwise.
//   x: (S, n) data; rows: (K, S) resampled subject indices; counts_out: (n(n-1)/2) samples keeping each edge
//   (upper triangle, row-major); rep_out: index of the representative sample (mean criterion), or NULL;
//   raw_out: (K, n(n-1)/2) raw correlations, or NULL; nan_out: set to 1 if a correlation was undefined.
//   method: 0 BH, 1 BY, 2 Bonferroni; by_c: sum of 1/i for BY.
int ms_gpu_build(int S, int n, const double *x, int K, const int32_t *rows, double alpha, double t_cut, int method,
                 double by_c, double thr, int32_t *counts_out, int32_t *rep_out, double *raw_out, int32_t *nan_out) {
    const int F = n * (n - 1) / 2;
    if (n < 3 || n > MAXN || F > THREADS * MAXACC || S < 4 || K < 1) return -1;

    int err = 0;
    double *d_x = NULL, *d_raw = NULL, *d_center = NULL, *d_dist = NULL;
    int32_t *d_rows = NULL, *d_counts = NULL, *d_nan = NULL;
    uint32_t *d_pairs = NULL;
    uint32_t *pairs = new uint32_t[F];
    double *dist = new double[K];
    int f = 0;
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++) pairs[f++] = ((uint32_t)i << 16) | (uint32_t)j;

    int sort_size = 2;
    while (sort_size < F) sort_size <<= 1;
    size_t smem = sizeof(double) * (size_t)(TS * n > sort_size ? TS * n : sort_size);

    CHECK(cudaMalloc(&d_x, sizeof(double) * (size_t)S * n));
    CHECK(cudaMalloc(&d_rows, sizeof(int32_t) * (size_t)K * S));
    CHECK(cudaMalloc(&d_pairs, sizeof(uint32_t) * F));
    CHECK(cudaMalloc(&d_counts, sizeof(int32_t) * F));
    CHECK(cudaMalloc(&d_nan, sizeof(int32_t)));
    CHECK(cudaMalloc(&d_raw, sizeof(double) * (size_t)K * F));
    CHECK(cudaMemcpy(d_x, x, sizeof(double) * (size_t)S * n, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_rows, rows, sizeof(int32_t) * (size_t)K * S, cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_pairs, pairs, sizeof(uint32_t) * F, cudaMemcpyHostToDevice));
    CHECK(cudaMemset(d_counts, 0, sizeof(int32_t) * F));
    CHECK(cudaMemset(d_nan, 0, sizeof(int32_t)));

    CHECK(cudaFuncSetAttribute(sample_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    sample_kernel<<<K, THREADS, smem>>>(S, n, F, d_x, d_rows, d_pairs, alpha, t_cut, method, by_c, thr, d_counts, d_raw,
                                        d_nan);
    CHECK(cudaGetLastError());

    if (rep_out) {
        CHECK(cudaMalloc(&d_center, sizeof(double) * F));
        CHECK(cudaMalloc(&d_dist, sizeof(double) * K));
        center_kernel<<<(F + THREADS - 1) / THREADS, THREADS>>>(K, F, d_raw, d_center);
        distance_kernel<<<K, THREADS>>>(F, d_raw, d_center, d_dist);
        CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(dist, d_dist, sizeof(double) * K, cudaMemcpyDeviceToHost));
        int best = 0;
        for (int k = 1; k < K; k++)
            if (dist[k] < dist[best]) best = k;
        *rep_out = best;
    }
    CHECK(cudaMemcpy(counts_out, d_counts, sizeof(int32_t) * F, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(nan_out, d_nan, sizeof(int32_t), cudaMemcpyDeviceToHost));
    if (raw_out) CHECK(cudaMemcpy(raw_out, d_raw, sizeof(double) * (size_t)K * F, cudaMemcpyDeviceToHost));

done:
    cudaFree(d_x); cudaFree(d_rows); cudaFree(d_pairs); cudaFree(d_counts); cudaFree(d_nan); cudaFree(d_raw);
    cudaFree(d_center); cudaFree(d_dist);
    delete[] pairs;
    delete[] dist;
    return err;
}

}  // extern "C"
