"""The optimized code paths must give the same results as the straightforward ones."""

import numpy as np
import pytest
from scipy import stats

from src import native, null_models
from tests import reference_kernels
from src.base_classes import CorrectionType
from src.mbn_statistics import (
    adjust_pvalues,
    multiple_comparison_correction,
    pearson_correlation,
    threshold_correction,
)


class S:
    alpha = 0.05
    threshold = 0.3
    correction_type = CorrectionType.FDR_BH


@pytest.mark.parametrize("method,scipy_method", [(CorrectionType.FDR_BH, "bh"), (CorrectionType.FDR_BY, "by")])
def test_fdr_matches_scipy(method, scipy_method):
    rng = np.random.default_rng(0)
    p = rng.random((50, 91)) ** 3
    p[:, :5] = p[:, [0]]  # ties
    q = adjust_pvalues(p, method)
    for row, qrow in zip(p, q):
        assert np.allclose(qrow, stats.false_discovery_control(row, method=scipy_method), rtol=0, atol=1e-15)


def test_fdr_nan_is_not_significant():
    q = adjust_pvalues(np.array([0.001, np.nan, 0.02]), CorrectionType.FDR_BH)
    assert np.isnan(q[1]) and np.isfinite(q[[0, 2]]).all()


def test_batched_network_pipeline_matches_one_at_a_time():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(30, 12))
    x[:, 1:5] += x[:, [0]]
    samples = np.stack([x[rng.integers(30, size=30)] for _ in range(7)])

    w_b, p_b = pearson_correlation(samples)
    wc_b, pc_b = threshold_correction(*multiple_comparison_correction(w_b, p_b, S), S)
    for k in range(len(samples)):
        w, p = pearson_correlation(samples[k])
        wc, pc = threshold_correction(*multiple_comparison_correction(w, p, S), S)
        assert np.allclose(w, w_b[k], rtol=0, atol=1e-12)
        assert np.allclose(p, p_b[k], rtol=0, atol=1e-12)
        assert np.array_equal(wc != 0, wc_b[k] != 0)
        assert np.allclose(pc, pc_b[k], rtol=0, atol=1e-12)


@pytest.mark.parametrize("correction", list(CorrectionType))
@pytest.mark.parametrize("alpha", [0.05, 0.01, 0.2])
@pytest.mark.parametrize("coupling", [0.0, 0.5, 3.0])  # sparse to nearly complete networks
def test_networks_without_exact_pvalues_are_identical(correction, alpha, coupling):
    class Setup:
        threshold = 0.3

    Setup.alpha, Setup.correction_type = alpha, correction
    rng = np.random.default_rng(int(coupling * 10) + int(alpha * 100))
    x = rng.normal(size=(25, 30))
    x[:, ::2] += coupling * x[:, [0]]
    samples = np.stack([x[rng.integers(25, size=25)] for _ in range(40)])

    exact = threshold_correction(*multiple_comparison_correction(*pearson_correlation(samples), Setup), Setup)
    w, p_fast = pearson_correlation(samples, exact_below=alpha)
    fast = threshold_correction(*multiple_comparison_correction(w, p_fast, Setup), Setup)
    assert np.array_equal(exact[0], fast[0])  # same networks, same weights
    significant = exact[1] < alpha
    assert np.array_equal(exact[1][significant], fast[1][significant])  # same q-values where significant


def test_sample_data_without_exact_pvalues_gives_the_same_networks():
    from src.base_classes import Representative, SamplingType
    from src.ms_scheme import sample_data

    class Setup:
        alpha, theta, threshold, n_samples = 0.05, 0.95, 0.3, 30
        correction_type, random_type = CorrectionType.FDR_BH, SamplingType.BOOTSTRAP
        weights, criteria_representation = "pearson_correlation", Representative.MEAN

    rng = np.random.default_rng(0)
    x = rng.normal(size=(30, 20))
    x[:, :8] += x[:, [0]]
    a = sample_data((x, "g"), Setup, seed=3, progress=False)
    b = sample_data((x, "g"), Setup, seed=3, progress=False, exact_pvalues=False)
    assert np.array_equal(a[0], b[0])  # corrected weights
    assert np.array_equal(a[2], b[2])  # raw weights
    assert np.array_equal(a[4], b[4])  # probability map


def random_graph(n, p, seed):
    rng = np.random.default_rng(seed)
    a = np.triu((rng.random((n, n)) < p).astype(float), 1)
    return a + a.T


def weighted_graph(n, seed, threshold=0.25):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(40, n))
    x[:, ::3] += rng.normal(size=(40, 1))
    W = np.abs(np.corrcoef(x.T))
    np.fill_diagonal(W, 0)
    W[W < threshold] = 0
    return W


def _rewire_both(B, n_rewire, max_attempts, dist, seed):
    """Run the C kernel and the Python reference on the same input; return both results."""
    import ctypes

    adj = np.ascontiguousarray(B != 0, dtype=np.uint8)
    ei, ej = (np.ascontiguousarray(x, dtype=np.int64) for x in np.nonzero(np.tril(adj)))
    k = ei.size
    c = (adj.copy(), ei.copy(), ej.copy())
    p = (adj.copy(), ei.copy(), ej.copy())
    d = None if dist is None else np.ascontiguousarray(dist, dtype=np.int64)
    eff_c = native.library().rewire(
        len(B), *c, k, n_rewire * k, max_attempts, null_models.MAX_DRAWS,
        None if d is None else d.ctypes.data_as(ctypes.c_void_p), seed,
    )
    eff_p = reference_kernels.rewire_python(len(B), *p, n_rewire * k, max_attempts, null_models.MAX_DRAWS, d, seed)
    return (eff_c, *c), (eff_p, *p)


@pytest.mark.parametrize("n,p", [(14, 0.3), (30, 0.1), (60, 0.2)])
@pytest.mark.parametrize("lattice", [False, True])
def test_rewire_c_matches_reference(n, p, lattice):
    B = random_graph(n, p, n)
    dist = null_models.ring_distances(n) if lattice else None
    for seed in (0, 1, 2**63 + 5):
        out_c, out_p = _rewire_both(B, 5, 3, dist, seed)
        assert out_c[0] == out_p[0] > 0  # same number of swaps
        for a, b in zip(out_c[1:], out_p[1:]):
            assert np.array_equal(a, b)


def test_binary_clustering_matches_bct():
    import bct

    from src.mbn_measures import clustering_coef_bin

    for seed in range(5):
        B = random_graph(25, 0.2, seed)
        assert np.allclose(clustering_coef_bin(B), np.nan_to_num(bct.clustering_coef_bu(B)))


@pytest.mark.parametrize("n", [14, 40])
def test_louvain_c_matches_reference(n):
    from src import community

    W = weighted_graph(n, n)
    B = np.ascontiguousarray(community.modularity_matrix(W))
    for seed in range(5):
        ci = np.zeros(n, dtype=np.int64)
        assert native.library().louvain(n, B, ci, seed) == 0
        assert np.array_equal(ci, reference_kernels.louvain_python(B, seed))


def test_louvain_modularity_is_consistent_and_as_good_as_bct():
    import bct

    from src import community

    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 30))
    for g in range(3):
        x[:, g::3] += 1.5 * rng.normal(size=(60, 1))
    W = np.abs(np.corrcoef(x.T))
    np.fill_diagonal(W, 0)
    W[W < 0.3] = 0
    ours = [community.louvain(W, seed=s) for s in range(10)]
    for ci, q in ours:
        assert q == pytest.approx(community.modularity(W, ci))
    best_bct = max(bct.community_louvain(W, seed=s)[1] for s in range(10))
    assert max(q for _, q in ours) >= best_bct - 1e-3


@pytest.mark.parametrize("n,threshold", [(14, 0.25), (40, 0.3), (40, 0.6)])
def test_betweenness_matches_bct(n, threshold):
    import bct

    from src.mbn_measures import betweenness_wei

    W = weighted_graph(n, n, threshold)
    L = np.zeros_like(W)
    L[W > 0] = 1 / W[W > 0]
    expected = bct.betweenness_wei(L)
    assert np.allclose(betweenness_wei(L), expected, rtol=1e-12, atol=1e-12)
    # equal-length paths (all lengths 1) exercise the path counting
    B = (W > 0).astype(float)
    assert np.allclose(betweenness_wei(B), bct.betweenness_wei(B), rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n,p", [(14, 0.3), (40, 0.1), (40, 0.5), (90, 0.2)])
def test_binary_local_efficiency_matches_bct(n, p):
    import bct

    from src.mbn_measures import local_efficiency_bin_nodes

    B = random_graph(n, p, n)
    expected = np.nan_to_num(np.ravel(bct.efficiency_bin(B, local=True)))
    assert np.allclose(local_efficiency_bin_nodes(B), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("n,threshold", [(14, 0.25), (40, 0.3), (40, 0.6)])
def test_weighted_local_efficiency_matches_bct(n, threshold):
    import bct

    from src.mbn_measures import local_efficiency_wei_nodes

    W = weighted_graph(n, n + 1, threshold)
    expected = np.nan_to_num(np.ravel(bct.efficiency_wei(W, local=True)))
    assert np.allclose(local_efficiency_wei_nodes(W), expected, rtol=1e-10, atol=1e-12)


def test_null_models_preserve_degrees():
    B = random_graph(40, 0.15, 0)
    R = null_models.random_network(B, 10, 1)
    L = null_models.lattice_network(B, 10, 1)
    assert np.array_equal(R.sum(0), B.sum(0))
    assert np.array_equal(np.sort(L.sum(0)), np.sort(B.sum(0)))  # lattice comes back relabelled
    for G in (R, L):
        assert np.allclose(G, G.T) and not G.diagonal().any() and set(np.unique(G)) <= {0.0, 1.0}
    assert (R != B).any()


def test_null_models_on_unswappable_graph_return_quickly():
    star = np.zeros((6, 6))
    star[0, 1:] = star[1:, 0] = 1
    assert np.array_equal(null_models.random_network(star, 10, 1), star)


def test_missing_compiler_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("CC", str(tmp_path / "no-such-compiler"))
    monkeypatch.setenv("PYMBN_CACHE_DIR", str(tmp_path))  # nothing cached: forces a build
    native.reset()
    try:
        with pytest.raises(native.NativeBuildError, match="C compiler is required"):
            native.library()
    finally:
        native.reset()
