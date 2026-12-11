"""The GPU build of the MS network (src/gpu.py) must give exactly the CPU network. Skipped without nvcc and a GPU."""

import numpy as np
import pytest

from src import gpu
from src.ms_config import CorrectionType, MSConfig
from src.ms_scheme import ms_group_network


@pytest.fixture
def gpu_enabled(monkeypatch):
    monkeypatch.setenv("PYMBN_GPU", "1")
    if gpu.library() is None:
        pytest.skip("no CUDA compiler or GPU")


@pytest.mark.parametrize("correction", [CorrectionType.FDR_BH, CorrectionType.FDR_BY, CorrectionType.BONFERRONI])
def test_gpu_network_matches_cpu(gpu_enabled, monkeypatch, correction):
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(60, 4))
    x = latent @ rng.normal(size=(4, 20)) + rng.normal(size=(60, 20))  # correlated regions
    setup = MSConfig(n_samples=300, threshold=0.2, correction_type=correction)

    monkeypatch.setenv("PYMBN_GPU", "0")
    cpu = ms_group_network(x, setup, seed=3)
    monkeypatch.setenv("PYMBN_GPU", "1")
    on_gpu = ms_group_network(x, setup, seed=3)

    for a, b in zip(cpu, on_gpu):
        np.testing.assert_allclose(a, b, atol=1e-12)
    assert np.count_nonzero(cpu[0]) > 20  # the comparison is not trivially empty
