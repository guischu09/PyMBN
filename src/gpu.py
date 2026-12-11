"""Optional GPU build of the MS scheme networks (CUDA kernel in ``native/kernels.cu``).

The kernel is compiled with ``nvcc`` the first time it is needed and cached next to the C kernels (see native.py).
There is no Python dependency: only the CUDA compiler (``micromamba install -c nvidia -c conda-forge cuda-nvcc``) and an
NVIDIA driver. Without them :func:`available` is False and PyMBN builds the networks on the CPU as always.

The GPU is used when the environment variable ``PYMBN_GPU`` is ``1`` (``python main.py run --gpu`` sets it).
"""

import ctypes
import hashlib
import logging
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Optional, Tuple

import numpy as np
from scipy import special

from .ms_config import CorrectionType, MSConfig, Representative, SamplingType, WeightType
from .native import _cache_dir

logger = logging.getLogger(__name__)

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "kernels.cu")
MAX_REGIONS = 128

_lib: Optional[ctypes.CDLL] = None
_unavailable: Optional[str] = None  # why the GPU cannot be used, once known
_METHODS = {CorrectionType.FDR_BH: 0, CorrectionType.FDR_BY: 1, CorrectionType.BONFERRONI: 2}


def requested() -> bool:
    return os.environ.get("PYMBN_GPU", "0").lower() in ("1", "true", "yes", "on")


def _find_nvcc() -> Optional[str]:
    candidates = [
        shutil.which("nvcc"),
        os.path.join(sys.prefix, "bin", "nvcc"),  # the conda/micromamba environment running Python
        os.path.join(os.environ.get("CUDA_HOME", ""), "bin", "nvcc"),
        "/usr/local/cuda/bin/nvcc",
    ]
    return next((c for c in candidates if c and os.path.exists(c)), None)


def _compile(nvcc: str, target: str) -> None:
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=os.path.dirname(target))
    os.close(fd)
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(nvcc) + os.pathsep + env.get("PATH", "")  # nvcc's host compiler (conda: gcc)
    try:
        # No --use_fast_math: the edges must agree with the numpy code.
        subprocess.run(
            [nvcc, "-O3", "-arch=native", "-shared", "-Xcompiler", "-fPIC", "-o", tmp, SOURCE],
            check=True, capture_output=True, text=True, env=env,
        )
        os.replace(tmp, target)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"nvcc failed: {e.stderr.strip()}") from e
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _load() -> ctypes.CDLL:
    nvcc = _find_nvcc()
    if nvcc is None:
        raise RuntimeError("nvcc not found (micromamba install -c nvidia -c conda-forge cuda-nvcc)")
    with open(SOURCE, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:16]
    target = os.path.join(_cache_dir(), f"gpu-{digest}-{platform.machine()}.so")
    if os.path.exists(target):
        logger.debug(f"CUDA kernel loaded from the cache: {target}")
    else:
        logger.info(
            f"Compiling the CUDA kernel with {nvcc} (first use, or the source changed; takes a few seconds and is "
            f"cached in {os.path.dirname(target)})"
        )
        start = time.perf_counter()
        _compile(nvcc, target)
        logger.info(f"CUDA kernel compiled in {time.perf_counter() - start:.0f} s: {target}")
    lib = ctypes.CDLL(target)
    ptr = np.ctypeslib.ndpointer
    lib.ms_gpu_build.restype = ctypes.c_int
    lib.ms_gpu_build.argtypes = [
        ctypes.c_int, ctypes.c_int, ptr(np.float64, flags="C_CONTIGUOUS"),  # S, n, x
        ctypes.c_int, ptr(np.int32, flags="C_CONTIGUOUS"),  # K, rows
        ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_double,  # alpha, t_cut, method, by_c, thr
        ptr(np.int32, flags="C_CONTIGUOUS"), ctypes.c_void_p, ctypes.c_void_p, ptr(np.int32, flags="C_CONTIGUOUS"),
    ]
    return lib


def library() -> Optional[ctypes.CDLL]:
    """The compiled kernel, or None (with the reason logged once) if the GPU cannot be used."""
    global _lib, _unavailable
    if _lib is not None:
        return _lib
    if _unavailable is not None:
        return None
    try:
        _lib = _load()
    except Exception as e:
        _unavailable = str(e)
        logger.warning(f"GPU unavailable, using the CPU: {e}")
    return _lib


def describe() -> str:
    """One line for the run log: the GPU, the compiler and where the compiled kernel is cached."""
    nvcc = _find_nvcc()
    try:
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip().splitlines()[0]
    except Exception:
        gpu = "unknown GPU (nvidia-smi not available)"
    return (
        f"GPU: {gpu}; nvcc: {nvcc}; kernel: {SOURCE}; cache: {_cache_dir()}. "
        "The MS networks of every bootstrap and permutation are built on the GPU (float64, same result as the CPU); "
        "the graph measures stay on the CPU workers."
    )


def available() -> bool:
    return requested() and library() is not None


def supports(setup: MSConfig, n_regions: int) -> bool:
    return (
        setup.random_type == SamplingType.BOOTSTRAP
        and setup.weights == WeightType.PEARSON
        and setup.correction_type in _METHODS
        and 3 <= n_regions <= MAX_REGIONS
    )


def ms_build(
    x: np.ndarray, rows: np.ndarray, setup: MSConfig, want_raw: bool = False
) -> Optional[Tuple[np.ndarray, int, Optional[np.ndarray]]]:
    """Probability map, representative sample index and (optionally) the raw correlations of the K samples.

    ``rows`` is (K, subjects): the subjects of every bootstrap sample. Returns None when the GPU cannot do it (or a
    correlation is undefined), in which case the caller uses the CPU. With ``want_raw`` (criteria other than "mean")
    the raw upper triangles are returned as (n_edges, K), as ms_group_network keeps them, and the index is not set.
    """
    lib = library()
    if lib is None:
        return None
    x = np.ascontiguousarray(x, dtype=np.float64)
    rows = np.ascontiguousarray(rows, dtype=np.int32)
    n_subjects, n = x.shape
    k = rows.shape[0]
    n_edges = n * (n - 1) // 2
    # |t| at which p = 2 * alpha: smaller |t| cannot be significant (same cut as pearson_correlation's exact_below)
    t_cut = float(-special.stdtrit(n_subjects - 2, min(1.0, 2 * setup.alpha) / 2))
    by_c = float(np.sum(1 / np.arange(1, n_edges + 1)))

    counts = np.zeros(n_edges, dtype=np.int32)
    nan_flag = np.zeros(1, dtype=np.int32)
    rep = np.zeros(1, dtype=np.int32)
    raw = np.empty((k, n_edges)) if want_raw else None
    status = lib.ms_gpu_build(
        n_subjects, n, x, k, rows, float(setup.alpha), t_cut, _METHODS[setup.correction_type], by_c,
        float(setup.threshold), counts,
        None if want_raw else rep.ctypes.data_as(ctypes.c_void_p),
        raw.ctypes.data_as(ctypes.c_void_p) if want_raw else None,
        nan_flag,
    )
    if status != 0 or nan_flag[0]:
        logger.warning(f"GPU build not used (status {status}, undefined correlations: {bool(nan_flag[0])})")
        return None
    prob = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    prob[iu] = counts / k
    prob = prob + prob.T
    np.fill_diagonal(prob, 1.0)
    return prob, int(rep[0]), None if raw is None else raw.T
