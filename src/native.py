"""Native (C) kernels, compiled on first use.

``native/kernels.c`` is compiled with the system C compiler the first time a kernel is needed and cached in
``~/.cache/pymbn`` (or ``$PYMBN_CACHE_DIR``), keyed by a hash of the source, so installing PyMBN needs no build
step and editing the C file triggers a rebuild. A C compiler (cc, gcc or clang; or ``$CC``) is required: without
one, :func:`library` raises :class:`NativeBuildError`.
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
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native", "kernels.c")
MASK64 = (1 << 64) - 1

_lib: Optional[ctypes.CDLL] = None


def _cache_dir() -> str:
    base = os.environ.get("PYMBN_CACHE_DIR") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.join(os.path.expanduser("~"), ".cache")), "pymbn"
    )
    os.makedirs(base, exist_ok=True)
    return base


def _compile(source: str, target: str) -> None:
    compiler = os.environ.get("CC") or shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if compiler is None:
        raise RuntimeError("no C compiler found (cc, gcc or clang)")
    # Compile to a temporary name and rename, so parallel workers never load a half-written library.
    fd, tmp = tempfile.mkstemp(suffix=os.path.splitext(target)[1], dir=os.path.dirname(target))
    os.close(fd)
    try:
        subprocess.run(
            [compiler, "-O2", "-shared", "-fPIC", "-std=c99", "-o", tmp, source],
            check=True,
            capture_output=True,
            text=True,
        )
        os.replace(tmp, target)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"compilation failed: {e.stderr.strip()}") from e
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def _declare(lib: ctypes.CDLL) -> None:
    i64, u64 = ctypes.c_int64, ctypes.c_uint64
    ptr = np.ctypeslib.ndpointer
    lib.rewire.restype = i64
    lib.rewire.argtypes = [
        i64,  # n
        ptr(np.uint8, flags="C_CONTIGUOUS"),  # adj
        ptr(np.int64, flags="C_CONTIGUOUS"),  # ei
        ptr(np.int64, flags="C_CONTIGUOUS"),  # ej
        i64,  # k
        i64,  # n_iterations
        i64,  # max_attempts
        i64,  # max_draws
        ctypes.c_void_p,  # dist or NULL
        u64,  # seed
    ]
    lib.louvain.restype = i64
    lib.louvain.argtypes = [
        i64,  # n
        ptr(np.float64, flags="C_CONTIGUOUS"),  # B
        ptr(np.int64, flags="C_CONTIGUOUS"),  # ci (output)
        u64,  # seed
    ]
    lib.betweenness_wei.restype = i64
    lib.betweenness_wei.argtypes = [
        i64,  # n
        ptr(np.float64, flags="C_CONTIGUOUS"),  # L (lengths)
        ptr(np.float64, flags="C_CONTIGUOUS"),  # BC (output)
    ]
    lib.local_efficiency_bin.restype = i64
    lib.local_efficiency_bin.argtypes = [
        i64,  # n
        ptr(np.uint8, flags="C_CONTIGUOUS"),  # A
        ptr(np.float64, flags="C_CONTIGUOUS"),  # E (output)
    ]


class NativeBuildError(RuntimeError):
    pass


def library() -> ctypes.CDLL:
    """The compiled kernels, compiling them first if needed."""
    global _lib
    if _lib is not None:
        return _lib
    try:
        with open(SOURCE, "rb") as f:
            digest = hashlib.sha256(f.read()).hexdigest()[:16]
        ext = ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"
        target = os.path.join(_cache_dir(), f"kernels-{digest}-{platform.machine()}{ext}")
        if os.path.exists(target):
            logger.debug(f"C kernels loaded from the cache: {target}")
        else:
            logger.info(f"Compiling the C kernels ({SOURCE}); first use, or the source changed (cached in {_cache_dir()})")
            start = time.perf_counter()
            _compile(SOURCE, target)
            logger.info(f"C kernels compiled in {time.perf_counter() - start:.1f} s: {target}")
        lib = ctypes.CDLL(target)
        _declare(lib)
    except Exception as e:
        raise NativeBuildError(
            f"Could not build or load PyMBN's C kernels: {e}. A C compiler is required "
            "(e.g. `sudo apt-get install build-essential`, or `micromamba install -c conda-forge c-compiler`)."
        ) from e
    _lib = lib
    return _lib


def reset() -> None:
    """Forget the loaded library, so the next call to library() loads it again (used by tests)."""
    global _lib
    _lib = None
