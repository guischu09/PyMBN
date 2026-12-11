"""Terminal output shared by the whole package: one rich console, logging and progress bars."""

import logging
import os
import time
from contextlib import contextmanager
from typing import Callable, Iterable, Iterator, Optional, TypeVar

from joblib import Parallel
from rich.console import Console
from rich.logging import RichHandler
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

T = TypeVar("T")

PACKAGE_LOGGER = __name__.rsplit(".", 1)[0]  # every module logs to a child of this logger

console = Console(stderr=True)
_progress_active = False
_console_level = logging.INFO
_log = logging.getLogger(__name__)


def configure_logging(verbose: bool = False) -> None:
    """Rich log lines (time, level, message) for this package; other libraries only show warnings."""
    handler = RichHandler(console=console, show_path=False, rich_tracebacks=True, log_time_format="[%X]")
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.WARNING)
    global _console_level
    _console_level = logging.DEBUG if verbose else logging.INFO
    handler.setLevel(_console_level)
    logging.getLogger(PACKAGE_LOGGER).setLevel(_console_level)
    logging.captureWarnings(True)


def add_log_file(path: str) -> None:
    """Also write the log (with dates, always at debug level) to ``path``, to check a long run from another terminal.

    Unlike the progress bars, which vanish, the file keeps one line per stage and per 10% of each long step:
    ``tail -f results/.../run.log``.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"))
    logging.getLogger().addHandler(handler)
    logging.getLogger(PACKAGE_LOGGER).setLevel(logging.DEBUG)  # the file gets debug; the console keeps its own level
    for h in logging.getLogger().handlers:
        if isinstance(h, RichHandler):
            h.setLevel(_console_level)


@contextmanager
def _progress(disable: bool):
    """A progress display, or None when disabled or when another one is already showing."""
    global _progress_active
    if disable or _progress_active:
        yield None
        return
    _progress_active = True
    try:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=30),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TextColumn("eta"),
            TimeRemainingColumn(),
            console=console,
            transient=True,
        ) as progress:
            yield progress
    finally:
        _progress_active = False


def _logged(iterable: Iterable[T], description: str, total: Optional[int]) -> Iterator[T]:
    """Pass items through, logging start, every 10% (with elapsed time and eta) and the end."""
    start = time.perf_counter()
    _log.debug(f"{description}: started" + (f" ({total} steps)" if total else ""))
    next_pct, done = 10, 0
    for done, item in enumerate(iterable, 1):
        yield item
        if total and done * 100 // total >= next_pct:
            elapsed = time.perf_counter() - start
            eta = elapsed * (total - done) / done
            _log.debug(f"{description}: {done}/{total} ({done * 100 // total}%), {elapsed:.0f} s elapsed, eta {eta:.0f} s")
            next_pct = done * 100 // total // 10 * 10 + 10
    _log.debug(f"{description}: finished {done} steps in {time.perf_counter() - start:.1f} s")


def track(iterable: Iterable[T], description: str, total: Optional[int] = None, disable: bool = False) -> Iterator[T]:
    if total is None and hasattr(iterable, "__len__"):
        total = len(iterable)
    iterable = _logged(iterable, description, total)
    with _progress(disable) as progress:
        if progress is None:
            yield from iterable
        else:
            yield from progress.track(iterable, total=total, description=description)


def parallel_map(tasks: Iterable[Callable], n_jobs: int, description: str, total: int) -> list:
    """Run joblib delayed tasks with a progress bar that advances as results come back."""
    results = Parallel(n_jobs=n_jobs, return_as="generator")(tasks)
    return list(track(results, description, total=total))
