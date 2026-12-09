"""Terminal output shared by the whole package: one rich console, logging and progress bars."""

import logging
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


def configure_logging(verbose: bool = False) -> None:
    """Rich log lines (time, level, message) for this package; other libraries only show warnings."""
    handler = RichHandler(console=console, show_path=False, rich_tracebacks=True, log_time_format="[%X]")
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.WARNING)
    logging.getLogger(PACKAGE_LOGGER).setLevel(logging.DEBUG if verbose else logging.INFO)
    logging.captureWarnings(True)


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


def track(iterable: Iterable[T], description: str, total: Optional[int] = None, disable: bool = False) -> Iterator[T]:
    with _progress(disable) as progress:
        if progress is None:
            yield from iterable
        else:
            yield from progress.track(iterable, total=total, description=description)


def parallel_map(tasks: Iterable[Callable], n_jobs: int, description: str, total: int) -> list:
    """Run joblib delayed tasks with a progress bar that advances as results come back."""
    results = Parallel(n_jobs=n_jobs, return_as="generator")(tasks)
    return list(track(results, description, total=total))
