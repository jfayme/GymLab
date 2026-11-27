"""Process pools for the long runs that keep finished work (D-059).

``ProcessPoolExecutor.map`` hands results back in submission order. Two faults followed on
27 November 2026: a slow first task held back every result that had already finished, so a
crash lost them; and one exception, in a worker or in the loop that writes the results, ended
the whole run. :func:`run_tasks` yields each result as it finishes and returns a task's error
as text instead of raising it, so the caller records it and the run goes on. A rerun retries
the failed task, as every runner here skips finished work.
"""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from typing import Any


def run_tasks(
    worker: Callable[[Any], Any],
    todo: Iterable[Any],
    workers: int,
    max_tasks_per_child: int | None = 1,
) -> Iterator[tuple[Any, Any, str | None]]:
    """Yield ``(task, result, None)`` or ``(task, None, traceback)`` as each task finishes.

    If the caller stops early (or raises), the tasks not yet started are cancelled, so the
    pool does not run on for hours with no one to write its results.
    """
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=max_tasks_per_child) as pool:
        futures: dict[Future[Any], Any] = {pool.submit(worker, t): t for t in todo}
        try:
            for fut in as_completed(futures):
                try:
                    yield futures[fut], fut.result(), None
                except Exception:  # the task failed: hand its traceback back, keep going
                    yield futures[fut], None, traceback.format_exc()
        finally:
            for fut in futures:
                fut.cancel()


def short_error(tb: str) -> str:
    """The last line of a traceback, for one-line progress logs."""
    lines = [x for x in tb.strip().splitlines() if x.strip()]
    return lines[-1] if lines else "unknown error"
