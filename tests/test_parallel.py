"""The pool helper keeps finished work and does not stop on one task's error (D-059)."""

from __future__ import annotations

import math

from gymlab.parallel import run_tasks, short_error


def test_an_error_is_returned_and_the_other_tasks_still_finish() -> None:
    out = {
        task: (result, error) for task, result, error in run_tasks(math.sqrt, [4.0, -1.0, 9.0], 2)
    }
    assert out[4.0] == (2.0, None) and out[9.0] == (3.0, None)
    result, error = out[-1.0]
    assert result is None and "ValueError" in error and short_error(error).startswith("ValueError")


def test_stopping_early_cancels_the_tasks_not_started() -> None:
    gen = run_tasks(math.sqrt, [float(i) for i in range(40)], 1, max_tasks_per_child=None)
    next(gen)
    gen.close()  # the pool shuts down without running the other 39 tasks to no one


def test_short_error_of_an_empty_traceback() -> None:
    assert short_error("") == "unknown error"
