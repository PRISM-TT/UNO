"""The pool actually overlaps work, stays bounded, and preserves input order."""

from __future__ import annotations

import threading
from itertools import count
from typing import TYPE_CHECKING

import pytest

from triad_uno.concurrency import bounded_map

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_overlap_order_and_lazy_input() -> None:
    """A huge/lazy source starts only two jobs before the first result is read."""
    barrier = threading.Barrier(2)
    consumed: list[int] = []

    def jobs() -> Iterator[int]:
        for i in count():
            consumed.append(i)
            yield i

    def one(i: int) -> int:
        if i < 2:
            barrier.wait(timeout=5)
        return i

    results = bounded_map(one, jobs(), 2)
    assert next(results) == 0
    assert consumed == [0, 1]
    assert next(results) == 1
    assert consumed == [0, 1, 2]
    results.close()


def test_none_is_a_valid_job_and_errors_propagate() -> None:
    """None does not truncate an input stream; task errors reach the caller."""
    assert list(bounded_map(lambda job: job, [None, 1], 2)) == [None, 1]
    with pytest.raises(ZeroDivisionError):
        list(bounded_map(lambda job: 1 / job, [1, 0, 2], 2))
    with pytest.raises(ValueError, match="positive"):
        list(bounded_map(lambda job: job, [1], 0))
