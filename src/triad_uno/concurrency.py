"""Bounded, ordered execution without queuing an entire tournament in RAM."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable

T = TypeVar("T")
R = TypeVar("R")


def bounded_map(
    function: Callable[[T], R], jobs: Iterable[T], concurrency: int
) -> Generator[R, None, None]:
    """Yield results in input order with at most concurrency submitted jobs."""
    if concurrency < 1:
        msg = "concurrency must be positive"
        raise ValueError(msg)
    source = iter(jobs)
    with ThreadPoolExecutor(max_workers=concurrency, thread_name_prefix="uno-match") as pool:
        pending = deque(pool.submit(function, job) for job in islice(source, concurrency))
        while pending:
            yield pending.popleft().result()
            for job in islice(source, 1):
                pending.append(pool.submit(function, job))
