"""Bounded parallel execution with deterministic result ordering."""

from concurrent.futures import (
    ThreadPoolExecutor,
    FIRST_COMPLETED,
    wait,
)
from threading import local


MAX_WORKERS = 16
MAX_IN_FLIGHT = 256


def validate_parallel_options(workers, max_in_flight):
    if type(workers) is not int or not 1 <= workers <= MAX_WORKERS:
        raise ValueError(
            f"Workers must be between 1 and {MAX_WORKERS}"
        )

    if max_in_flight is None:
        max_in_flight = workers * 2

    if (
        type(max_in_flight) is not int
        or not workers <= max_in_flight <= MAX_IN_FLIGHT
    ):
        raise ValueError(
            f"Max in-flight tasks must be between "
            f"workers and {MAX_IN_FLIGHT}"
        )

    return max_in_flight


class WorkerLocalDetector:
    """Create and reuse one detector per worker thread."""

    def __init__(self, factory):
        if not callable(factory):
            raise TypeError("Detector factory must be callable")

        self.factory = factory
        self.storage = local()

    def get(self):
        if not hasattr(self.storage, "detector"):
            self.storage.detector = self.factory()

        return self.storage.detector


def bounded_parallel_map(
    function,
    items,
    *,
    workers=1,
    max_in_flight=None,
    on_progress=None,
):
    """Run tasks with bounded submission and ordered results.

    At most max_in_flight futures are tracked at once.
    Input items are consumed lazily.

    Unexpected worker exceptions propagate to the caller.
    Pending tasks are cancelled during exceptional shutdown.
    Running tasks finish before the executor shuts down.
    """

    max_in_flight = validate_parallel_options(
        workers, max_in_flight
    )

    if workers == 1:
        results = []

        for item in items:
            results.append(function(item))

            if on_progress is not None:
                on_progress(len(results), 0)

        return results

    iterator = enumerate(items)

    pending = {}
    completed = {}
    exhausted = False

    executor = ThreadPoolExecutor(
        max_workers=workers,
        thread_name_prefix="visionforge",
    )

    def refill():
        nonlocal exhausted

        while (
            not exhausted
            and len(pending) < max_in_flight
        ):
            try:
                index, item = next(iterator)
            except StopIteration:
                exhausted = True
                break

            future = executor.submit(function, item)
            pending[future] = index

    try:
        refill()

        while pending:
            done, _ = wait(
                tuple(pending),
                return_when=FIRST_COMPLETED,
            )

            for future in done:
                index = pending.pop(future)
                completed[index] = future.result()

                if on_progress is not None:
                    on_progress(
                        len(completed),
                        len(pending),
                    )

            refill()

    except BaseException:
        for future in pending:
            future.cancel()

        raise

    finally:
        executor.shutdown(
            wait=True,
            cancel_futures=True,
        )

    return [
        completed[index]
        for index in range(len(completed))
    ]
