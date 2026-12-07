import threading
import unittest

from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

from visionforge.parallel import (
    bounded_parallel_map,
    WorkerLocalDetector,
    validate_parallel_options,
)


class ParallelSchedulerTest(unittest.TestCase):

    def test_sequential_execution(self):
        result = bounded_parallel_map(
            lambda x: x * x,
            range(100),
            workers=1,
        )

        self.assertEqual(
            result,
            [x * x for x in range(100)],
        )

    def test_parallel_execution(self):
        result = bounded_parallel_map(
            lambda x: x * x,
            range(1000),
            workers=4,
            max_in_flight=8,
        )

        self.assertEqual(
            result,
            [x * x for x in range(1000)],
        )

    def test_empty_input(self):
        self.assertEqual(
            bounded_parallel_map(
                lambda x: x,
                [],
                workers=4,
            ),
            [],
        )

    def test_generator_input(self):
        result = bounded_parallel_map(
            lambda x: x + 1,
            (x for x in range(100)),
            workers=3,
        )

        self.assertEqual(result, list(range(1, 101)))

    def test_deterministic_ordering(self):
        later_task = threading.Event()

        def task(value):
            if value == 0:
                if not later_task.wait(timeout=5):
                    raise TimeoutError("Synchronization failed")
            else:
                later_task.set()

            return value

        result = bounded_parallel_map(
            task,
            range(20),
            workers=2,
            max_in_flight=4,
        )

        self.assertEqual(result, list(range(20)))

    def test_multiple_workers_active(self):
        barrier = threading.Barrier(4)

        def task(value):
            barrier.wait(timeout=5)
            return threading.get_ident()

        result = bounded_parallel_map(
            task,
            range(4),
            workers=4,
            max_in_flight=4,
        )

        self.assertEqual(len(set(result)), 4)

    def test_bounded_outstanding_tasks(self):
        state = {
            "submitted": 0,
            "finished": 0,
            "peak": 0,
        }

        lock = threading.Lock()

        def inputs():
            for value in range(2000):
                with lock:
                    state["submitted"] += 1

                    outstanding = (
                        state["submitted"]
                        - state["finished"]
                    )

                    state["peak"] = max(
                        state["peak"],
                        outstanding,
                    )

                    self.assertLessEqual(outstanding, 8)

                yield value

        def task(value):
            with lock:
                state["finished"] += 1

            return value

        result = bounded_parallel_map(
            task,
            inputs(),
            workers=4,
            max_in_flight=8,
        )

        self.assertEqual(result, list(range(2000)))
        self.assertEqual(state["finished"], 2000)
        self.assertLessEqual(state["peak"], 8)

    def test_backpressure_blocks_input_consumption(self):
        entered = threading.Event()
        release = threading.Event()
        submitted = []
        lock = threading.Lock()

        def inputs():
            for value in range(100):
                with lock:
                    submitted.append(value)

                    if len(submitted) == 4:
                        entered.set()

                yield value

        def task(value):
            if not release.wait(timeout=10):
                raise TimeoutError("Synchronization failed")

            return value

        with ThreadPoolExecutor(max_workers=1) as pool:
            job = pool.submit(
                bounded_parallel_map,
                task,
                inputs(),
                workers=2,
                max_in_flight=4,
            )

            try:
                self.assertTrue(entered.wait(timeout=5))

                with lock:
                    self.assertEqual(len(submitted), 4)

            finally:
                release.set()

            self.assertEqual(
                job.result(timeout=10),
                list(range(100)),
            )

    def test_worker_exception_propagation(self):
        def task(value):
            if value == 3:
                raise RuntimeError("Worker failed")

            return value

        with self.assertRaisesRegex(
            RuntimeError, "Worker failed"
        ):
            bounded_parallel_map(
                task,
                range(100),
                workers=4,
                max_in_flight=8,
            )

    def test_progress_callback(self):
        progress = []

        bounded_parallel_map(
            lambda x: x,
            range(100),
            workers=4,
            max_in_flight=8,
            on_progress=lambda done, pending:
                progress.append((done, pending)),
        )

        self.assertEqual(
            [done for done, _ in progress],
            list(range(1, 101)),
        )

        self.assertTrue(
            all(0 <= pending <= 8
                for _, pending in progress)
        )

    def test_progress_callback_failure(self):
        def callback(done, pending):
            raise RuntimeError("Callback failed")

        with self.assertRaisesRegex(
            RuntimeError, "Callback failed"
        ):
            bounded_parallel_map(
                lambda x: x,
                range(100),
                workers=4,
                on_progress=callback,
            )

    def test_input_iterator_failure(self):
        def inputs():
            yield 1
            yield 2
            raise RuntimeError("Input failed")

        with self.assertRaisesRegex(
            RuntimeError, "Input failed"
        ):
            bounded_parallel_map(
                lambda x: x,
                inputs(),
                workers=2,
            )

    def test_invalid_worker_counts(self):
        for workers in [0, -1, 17, 2.5, True]:
            with self.subTest(workers=workers):
                with self.assertRaises(ValueError):
                    validate_parallel_options(
                        workers, None
                    )

    def test_invalid_in_flight_limits(self):
        for limit in [0, 1, 257, 4.5, True]:
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    validate_parallel_options(
                        4, limit
                    )

    def test_default_in_flight_limit(self):
        self.assertEqual(
            validate_parallel_options(4, None),
            8,
        )

    def test_valid_boundary_options(self):
        self.assertEqual(
            validate_parallel_options(16, 256),
            256,
        )


class WorkerIsolationTest(unittest.TestCase):

    def test_detector_reuse(self):
        factory = Mock(return_value=object())

        detectors = WorkerLocalDetector(factory)

        self.assertIs(
            detectors.get(),
            detectors.get(),
        )

        factory.assert_called_once()

    def test_detector_instances_are_thread_local(self):
        barrier = threading.Barrier(4)
        lock = threading.Lock()
        created = []

        class Detector:
            def __init__(self):
                self.owner = threading.get_ident()

                with lock:
                    created.append(self)

        detectors = WorkerLocalDetector(Detector)

        def task(value):
            instance = detectors.get()

            if value < 4:
                barrier.wait(timeout=5)

            self.assertEqual(
                instance.owner,
                threading.get_ident(),
            )

            self.assertIs(
                instance,
                detectors.get(),
            )

            return instance.owner

        result = bounded_parallel_map(
            task,
            range(100),
            workers=4,
            max_in_flight=8,
        )

        self.assertEqual(len(created), 4)
        self.assertEqual(len(set(result)), 4)

    def test_invalid_factory_rejected(self):
        with self.assertRaises(TypeError):
            WorkerLocalDetector(None)

    def test_factory_failure_propagation(self):
        factory = Mock(
            side_effect=RuntimeError("Model load failed")
        )

        detectors = WorkerLocalDetector(factory)

        with self.assertRaisesRegex(
            RuntimeError, "Model load failed"
        ):
            detectors.get()

    def test_failed_factory_can_retry(self):
        instance = object()

        factory = Mock(
            side_effect=[
                RuntimeError("Temporary failure"),
                instance,
            ]
        )

        detectors = WorkerLocalDetector(factory)

        with self.assertRaises(RuntimeError):
            detectors.get()

        self.assertIs(detectors.get(), instance)
        self.assertIs(detectors.get(), instance)
        self.assertEqual(factory.call_count, 2)


if __name__ == "__main__":
    unittest.main()
