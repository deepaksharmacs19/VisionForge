import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from visionforge.cli import (
    main,
    parser,
    _detector,
    tiled_options,
)

from visionforge.schema import Detection
from visionforge.tiled_detector import TiledDetector


class TiledCliTest(unittest.TestCase):

    def setUp(self):

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)

        self.root = Path(temporary.name)

        self.images = self.root / "images"
        self.images.mkdir()

        self.image = self.images / "sample.png"
        self.output = self.root / "annotated.png"

        with Image.new(
            "RGB", (800, 800), "white"
        ) as image:

            image.save(self.image)

        self.predictions = self.root / "predictions.json"
        self.predictions.write_text("[]", encoding="utf-8")

    def annotate_args(self, *options):

        return [
            "annotate",
            str(self.image),
            "--output", str(self.output),
            *options,
        ]

    def tile_args(self):

        return [
            "--tiled",
            "--tile-width", "400",
            "--tile-height", "400",
            "--tile-overlap", "0",
        ]

    def execute(self, arguments):

        stdout = io.StringIO()
        stderr = io.StringIO()

        with contextlib.redirect_stdout(stdout):
            with contextlib.redirect_stderr(stderr):

                code = main(arguments)

        return code, stdout.getvalue(), stderr.getvalue()

    def test_default_detector_not_wrapped(self):

        args = parser().parse_args(
            self.annotate_args()
        )

        backend = Mock()

        with patch(
            "visionforge.detector.YoloDetector",
            return_value=backend,
        ):

            result = _detector(args)

        self.assertIs(result, backend)

    def test_tiled_detector_configuration(self):

        args = parser().parse_args(
            self.annotate_args(
                *self.tile_args(),
                "--inference-sizes", "320", "416",
                "--fusion-method", "wbf",
                "--include-full-image",
                "--max-inference-calls", "100",
            )
        )

        options = tiled_options(args)

        self.assertEqual(options.tile_width, 400)
        self.assertEqual(options.overlap, 0)
        self.assertEqual(options.inference_sizes, (320, 416))
        self.assertEqual(options.fusion_method, "wbf")
        self.assertTrue(options.include_full_image)
        self.assertEqual(options.max_calls, 100)

        with patch(
            "visionforge.detector.YoloDetector",
            return_value=Mock(),
        ):

            self.assertIsInstance(
                _detector(args),
                TiledDetector,
            )

    def test_options_without_tiled_flag_rejected(self):

        code, _, error = self.execute(
            self.annotate_args(
                "--tile-width", "400",
            )
        )

        self.assertEqual(code, 1)
        self.assertIn("require --tiled", error)

    def test_offline_annotation_rejected(self):

        code, _, error = self.execute(
            self.annotate_args(
                "--detections", str(self.predictions),
                "--tiled",
            )
        )

        self.assertEqual(code, 1)
        self.assertIn("offline detections", error)

    def test_offline_batch_rejected(self):

        code, _, error = self.execute([
            "batch",
            str(self.images),
            "--output-dir", str(self.root / "batch-output"),
            "--detections-dir", str(self.root),
            "--tiled",
        ])

        self.assertEqual(code, 1)
        self.assertIn("offline detections", error)

    def test_offline_check_image_rejected(self):

        code, _, error = self.execute([
            "check-image",
            str(self.image),
            "--expect-label", "car",
            "--detections", str(self.predictions),
            "--tiled",
        ])

        self.assertEqual(code, 1)
        self.assertIn("offline detections", error)

    def test_invalid_options_before_model_loading(self):

        with patch(
            "visionforge.detector.YoloDetector"
        ) as constructor:

            code, _, error = self.execute(
                self.annotate_args(
                    "--tiled",
                    "--tile-overlap", "1.5",
                )
            )

        self.assertEqual(code, 1)
        self.assertIn("Overlap", error)
        constructor.assert_not_called()

    def test_annotate_end_to_end(self):

        backend = Mock()

        backend.detect.return_value = [
            Detection("car", 0.9, (10, 20, 30, 40))
        ]

        with patch(
            "visionforge.detector.YoloDetector",
            return_value=backend,
        ):

            code, _, error = self.execute(
                self.annotate_args(
                    *self.tile_args()
                )
            )

        self.assertEqual(code, 0, error)
        self.assertTrue(self.output.is_file())

        sidecar = self.output.with_suffix(".json")

        predictions = json.loads(
            sidecar.read_text(encoding="utf-8")
        )

        self.assertEqual(len(predictions), 4)
        self.assertEqual(backend.detect.call_count, 4)

        self.assertEqual(
            predictions[-1]["box"],
            [410, 420, 30, 40],
        )

    def test_batch_end_to_end(self):

        backend = Mock()
        backend.detect.return_value = []

        output = self.root / "batch-output"

        with patch(
            "visionforge.detector.YoloDetector",
            return_value=backend,
        ):

            code, stdout, error = self.execute([
                "batch",
                str(self.images),
                "--output-dir", str(output),
                *self.tile_args(),
            ])

        self.assertEqual(code, 0, error)

        report = json.loads(stdout)

        self.assertEqual(report["succeeded"], 1)
        self.assertEqual(backend.detect.call_count, 4)
        self.assertTrue((output / "manifest.json").exists())

    def test_check_image_end_to_end(self):

        backend = Mock()

        backend.detect.return_value = [
            Detection("car", 0.95, (10, 20, 30, 40))
        ]

        with patch(
            "visionforge.detector.YoloDetector",
            return_value=backend,
        ):

            code, stdout, error = self.execute([
                "check-image",
                str(self.image),
                "--output", str(self.output),
                "--expect-label", "car",
                *self.tile_args(),
            ])

        self.assertEqual(code, 0, error)
        self.assertTrue(json.loads(stdout)["passed"])
        self.assertEqual(backend.detect.call_count, 4)

    def test_call_budget_rejects_before_detection(self):

        backend = Mock()

        with patch(
            "visionforge.detector.YoloDetector",
            return_value=backend,
        ):

            code, _, error = self.execute(
                self.annotate_args(
                    *self.tile_args(),
                    "--max-inference-calls", "2",
                )
            )

        self.assertEqual(code, 1)
        self.assertIn("configured limit", error)

        backend.detect.assert_not_called()

        self.assertFalse(self.output.exists())
        self.assertFalse(
            self.output.with_suffix(".json").exists()
        )

    def test_synthetic_benchmark(self):

        repository = Path(__file__).resolve().parents[1]

        result = subprocess.run(
            [
                sys.executable,
                str(repository / "benchmarks" / "tiled_detection.py"),
                "--repeats", "1",
            ],
            cwd=repository,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertEqual(
            result.returncode,
            0,
            result.stderr,
        )

        report = json.loads(result.stdout)
        results = report["results"]

        self.assertEqual(
            results["baseline"]["inference_calls"],
            1,
        )

        self.assertEqual(
            results["baseline"]["metrics"]["tp"],
            0,
        )

        for mode, calls in (
            ("tiled", 20),
            ("multiscale", 42),
        ):

            with self.subTest(mode=mode):

                self.assertEqual(
                    results[mode]["inference_calls"],
                    calls,
                )

                metrics = results[mode]["metrics"]

                self.assertEqual(metrics["tp"], 3)
                self.assertEqual(metrics["fp"], 0)
                self.assertEqual(metrics["fn"], 0)
                self.assertEqual(metrics["recall"], 1.0)


if __name__ == "__main__":
    unittest.main()
