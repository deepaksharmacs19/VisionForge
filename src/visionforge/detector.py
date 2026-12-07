"""Optional CPU YOLOv3 backend. All imports and downloads are explicit."""

from pathlib import Path

from PIL import Image

from .geometry import clip_box, suppress_overlaps
from .schema import Detection
from .preprocessing import letterbox


class YoloDetector:
    def __init__(self, config: str, weights: str, labels: str,
                 *, preprocessing: str = "stretch"):
        if preprocessing not in {"stretch", "letterbox"}:
            raise ValueError("Unsupported preprocessing mode")

        self.preprocessing = preprocessing
        try:
            import cv2
            import numpy as np
        except ImportError as exc:
            raise RuntimeError("YOLO needs OpenCV: pip install '.[detector]'") from exc
        self.cv2, self.np = cv2, np
        for path in (config, weights, labels):
            if not Path(path).is_file():
                raise FileNotFoundError(f"Model file missing: {path}. Run 'visionforge download-model' or supply model paths.")
        self.net = cv2.dnn.readNetFromDarknet(config, weights)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        self.labels = [line.strip() for line in Path(labels).read_text(encoding="utf-8").splitlines() if line.strip()]
        layer_names = self.net.getLayerNames()
        self.output_layers = [layer_names[int(index) - 1] for index in np.array(self.net.getUnconnectedOutLayers()).flatten()]

    def detect(self, image: Image.Image, confidence: float = 0.5, nms: float = 0.4, size: int = 416) -> list[Detection]:
        if not 0 < confidence <= 1 or not 0 <= nms <= 1 or size < 32 or size % 32:
            raise ValueError("confidence must be (0,1], NMS [0,1], size >=32 and divisible by 32")
        cv2, np = self.cv2, self.np
        width, height = image.size
        transform = None

        if self.preprocessing == "letterbox":
            prepared, transform = letterbox(
                image, target_size=(size, size)
            )
        else:
            prepared = image.convert("RGB")

        rgb = np.asarray(prepared)

        blob = cv2.dnn.blobFromImage(
            rgb, 1 / 255.0, (size, size),
            swapRB=True, crop=False
        )
        self.net.setInput(blob)
        results: list[Detection] = []
        for output in self.net.forward(self.output_layers):
            for row in output:
                class_id = int(np.argmax(row[5:]))
                score = float(row[4] * row[5 + class_id])
                if score < confidence or class_id >= len(self.labels):
                    continue
                if transform is not None:
                    mapped = transform.inverse_normalized_yolo_box(
                        tuple(float(v) for v in row[:4])
                    )

                    if mapped is None:
                        continue

                    x, y, w, h = mapped

                    left, top = round(x), round(y)
                    right, bottom = round(x + w), round(y + h)

                    raw = (
                        left, top,
                        right - left,
                        bottom - top
                    )
                else:
                    center_x, center_y, box_w, box_h = (
                        row[:4] * np.array(
                            [width, height, width, height]
                        )
                    ).tolist()

                    raw = (
                        round(center_x - box_w / 2),
                        round(center_y - box_h / 2),
                        round(box_w),
                        round(box_h)
                    )
                box = clip_box(raw, width, height)
                if box is not None:
                    results.append(Detection(self.labels[class_id], min(1.0, score), box))
        return suppress_overlaps(results, nms)

