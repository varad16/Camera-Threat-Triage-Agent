"""Stage-1 detector: YOLO-World wrapper.

Two backends:
- "ultralytics":  real YOLOv8-World via the ultralytics package (needs GPU).
- "stub":         deterministic blob detector based on pixel intensity. Used
                  by tests and the demo so the project runs without weights.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from watchtower.types import BoundingBox, Detection, Frame

logger = logging.getLogger(__name__)


# Open-vocab classes that bump the suspicion score
SUSPICIOUS_CLASSES = {
    "person": 0.3,
    "vehicle": 0.2,
    "bag": 0.4,
    "weapon": 0.95,
    "ladder against wall": 0.7,
    "broken window": 0.85,
    "loitering individual": 0.6,
    "package on ground": 0.5,
}


@dataclass
class DetectorConfig:
    classes: list[str] | None = None
    conf_threshold: float = 0.25
    iou_threshold: float = 0.45
    max_detections: int = 50


class YoloWorldDetector:
    """Wraps a YOLO-World model with a deterministic stub fallback."""

    def __init__(
        self,
        backend: str = "stub",
        model_id: str = "yolov8s-worldv2.pt",
        config: DetectorConfig | None = None,
    ):
        self.backend = backend
        self.model_id = model_id
        self.config = config or DetectorConfig(classes=list(SUSPICIOUS_CLASSES.keys()))
        self._model = None
        if backend == "ultralytics":
            self._init_ultralytics()
        elif backend == "stub":
            logger.info("YoloWorldDetector using 'stub' backend (no weights)")
        else:
            raise ValueError(f"Unknown backend: {backend!r}")

    def _init_ultralytics(self) -> None:
        try:
            from ultralytics import YOLOWorld
        except ImportError as e:
            raise ImportError("ultralytics backend requires `pip install ...[torch]`") from e
        self._model = YOLOWorld(self.model_id)
        if self.config.classes:
            self._model.set_classes(self.config.classes)

    # ------------------------------------------------------------------ infer
    def detect(self, frame: Frame) -> list[Detection]:
        if self.backend == "ultralytics":
            return self._detect_ultralytics(frame)
        return self._detect_stub(frame)

    def detect_batch(self, frames: list[Frame]) -> list[list[Detection]]:
        return [self.detect(f) for f in frames]

    # ---------------------------------------------------------------- backends
    def _detect_ultralytics(self, frame: Frame) -> list[Detection]:
        results = self._model.predict(
            frame.image,
            conf=self.config.conf_threshold,
            iou=self.config.iou_threshold,
            max_det=self.config.max_detections,
            verbose=False,
        )
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls)
                label = r.names[cls_id]
                conf = float(box.conf)
                xyxy = box.xyxy[0].cpu().numpy().tolist()
                det = Detection(
                    label=label,
                    confidence=conf,
                    bbox=BoundingBox(*xyxy),
                    camera_id=frame.camera_id,
                    frame_id=frame.frame_id,
                    timestamp=frame.timestamp,
                    suspicion_score=SUSPICIOUS_CLASSES.get(label, 0.0) * conf,
                )
                detections.append(det)
        return detections[: self.config.max_detections]

    def _detect_stub(self, frame: Frame) -> list[Detection]:
        """Cheap detector: find bright/dark connected regions, label them.

        Deterministic — same input → same boxes. Suspicion is driven by region
        brightness and aspect ratio, so the demo behaves sensibly.
        """
        img = frame.image
        if img.ndim == 3:
            gray = img.mean(axis=2)
        else:
            gray = img
        h, w = gray.shape
        if h < 8 or w < 8:
            return []

        # Threshold against the median — pick "anomalous" pixels
        thresh = np.median(gray) + 1.2 * gray.std()
        mask = gray > thresh

        # Find connected regions on a coarse grid (16x16 blocks)
        bh, bw = max(1, h // 16), max(1, w // 16)
        detections = []
        for by in range(0, h - bh, bh):
            for bx in range(0, w - bw, bw):
                tile = mask[by : by + bh, bx : bx + bw]
                if tile.mean() < 0.4:
                    continue
                # treat this tile as a detection
                conf = float(min(1.0, tile.mean() * 1.5))
                label = self._stub_label(conf, bw / bh)
                susp = SUSPICIOUS_CLASSES.get(label, 0.0) * conf
                detections.append(
                    Detection(
                        label=label,
                        confidence=conf,
                        bbox=BoundingBox(bx, by, bx + bw, by + bh),
                        camera_id=frame.camera_id,
                        frame_id=frame.frame_id,
                        timestamp=frame.timestamp,
                        suspicion_score=susp,
                    )
                )
                if len(detections) >= self.config.max_detections:
                    return detections
        return detections

    @staticmethod
    def _stub_label(conf: float, aspect: float) -> str:
        if conf > 0.8:
            return "weapon" if aspect > 1.5 else "person"
        if conf > 0.6:
            return "bag"
        if conf > 0.4:
            return "vehicle"
        return "person"


def aggregate_suspicion(detections: list[Detection]) -> float:
    """Combine per-detection scores into one frame-level suspicion score."""
    if not detections:
        return 0.0
    # Use 1 - product of (1 - s) — same idea as combining independent probs
    p_clean = 1.0
    for d in detections:
        p_clean *= max(0.0, 1.0 - d.suspicion_score)
    return float(1.0 - p_clean)
