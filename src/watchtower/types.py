"""Shared dataclasses + types used across the pipeline."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

ThreatLabel = Literal[
    "normal",
    "loitering",
    "package_theft",
    "forced_entry_risk",
    "trespasser",
    "weapon_visible",
    "vandalism",
    "unknown",
]

Severity = Literal["low", "medium", "high", "critical"]


@dataclass
class BoundingBox:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def crop(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        x1 = max(0, int(self.x1))
        y1 = max(0, int(self.y1))
        x2 = min(w, int(self.x2))
        y2 = min(h, int(self.y2))
        return frame[y1:y2, x1:x2]


@dataclass
class Detection:
    label: str
    confidence: float
    bbox: BoundingBox
    camera_id: str
    frame_id: int
    timestamp: float = field(default_factory=time.time)
    suspicion_score: float = 0.0  # set by detector policy
    track_id: str | None = None  # set by re-ID


@dataclass
class Frame:
    camera_id: str
    frame_id: int
    image: np.ndarray
    timestamp: float = field(default_factory=time.time)


@dataclass
class SceneVerdict:
    label: ThreatLabel
    severity: Severity
    confidence: float
    reason: str

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "severity": self.severity,
            "confidence": self.confidence,
            "reason": self.reason,
        }


@dataclass
class TriageResult:
    camera_id: str
    frame_id: int
    timestamp: float
    detections: list[Detection]
    track_ids: list[str]
    verdict: SceneVerdict | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "camera_id": self.camera_id,
            "frame_id": self.frame_id,
            "timestamp": self.timestamp,
            "n_detections": len(self.detections),
            "track_ids": self.track_ids,
            "verdict": self.verdict.to_dict() if self.verdict else None,
            "tool_calls": [tc.to_dict() for tc in self.tool_calls],
            "latency_ms": self.latency_ms,
        }


@dataclass
class ToolCall:
    name: str
    args: dict
    status: Literal["proposed", "approved", "rejected", "executed", "failed", "timeout"]
    result: dict | None = None
    requires_hitl: bool = False
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "args": self.args,
            "status": self.status,
            "result": self.result,
            "requires_hitl": self.requires_hitl,
            "timestamp": self.timestamp,
        }
