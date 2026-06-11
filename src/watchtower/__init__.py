"""WatchTower: multi-camera threat triage agent."""

__version__ = "0.1.0"

from watchtower.types import (
    BoundingBox,
    Detection,
    Frame,
    SceneVerdict,
    ToolCall,
    TriageResult,
)

__all__ = [
    "__version__",
    "BoundingBox",
    "Detection",
    "Frame",
    "SceneVerdict",
    "ToolCall",
    "TriageResult",
]
