"""MCP-style tool layer for the agent.

Each tool has:
- A name and a Pydantic args schema (auto-validated)
- A `requires_hitl` flag (high-stakes tools default to true)
- A `min_confidence` gate
- An `execute()` that returns a dict result

The dispatcher routes a `ToolCall` to the right tool, checks gates, and
optionally pauses for human approval.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError

from watchtower.types import SceneVerdict, ToolCall

logger = logging.getLogger(__name__)


class ToolError(Exception):
    """Raised on validation/execution errors. Caller catches and marks tool as failed."""


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    requires_hitl: ClassVar[bool] = False
    min_confidence: ClassVar[float] = 0.5

    ArgsModel: ClassVar[type[BaseModel]]

    def validate(self, args: dict) -> BaseModel:
        try:
            return self.ArgsModel(**args)
        except ValidationError as e:
            raise ToolError(f"invalid args for {self.name}: {e}") from e

    @abstractmethod
    def execute(self, args: BaseModel) -> dict[str, Any]: ...

    def to_schema(self) -> dict:
        return {
            "name": self.name,
            "description": self.description,
            "requires_hitl": self.requires_hitl,
            "min_confidence": self.min_confidence,
            "args_schema": self.ArgsModel.model_json_schema(),
        }


# --------------------------------------------------------------- lock_door
class LockDoorArgs(BaseModel):
    zone: str
    duration_seconds: int = 300


class LockDoor(Tool):
    name = "lock_door"
    description = "Engage magnetic locks on doors in a zone."
    requires_hitl = False
    min_confidence = 0.75
    ArgsModel = LockDoorArgs

    def execute(self, args: BaseModel) -> dict:
        a: LockDoorArgs = args  # type: ignore[assignment]
        logger.info("lock_door zone=%s duration=%ds", a.zone, a.duration_seconds)
        return {
            "locked_zone": a.zone,
            "engaged_at": time.time(),
            "auto_release_at": time.time() + a.duration_seconds,
        }


# --------------------------------------------------------------- dispatch_security
class DispatchSecurityArgs(BaseModel):
    location: str
    priority: str = "medium"  # low|medium|high|critical
    note: str | None = None


class DispatchSecurity(Tool):
    name = "dispatch_security"
    description = "Dispatch a security officer to a location."
    requires_hitl = True  # human must approve real-world dispatch
    min_confidence = 0.7
    ArgsModel = DispatchSecurityArgs

    def execute(self, args: BaseModel) -> dict:
        a: DispatchSecurityArgs = args  # type: ignore[assignment]
        logger.info("dispatch_security loc=%s pri=%s", a.location, a.priority)
        return {
            "dispatched_to": a.location,
            "priority": a.priority,
            "ticket_id": f"SEC-{int(time.time()) % 100000:05d}",
        }


# --------------------------------------------------------------- pull_clip
class PullClipArgs(BaseModel):
    camera_id: str
    start_offset_seconds: int = -30
    end_offset_seconds: int = 30


class PullClip(Tool):
    name = "pull_clip"
    description = "Retrieve a video clip around the incident timestamp."
    requires_hitl = False
    min_confidence = 0.5
    ArgsModel = PullClipArgs

    def execute(self, args: BaseModel) -> dict:
        a: PullClipArgs = args  # type: ignore[assignment]
        return {
            "camera_id": a.camera_id,
            "clip_url": f"s3://clips/{a.camera_id}/{int(time.time())}.mp4",
            "start_offset": a.start_offset_seconds,
            "end_offset": a.end_offset_seconds,
        }


# --------------------------------------------------------------- notify_owner
class NotifyOwnerArgs(BaseModel):
    channel: str  # "sms" | "email" | "slack" | "push"
    message: str


class NotifyOwner(Tool):
    name = "notify_owner"
    description = "Push a notification to the site owner."
    requires_hitl = False
    min_confidence = 0.6
    ArgsModel = NotifyOwnerArgs

    def execute(self, args: BaseModel) -> dict:
        a: NotifyOwnerArgs = args  # type: ignore[assignment]
        logger.info("notify_owner channel=%s", a.channel)
        return {"channel": a.channel, "delivered_at": time.time()}


# --------------------------------------------------------------- registry
DEFAULT_TOOLS: list[Tool] = [LockDoor(), DispatchSecurity(), PullClip(), NotifyOwner()]


# ---------------------------------------------------- proposal heuristics
def propose_actions(verdict: SceneVerdict, camera_id: str) -> list[ToolCall]:
    """Map a verdict to a default list of tool calls. The agent can override."""
    proposals: list[ToolCall] = []

    if verdict.label == "weapon_visible":
        proposals.append(
            ToolCall("lock_door", {"zone": camera_id, "duration_seconds": 600}, status="proposed")
        )
        proposals.append(
            ToolCall(
                "dispatch_security",
                {"location": camera_id, "priority": "critical", "note": verdict.reason},
                status="proposed",
                requires_hitl=True,
            )
        )
        proposals.append(ToolCall("pull_clip", {"camera_id": camera_id}, status="proposed"))
        proposals.append(
            ToolCall(
                "notify_owner",
                {"channel": "sms", "message": f"Critical: {verdict.reason}"},
                status="proposed",
            )
        )
    elif verdict.label in ("forced_entry_risk", "trespasser"):
        proposals.append(
            ToolCall("lock_door", {"zone": camera_id, "duration_seconds": 300}, status="proposed")
        )
        proposals.append(
            ToolCall(
                "dispatch_security",
                {"location": camera_id, "priority": "high"},
                status="proposed",
                requires_hitl=True,
            )
        )
        proposals.append(ToolCall("pull_clip", {"camera_id": camera_id}, status="proposed"))
    elif verdict.label == "package_theft":
        proposals.append(ToolCall("pull_clip", {"camera_id": camera_id}, status="proposed"))
        proposals.append(
            ToolCall(
                "notify_owner",
                {"channel": "push", "message": "Possible package theft."},
                status="proposed",
            )
        )
    elif verdict.label in ("loitering", "vandalism"):
        proposals.append(
            ToolCall(
                "notify_owner",
                {"channel": "slack", "message": f"{verdict.label} on {camera_id}"},
                status="proposed",
            )
        )
    return proposals
