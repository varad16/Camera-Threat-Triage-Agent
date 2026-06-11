"""Supervisor agent: orchestrates detect → re-ID → reason → tool-call.

If `langgraph` is installed, uses a proper StateGraph. Otherwise, falls back to
a plain Python state machine with identical semantics. Tests exercise the
fallback by default so the project runs everywhere.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from watchtower.detectors import YoloWorldDetector, aggregate_suspicion
from watchtower.reid import ReIDTracker
from watchtower.tools import ToolDispatcher, propose_actions
from watchtower.types import Detection, Frame, SceneVerdict, ToolCall, TriageResult
from watchtower.vlm import SceneReasoner

logger = logging.getLogger(__name__)


@dataclass
class SupervisorConfig:
    suspicion_threshold: float = 0.4
    action_confidence_threshold: float = 0.6
    enable_reid: bool = True
    enable_tools: bool = True


@dataclass
class AgentState:
    """Mutable state passed between graph nodes."""

    frame: Frame
    detections: list[Detection] = field(default_factory=list)
    suspicion: float = 0.0
    track_ids: list[str] = field(default_factory=list)
    verdict: SceneVerdict | None = None
    tool_calls: list[ToolCall] = field(default_factory=list)
    latency_ms: dict = field(default_factory=dict)
    skipped_reason: str | None = None


class Supervisor:
    """Detect → re-ID → suspicion gate → reason → dispatch tools."""

    def __init__(
        self,
        detector: YoloWorldDetector,
        reasoner: SceneReasoner,
        tracker: ReIDTracker | None = None,
        dispatcher: ToolDispatcher | None = None,
        config: SupervisorConfig | None = None,
    ):
        self.detector = detector
        self.reasoner = reasoner
        self.tracker = tracker
        self.dispatcher = dispatcher
        self.config = config or SupervisorConfig()
        # counters for VLM-savings telemetry
        self.frames_seen = 0
        self.frames_escalated = 0

    # ------------------------------------------------------------ graph nodes
    def node_detect(self, s: AgentState) -> AgentState:
        t0 = time.perf_counter()
        s.detections = self.detector.detect(s.frame)
        s.suspicion = aggregate_suspicion(s.detections)
        s.latency_ms["detect"] = (time.perf_counter() - t0) * 1000
        return s

    def node_reid(self, s: AgentState) -> AgentState:
        if not self.config.enable_reid or self.tracker is None or not s.detections:
            return s
        t0 = time.perf_counter()
        crops = [d.bbox.crop(s.frame.image) for d in s.detections]
        s.track_ids = self.tracker.assign(s.detections, crops)
        s.latency_ms["reid"] = (time.perf_counter() - t0) * 1000
        return s

    def node_gate(self, s: AgentState) -> AgentState:
        if s.suspicion < self.config.suspicion_threshold:
            s.skipped_reason = f"suspicion {s.suspicion:.2f} < threshold"
        return s

    def node_reason(self, s: AgentState) -> AgentState:
        if s.skipped_reason is not None:
            return s
        t0 = time.perf_counter()
        s.verdict = self.reasoner.reason(s.frame.image, s.detections)
        s.latency_ms["reason"] = (time.perf_counter() - t0) * 1000
        self.frames_escalated += 1
        return s

    def node_act(self, s: AgentState) -> AgentState:
        if not self.config.enable_tools or s.verdict is None or self.dispatcher is None:
            return s
        if s.verdict.confidence < self.config.action_confidence_threshold:
            return s
        t0 = time.perf_counter()
        proposals = propose_actions(s.verdict, s.frame.camera_id)
        for call in proposals:
            self.dispatcher.dispatch(call, s.verdict.confidence)
            s.tool_calls.append(call)
        s.latency_ms["act"] = (time.perf_counter() - t0) * 1000
        return s

    # ------------------------------------------------------------------- run
    def step(self, frame: Frame) -> TriageResult:
        self.frames_seen += 1
        t0 = time.perf_counter()
        state = AgentState(frame=frame)
        state = self.node_detect(state)
        state = self.node_reid(state)
        state = self.node_gate(state)
        state = self.node_reason(state)
        state = self.node_act(state)
        state.latency_ms["total"] = (time.perf_counter() - t0) * 1000

        return TriageResult(
            camera_id=frame.camera_id,
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            detections=state.detections,
            track_ids=state.track_ids,
            verdict=state.verdict,
            tool_calls=state.tool_calls,
            latency_ms=state.latency_ms,
        )

    def escalation_rate(self) -> float:
        if self.frames_seen == 0:
            return 0.0
        return self.frames_escalated / self.frames_seen


# -------------------------------------------------------- optional LangGraph
def build_langgraph(supervisor: Supervisor) -> Any:
    """Return a compiled LangGraph StateGraph that runs the same flow.

    Importing this requires `pip install watchtower[langgraph]`. The plain
    `Supervisor.step()` is used in tests and as the default at runtime.
    """
    try:
        from langgraph.graph import END, START, StateGraph
    except ImportError as e:
        raise ImportError("langgraph backend requires [langgraph] extra") from e

    g = StateGraph(AgentState)
    g.add_node("detect", supervisor.node_detect)
    g.add_node("reid", supervisor.node_reid)
    g.add_node("gate", supervisor.node_gate)
    g.add_node("reason", supervisor.node_reason)
    g.add_node("act", supervisor.node_act)
    g.add_edge(START, "detect")
    g.add_edge("detect", "reid")
    g.add_edge("reid", "gate")
    g.add_edge("gate", "reason")
    g.add_edge("reason", "act")
    g.add_edge("act", END)
    return g.compile()
