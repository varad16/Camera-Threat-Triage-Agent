"""Routes ToolCalls to the right Tool, enforcing confidence + HITL gates."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from watchtower.tools.hitl import AutoApprover, HitlApprover
from watchtower.tools.registry import DEFAULT_TOOLS, Tool, ToolError
from watchtower.types import ToolCall

logger = logging.getLogger(__name__)


@dataclass
class DispatcherConfig:
    hitl_timeout_seconds: float = 60.0


class ToolDispatcher:
    def __init__(
        self,
        tools: list[Tool] | None = None,
        approver: HitlApprover | None = None,
        config: DispatcherConfig | None = None,
    ):
        self.tools = {t.name: t for t in (tools or DEFAULT_TOOLS)}
        self.approver = approver or AutoApprover(approve=True)
        self.config = config or DispatcherConfig()

    def dispatch(self, call: ToolCall, verdict_confidence: float) -> ToolCall:
        tool = self.tools.get(call.name)
        if tool is None:
            call.status = "failed"
            call.result = {"error": f"unknown tool: {call.name}"}
            return call

        if verdict_confidence < tool.min_confidence:
            call.status = "rejected"
            call.result = {
                "reason": f"confidence {verdict_confidence:.2f} below "
                f"min {tool.min_confidence:.2f}"
            }
            return call

        if tool.requires_hitl or call.requires_hitl:
            approved = self.approver.request(call, self.config.hitl_timeout_seconds)
            if not approved:
                call.status = "rejected"
                call.result = {"reason": "HITL denied / timeout"}
                return call
            call.status = "approved"

        try:
            args = tool.validate(call.args)
            result = tool.execute(args)
            call.status = "executed"
            call.result = result
        except ToolError as e:
            call.status = "failed"
            call.result = {"error": str(e)}
        except Exception as e:  # noqa: BLE001
            logger.exception("tool execution failed")
            call.status = "failed"
            call.result = {"error": repr(e)}
        return call
