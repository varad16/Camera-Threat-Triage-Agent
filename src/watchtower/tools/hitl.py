"""Human-in-the-loop approval for high-stakes tool calls."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod

from watchtower.types import ToolCall

logger = logging.getLogger(__name__)


class HitlApprover(ABC):
    @abstractmethod
    def request(self, call: ToolCall, timeout_seconds: float) -> bool: ...


class AutoApprover(HitlApprover):
    """Always approves. Use only for tests/demos."""

    def __init__(self, *, approve: bool = True):
        self.approve = approve

    def request(self, call: ToolCall, timeout_seconds: float) -> bool:
        return self.approve


class DefaultDenyApprover(HitlApprover):
    """If nobody approves within `timeout`, deny. Safer default."""

    def request(self, call: ToolCall, timeout_seconds: float) -> bool:
        logger.warning("HITL request not implemented for tool=%s — denying", call.name)
        time.sleep(0)  # placeholder: real impl would poll a queue
        return False
