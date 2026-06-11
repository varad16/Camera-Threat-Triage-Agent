"""Stage-2 scene reasoner.

Backends:
- "openai":   GPT-4o-mini (or any OpenAI vision model)
- "gemini":   Gemini 2.5 Flash
- "anthropic": Claude Sonnet 4.x
- "stub":     rule-based classifier on aggregated detections. Tests/CI/demo.

All backends return a `SceneVerdict`. The agent never sees raw model output.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from typing import Literal

import numpy as np

from watchtower.types import Detection, SceneVerdict

logger = logging.getLogger(__name__)

Backend = Literal["openai", "gemini", "anthropic", "stub"]

LABELS = [
    "normal",
    "loitering",
    "package_theft",
    "forced_entry_risk",
    "trespasser",
    "weapon_visible",
    "vandalism",
    "unknown",
]

SEVERITY_BY_LABEL = {
    "normal": "low",
    "loitering": "medium",
    "package_theft": "high",
    "forced_entry_risk": "high",
    "trespasser": "high",
    "weapon_visible": "critical",
    "vandalism": "medium",
    "unknown": "low",
}

PROMPT = """You are a security operator analyzing a frame from a camera. Look
at the image and the detected objects, then decide whether the scene shows one
of these threat events: loitering, package_theft, forced_entry_risk,
trespasser, weapon_visible, vandalism. If none apply, return "normal".

Reply with ONLY a JSON object — no markdown, no prose:

{"label": "<one of: normal|loitering|package_theft|forced_entry_risk|trespasser|weapon_visible|vandalism>",
 "confidence": <number between 0 and 1>,
 "reason": "<one-sentence justification>"}

Detected objects: {detections_summary}
"""


class SceneReasoner:
    def __init__(self, backend: Backend = "stub", model: str | None = None):
        self.backend = backend
        self.model = model or self._default_model(backend)
        self._client = None
        if backend == "openai":
            self._init_openai()
        elif backend == "gemini":
            self._init_gemini()
        elif backend == "anthropic":
            self._init_anthropic()
        elif backend == "stub":
            logger.info("SceneReasoner using 'stub' backend")
        else:
            raise ValueError(f"Unknown backend: {backend!r}")

    @staticmethod
    def _default_model(backend: Backend) -> str:
        return {
            "openai": "gpt-4o-mini",
            "gemini": "gemini-2.5-flash",
            "anthropic": "claude-sonnet-4-6",
            "stub": "stub-v0",
        }[backend]

    # ----------------------------------------------------------------- inits
    def _init_openai(self) -> None:
        try:
            from openai import OpenAI
        except ImportError as e:
            raise ImportError("openai backend requires [llm] extra") from e
        self._client = OpenAI()

    def _init_gemini(self) -> None:
        try:
            import google.generativeai as genai  # noqa: F401
        except ImportError as e:
            raise ImportError("gemini backend requires [llm] extra") from e
        self._client = genai

    def _init_anthropic(self) -> None:
        try:
            from anthropic import Anthropic
        except ImportError as e:
            raise ImportError("anthropic backend requires [llm] extra") from e
        self._client = Anthropic()

    # ----------------------------------------------------------------- reason
    def reason(self, image: np.ndarray, detections: list[Detection]) -> SceneVerdict:
        summary = self._summarize(detections)
        prompt = PROMPT.replace("{detections_summary}", summary)
        if self.backend == "openai":
            raw = self._reason_openai(image, prompt)
        elif self.backend == "gemini":
            raw = self._reason_gemini(image, prompt)
        elif self.backend == "anthropic":
            raw = self._reason_anthropic(image, prompt)
        else:
            return self._reason_stub(detections)
        return self._parse(raw)

    # ----------------------------------------------------------------- stub
    def _reason_stub(self, detections: list[Detection]) -> SceneVerdict:
        if not detections:
            return SceneVerdict(
                label="normal", severity="low", confidence=0.95, reason="no detections"
            )
        labels = {d.label for d in detections}
        max_susp = max(d.suspicion_score for d in detections)
        if "weapon" in labels:
            return SceneVerdict("weapon_visible", "critical", 0.92, "weapon-like object detected")
        if "broken window" in labels:
            return SceneVerdict("forced_entry_risk", "high", 0.86, "broken window in frame")
        if "ladder against wall" in labels and "person" in labels:
            return SceneVerdict(
                "forced_entry_risk", "high", 0.78, "person near ladder against wall"
            )
        if "package on ground" in labels:
            return SceneVerdict("package_theft", "high", 0.72, "unattended package + person")
        if max_susp > 0.5 and "person" in labels:
            return SceneVerdict("loitering", "medium", 0.65, "person in restricted zone")
        return SceneVerdict(
            "normal", "low", 0.9, f"detections present but below threat threshold ({max_susp:.2f})"
        )

    # ----------------------------------------------------------------- LLM
    def _reason_openai(self, image: np.ndarray, prompt: str) -> str:
        b64 = _png_b64(image)
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
            max_tokens=200,
            temperature=0.0,
        )
        return resp.choices[0].message.content or ""

    def _reason_gemini(self, image: np.ndarray, prompt: str) -> str:
        import google.generativeai as genai

        model = genai.GenerativeModel(self.model)
        b64 = _png_b64(image)
        resp = model.generate_content(
            [
                prompt,
                {"mime_type": "image/png", "data": base64.b64decode(b64)},
            ]
        )
        return resp.text or ""

    def _reason_anthropic(self, image: np.ndarray, prompt: str) -> str:
        b64 = _png_b64(image)
        msg = self._client.messages.create(
            model=self.model,
            max_tokens=200,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {"type": "base64", "media_type": "image/png", "data": b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        )
        return msg.content[0].text if msg.content else ""

    # ----------------------------------------------------------------- parse
    @staticmethod
    def _parse(raw: str) -> SceneVerdict:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if not m:
            return SceneVerdict("unknown", "low", 0.0, f"unparseable: {raw[:80]}")
        try:
            obj = json.loads(m.group(0))
            label = obj.get("label", "unknown")
            if label not in LABELS:
                label = "unknown"
            conf = max(0.0, min(1.0, float(obj.get("confidence", 0.0))))
            reason = str(obj.get("reason", ""))[:240]
            sev = SEVERITY_BY_LABEL.get(label, "low")
            return SceneVerdict(label=label, severity=sev, confidence=conf, reason=reason)
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            return SceneVerdict("unknown", "low", 0.0, f"parse error: {e}")

    @staticmethod
    def _summarize(detections: list[Detection]) -> str:
        if not detections:
            return "(none)"
        parts = [f"{d.label} ({d.confidence:.2f})" for d in detections[:10]]
        return ", ".join(parts)


def _png_b64(image: np.ndarray) -> str:
    """Encode an ndarray frame as base64 PNG. Uses PIL if available, else raw bytes."""
    try:
        from PIL import Image
    except ImportError:
        # No Pillow — encode as raw bytes (only used in tests, never sent over wire)
        return base64.b64encode(image.tobytes()).decode("ascii")
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
