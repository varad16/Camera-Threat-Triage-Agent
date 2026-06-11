"""Async camera stream manager.

Pulls frames from N camera sources at a target FPS and fans them out to a
worker callback. For prod, swap `SyntheticSource` with an RTSP / WebRTC
implementation.
"""

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass

import numpy as np

from watchtower.types import Frame

logger = logging.getLogger(__name__)


class CameraSource(ABC):
    camera_id: str

    @abstractmethod
    async def frames(self) -> AsyncIterator[Frame]: ...


@dataclass
class SyntheticSource(CameraSource):
    """Generates frames with controllable suspicious content. For demos/tests."""

    camera_id: str
    fps: float = 5.0
    width: int = 128
    height: int = 96
    n_frames: int = 30
    seed: int = 0
    anomaly_at_frame: int | None = None
    intensity: float = 0.9

    async def frames(self) -> AsyncIterator[Frame]:
        rng = np.random.default_rng(self.seed)
        for i in range(self.n_frames):
            img = (
                (rng.standard_normal((self.height, self.width, 3)) * 10 + 60)
                .clip(0, 255)
                .astype(np.uint8)
            )
            if self.anomaly_at_frame is not None and i >= self.anomaly_at_frame:
                # Inject a bright rectangle
                ys = self.height // 4
                xs = self.width // 4
                img[ys : ys + self.height // 3, xs : xs + self.width // 3, :] = int(
                    255 * self.intensity
                )
            yield Frame(camera_id=self.camera_id, frame_id=i, image=img, timestamp=time.time())
            await asyncio.sleep(1.0 / self.fps)


FrameHandler = Callable[[Frame], Awaitable[None]]


class StreamManager:
    """Subscribes to N sources concurrently and dispatches frames to a handler."""

    def __init__(
        self, sources: list[CameraSource], handler: FrameHandler, max_concurrent: int = 16
    ):
        self.sources = sources
        self.handler = handler
        self.semaphore = asyncio.Semaphore(max_concurrent)
        self.dropped_frames = 0
        self.processed_frames = 0

    async def run(self) -> None:
        tasks = [asyncio.create_task(self._pump(src)) for src in self.sources]
        await asyncio.gather(*tasks)

    async def _pump(self, src: CameraSource) -> None:
        async for frame in src.frames():
            acquired = False
            try:
                # Non-blocking acquire — drop if we're full
                acquired = self.semaphore.locked() and False
                try:
                    self.semaphore.acquire_nowait()
                    acquired = True
                except (AttributeError, ValueError):
                    pass
                if not acquired:
                    try:
                        await asyncio.wait_for(self.semaphore.acquire(), timeout=0.05)
                        acquired = True
                    except asyncio.TimeoutError:
                        self.dropped_frames += 1
                        continue
                try:
                    await self.handler(frame)
                    self.processed_frames += 1
                finally:
                    self.semaphore.release()
                    acquired = False
            except Exception as e:  # noqa: BLE001
                logger.exception("frame handler raised: %s", e)
                if acquired:
                    self.semaphore.release()
