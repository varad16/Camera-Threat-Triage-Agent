import asyncio

import pytest

from watchtower.agent import Supervisor, SupervisorConfig
from watchtower.detectors import YoloWorldDetector
from watchtower.reid import DinoEmbedder, ReIDTracker
from watchtower.streams import StreamManager, SyntheticSource
from watchtower.tools import AutoApprover, ToolDispatcher
from watchtower.vlm import SceneReasoner


@pytest.mark.asyncio
async def test_synthetic_source_yields_frames():
    src = SyntheticSource(camera_id="cam-00", fps=50.0, n_frames=3)
    out = []
    async for f in src.frames():
        out.append(f)
    assert len(out) == 3
    assert all(f.image.shape == (96, 128, 3) for f in out)


@pytest.mark.asyncio
async def test_stream_manager_runs_multiple_sources():
    sources = [
        SyntheticSource(camera_id=f"cam-{i:02d}", fps=50.0, n_frames=3, seed=i)
        for i in range(3)
    ]
    seen = []
    async def handler(frame):
        seen.append(frame.camera_id)
    mgr = StreamManager(sources, handler, max_concurrent=4)
    await asyncio.wait_for(mgr.run(), timeout=5.0)
    assert mgr.processed_frames >= 9
    assert {"cam-00", "cam-01", "cam-02"}.issubset(set(seen))


@pytest.mark.asyncio
async def test_end_to_end_pipeline_runs():
    detector = YoloWorldDetector(backend="stub")
    reasoner = SceneReasoner(backend="stub")
    tracker = ReIDTracker(DinoEmbedder(backend="hash"))
    dispatcher = ToolDispatcher(approver=AutoApprover(approve=True))
    sup = Supervisor(detector, reasoner, tracker, dispatcher,
                     config=SupervisorConfig(suspicion_threshold=0.3))

    sources = [
        SyntheticSource(camera_id="cam-00", fps=50.0, n_frames=4,
                        anomaly_at_frame=2, seed=0),
        SyntheticSource(camera_id="cam-01", fps=50.0, n_frames=4,
                        anomaly_at_frame=None, seed=1),
    ]
    results = []
    async def handler(frame):
        results.append(sup.step(frame))

    mgr = StreamManager(sources, handler, max_concurrent=4)
    await asyncio.wait_for(mgr.run(), timeout=5.0)

    assert sup.frames_seen >= 8
    # At least some frames should have escalated to the reasoner
    verdicts = [r.verdict for r in results if r.verdict is not None]
    assert len(verdicts) > 0
