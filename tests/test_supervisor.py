from watchtower.agent import Supervisor, SupervisorConfig
from watchtower.detectors import YoloWorldDetector
from watchtower.reid import DinoEmbedder, ReIDTracker
from watchtower.tools import AutoApprover, ToolDispatcher
from watchtower.vlm import SceneReasoner


def _supervisor(approve=True):
    return Supervisor(
        detector=YoloWorldDetector(backend="stub"),
        reasoner=SceneReasoner(backend="stub"),
        tracker=ReIDTracker(DinoEmbedder(backend="hash")),
        dispatcher=ToolDispatcher(approver=AutoApprover(approve=approve)),
        config=SupervisorConfig(suspicion_threshold=0.3),
    )


def test_normal_frame_does_not_escalate(normal_frame):
    s = _supervisor()
    r = s.step(normal_frame)
    # may or may not produce a verdict; if it does, it should be 'normal'
    if r.verdict is not None:
        assert r.verdict.label == "normal"


def test_anomaly_frame_escalates(anomaly_frame):
    s = _supervisor()
    r = s.step(anomaly_frame)
    assert len(r.detections) > 0
    assert r.verdict is not None  # should have crossed the gate
    assert r.latency_ms["total"] > 0


def test_escalation_rate_tracks_calls(make_frame):
    s = _supervisor()
    for i in range(10):
        s.step(make_frame(frame_id=i, with_anomaly=i % 2 == 0))
    assert s.frames_seen == 10
    assert 0.0 <= s.escalation_rate() <= 1.0


def test_supervisor_emits_track_ids(anomaly_frame):
    s = _supervisor()
    r = s.step(anomaly_frame)
    if r.detections:
        # every detection has a track_id assigned
        assert all(d.track_id is not None for d in r.detections)


def test_supervisor_disabled_tools_skips_dispatch(anomaly_frame):
    s = Supervisor(
        detector=YoloWorldDetector(backend="stub"),
        reasoner=SceneReasoner(backend="stub"),
        tracker=ReIDTracker(DinoEmbedder(backend="hash")),
        dispatcher=ToolDispatcher(approver=AutoApprover(approve=True)),
        config=SupervisorConfig(suspicion_threshold=0.3, enable_tools=False),
    )
    r = s.step(anomaly_frame)
    assert r.tool_calls == []


def test_supervisor_low_confidence_no_actions(anomaly_frame):
    # Force the verdict confidence below action threshold by setting threshold high
    s = Supervisor(
        detector=YoloWorldDetector(backend="stub"),
        reasoner=SceneReasoner(backend="stub"),
        tracker=ReIDTracker(DinoEmbedder(backend="hash")),
        dispatcher=ToolDispatcher(),
        config=SupervisorConfig(action_confidence_threshold=0.99),
    )
    r = s.step(anomaly_frame)
    # tools either skipped entirely or all rejected
    for tc in r.tool_calls:
        assert tc.status in ("rejected", "proposed")
