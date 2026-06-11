from watchtower.audit import AuditLogger
from watchtower.types import (
    BoundingBox,
    Detection,
    SceneVerdict,
    ToolCall,
    TriageResult,
)


def _result(camera="cam-00", frame_id=0):
    det = Detection(
        label="person",
        confidence=0.9,
        bbox=BoundingBox(0, 0, 32, 32),
        camera_id=camera,
        frame_id=frame_id,
        suspicion_score=0.5,
        track_id="T-abc123",
    )
    verdict = SceneVerdict(
        label="loitering", severity="medium", confidence=0.7, reason="standing too long"
    )
    call = ToolCall(
        "notify_owner",
        {"channel": "sms", "message": "hi"},
        status="executed",
        result={"delivered_at": 0},
    )
    return TriageResult(
        camera_id=camera,
        frame_id=frame_id,
        timestamp=0.0,
        detections=[det],
        track_ids=["T-abc123"],
        verdict=verdict,
        tool_calls=[call],
    )


def test_audit_logger_persists_triage(tmp_path):
    db = tmp_path / "audit.db"
    a = AuditLogger(db_url=f"sqlite:///{db}")
    a.log_triage(_result())
    assert a.count_events() == 1


def test_audit_logger_persists_tool_calls(tmp_path):
    db = tmp_path / "audit.db"
    a = AuditLogger(db_url=f"sqlite:///{db}")
    a.log_triage(_result())
    with a.session() as s:
        from watchtower.audit.logger import ToolCallRow

        rows = s.query(ToolCallRow).all()
        assert len(rows) == 1
        assert rows[0].name == "notify_owner"
        assert rows[0].status == "executed"


def test_audit_logger_accepts_no_verdict(tmp_path):
    db = tmp_path / "audit.db"
    a = AuditLogger(db_url=f"sqlite:///{db}")
    r = _result()
    r.verdict = None
    a.log_triage(r)
    assert a.count_events() == 1
