from watchtower.tools import (
    DEFAULT_TOOLS,
    AutoApprover,
    DispatcherConfig,
    LockDoor,
    ToolDispatcher,
    propose_actions,
)
from watchtower.types import SceneVerdict, ToolCall


def test_lock_door_validates_and_executes():
    tool = LockDoor()
    args = tool.validate({"zone": "loading-dock", "duration_seconds": 60})
    result = tool.execute(args)
    assert result["locked_zone"] == "loading-dock"


def test_dispatcher_executes_low_stakes_tool():
    d = ToolDispatcher()
    call = ToolCall("pull_clip", {"camera_id": "cam-00"}, status="proposed")
    out = d.dispatch(call, verdict_confidence=0.9)
    assert out.status == "executed"
    assert out.result is not None


def test_dispatcher_rejects_low_confidence():
    d = ToolDispatcher()
    call = ToolCall("lock_door", {"zone": "z"}, status="proposed")
    out = d.dispatch(call, verdict_confidence=0.4)   # below LockDoor min 0.75
    assert out.status == "rejected"


def test_dispatcher_hitl_approved():
    d = ToolDispatcher(approver=AutoApprover(approve=True))
    call = ToolCall("dispatch_security", {"location": "z", "priority": "high"},
                    status="proposed")
    out = d.dispatch(call, verdict_confidence=0.9)
    assert out.status == "executed"


def test_dispatcher_hitl_denied():
    d = ToolDispatcher(approver=AutoApprover(approve=False))
    call = ToolCall("dispatch_security", {"location": "z"}, status="proposed")
    out = d.dispatch(call, verdict_confidence=0.9)
    assert out.status == "rejected"


def test_dispatcher_unknown_tool_fails():
    d = ToolDispatcher()
    call = ToolCall("delete_universe", {}, status="proposed")
    out = d.dispatch(call, verdict_confidence=0.99)
    assert out.status == "failed"


def test_dispatcher_invalid_args_fails():
    d = ToolDispatcher()
    call = ToolCall("lock_door", {"wrong_field": "x"}, status="proposed")
    out = d.dispatch(call, verdict_confidence=0.99)
    assert out.status == "failed"


def test_propose_actions_for_weapon():
    v = SceneVerdict(label="weapon_visible", severity="critical",
                     confidence=0.95, reason="x")
    proposals = propose_actions(v, "cam-00")
    names = {p.name for p in proposals}
    assert "lock_door" in names
    assert "dispatch_security" in names
    assert "notify_owner" in names


def test_propose_actions_for_normal_is_empty():
    v = SceneVerdict("normal", "low", 0.99, "ok")
    assert propose_actions(v, "cam-00") == []


def test_default_tools_have_schemas():
    for t in DEFAULT_TOOLS:
        schema = t.to_schema()
        assert "name" in schema
        assert "args_schema" in schema


def test_dispatcher_config_attached():
    d = ToolDispatcher(config=DispatcherConfig(hitl_timeout_seconds=10.0))
    assert d.config.hitl_timeout_seconds == 10.0
