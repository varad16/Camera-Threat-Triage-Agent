import numpy as np

from watchtower.types import BoundingBox, Detection
from watchtower.vlm import LABELS, SceneReasoner


def _det(label, conf=0.9, susp=0.5):
    return Detection(label=label, confidence=conf,
                     bbox=BoundingBox(0, 0, 32, 32),
                     camera_id="cam-00", frame_id=0,
                     suspicion_score=susp)


def test_stub_reasoner_returns_valid_verdict():
    r = SceneReasoner(backend="stub")
    img = np.zeros((96, 128, 3), dtype=np.uint8)
    v = r.reason(img, [_det("person", susp=0.5)])
    assert v.label in LABELS
    assert 0 <= v.confidence <= 1
    assert v.severity in ("low", "medium", "high", "critical")


def test_stub_reasoner_flags_weapon():
    r = SceneReasoner(backend="stub")
    img = np.zeros((96, 128, 3), dtype=np.uint8)
    v = r.reason(img, [_det("weapon", susp=0.95)])
    assert v.label == "weapon_visible"
    assert v.severity == "critical"


def test_stub_reasoner_no_detections_is_normal():
    r = SceneReasoner(backend="stub")
    img = np.zeros((96, 128, 3), dtype=np.uint8)
    v = r.reason(img, [])
    assert v.label == "normal"


def test_parse_clean_json():
    raw = '{"label": "trespasser", "confidence": 0.8, "reason": "x"}'
    v = SceneReasoner._parse(raw)
    assert v.label == "trespasser"
    assert v.confidence == 0.8
    assert v.severity == "high"


def test_parse_malformed():
    v = SceneReasoner._parse("nothing here")
    assert v.label == "unknown"
    assert v.confidence == 0.0


def test_parse_unknown_label_clamped():
    raw = '{"label": "alien_invasion", "confidence": 0.99, "reason": "x"}'
    v = SceneReasoner._parse(raw)
    assert v.label == "unknown"
