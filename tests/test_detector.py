from watchtower.detectors import YoloWorldDetector, aggregate_suspicion


def test_detector_on_blank_frame_few_detections(normal_frame):
    d = YoloWorldDetector(backend="stub")
    out = d.detect(normal_frame)
    assert isinstance(out, list)
    # blank frame: expect very few high-suspicion detections
    high = [x for x in out if x.suspicion_score > 0.4]
    assert len(high) <= 3


def test_detector_on_anomaly_returns_detections(anomaly_frame):
    d = YoloWorldDetector(backend="stub")
    out = d.detect(anomaly_frame)
    assert len(out) > 0
    # at least one high-suspicion detection
    assert max(x.suspicion_score for x in out) > 0.3


def test_aggregate_suspicion_in_unit_range(anomaly_frame):
    d = YoloWorldDetector(backend="stub")
    dets = d.detect(anomaly_frame)
    s = aggregate_suspicion(dets)
    assert 0.0 <= s <= 1.0


def test_aggregate_suspicion_empty():
    assert aggregate_suspicion([]) == 0.0


def test_detector_deterministic(anomaly_frame):
    d = YoloWorldDetector(backend="stub")
    a = d.detect(anomaly_frame)
    b = d.detect(anomaly_frame)
    assert [x.label for x in a] == [x.label for x in b]
