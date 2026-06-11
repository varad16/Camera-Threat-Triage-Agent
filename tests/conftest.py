import numpy as np
import pytest

from watchtower.types import Frame


def _frame(camera_id: str, frame_id: int, with_anomaly: bool, rng) -> Frame:
    img = (rng.standard_normal((96, 128, 3)) * 10 + 60).clip(0, 255).astype(np.uint8)
    if with_anomaly:
        img[20:60, 30:70, :] = 240
    return Frame(camera_id=camera_id, frame_id=frame_id, image=img)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def normal_frame(rng):
    return _frame("cam-00", 0, with_anomaly=False, rng=rng)


@pytest.fixture
def anomaly_frame(rng):
    return _frame("cam-00", 1, with_anomaly=True, rng=rng)


@pytest.fixture
def make_frame(rng):
    def _make(camera_id="cam-00", frame_id=0, with_anomaly=False):
        return _frame(camera_id, frame_id, with_anomaly, rng)

    return _make
