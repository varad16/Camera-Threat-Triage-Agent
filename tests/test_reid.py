import numpy as np

from watchtower.reid import EMBED_DIM, DinoEmbedder, ReIDTracker
from watchtower.types import BoundingBox, Detection


def _det(camera_id, frame_id, label="person", conf=0.9):
    return Detection(
        label=label,
        confidence=conf,
        bbox=BoundingBox(0, 0, 32, 32),
        camera_id=camera_id,
        frame_id=frame_id,
    )


def test_embedder_output_shape():
    e = DinoEmbedder(backend="hash")
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    v = e.embed(crop)
    assert v.shape == (EMBED_DIM,)
    assert abs(float(np.linalg.norm(v)) - 1.0) < 1e-4


def test_embedder_deterministic():
    e = DinoEmbedder(backend="hash")
    crop = np.full((32, 32, 3), 100, dtype=np.uint8)
    a = e.embed(crop)
    b = e.embed(crop)
    np.testing.assert_allclose(a, b)


def test_tracker_spawns_new_id_on_first_obs():
    e = DinoEmbedder(backend="hash")
    t = ReIDTracker(e)
    crop = np.full((32, 32, 3), 100, dtype=np.uint8)
    det = _det("cam-00", 0)
    ids = t.assign([det], [crop])
    assert len(ids) == 1
    assert ids[0].startswith("T-")
    assert det.track_id == ids[0]
    assert len(t.tracks) == 1


def test_tracker_reuses_id_for_same_crop():
    e = DinoEmbedder(backend="hash")
    t = ReIDTracker(e)
    crop = np.full((32, 32, 3), 100, dtype=np.uint8)
    a = t.assign([_det("cam-00", 0)], [crop])
    b = t.assign([_det("cam-01", 1)], [crop])
    assert a[0] == b[0], "same appearance should re-use track across cameras"
    track = t.tracks[a[0]]
    assert track.cameras_seen == {"cam-00", "cam-01"}
    assert track.n_observations == 2


def test_tracker_assigns_new_id_for_different_crops():
    e = DinoEmbedder(backend="hash")
    t = ReIDTracker(e)
    # Use structured crops with different spatial patterns, not just uniform
    # solids — the hash embedder uses downsampled pixel features, so two
    # uniform crops of any colour project to nearly the same direction.
    rng = np.random.default_rng(0)
    crop_a = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    crop_b = rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
    a = t.assign([_det("cam-00", 0)], [crop_a])
    b = t.assign([_det("cam-01", 1)], [crop_b])
    assert a[0] != b[0]


def test_idf1_perfect_mapping():
    e = DinoEmbedder(backend="hash")
    t = ReIDTracker(e)
    gt = [(0, "A"), (1, "A"), (2, "B")]
    pred = [(0, "X"), (1, "X"), (2, "Y")]
    # X always maps to A; Y always to B → perfect IDF1
    assert t.idf1_pairs(gt, pred) == 1.0


def test_idf1_empty():
    e = DinoEmbedder(backend="hash")
    t = ReIDTracker(e)
    assert t.idf1_pairs([], []) == 0.0
