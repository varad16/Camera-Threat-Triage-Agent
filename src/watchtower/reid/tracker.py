"""Cross-camera re-ID.

- DinoEmbedder: produces a 384-d (DINOv2-S) or 768-d (DINOv2-B) embedding per
  detection crop. Has a deterministic 'hash' fallback for tests/CI.
- HungarianMatcher: assigns detections to existing tracks using cosine cost +
  scipy's linear_sum_assignment.
- ReIDTracker: keeps a rolling gallery of (track_id, embedding) and emits a
  stable global track_id across cameras.
"""

from __future__ import annotations

import hashlib
import logging
import time
import uuid
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from watchtower.types import Detection

logger = logging.getLogger(__name__)

EMBED_DIM = 384  # DINOv2-small


class DinoEmbedder:
    """DINOv2 image embedder. Backends: 'torch' | 'hash' (deterministic stub)."""

    def __init__(self, backend: str = "hash", model_id: str = "facebook/dinov2-small"):
        self.backend = backend
        self.model_id = model_id
        self._model = None
        self._transform = None
        if backend == "torch":
            self._init_torch()
        elif backend == "hash":
            logger.info("DinoEmbedder using 'hash' backend")
        else:
            raise ValueError(f"Unknown backend: {backend!r}")

    def _init_torch(self) -> None:
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as e:
            raise ImportError("torch backend requires [torch] extra") from e
        self._processor = AutoImageProcessor.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(self.model_id).eval()
        self._torch = torch

    # ------------------------------------------------------------------ embed
    def embed(self, crop: np.ndarray) -> np.ndarray:
        if crop.size == 0:
            return np.zeros(EMBED_DIM, dtype=np.float32)
        if self.backend == "torch":
            return self._embed_torch(crop)
        return self._embed_hash(crop)

    def embed_batch(self, crops: list[np.ndarray]) -> np.ndarray:
        return np.stack([self.embed(c) for c in crops], axis=0)

    # ---------------------------------------------------------------- backends
    def _embed_torch(self, crop: np.ndarray) -> np.ndarray:
        inputs = self._processor(images=crop, return_tensors="pt")
        with self._torch.no_grad():
            out = self._model(**inputs)
        feats = out.last_hidden_state[:, 0]  # CLS token
        v = feats.cpu().numpy().squeeze(0)
        return _l2_norm(v)

    def _embed_hash(self, crop: np.ndarray) -> np.ndarray:
        """Cheap deterministic descriptor: hash-seeded Gaussian + pixel stats.

        Same input bytes → identical vector. Different inputs → ~orthogonal
        vectors. Enough signal for tests to exercise the tracker.
        """
        if crop.ndim == 3:
            small = _resize(crop.mean(axis=2), 8, 8)
        else:
            small = _resize(crop.astype(np.float32), 8, 8)
        # Hash-seeded base vector — this is what makes different crops
        # discriminative. Without it, two same-mean crops are collinear.
        h = hashlib.sha256(crop.tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(h[:8], "big"))
        base = rng.standard_normal(EMBED_DIM).astype(np.float32)
        # Mix in a small amount of real pixel signal so same-person crops
        # from different angles can stay loosely close.
        pix = small.flatten().astype(np.float32) / 255.0 - 0.5
        base[: len(pix)] += 0.2 * pix
        return _l2_norm(base)


# ----------------------------------------------------------------------- math
def _l2_norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x) + 1e-9
    return (x / n).astype(np.float32)


def _resize(img: np.ndarray, h: int, w: int) -> np.ndarray:
    """Nearest-neighbour resize, no Pillow dep."""
    if img.shape == (h, w):
        return img
    src_h, src_w = img.shape
    ys = (np.linspace(0, src_h - 1, h)).astype(int)
    xs = (np.linspace(0, src_w - 1, w)).astype(int)
    return img[ys][:, xs]


# ----------------------------------------------------------------- assignment
@dataclass
class _Track:
    track_id: str
    embedding: np.ndarray
    last_seen: float
    cameras_seen: set[str] = field(default_factory=set)
    n_observations: int = 1


@dataclass
class ReIDConfig:
    cosine_threshold: float = 0.55  # cosine sim ≥ this to match
    max_age_seconds: float = 30.0
    ema_alpha: float = 0.2  # how quickly gallery embedding tracks new obs


class ReIDTracker:
    """Rolling gallery + Hungarian assignment for global track IDs."""

    def __init__(self, embedder: DinoEmbedder, config: ReIDConfig | None = None):
        self.embedder = embedder
        self.config = config or ReIDConfig()
        self.tracks: dict[str, _Track] = {}

    def assign(self, detections: list[Detection], crops: list[np.ndarray]) -> list[str]:
        """Return one track_id per detection. Mutates det.track_id too."""
        if not detections:
            return []
        self._gc()
        embeddings = self.embedder.embed_batch(crops) if crops else np.zeros((0, EMBED_DIM))
        track_ids = list(self.tracks.keys())

        if not track_ids:
            return self._birth_all(detections, embeddings)

        gallery = np.stack([self.tracks[t].embedding for t in track_ids])
        # cosine cost = 1 - sim. Both vectors are unit-norm.
        sim = embeddings @ gallery.T
        cost = 1.0 - sim

        # Pad to square so Hungarian doesn't choke
        n_det, n_track = cost.shape
        pad_size = max(n_det, n_track)
        big = np.full((pad_size, pad_size), 2.0, dtype=np.float32)  # 2.0 > any real cost
        big[:n_det, :n_track] = cost
        row_ind, col_ind = linear_sum_assignment(big)

        out: list[str] = [""] * n_det
        threshold_cost = 1.0 - self.config.cosine_threshold
        for r, c in zip(row_ind, col_ind, strict=False):
            if r >= n_det:
                continue
            if c >= n_track or big[r, c] > threshold_cost:
                # no good match → spawn a new track
                tid = self._birth(detections[r], embeddings[r])
                out[r] = tid
            else:
                tid = track_ids[c]
                self._update(tid, detections[r], embeddings[r])
                out[r] = tid
                detections[r].track_id = tid

        for i, tid in enumerate(out):
            if tid:
                detections[i].track_id = tid
        return out

    def idf1_pairs(self, gt: list[tuple[int, str]], pred: list[tuple[int, str]]) -> float:
        """Lightweight IDF1 over (frame_id, identity) pairs."""
        gt_set = set(gt)
        pred_set = set(pred)
        if not gt_set or not pred_set:
            return 0.0
        # majority-mapping each predicted id to the gt id it overlaps with most
        from collections import Counter, defaultdict

        cooc: dict[str, Counter] = defaultdict(Counter)
        for f, p in pred:
            for fg, g in gt:
                if f == fg:
                    cooc[p][g] += 1
        mapping = {p: cnt.most_common(1)[0][0] for p, cnt in cooc.items()}
        mapped = {(f, mapping.get(p, p)) for f, p in pred}
        tp = len(mapped & gt_set)
        fp = len(mapped - gt_set)
        fn = len(gt_set - mapped)
        denom = 2 * tp + fp + fn
        return (2 * tp / denom) if denom else 0.0

    # ----------------------------------------------------------------- helpers
    def _birth_all(self, dets: list[Detection], embs: np.ndarray) -> list[str]:
        return [self._birth(d, embs[i]) for i, d in enumerate(dets)]

    def _birth(self, det: Detection, emb: np.ndarray) -> str:
        tid = f"T-{uuid.uuid4().hex[:6]}"
        self.tracks[tid] = _Track(
            track_id=tid,
            embedding=emb.copy(),
            last_seen=det.timestamp,
            cameras_seen={det.camera_id},
        )
        det.track_id = tid
        return tid

    def _update(self, tid: str, det: Detection, emb: np.ndarray) -> None:
        t = self.tracks[tid]
        a = self.config.ema_alpha
        t.embedding = _l2_norm((1 - a) * t.embedding + a * emb)
        t.last_seen = det.timestamp
        t.cameras_seen.add(det.camera_id)
        t.n_observations += 1

    def _gc(self) -> None:
        now = time.time()
        dead = [
            t for t, v in self.tracks.items() if now - v.last_seen > self.config.max_age_seconds
        ]
        for d in dead:
            del self.tracks[d]
