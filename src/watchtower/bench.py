"""Benchmark harness.

Reports:
- Stage-2 (VLM) escalation rate — i.e. how much token spend is saved vs always-on
- Recall of true-positive escalations (incident frames that crossed the gate)
- Cross-camera re-ID IDF1 on synthetic ground truth
- End-to-end latency percentiles
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import click
import numpy as np

from watchtower.agent import Supervisor, SupervisorConfig
from watchtower.detectors import YoloWorldDetector
from watchtower.reid import DinoEmbedder, ReIDTracker
from watchtower.tools import AutoApprover, ToolDispatcher
from watchtower.types import Frame
from watchtower.utils import latency_percentiles
from watchtower.vlm import SceneReasoner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _synthetic_incidents(
    n: int, n_cameras: int, frames_per: int, seed: int = 0
) -> list[tuple[Frame, bool, str]]:
    """Generate (frame, is_incident, identity) triples for benchmarking."""
    rng = np.random.default_rng(seed)
    out: list[tuple[Frame, bool, str]] = []
    # ~1 in 5 frames is an incident
    for cam in range(n_cameras):
        identity = f"person-{cam % 4}"
        for fid in range(frames_per):
            is_incident = (cam + fid) % 5 == 0
            img = (rng.standard_normal((96, 128, 3)) * 10 + 60).clip(0, 255).astype(np.uint8)
            if is_incident:
                ys, xs = 20, 30
                img[ys : ys + 40, xs : xs + 40, :] = 240
            out.append(
                (
                    Frame(
                        camera_id=f"cam-{cam:02d}", frame_id=fid, image=img, timestamp=time.time()
                    ),
                    is_incident,
                    identity if is_incident else "background",
                )
            )
            if len(out) >= n:
                return out
    return out


@click.command()
@click.option("--n-incidents", default=500, type=int)
@click.option("--n-cameras", default=4, type=int)
@click.option("--frames-per-cam", default=200, type=int)
@click.option("--report", required=True, type=click.Path())
def main(n_incidents: int, n_cameras: int, frames_per_cam: int, report: str) -> None:
    detector = YoloWorldDetector(backend="stub")
    embedder = DinoEmbedder(backend="hash")
    tracker = ReIDTracker(embedder)
    reasoner = SceneReasoner(backend="stub")
    dispatcher = ToolDispatcher(approver=AutoApprover(approve=True))
    supervisor = Supervisor(
        detector, reasoner, tracker, dispatcher, config=SupervisorConfig(suspicion_threshold=0.3)
    )

    samples = _synthetic_incidents(n_incidents, n_cameras, frames_per_cam)

    latencies: list[float] = []
    detect_latencies: list[float] = []
    reason_latencies: list[float] = []
    tp_recalled = 0
    incidents_total = 0
    gt_id_pairs: list[tuple[int, str]] = []
    pred_id_pairs: list[tuple[int, str]] = []

    t_start = time.perf_counter()
    for i, (frame, is_incident, identity) in enumerate(samples):
        r = supervisor.step(frame)
        latencies.append(r.latency_ms["total"])
        if "detect" in r.latency_ms:
            detect_latencies.append(r.latency_ms["detect"])
        if "reason" in r.latency_ms:
            reason_latencies.append(r.latency_ms["reason"])
        if is_incident:
            incidents_total += 1
            if r.verdict is not None and r.verdict.label != "normal":
                tp_recalled += 1
            gt_id_pairs.append((i, identity))
            if r.track_ids:
                pred_id_pairs.append((i, r.track_ids[0]))

    elapsed = time.perf_counter() - t_start
    recall = (tp_recalled / incidents_total) if incidents_total else float("nan")
    escalation_rate = supervisor.escalation_rate()
    vlm_savings = 1.0 - escalation_rate
    idf1 = tracker.idf1_pairs(gt_id_pairs, pred_id_pairs) if gt_id_pairs else float("nan")

    out = {
        "config": {
            "n_samples": len(samples),
            "n_cameras": n_cameras,
            "frames_per_cam": frames_per_cam,
        },
        "elapsed_seconds": elapsed,
        "frames_per_second": len(samples) / elapsed if elapsed > 0 else float("nan"),
        "escalation_rate": escalation_rate,
        "vlm_token_savings": vlm_savings,
        "incident_recall": recall,
        "reid_idf1": idf1,
        "latency_ms": {
            "total": latency_percentiles(latencies),
            "detect": latency_percentiles(detect_latencies),
            "reason": latency_percentiles(reason_latencies),
        },
    }

    Path(report).parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w") as f:
        json.dump(out, f, indent=2)

    logger.info(
        "Frames: %d  |  VLM savings: %.1f%%  |  Recall: %.2f  |  IDF1: %.2f  |  p95: %.1fms",
        len(samples),
        vlm_savings * 100,
        recall,
        idf1,
        out["latency_ms"]["total"]["p95"],
    )
    click.echo(f"✓ Wrote {report}")


if __name__ == "__main__":
    main()
