"""Production-style entry point: wire everything together and run."""

from __future__ import annotations

import asyncio
import logging

import click
import yaml

from watchtower.agent import Supervisor, SupervisorConfig
from watchtower.audit import AuditLogger
from watchtower.detectors import YoloWorldDetector
from watchtower.reid import DinoEmbedder, ReIDTracker
from watchtower.streams import StreamManager, SyntheticSource
from watchtower.tools import AutoApprover, ToolDispatcher
from watchtower.types import Frame
from watchtower.vlm import SceneReasoner

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@click.command()
@click.option(
    "--streams",
    default=None,
    type=click.Path(exists=True),
    help="YAML file listing camera streams. Omit for a synthetic demo.",
)
@click.option("--detector", default="stub", type=click.Choice(["stub", "ultralytics"]))
@click.option(
    "--reasoner", default="stub", type=click.Choice(["stub", "openai", "gemini", "anthropic"])
)
@click.option("--embedder", default="hash", type=click.Choice(["hash", "torch"]))
@click.option("--db-url", default="sqlite:///watchtower_audit.db")
@click.option("--n-synthetic", default=4, type=int)
@click.option("--frames-per-stream", default=20, type=int)
@click.option(
    "--auto-approve/--no-auto-approve",
    default=True,
    help="Auto-approve HITL tool calls (demo). Default-deny in prod.",
)
def main(
    streams, detector, reasoner, embedder, db_url, n_synthetic, frames_per_stream, auto_approve
) -> None:
    # Build pipeline
    yolo = YoloWorldDetector(backend=detector)
    embed = DinoEmbedder(backend=embedder)
    tracker = ReIDTracker(embed)
    scene = SceneReasoner(backend=reasoner)
    dispatcher = ToolDispatcher(approver=AutoApprover(approve=auto_approve))
    audit = AuditLogger(db_url=db_url)

    supervisor = Supervisor(yolo, scene, tracker, dispatcher, config=SupervisorConfig())

    # Build sources
    sources: list = []
    if streams:
        with open(streams) as f:
            cfg = yaml.safe_load(f)
        for entry in cfg.get("streams", []):
            sources.append(
                SyntheticSource(
                    camera_id=entry["id"],
                    fps=entry.get("fps", 5.0),
                    n_frames=entry.get("n_frames", frames_per_stream),
                    anomaly_at_frame=entry.get("anomaly_at_frame"),
                    seed=entry.get("seed", 0),
                )
            )
    else:
        for i in range(n_synthetic):
            sources.append(
                SyntheticSource(
                    camera_id=f"cam-{i:02d}",
                    n_frames=frames_per_stream,
                    anomaly_at_frame=frames_per_stream // 2 if i % 2 == 0 else None,
                    seed=i,
                )
            )

    async def handle_frame(frame: Frame) -> None:
        result = supervisor.step(frame)
        audit.log_triage(result)
        if result.verdict is not None and result.verdict.label != "normal":
            logger.warning(
                "⚠  %s [%s]  cam=%s frame=%d  conf=%.2f  %s",
                result.verdict.label,
                result.verdict.severity,
                result.camera_id,
                result.frame_id,
                result.verdict.confidence,
                result.verdict.reason,
            )

    manager = StreamManager(sources, handle_frame, max_concurrent=16)
    asyncio.run(manager.run())

    logger.info(
        "Done. frames=%d escalation_rate=%.2f%% audited=%d",
        supervisor.frames_seen,
        supervisor.escalation_rate() * 100,
        audit.count_events(),
    )


if __name__ == "__main__":
    main()
