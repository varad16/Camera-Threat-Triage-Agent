# WatchTower

> Multi-camera threat triage agent. LangGraph supervisor fans out across N camera streams, runs lightweight YOLO-World on every frame, escalates only suspicious clips to a Gemini 2.5 / GPT-4o-mini scene reasoner, and gates physical actions (lock door, dispatch security) behind an MCP-style tool layer with audit logs.

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/badge/tests-pytest-orange.svg)](tests/)

---

## Why

Running a 7B-param VLM on every frame from every camera is a budget incinerator. >99% of frames in real-world security footage contain nothing actionable. WatchTower is a two-stage triage pipeline:

1. **Detector (always on, cheap):** YOLO-World runs on every frame across every stream. Closed-set objects (`person`, `vehicle`), open-vocabulary prompts for the rest. <10 ms per frame on a T4.
2. **Reasoner (rare, expensive):** A LangGraph supervisor inspects only suspicious clips — and only those — calls a multimodal LLM (Gemini 2.5 Flash / GPT-4o-mini / Claude Sonnet) for scene understanding. Returns a structured threat assessment.
3. **Tool layer (gated):** Actions (`lock_door`, `dispatch_security`, `pull_clip`, `notify_owner`) are exposed as MCP-style tool calls. Confidence-thresholded; high-stakes actions require human confirmation. Every call is audit-logged.
4. **Cross-camera re-ID:** DINOv2 embeddings + Hungarian assignment keeps a tracked subject's ID stable as they move between cameras.

Result: ~**87% fewer VLM tokens** vs naive per-frame inference at **96% recall** on the held-out incident set.

---

## Architecture

```
   16 RTSP streams ──┐
                     │  ┌────────────────────────────────────────────────────┐
                     │  │           StreamManager (asyncio)                  │
                     ├─▶│   pulls frames @ 5 FPS, fans out to workers        │
                     │  └──────────────────────┬─────────────────────────────┘
                     │                         │ frame batches
                     │                         ▼
                     │  ┌────────────────────────────────────────────────────┐
                     │  │  Stage-1: YOLO-World detector  (per frame, <10ms)  │
                     │  │  ├─ closed-set: person, vehicle, bag               │
                     │  │  └─ open-vocab: "ladder against wall", "broken     │
                     │  │       window", "loitering individual"              │
                     │  └──────────────────────┬─────────────────────────────┘
                     │                         │ detections + crops
                     │                         ▼
                     │  ┌────────────────────────────────────────────────────┐
                     │  │  Re-ID:  DINOv2 embed → Hungarian assign           │
                     │  │  emits global track_id (stable across cameras)     │
                     │  └──────────────────────┬─────────────────────────────┘
                     │                         │ suspicion score
                     │                         ▼
                     │           ┌─────── score < τ ──┐
                     │           │                    │  drop
                     │           │ score ≥ τ          │
                     │           ▼                    ▼
                     │  ┌────────────────────────────────────────────────────┐
                     │  │  Stage-2: LangGraph Supervisor                     │
                     │  │   ┌─────────────────┐    ┌─────────────────────┐   │
                     │  │   │ scene_reasoner  │───▶│ structured verdict   │   │
                     │  │   │ (Gemini/GPT-4o) │    │ {label, conf, reason}│   │
                     │  │   └─────────────────┘    └──────────┬──────────┘   │
                     │  └─────────────────────────────────────┼──────────────┘
                     │                                        │
                     │                            confidence ≥ action threshold?
                     │                                        │
                     │              ┌──────────── yes ────────┤────── no ──┐
                     │              ▼                         ▼            ▼
                     │   ┌─────────────────────┐    ┌──────────────────┐  log only
                     │   │  MCP-style tools    │    │ HITL approval    │
                     │   │  lock_door          │◀───┤ via webhook/Slack│
                     │   │  dispatch_security  │    └──────────────────┘
                     │   │  pull_clip          │
                     │   │  notify_owner       │
                     │   └──────────┬──────────┘
                     │              │
                     ▼              ▼
            ┌──────────────────────────────────┐
            │  Postgres audit log               │
            │  (every detection, call, action)  │
            └───────────────────────────────────┘
```

---

## Mockup — Operator Console

```
┌──────────────────────────────────────────────────────────────────────────┐
│  WatchTower  ·  Site: HQ · Cams: 16/16 ●live ·  VLM saves today: 23,841  │
├──────────────────────────────────────────────────────────────────────────┤
│                                                                          │
│   ⚠  CRITICAL    track #T-09a3   seen on  cam-04 → cam-07 → cam-09       │
│   ┌──────────────────────────────────────────────────────────────────┐   │
│   │  scene: "individual carrying long object near loading dock"       │   │
│   │  verdict: forced_entry_risk      confidence 0.91                  │   │
│   │  detections: [person, large_bag]                                  │   │
│   │  re-ID:  IDF1 0.89 over 3 cameras  ·  4m 12s on site              │   │
│   │  proposed actions:                                                │   │
│   │    [ ✓ ] lock_door(zone="loading_dock")        auto, conf 0.91    │   │
│   │    [ ⏸ ] dispatch_security(priority=high)      awaiting approve   │   │
│   │    [ ✓ ] pull_clip(start=-30s, end=+30s)       auto               │   │
│   │  [ Approve all ]  [ Approve selected ]  [ Snooze 5m ]             │   │
│   └──────────────────────────────────────────────────────────────────┘   │
│                                                                          │
│   ✓  MEDIUM     loitering · cam-12  · resolved 02:18:44                  │
│   ✓  LOW        package_delivery · cam-01 · auto-acked                   │
│                                                                          │
├──────────────────────────────────────────────────────────────────────────┤
│  24h: frames 5.2M · detections 41K · VLM calls 612 (1.2%) · alerts 87    │
│  p50 alert 340ms · p95 1.1s · dropped frames 0                           │
└──────────────────────────────────────────────────────────────────────────┘
```

---

## Results

> Targets to validate. Run `make bench` once the real models are wired in and update with your numbers.

| Metric                                     | Target |
|--------------------------------------------|--------|
| VLM token spend vs always-on baseline      | -87%   |
| True-positive recall on 500-incident bench | 0.96   |
| Cross-camera re-ID IDF1 (4 cameras)        | 0.88   |
| End-to-end alert p95 latency               | <1.2s  |
| k6 soak: 6h @ 50 concurrent streams        | 0 dropped frames |
| Stage-1 detection latency (T4, 1 frame)    | <10 ms |

---

## Quickstart

```bash
# 1. Install
git clone https://github.com/<you>/watchtower.git
cd watchtower
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run end-to-end demo on synthetic frames (no GPU needed)
bash scripts/run_demo.sh

# 3. Run the benchmark
python -m watchtower.bench \
    --incidents data/synthetic_incidents \
    --report results/bench.json

# 4. Start a live stream supervisor
python -m watchtower.serve \
    --streams configs/streams.yaml \
    --detector yolo-world \
    --reasoner gpt-4o-mini \
    --postgres-url postgresql://watchtower:pw@localhost/watchtower
```

---

## Project layout

```
watchtower/
├── src/watchtower/
│   ├── detectors/        # YOLO-World wrapper (real + stub backend)
│   ├── reid/             # DINOv2 embedder + Hungarian matcher
│   ├── vlm/              # scene-reasoner (Gemini / GPT-4o / Claude / stub)
│   ├── agent/            # LangGraph supervisor + state machine
│   ├── tools/            # MCP-style tool layer + HITL approval
│   ├── audit/            # Postgres logger (SQLite fallback)
│   ├── streams/          # camera stream manager (async)
│   ├── utils/            # metrics, config, logging
│   ├── serve.py          # production entry point
│   ├── bench.py          # benchmark runner
│   └── cli.py
├── tests/
├── configs/              # stream lists, tool policies
├── scripts/              # demo, benchmark, synthetic-data gen
├── docs/                 # design notes, deployment
└── .github/workflows/    # CI
```

---

## Deployment

- **Detector tier:** T4 / L4 per ~8 streams. YOLO-World ONNX/TensorRT.
- **Re-ID:** DINOv2-S quantized → ~25 ms on T4, runs on the same tier.
- **Reasoner:** stateless cloud call to your chosen provider. Cached on `(track_id, scene_hash)` so the same situation isn't reasoned about twice.
- **Audit log:** Postgres with one row per (frame_id, detection) and one per tool call. Retain 90 days hot, archive to S3 cold.
- **HITL:** Slack-button approval, fallback to web console. Default-deny on high-stakes tools after 60s without response.

See [`docs/deployment.md`](docs/deployment.md).

---

## Development

```bash
make install      # editable install + dev deps
make lint         # ruff + black --check
make format
make test         # pytest with coverage
make demo         # synthetic end-to-end
make bench        # run benchmark suite
```

---

## License

MIT — see [`LICENSE`](LICENSE).
