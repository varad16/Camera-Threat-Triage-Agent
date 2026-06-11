# Deployment

## Topology

```
   Cameras (RTSP/WebRTC)
        │
        ▼
   ┌─────────────────────┐   T4 / L4 GPU per ~8 streams
   │  Detector tier      │   YOLO-World ONNX + DINOv2 quantized
   │  (StreamManager +   │
   │   Supervisor nodes  │
   │   detect, reid)     │
   └──────────┬──────────┘
              │ escalations only
              ▼
   ┌─────────────────────┐   stateless; horizontally scalable
   │  Reasoner tier      │   calls GPT-4o-mini / Gemini / Claude
   │  (Supervisor reason │   shared across all sites
   │   + act nodes)      │
   └──────────┬──────────┘
              │
              ▼
   ┌─────────────────────┐
   │  Postgres + S3      │   audit + clip storage
   └─────────────────────┘
```

## Build steps

### 1. Detector tier (real models)

```bash
pip install "watchtower[torch]"
# YOLOv8-World will auto-download on first use.
python -m watchtower.serve \
    --detector ultralytics \
    --reasoner stub  # swap to a real one once keys are set
```

### 2. Reasoner tier (real LLM)

Pick one:

```bash
export OPENAI_API_KEY=...
python -m watchtower.serve --reasoner openai

export GOOGLE_API_KEY=...
python -m watchtower.serve --reasoner gemini

export ANTHROPIC_API_KEY=...
python -m watchtower.serve --reasoner anthropic
```

### 3. Postgres audit log

```bash
docker run -d --name watchtower-db \
    -e POSTGRES_USER=watchtower \
    -e POSTGRES_PASSWORD=pw \
    -e POSTGRES_DB=watchtower \
    -p 5432:5432 \
    postgres:16

pip install "watchtower[postgres]"
python -m watchtower.serve \
    --db-url "postgresql+psycopg://watchtower:pw@localhost/watchtower"
```

## Load testing with k6

```bash
# Install k6: https://k6.io/docs/get-started/installation/
k6 run scripts/k6_soak.js
```

A target soak: 50 concurrent synthetic streams for 6 hours. We expect:

- p95 alert latency < 1.2 s
- 0 dropped frames (StreamManager metric)
- Postgres write latency p95 < 50 ms

## Monitoring

Recommended Prometheus metrics:

- `watchtower_frames_seen_total{camera}`
- `watchtower_frames_escalated_total{camera}` — track the cost-saving ratio
- `watchtower_tool_calls_total{name, status}` — alert on `failed` status
- `watchtower_pipeline_latency_seconds{stage}` — histogram by stage
- `watchtower_dropped_frames_total{camera}` — page on >0 for any sustained period
