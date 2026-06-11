# Design notes

## Why two-stage triage?

Running GPT-4o-mini / Gemini 2.5 Flash / Claude Sonnet on every frame from
every camera is ~$0.001–0.005 per image. At 16 cameras × 5 FPS × 86,400 s/day,
that's **6.9M frames/day** — call it $7K–$35K/day in pure inference cost. Most
of those frames contain nothing actionable.

So Stage 1 is the cheap gate:

- **YOLO-World** is open-vocabulary, so we can extend the threat taxonomy at
  inference time by editing a prompt list — no retraining.
- Lightweight: 10 ms/frame on a T4 for the small variant.
- Per-detection suspicion scores are baked in (`SUSPICIOUS_CLASSES` map), and
  the frame-level score is `1 − ∏(1 − sᵢ)`. Independent-event combine, intuitive
  to tune.

Only frames above `suspicion_threshold` (default 0.4) reach Stage 2.

## Why DINOv2 for re-ID?

We need a stable identity across cameras with different angles, lighting, and
crop quality. DINOv2 is:

- Self-supervised → no person-ReID labels needed, transfers well.
- Available in small (384-d) and base (768-d) variants → tunable cost/accuracy.
- Easy to export to ONNX/TensorRT.

We pair it with **scipy's Hungarian assignment** and a rolling gallery
(EMA-updated track embeddings). Tracks die after `max_age_seconds` of no
observation. This is the simplest thing that works; for higher accuracy, swap
in a transformer-based tracker like SAM-Track or DEVA later.

## Why an MCP-style tool layer?

Three goals:

1. **Type safety:** every tool has a Pydantic args schema. Garbage in →
   structured `ToolError`, audit-logged.
2. **Confidence + HITL gates:** dangerous tools (`dispatch_security`)
   require human approval *and* a verdict-confidence floor. Default-deny on
   timeout.
3. **Audit:** every proposal and every action is persisted. If something
   went wrong, we can replay the full state.

The schema is MCP-compatible (`to_schema()` returns a JSON schema) so the same
tools can later be served to other MCP clients (Claude Desktop, custom
runners, etc.).

## Why a Postgres audit log?

- Tool calls have legal/operational consequences (real doors lock, real
  guards dispatch). We need an immutable record.
- Postgres is boring, fast for our write rate (~10 inserts/s peak per site),
  and supports JSON columns for the raw payload.
- SQLite is the local-dev / test fallback — same SQLAlchemy schema, zero
  config.

## Throughput model

Each camera produces 5 FPS. The pipeline per frame:

- Detect: ~10 ms (T4)
- Re-ID embed (only on detected crops): ~5–25 ms
- Reason (only on escalated frames, ~5–15% of total): ~250–600 ms
- Action dispatch + DB write: ~5 ms

So **steady-state CPU/GPU budget is dominated by Stage 1**. A single T4 can
comfortably handle 8–10 streams; an L4 covers 16. The reasoner runs cloud-side
and is shared across all cameras.

## Failure modes & mitigations

| Failure                         | Mitigation                                   |
|---------------------------------|----------------------------------------------|
| VLM provider down               | Fall back to stub reasoner; keep alerting    |
| Postgres unavailable            | Buffer to local SQLite, replay on reconnect  |
| Camera stream drops             | StreamManager logs dropped frames; auto-reconnect (TODO) |
| HITL approver no-reply          | Default-deny after timeout                   |
| Wrong tool args from agent      | Pydantic validation → `failed` status, no execution |
| Re-ID identity confusion        | EMA + cosine threshold; new ID after long gap |
