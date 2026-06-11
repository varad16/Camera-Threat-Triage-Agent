#!/usr/bin/env bash
# One-command demo: synthetic streams → triage → audit log → benchmark.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "▶ Running synthetic serve (4 cameras, 12 frames each)…"
python -m watchtower.serve \
    --detector stub \
    --reasoner stub \
    --embedder hash \
    --n-synthetic 4 \
    --frames-per-stream 12 \
    --db-url "sqlite:///demo_audit.db"

echo ""
echo "▶ Running benchmark (200 frames, 4 cameras)…"
mkdir -p results
python -m watchtower.bench \
    --n-incidents 200 \
    --n-cameras 4 \
    --frames-per-cam 50 \
    --report results/bench.json

echo ""
echo "▶ Benchmark summary:"
python -c "import json; r = json.load(open('results/bench.json')); \
  print(f'  VLM token savings: {r[\"vlm_token_savings\"]*100:.1f}%'); \
  print(f'  Incident recall:   {r[\"incident_recall\"]:.2f}'); \
  print(f'  Re-ID IDF1:        {r[\"reid_idf1\"]:.2f}'); \
  print(f'  p95 latency:       {r[\"latency_ms\"][\"total\"][\"p95\"]:.1f} ms'); \
  print(f'  Throughput:        {r[\"frames_per_second\"]:.1f} fps')"
