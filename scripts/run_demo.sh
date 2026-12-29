#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

echo "Commercial Intelligence Platform"

if ! curl -fsS http://localhost:11434/api/tags >/dev/null; then
    echo "Ollama is not running. Start Ollama first."
    exit 1
fi

uv run python scripts/setup_demo.py

API_PID=""

cleanup() {
    if [ -n "$API_PID" ]; then
        kill "$API_PID" 2>/dev/null || true
    fi
}

trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

echo "Starting FastAPI..."

uv run uvicorn commercial_intelligence.api.main:app \
    --host 127.0.0.1 \
    --port 8000 &

API_PID=$!

echo "Waiting for API startup..."

READY=false

for ((i=1; i<=180; i++)); do
    if ! kill -0 "$API_PID" 2>/dev/null; then
        echo "API process stopped unexpectedly."
        exit 1
    fi

    if curl -fsS http://127.0.0.1:8000/health >/dev/null; then
        READY=true
        break
    fi

    sleep 1
done

if [ "$READY" != "true" ]; then
    echo "API startup timed out."
    exit 1
fi

echo "API ready."
echo "Starting Streamlit..."
echo "Application: http://127.0.0.1:8501"

uv run streamlit run app/streamlit_app.py \
    --server.address 127.0.0.1 \
    --server.port 8501
