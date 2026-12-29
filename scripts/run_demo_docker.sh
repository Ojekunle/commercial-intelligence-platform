#!/usr/bin/env bash
# One-command local demo. Requires Docker Engine/Desktop with Compose v2.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT="$PWD"
ACTION="${1:-start}"
case "$ACTION" in
    start|stop|status|logs|verify) ;;
    -h|--help|help)
        echo "Usage: bash scripts/run_demo_docker.sh [start|stop|status|logs|verify]"
        echo "Optional: DEMO_PORT=8503 bash scripts/run_demo_docker.sh start"
        exit 0 ;;
    *) echo "Unknown command: $ACTION" >&2; exit 2 ;;
esac
if ! command -v docker >/dev/null 2>&1 ||
   ! docker compose version >/dev/null 2>&1; then
    echo "Install Docker Desktop (Mac/Windows) or Docker Engine + Compose v2 (Linux)." >&2
    exit 1
fi
if ! docker info >/dev/null 2>&1; then
    echo "Start Docker Desktop or the Docker daemon, then retry." >&2
    exit 1
fi
PORT="${DEMO_PORT:-8501}"
if ! [[ "$PORT" =~ ^[0-9]{1,5}$ ]] || (( 10#$PORT < 1 || 10#$PORT > 65535 )); then
    echo "DEMO_PORT must be a valid TCP port." >&2
    exit 2
fi
export DEMO_PORT="$PORT"

# Store a random, project-local API key outside version control.
RUNTIME="$ROOT/artifacts/docker_demo"
ENV_FILE="$RUNTIME/.env"
if [[ ! -f "$ENV_FILE" ]]; then
    if [[ "$ACTION" != "start" ]]; then
        echo "No demo initialized yet. Run: bash scripts/run_demo_docker.sh start" >&2
        exit 1
    fi
    if ! git check-ignore -q artifacts/docker_demo/.env; then
        echo "Refusing to store credentials outside an ignored directory." >&2
        exit 1
    fi
    (
        umask 077
        mkdir -p "$RUNTIME"
        key="$(od -An -N32 -tx1 /dev/urandom | tr -d '[:space:]')"
        [[ "${#key}" == 64 ]]
        tmp="$(mktemp "$RUNTIME/.env.XXXXXX")"
        printf 'COMMERCIAL_API_KEY=%s\n' "$key" > "$tmp"
        mv "$tmp" "$ENV_FILE"
    )
fi
chmod 600 "$ENV_FILE"
# Do not let an externally exported key override this demo's own secret.
unset COMMERCIAL_API_KEY
compose() {
    docker compose --env-file "$ENV_FILE" -f "$ROOT/compose.demo.yaml" "$@"
}
verify_api() {
    # Verify from the frontend container exactly as the application calls the API.
    # No approvals or other state are modified.
    compose exec -T streamlit python - <<'PY'
import os
import httpx

base = os.environ["COMMERCIAL_API_URL"]
key = os.environ["COMMERCIAL_API_KEY"]

with httpx.Client(base_url=base, timeout=30.0) as client:
    health = client.get("/health")
    health.raise_for_status()
    payload = health.json()
    assert payload["environment"] == "synthetic_demo", payload
    assert payload["price_execution_enabled"] is False, payload
    print("PASS: synthetic-only backend; price execution disabled")

    assert client.get("/coverage").status_code == 401
    assert client.get("/coverage", headers={"X-API-Key": "invalid"}).status_code == 401
    print("PASS: missing and incorrect API keys rejected")

    headers = {"X-API-Key": key}
    coverage = client.get("/coverage", headers=headers)
    coverage.raise_for_status()
    assert coverage.json()["total_groups"] > 0
    approvals = client.get("/approvals", headers=headers)
    approvals.raise_for_status()
    print("PASS: authenticated coverage and approvals")
    print("Demo groups:", coverage.json()["total_groups"])
PY
}

case "$ACTION" in
    stop)
        compose down
        echo "Stopped. Models and governance records retained in Docker volumes."
        ;;
    status) compose ps ;;
    logs) compose logs --tail=100 -f ;;
    verify) verify_api ;;
    start)
        echo "Preparing the local Commercial Intelligence demonstration..."
        echo "The first run downloads container images and AI models; internet access and disk space are required."
        compose config --quiet
        compose up -d --wait --wait-timeout 180 ollama
        for model in qwen2.5:3b bge-m3; do
            if ! compose exec -T ollama ollama show "$model" >/dev/null 2>&1; then
                compose exec -T ollama ollama pull "$model"
            else
                echo "Model already available: $model"
            fi
        done
        compose build api
        if ! compose up -d --no-build --wait --wait-timeout 600 api streamlit; then
            compose logs --tail=80 api streamlit
            echo "Startup failed. See the logs above; run 'stop' before troubleshooting if needed." >&2
            exit 1
        fi
        verify_api
        compose ps
        echo
        echo "Open your browser: http://127.0.0.1:$PORT"
        echo "Try: Calculate a pricing recommendation for product P000088 in IT on amazon."
        echo "Stop with: bash scripts/run_demo_docker.sh stop"
        ;;
esac
