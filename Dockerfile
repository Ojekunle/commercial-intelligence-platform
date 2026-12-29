FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

COPY src/ ./src/
COPY configs/ ./configs/
COPY knowledge_base/ ./knowledge_base/
COPY demo/ ./demo/
COPY scripts/setup_demo.py ./scripts/setup_demo.py
COPY README.md ./

RUN uv sync --locked --no-dev

RUN python scripts/setup_demo.py

EXPOSE 8000

CMD ["uvicorn", "commercial_intelligence.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
