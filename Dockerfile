# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.11.16 AS uv

FROM python:3.12.11-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv

ENV UV_FROZEN=1 \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# Dependency layer (cached unless the lockfile changes). Dev group included so the
# invariant / QuantLib-parity suite can run inside the same image.
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --no-install-project

COPY src ./src
COPY tests ./tests
COPY scripts ./scripts
COPY data ./data
RUN uv sync

EXPOSE 8000
# One-command end-to-end run: generate sample data, price it, solve yields,
# run the invariant suite, print benchmarks.
CMD ["bondengine", "demo"]
