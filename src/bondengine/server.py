"""Run the HTTP API with uvicorn."""

from __future__ import annotations


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    import uvicorn

    uvicorn.run("bondengine.api:app", host=host, port=port)
