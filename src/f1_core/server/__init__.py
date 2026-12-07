"""Real-time FastAPI and WebSocket causal replay server for f1_core."""

from __future__ import annotations

from f1_core.server.app import create_app

__all__ = ["create_app"]
