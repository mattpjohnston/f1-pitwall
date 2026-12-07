"""CLI entrypoint for running the f1_core Litestar + Granian causal replay server."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from granian import Granian
from granian.constants import Interfaces

from f1_core.server.app import DEFAULT_DATA_DIR, _resolve_default_web_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the live f1_core Litestar + Granian server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    parser.add_argument("--workers", type=int, default=1, help="Worker count (default: 1)")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Path to cached OpenF1 race directories.",
    )
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=_resolve_default_web_dir(),
        help="Path to static web frontend directory.",
    )
    args = parser.parse_args(argv)
    os.environ["F1STRAT_DATA_DIR"] = str(args.data_dir.resolve())
    os.environ["F1STRAT_WEB_DIR"] = str(args.web_dir.resolve())

    server = Granian(
        target="f1_core.server.app:create_default_app",
        address=args.host,
        port=args.port,
        interface=Interfaces.ASGI,
        workers=max(1, args.workers),
        factory=True,
    )
    server.serve()
    return 0


if __name__ == "__main__":
    sys.exit(main())
