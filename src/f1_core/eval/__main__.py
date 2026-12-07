"""Module entrypoint for `python -m f1_core.eval`."""

from __future__ import annotations

import sys

from f1_core.eval.cli import main

if __name__ == "__main__":
    sys.exit(main())
