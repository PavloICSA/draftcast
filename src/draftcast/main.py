"""Draftcast entry point.

    draftcast                 launch the desktop app (native window)
    draftcast --browser       launch the app in a browser tab instead
    draftcast <command> ...   maintenance commands: build, ingest, retrain, status, report (see `draftcast -h`)
"""
from __future__ import annotations

import argparse
import multiprocessing
import sys
from pathlib import Path

from draftcast.config import DEFAULT_BUNDLE_DIR

MAINTENANCE = {"build", "ingest", "retrain", "status", "report"}


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()  # required for PyInstaller on macOS
    argv = list(sys.argv[1:] if argv is None else argv)
    if any(a in MAINTENANCE for a in argv) or "-h" in argv or "--help" in argv:
        from draftcast.cli import main as cli_main
        return cli_main(argv)
    ap = argparse.ArgumentParser(prog="draftcast", description="LoL draft simulator and win predictor")
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_DIR, help="model bundle directory")
    ap.add_argument("--browser", action="store_true", help="open in a browser tab instead of a native window")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    from draftcast.cli import _setup_logging
    _setup_logging(False)
    from draftcast.ui.shell import run
    run(args.bundle, native=not args.browser, port=args.port)
    return 0


if __name__ in {"__main__", "__mp_main__"}:
    raise SystemExit(main())
