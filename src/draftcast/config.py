"""Application paths and defaults (overridable via environment variables or CLI flags)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

APP_HOME = Path(os.environ.get("DRAFTCAST_HOME", Path.home() / ".draftcast"))

# User bundle takes priority; fall back to in-app resources when the user bundle is absent.
def _default_bundle_dir() -> Path:
    user_bundle = APP_HOME / "bundle"
    if user_bundle.exists():
        return user_bundle
    # Frozen app (PyInstaller / nicegui-pack): resources live under sys._MEIPASS
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / "draftcast" / "resources" / "bundle"
    # Development: resolve relative to this file
    return Path(__file__).parent / "resources" / "bundle"

_env_bundle = os.environ.get("DRAFTCAST_BUNDLE", "")
DEFAULT_BUNDLE_DIR = Path(_env_bundle) if _env_bundle else _default_bundle_dir()
LOG_FILE = APP_HOME / "draftcast.log"

# Shown on the welcome screen, About and Contact pages. Edit the contact details for your team.
APP_INFO = {
    "name": "Draftcast",
    "tagline": "Draft simulator & win predictor",
    "version": "0.3.0",
    "team": "Pavlo Lykhovyd",
    "email": "pavel.likhovid@gmail.com",          # placeholder: replace with your team's address
    "website": "https://github.com/PavloICSA/draftcast",                                  # optional project page / repository URL
}
