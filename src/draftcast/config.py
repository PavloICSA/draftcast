"""Application paths and defaults (overridable via environment variables or CLI flags)."""
from __future__ import annotations

import os
from pathlib import Path

APP_HOME = Path(os.environ.get("DRAFTCAST_HOME", Path.home() / ".draftcast"))
DEFAULT_BUNDLE_DIR = Path(os.environ.get("DRAFTCAST_BUNDLE", APP_HOME / "bundle"))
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
