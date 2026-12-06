import shutil
from pathlib import Path

import pytest

from draftcast.config import DEFAULT_BUNDLE_DIR

pytest_plugins = ["nicegui.testing.user_plugin"]

DATA_ROOT = Path(__file__).resolve().parents[2] / "stl-hackathon-2026-grid-starter"


@pytest.fixture
def bundle_copy(tmp_path) -> Path:
    """A disposable copy of the trained bundle (tests may write to it)."""
    if not (DEFAULT_BUNDLE_DIR / "manifest.json").exists():
        pytest.skip("no trained bundle; run `draftcast build` first")
    dst = tmp_path / "bundle"
    shutil.copytree(DEFAULT_BUNDLE_DIR, dst)
    return dst


@pytest.fixture
def grid_root() -> Path:
    if not (DATA_ROOT / "lol" / "series.csv").exists():
        pytest.skip("GRID dataset not found next to the project")
    return DATA_ROOT
