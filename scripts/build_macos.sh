#!/usr/bin/env bash
# Build Draftcast.app and wrap it in a distributable DMG.
# Run from the repo root: bash scripts/build_macos.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# ── Activate virtual environment ──────────────────────────────────────────────
if [[ ! -f ".venv/bin/activate" ]]; then
  echo "ERROR: .venv not found. Run 'python -m venv .venv && pip install -e .' first." >&2
  exit 1
fi
# shellcheck source=/dev/null
source .venv/bin/activate

# ── Build the app bundle with nicegui-pack ────────────────────────────────────
echo "→ Building Draftcast.app …"
nicegui-pack \
  --name Draftcast \
  --windowed \
  --onedir \
  --add-data "src/draftcast/resources:draftcast/resources" \
  src/draftcast/main.py

echo "✓ Draftcast.app created at dist/Draftcast.app"

# ── Wrap in a DMG with create-dmg ─────────────────────────────────────────────
if ! command -v create-dmg &>/dev/null; then
  echo ""
  echo "ERROR: create-dmg is not installed." >&2
  echo "Install it with:  brew install create-dmg" >&2
  exit 1
fi

echo "→ Building Draftcast.dmg …"
rm -f dist/Draftcast.dmg

create-dmg \
  --volname "Draftcast" \
  --window-size 600 400 \
  --icon-size 128 \
  --icon "Draftcast.app" 150 185 \
  --app-drop-link 450 185 \
  dist/Draftcast.dmg \
  dist/Draftcast.app

echo "✓ Installer ready: dist/Draftcast.dmg"
