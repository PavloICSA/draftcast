# Packaging Draftcast for macOS

These steps produce a `Draftcast.dmg` that coaches and end-users can install with a double-click — no Python or terminal required.

## Prerequisites

- macOS with [Homebrew](https://brew.sh) installed
- Python virtual environment already set up (`python -m venv .venv && pip install -e .`)
- `create-dmg` installed: `brew install create-dmg`

## Steps

### 1 — Train the model

Run the training pipeline as normal. The trained bundle is written to `~/.draftcast/bundle/`.

### 2 — Copy the bundle into the app resources

```bash
cp -r ~/.draftcast/bundle/ src/draftcast/resources/bundle/
```

The `bundle/` directory is listed in `.gitignore` so the model files will not be committed.

### 3 — Build

```bash
bash scripts/build_macos.sh
```

The script activates `.venv`, runs `nicegui-pack` to produce `dist/Draftcast.app`, then calls `create-dmg` to wrap it into `dist/Draftcast.dmg`.

### 4 — Distribute

Send `dist/Draftcast.dmg` to users. They open the DMG, drag **Draftcast** to their Applications folder, and launch it like any other Mac app.

## Notes

- The build embeds the bundle inside the `.app`, so the installed app is fully self-contained.
- If a `~/.draftcast/bundle/` directory already exists on the user's machine, the app will prefer it over the embedded bundle — useful for updating models without rebuilding the installer.
