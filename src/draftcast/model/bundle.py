"""ModelBundle: the self-contained artifact the app runs on — no original dataset required.

Layout of a bundle directory::

    manifest.json     version, creation time, data coverage, training configuration
    model.pt          DraftNet weights + NetConfig
    vocabs.json       champion / player / team vocabularies (append-only)
    normalizer.json   per-role performance normalisation constants
    calibration.json  temperature scaling per draft step / game-minute band (fitted on an inner split)
    metrics.json      held-out evaluation (time split) and training history
    ingame.pt         in-game (minute-by-minute) win model, optional
    store/            compact MatchStore (derived tables) — the knowledge base that is replayed into a
                      KnowledgeState at load time and extended when new matches are ingested

Bundles are written atomically (temp dir + rename) so a failed retrain never corrupts the working model.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch

from draftcast.data.store import MatchStore
from draftcast.features.encoder import DraftEncoder, Vocabs
from draftcast.features.knowledge import KnowledgeState
from draftcast.features.records import GameRecord, PerfNormalizer, records_from_store
from draftcast.model.dataset import replay_knowledge
from draftcast.model.ingame_model import InGameConfig, InGameNet
from draftcast.model.network import DraftNet, NetConfig

BUNDLE_VERSION = 1


@dataclass
class ModelBundle:
    net: DraftNet
    vocabs: Vocabs
    normalizer: PerfNormalizer
    store: MatchStore
    metrics: dict = field(default_factory=dict)
    manifest: dict = field(default_factory=dict)
    ingame: InGameNet | None = None             # in-game (minute-by-minute) win model; optional
    calibration: dict = field(default_factory=dict)   # {"draft": StageTemperature json, "ingame": ...}
    _records: list[GameRecord] | None = field(default=None, repr=False)
    _knowledge: KnowledgeState | None = field(default=None, repr=False)

    @property
    def encoder(self) -> DraftEncoder:
        return DraftEncoder(self.vocabs)

    @property
    def records(self) -> list[GameRecord]:
        if self._records is None:
            self._records = records_from_store(self.store, self.normalizer)
        return self._records

    @property
    def knowledge(self) -> KnowledgeState:
        """Knowledge after every game in the store (what the live app predicts with)."""
        if self._knowledge is None:
            self._knowledge = replay_knowledge(self.records)
        return self._knowledge

    def with_store(self, store: MatchStore) -> "ModelBundle":
        """Same model, different knowledge base (copies vocabularies so the original stays untouched)."""
        return ModelBundle(net=self.net, vocabs=Vocabs.from_json(self.vocabs.to_json()), normalizer=self.normalizer,
                           store=store, metrics=self.metrics, manifest=dict(self.manifest), ingame=self.ingame,
                           calibration=dict(self.calibration))

    def invalidate_cache(self) -> None:
        self._records = None
        self._knowledge = None

    # ---- persistence ----------------------------------------------------------------------------
    def save(self, directory: str | Path) -> Path:
        target = Path(directory)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".bundle-", dir=target.parent))
        try:
            torch.save({"config": self.net.cfg.to_dict(), "state_dict": self.net.state_dict()}, tmp / "model.pt")
            if self.ingame is not None:
                torch.save({"config": self.ingame.cfg.to_dict(), "state_dict": self.ingame.state_dict()},
                           tmp / "ingame.pt")
            (tmp / "vocabs.json").write_text(self.vocabs.to_json())
            (tmp / "calibration.json").write_text(json.dumps(self.calibration))
            (tmp / "normalizer.json").write_text(json.dumps(self.normalizer.to_json()))
            (tmp / "metrics.json").write_text(json.dumps(self.metrics, indent=1, default=str))
            g = self.store.games
            manifest = {
                **self.manifest,
                "bundle_version": BUNDLE_VERSION,
                "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "n_games": int(len(g)),
                "n_teams": int(len(set(g.blue_team_id) | set(g.red_team_id))) if len(g) else 0,
                "n_players": int(self.store.players.player_id.nunique()) if len(self.store.players) else 0,
                "n_champions": len(self.vocabs.champion_names()),
                "data_from": str(g.started_at.min()) if len(g) else None,
                "data_to": str(g.started_at.max()) if len(g) else None,
            }
            (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1))
            self.store.save(tmp / "store")
            if target.exists():
                backup = target.with_name(target.name + ".prev")
                shutil.rmtree(backup, ignore_errors=True)
                target.rename(backup)
            tmp.rename(target)
            self.manifest = manifest
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return target

    @classmethod
    def load(cls, directory: str | Path, map_location: str = "cpu") -> "ModelBundle":
        d = Path(directory)
        if not (d / "manifest.json").exists():
            raise FileNotFoundError(f"no model bundle at {d}")
        ckpt = torch.load(d / "model.pt", map_location=map_location, weights_only=True)
        net = DraftNet(NetConfig(**ckpt["config"]))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        ingame = None
        if (d / "ingame.pt").exists():
            ig = torch.load(d / "ingame.pt", map_location=map_location, weights_only=True)
            ingame = InGameNet(InGameConfig(**ig["config"]))
            ingame.load_state_dict(ig["state_dict"])
            ingame.eval()
        return cls(net=net, vocabs=Vocabs.from_json((d / "vocabs.json").read_text()),
                   normalizer=PerfNormalizer.from_json(json.loads((d / "normalizer.json").read_text())),
                   store=MatchStore.load(d / "store"),
                   metrics=json.loads((d / "metrics.json").read_text()),
                   manifest=json.loads((d / "manifest.json").read_text()), ingame=ingame,
                   calibration=json.loads((d / "calibration.json").read_text())
                   if (d / "calibration.json").exists() else {})
