"""Application layer: the single entry point the UI talks to.

Composes the model layer (``orchestrator.service.DraftcastService`` over the trained bundle), the draft
simulation engine (``simulation``), persistence of simulations (``save_load``) and the web data sources
(``api``). It owns user settings and turns raw data into view-ready structures, so UI code stays declarative.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from draftcast.api import Champion, Fetched, FetchInfo, NewsItem, TeamProfile, WebData
from draftcast.config import APP_HOME, DEFAULT_BUNDLE_DIR
from draftcast.domain.rules import ROLES
from draftcast.orchestrator.service import DraftcastService, TeamInfo
from draftcast.save_load import SavedSummary, SimulationStore
from draftcast.simulation import DraftSimulator, EngineSettings, Mode, SimulationReport

log = logging.getLogger(__name__)
SETTINGS_FILE = APP_HOME / "settings.json"
SNAPSHOT_FILE = Path(__file__).parent / "resources" / "champions_snapshot.json"   # official list, shipped offline


@dataclass
class Settings:
    ask_for_tour: bool = True
    tour_completed: bool = False

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "Settings":
        try:
            d = json.loads(path.read_text())
            return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        except (OSError, ValueError):
            return cls()

    def save(self, path: Path = SETTINGS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1))


@dataclass
class ChampionEntry:
    name: str
    title: str
    tags: list[str]
    pro_games: int          # picks in the pro data the model was trained on (0 = new to the model)


@dataclass
class MetaOverview:
    patch: str
    patch_info: FetchInfo
    patch_notes: NewsItem | None
    pro_meta: list[dict]            # presence / ban rate / win rate from the pro games in the knowledge base
    unseen_champions: list[str]     # current champions never played in the pro data
    data_window: str


class DraftcastApp:
    def __init__(self, bundle_dir: str | Path = DEFAULT_BUNDLE_DIR, simulations_dir: str | Path | None = None,
                 web: WebData | None = None, settings_path: Path = SETTINGS_FILE) -> None:
        self.service = DraftcastService(bundle_dir)
        self.saves = SimulationStore(simulations_dir) if simulations_dir else SimulationStore()
        self.web = web or WebData()
        self.settings_path = settings_path
        self.settings = Settings.load(settings_path)
        self._catalog: list[ChampionEntry] | None = None

    # ---------------------------------------------------------------------------------- general
    @property
    def ready(self) -> bool:
        return self.service.has_model

    def save_settings(self) -> None:
        self.settings.save(self.settings_path)

    # ---------------------------------------------------------------------------------- catalog
    def teams(self) -> list[TeamInfo]:
        return self.service.teams()

    def team_name(self, team_id: str) -> str:
        return self.service.team_name(team_id)

    def default_roster(self, team_id: str) -> dict[str, str]:
        return self.service.default_roster(team_id)

    def roster_options(self, team_id: str) -> dict[str, list[tuple[str, str]]]:
        return self.service.roster_options(team_id)

    def player_name(self, pid: str | None) -> str:
        return self.service.player_name(pid)

    @staticmethod
    def _snapshot_champions() -> list[Champion]:
        data = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
        return [Champion(**c) for c in data["champions"]]

    def champion_catalog(self, refresh: bool = False) -> list[ChampionEntry]:
        """Every current champion (Data Dragon, else the bundled snapshot) plus any champion in the pro data."""
        if self._catalog is not None and not refresh:
            return self._catalog
        live = self.web.ddragon.champions()
        champs = {c.name: c for c in (live.data or self._snapshot_champions())}
        kn = self.service.predictor.kn if self.ready else None
        names = set(champs) | (set(n for n in self.service.champions() if n) if self.ready else set())
        out = []
        for n in sorted(names):
            c = champs.get(n)
            out.append(ChampionEntry(n, c.title if c else "", c.tags if c else [],
                                     kn.champ(n).n_picks if kn else 0))
        self._catalog = out
        return out

    def champion_names(self) -> list[str]:
        return [c.name for c in self.champion_catalog()]

    # ---------------------------------------------------------------------------------- simulator
    def new_simulation(self, mode: Mode, team_a: str, team_b: str, series_format: str,
                       rosters: tuple[dict[str, str], dict[str, str]] | None = None, first_pick_team: int = 0,
                       blue_team: int = 0, user_team: int | None = None,
                       engine: EngineSettings | None = None) -> DraftSimulator:
        return DraftSimulator(self.service, mode, team_a, team_b, series_format, rosters, first_pick_team,
                              blue_team, user_team, engine)

    def save_simulation(self, sim: DraftSimulator | SimulationReport, name: str | None = None) -> Path:
        report = sim.report if isinstance(sim, DraftSimulator) else sim
        if name:
            report.name = name.strip()
        return self.saves.save(report)

    def saved_simulations(self) -> list[SavedSummary]:
        return self.saves.list()

    def load_simulation(self, sim_id: str) -> SimulationReport:
        return self.saves.load(sim_id)

    def resume_simulation(self, sim_id: str) -> DraftSimulator:
        return DraftSimulator.resume(self.service, self.saves.load(sim_id))

    def delete_simulation(self, sim_id: str) -> None:
        self.saves.delete(sim_id)

    # ---------------------------------------------------------------------------------- rosters
    def official_team(self, team_id: str, refresh: bool = False) -> Fetched[TeamProfile | None]:
        return self.web.leaguepedia.team(self.team_name(team_id), force=refresh)

    def roster_from_official(self, team_id: str, profile: TeamProfile) -> dict[str, str]:
        """Map an official roster onto player ids: known players keep their history; new players get a fresh id
        (the model treats them as unknown until data about them is added)."""
        by_name = {}
        for pid in self.service.predictor.kn.players:
            by_name.setdefault(self.player_name(pid).lower(), pid)
        roster = {}
        for role in ROLES:
            starters = [r for r in profile.roster if r.role == role and not r.substitute] or \
                [r for r in profile.roster if r.role == role]
            if starters:
                name = starters[0].player
                roster[role] = by_name.get(name.lower(), f"lp:{name}")
        return roster

    # ---------------------------------------------------------------------------------- information pages
    def meta_overview(self, days: int = 120) -> MetaOverview:
        version = self.web.ddragon.latest_version()
        notes = self.web.news.latest_patch_notes()
        g = self.service.bundle.store.games
        window = f"pro games {(g.started_at.max() - pd.Timedelta(days=days)):%Y-%m-%d} → {g.started_at.max():%Y-%m-%d}"
        catalog = self.champion_catalog()
        return MetaOverview(version.data or "unknown", version.info, notes.data,
                            self.service.scouting.meta(days=days, top=40),
                            [c.name for c in catalog if c.pro_games == 0], window)

    def news(self, refresh: bool = False) -> Fetched[list[NewsItem]]:
        return self.web.news.latest(force=refresh)

    def team_stats(self, team_id: str) -> dict:
        sc = self.service.scouting
        roster = self.default_roster(team_id)
        return {"record": sc.team_record(team_id), "elo": self.service.predictor.kn.team(team_id).elo,
                "roster": {r: self.player_name(p) for r, p in roster.items()},
                "pools": sc.player_pools(team_id, roster), "priorities": sc.priorities(team_id),
                "combos": sc.best_combinations(team_id)}

    def head_to_head(self, team_id: str, opponent_id: str) -> dict:
        return self.service.scouting.head_to_head(team_id, opponent_id)
