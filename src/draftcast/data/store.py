"""MatchStore: the compact, self-contained knowledge base the model is trained on and keeps growing.

It holds only flat derived tables (games, draft actions, player-games) plus an entity catalog, so the app runs
without the original GRID dataset. New data (more GRID feeds, a meta folder, or results recorded in the app) is
merged incrementally and deduplicated by game id.
"""
from __future__ import annotations

import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import pandas as pd

from draftcast.data.grid_reader import ParsedSeries, parse_series_file
from draftcast.data.roles import career_main_role, refine_roles
from draftcast.domain.ingame import GameState, TeamState
from draftcast.domain.rules import ActionType, DraftState

log = logging.getLogger(__name__)

GAME_COLUMNS = ["game_id", "series_id", "game_number", "format", "event", "league", "stage", "started_at", "patch",
                "duration_s", "blue_team_id", "red_team_id", "first_pick_team_id", "winner_team_id",
                "gold_diff_15", "source", "ingested_at"]
DRAFT_COLUMNS = ["game_id", "seq", "action", "team_id", "champion", "role"]
TIMELINE_COLUMNS = ["game_id", "minute", "second"] + [f"{side}_{f}" for side in ("blue", "red")
                                                        for f in TeamState.field_names()]
PLAYER_COLUMNS = ["game_id", "team_id", "player_id", "active", "champion", "role_game", "role", "won", "kills",
                  "deaths", "assists", "gold_share", "damage_share", "vision", "kill_participation",
                  "vote_top", "vote_mid", "vote_bot"]

ProgressFn = Callable[[str], None]


def _league_of(event: str | None) -> str | None:
    return event.split(" - ")[0].strip() if isinstance(event, str) and " - " in event else event


def _concat(old: pd.DataFrame, new: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    parts = [x for x in (old, new) if len(x)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)


def _parse_job(args: tuple[str, dict]) -> ParsedSeries:
    path, meta = args
    try:
        return parse_series_file(path, meta)
    except Exception as exc:  # a single corrupt feed must not abort a bulk import
        log.warning("failed to parse %s: %s", path, exc)
        return ParsedSeries()


@dataclass
class Catalog:
    team_names: dict[str, str] = field(default_factory=dict)
    player_names: dict[str, str] = field(default_factory=dict)
    champions: set[str] = field(default_factory=set)

    def to_json(self) -> dict:
        return {"team_names": self.team_names, "player_names": self.player_names,
                "champions": sorted(self.champions)}

    @classmethod
    def from_json(cls, d: dict) -> "Catalog":
        return cls(dict(d.get("team_names", {})), dict(d.get("player_names", {})), set(d.get("champions", [])))


class MatchStore:
    def __init__(self, games: pd.DataFrame | None = None, draft: pd.DataFrame | None = None,
                 players: pd.DataFrame | None = None, catalog: Catalog | None = None,
                 timeline: pd.DataFrame | None = None) -> None:
        self.timeline = timeline if timeline is not None else pd.DataFrame(columns=TIMELINE_COLUMNS)
        self.games = games if games is not None else pd.DataFrame(columns=GAME_COLUMNS)
        self.draft = draft if draft is not None else pd.DataFrame(columns=DRAFT_COLUMNS)
        self.players = players if players is not None else pd.DataFrame(columns=PLAYER_COLUMNS)
        self.catalog = catalog or Catalog()

    # ---- persistence ----------------------------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.games.to_parquet(d / "games.parquet", index=False)
        self.draft.to_parquet(d / "draft.parquet", index=False)
        self.players.to_parquet(d / "players.parquet", index=False)
        self.timeline.to_parquet(d / "timeline.parquet", index=False)
        (d / "catalog.json").write_text(json.dumps(self.catalog.to_json(), ensure_ascii=False, indent=1))

    @classmethod
    def load(cls, directory: str | Path) -> "MatchStore":
        d = Path(directory)
        games = pd.read_parquet(d / "games.parquet").reindex(columns=GAME_COLUMNS)
        games["ingested_at"] = pd.to_datetime(games.ingested_at, utc=True).fillna(pd.Timestamp(0, tz="UTC"))
        timeline = pd.read_parquet(d / "timeline.parquet") if (d / "timeline.parquet").exists() else None
        return cls(games, pd.read_parquet(d / "draft.parquet"), pd.read_parquet(d / "players.parquet"),
                   Catalog.from_json(json.loads((d / "catalog.json").read_text())), timeline)

    @property
    def snapshot(self) -> str:
        """Ingestion watermark: games ingested after it are newer than a model trained at this snapshot."""
        return str(self.games.ingested_at.max()) if len(self.games) else ""

    def add_games_from(self, other: "MatchStore", game_ids: set[str]) -> int:
        """Copy the given games (with their draft and player rows) from another store."""
        return self._merge(other.games[other.games.game_id.isin(game_ids)],
                           other.draft[other.draft.game_id.isin(game_ids)],
                           other.players[other.players.game_id.isin(game_ids)],
                           other.timeline[other.timeline.game_id.isin(game_ids)])

    def copy(self) -> "MatchStore":
        return MatchStore(self.games.copy(), self.draft.copy(), self.players.copy(),
                          Catalog.from_json(self.catalog.to_json()), self.timeline.copy())

    # ---- views ----------------------------------------------------------------------------------
    @property
    def n_games(self) -> int:
        return len(self.games)

    def games_sorted(self) -> pd.DataFrame:
        return self.games.sort_values(["started_at", "series_id", "game_number"], kind="stable")

    def team_name(self, team_id: str) -> str:
        return self.catalog.team_names.get(team_id, team_id)

    def player_name(self, player_id: str) -> str:
        return self.catalog.player_names.get(player_id, player_id)

    # ---- ingestion ------------------------------------------------------------------------------
    def ingest_grid_folder(self, folder: str | Path, progress: ProgressFn | None = None,
                           workers: int | None = None) -> int:
        """Import every GRID feed in ``folder`` (uses ``series.csv`` there for event/stage when present).
        Returns the number of new games added."""
        folder = Path(folder)
        index: dict[str, dict] = {}
        series_csv = folder / "series.csv"
        if series_csv.exists():
            with open(series_csv, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    index[Path(row.get("file", "")).name] = {"event": row.get("event"), "stage": row.get("stage"),
                                                             "series_id": row.get("series_id")}
        files = sorted([*folder.glob("*.jsonl.zst"), *folder.glob("*.jsonl")])
        if not files:
            raise FileNotFoundError(f"no GRID feeds (*.jsonl.zst / *.jsonl) found in {folder}")
        # skip series we already hold full feed data for (meta-only series are re-parsed to upgrade them)
        known_series = set(self.games.series_id[self.games.source == "grid"].astype(str)) if len(self.games) else set()
        jobs = [(str(f), index.get(f.name, {})) for f in files
                if index.get(f.name, {}).get("series_id") not in known_series]  # dedup again by game id on merge
        parsed = ParsedSeries()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, part in enumerate(pool.map(_parse_job, jobs, chunksize=4), 1):
                parsed.games += part.games
                parsed.draft += part.draft
                parsed.players += part.players
                parsed.timeline += part.timeline
                if progress and (i % 50 == 0 or i == len(jobs)):
                    progress(f"parsed {i}/{len(jobs)} feeds")
        for g in parsed.games:  # broadcast names are only a fallback when the meta catalog lacks the team
            for side in ("blue", "red"):
                name = g.pop(f"{side}_team_name", None)
                self.catalog.team_names.setdefault(g[f"{side}_team_id"], name or g[f"{side}_team_id"])
        for p in parsed.players:
            name = p.pop("player_name", None)
            if name:
                self.catalog.player_names.setdefault(p["player_id"], name)
        return self._merge(pd.DataFrame(parsed.games), pd.DataFrame(parsed.draft), pd.DataFrame(parsed.players),
                           pd.DataFrame(parsed.timeline))

    def ingest_meta_folder(self, folder: str | Path, add_games: bool = True) -> int:
        """Use GRID ``meta/`` tables: canonical (latest) team/player names, the champion catalog and, when
        ``add_games``, LoL games present in ``games.csv``/``rosters.csv`` but missing from the store (results and
        rosters only, no draft order). Import feeds first so only genuinely missing games are added."""
        folder = Path(folder)

        def lol(name: str) -> pd.DataFrame:
            p = folder / name
            if not p.exists():
                return pd.DataFrame()
            df = pd.read_csv(p, dtype=str)
            return df[df.get("title", "lol") == "lol"] if "title" in df else df

        teams, players, chars = lol("teams.csv"), lol("players.csv"), lol("characters.csv")
        if len(teams):
            self.catalog.team_names.update(dict(zip(teams.team_id, teams.name)))
        if len(players):
            self.catalog.player_names.update(dict(zip(players.player_id, players.name)))
        if len(chars):
            self.catalog.champions.update(chars.name.dropna())

        if not add_games:
            return 0
        mgames, rosters = lol("games.csv"), lol("rosters.csv")
        if not len(mgames):
            return 0
        missing = mgames[~mgames.game_id.isin(set(self.games.game_id))]
        missing = missing[missing.finished.str.lower() == "true"] if "finished" in missing else missing
        if not len(missing):
            return 0
        series_event = {}
        if len(self.games):
            series_event = self.games.drop_duplicates("series_id").set_index("series_id").event.to_dict()
        g_rows, p_rows = [], []
        for r in missing.itertuples():
            blue_is_1 = r.team1_side == "blue"
            g_rows.append({
                "game_id": r.game_id, "series_id": r.series_id, "game_number": int(r.game_number),
                "format": None, "event": series_event.get(r.series_id), "stage": None, "started_at": r.started_at,
                "patch": r.patch, "duration_s": None,
                "blue_team_id": r.team1_id if blue_is_1 else r.team2_id,
                "red_team_id": r.team2_id if blue_is_1 else r.team1_id,
                "first_pick_team_id": None, "winner_team_id": r.winner_team_id, "gold_diff_15": None,
                "source": "meta"})
            for rr in rosters[rosters.game_id == r.game_id].itertuples():
                p_rows.append({"game_id": r.game_id, "team_id": rr.team_id, "player_id": rr.player_id,
                               "active": rr.participation_status == "active", "champion": rr.character_name,
                               "role_game": None, "won": rr.team_id == r.winner_team_id})
        return self._merge(pd.DataFrame(g_rows), pd.DataFrame(columns=DRAFT_COLUMNS), pd.DataFrame(p_rows))

    def add_manual_game(self, *, series_id: str, game_number: int, team_ids: tuple[str, str],
                        rosters: tuple[dict[str, str], dict[str, str]], draft: DraftState, winner: int,
                        started_at: str, event: str = "Manual entry", series_format: str | None = None,
                        timeline: list[GameState] | None = None) -> str:
        """Record a game drafted in the app (draft + rosters + winner, plus any in-game snapshots tracked;
        no player stats). ``timeline`` states are in team A/B order."""
        game_id = f"manual-{series_id}-{game_number}"
        blue = team_ids[draft.blue_team]
        red = team_ids[1 - draft.blue_team]
        games = pd.DataFrame([{
            "game_id": game_id, "series_id": series_id, "game_number": game_number, "format": series_format,
            "event": event, "stage": None, "started_at": started_at, "patch": None, "duration_s": None,
            "blue_team_id": blue, "red_team_id": red, "first_pick_team_id": team_ids[draft.first_pick_team],
            "winner_team_id": team_ids[winner], "gold_diff_15": None, "source": "manual"}])
        draft_rows = [{"game_id": game_id, "seq": i + 1, "action": a.action.value, "team_id": team_ids[a.team],
                       "champion": a.champion} for i, a in enumerate(draft.actions)]
        player_rows = []
        for t in (0, 1):
            for a in draft.picks(t):
                pid = rosters[t].get(a.role)
                if pid:
                    player_rows.append({"game_id": game_id, "team_id": team_ids[t], "player_id": pid, "active": True,
                                        "champion": a.champion, "role_game": a.role, "won": winner == t})
        tl_rows = []
        for st in timeline or []:
            row = {"game_id": game_id, "minute": int(st.minute), "second": float(st.minute) * 60}
            for side, t in (("blue", draft.blue_team), ("red", 1 - draft.blue_team)):
                row.update({f"{side}_{k}": v for k, v in st.teams[t].to_dict().items()})
            tl_rows.append(row)
        self._merge(games, pd.DataFrame(draft_rows), pd.DataFrame(player_rows), pd.DataFrame(tl_rows))
        return game_id

    # ---- internals ------------------------------------------------------------------------------
    def _merge(self, games: pd.DataFrame, draft: pd.DataFrame, players: pd.DataFrame,
               timeline: pd.DataFrame | None = None) -> int:
        """Add unseen games. A GRID feed for a game known only from meta tables (result + rosters) replaces
        that thinner record, since the feed adds the draft order and in-game stats."""
        if games.empty:
            return 0
        if len(self.games) and "source" in games:
            thin = set(self.games.game_id[self.games.source == "meta"])
            upgrades = set(games.game_id[games.source == "grid"]) & thin
            if upgrades:
                self.games = self.games[~self.games.game_id.isin(upgrades)].reset_index(drop=True)
                self.draft = self.draft[~self.draft.game_id.isin(upgrades)].reset_index(drop=True)
                self.players = self.players[~self.players.game_id.isin(upgrades)].reset_index(drop=True)
                self.timeline = self.timeline[~self.timeline.game_id.isin(upgrades)].reset_index(drop=True)
                log.info("upgrading %d meta-only games with their GRID feeds", len(upgrades))
        new_ids = set(games.game_id) - set(self.games.game_id)
        if not new_ids:
            return 0
        games = games[games.game_id.isin(new_ids)].reindex(columns=GAME_COLUMNS)
        games["league"] = games.event.map(_league_of)
        games["ingested_at"] = pd.Timestamp.now(tz="UTC")
        draft = draft[draft.game_id.isin(new_ids)].reindex(columns=DRAFT_COLUMNS) if len(draft) else \
            pd.DataFrame(columns=DRAFT_COLUMNS)
        players = players[players.game_id.isin(new_ids)].reindex(columns=PLAYER_COLUMNS) if len(players) else \
            pd.DataFrame(columns=PLAYER_COLUMNS)

        self.games = _concat(self.games, games, GAME_COLUMNS)
        self.draft = _concat(self.draft, draft, DRAFT_COLUMNS)
        self.players = _concat(self.players, players, PLAYER_COLUMNS)
        if timeline is not None and len(timeline):
            timeline = timeline[timeline.game_id.isin(new_ids)].reindex(columns=TIMELINE_COLUMNS)
            self.timeline = _concat(self.timeline, timeline, TIMELINE_COLUMNS)
        self._normalise()
        self.catalog.champions.update(self.players.champion.dropna())
        self.catalog.champions.update(self.draft.champion.dropna())
        log.info("merged %d new games (store now %d)", len(new_ids), len(self.games))
        return len(new_ids)

    def _normalise(self) -> None:
        g = self.games
        for c in ("game_id", "series_id", "blue_team_id", "red_team_id", "first_pick_team_id", "winner_team_id"):
            g[c] = g[c].astype("string")
        g["started_at"] = pd.to_datetime(g.started_at, utc=True, format="ISO8601")
        g["ingested_at"] = pd.to_datetime(g.ingested_at, utc=True).fillna(pd.Timestamp(0, tz="UTC"))
        g["game_number"] = g.game_number.astype(int)
        p = self.players
        p["active"] = p.active.fillna(True).astype(bool)
        p["won"] = p.won.astype(bool)
        for c in ("vote_top", "vote_mid", "vote_bot"):
            p[c] = p[c].fillna(0).astype(int)
        # roles: refine per-game evidence with career priors, then fill games without evidence (meta/manual)
        p["role"] = refine_roles(p)
        main = career_main_role(p)
        p["role"] = p.role.fillna(p.player_id.map(main))
        # propagate the played role onto pick actions
        role_of = p.dropna(subset=["champion"]).drop_duplicates(["game_id", "champion"]) \
            .set_index(["game_id", "champion"]).role
        d = self.draft
        d["seq"] = d.seq.astype(int)
        keys = list(zip(d.game_id, d.champion))
        d["role"] = [role_of.get(k) if a == ActionType.PICK.value else None for k, a in zip(keys, d.action)]


def build_store(lol_folder: str | Path, meta_folder: str | Path | None = None,
                progress: ProgressFn | None = None) -> MatchStore:
    store = MatchStore()
    if meta_folder:
        store.ingest_meta_folder(meta_folder, add_games=False)  # canonical names + champion catalog first
    n = store.ingest_grid_folder(lol_folder, progress=progress)
    if progress:
        progress(f"imported {n} games from GRID feeds")
    if meta_folder:
        extra = store.ingest_meta_folder(meta_folder)
        if progress:
            progress(f"added {extra} games known only from meta tables")
    return store
