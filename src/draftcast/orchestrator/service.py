"""DraftcastService — the orchestrator between the UI and the model/data layers.

The UI never touches pandas, torch or files directly: it calls this service, which owns the loaded bundle, the
live series sessions, scouting analytics and data/model maintenance (ingest + retrain). Long operations accept a
``progress`` callback and are safe to run in a worker thread; the active bundle is swapped atomically under a
lock so live sessions keep working while a new model trains.
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from draftcast.domain.rules import ROLES, ActionType, DraftAction, DraftRuleError, DraftState, SeriesState
from draftcast.features.encoder import MatchContext
from draftcast.model.bundle import ModelBundle
from draftcast.model.pipeline import extend_vocabulary, train_new_bundle, update_bundle
from draftcast.data.grid_reader import parse_series_file
from draftcast.domain.ingame import GameState, TeamState
from draftcast.features.ingame import states_from_timeline
from draftcast.model.predictor import DraftPredictor, InGamePredictor, Recommendation
from draftcast.model.train import TrainConfig
from draftcast.orchestrator.analytics import Scouting

log = logging.getLogger(__name__)
Progress = Callable[[str], None]


@dataclass
class TeamInfo:
    team_id: str
    name: str
    league: str
    games: int
    elo: float
    last_played: str


@dataclass
class LiveView:
    """Everything the live-draft screen needs after each action."""
    team_names: tuple[str, str]
    series_format: str
    series_score: tuple[int, int]
    game_number: int
    draft: DraftState | None
    next_turn: tuple[int, str] | None          # (team index, "ban"/"pick")
    win_prob_a: float | None
    trajectory: list[float]
    recommendations: list[Recommendation]
    locked: list[str]
    series_over: bool
    ingame_available: bool = False
    ingame_minutes: list[float] = field(default_factory=list)
    ingame_curve: list[float] = field(default_factory=list)      # P(A wins) after each in-game snapshot


@dataclass
class ReplayGame:
    """A finished game from a GRID feed, replayed through the models."""
    game_number: int
    team_names: tuple[str, str]       # (blue, red); team A = blue
    winner: int
    draft_prob_a: float               # draft model, before the game
    minutes: list[float]
    curve: list[float]                # in-game model, P(blue wins) per minute
    gold_diff: list[float]


@dataclass
class SeriesSession:
    session_id: str
    team_ids: tuple[str, str]
    rosters: tuple[dict[str, str], dict[str, str]]
    series: SeriesState
    event: str = "Live session"
    draft: DraftState | None = None
    saved_game_ids: list[str] = field(default_factory=list)
    ingame: list[GameState] = field(default_factory=list)       # snapshots of the current game

    def context(self) -> MatchContext:
        return MatchContext(team_ids=self.team_ids, rosters=self.rosters, game_number=self.series.next_game_number,
                            series_format=self.series.format, series_score=self.series.score())


class NoModelError(RuntimeError):
    pass


class DraftcastService:
    def __init__(self, bundle_dir: str | Path) -> None:
        self.bundle_dir = Path(bundle_dir)
        self._lock = threading.RLock()
        self._bundle: ModelBundle | None = None
        self._predictor: DraftPredictor | None = None
        self._scouting: Scouting | None = None
        self.sessions: dict[str, SeriesSession] = {}
        if (self.bundle_dir / "manifest.json").exists():
            self._set_bundle(ModelBundle.load(self.bundle_dir))

    # ---- bundle management ----------------------------------------------------------------------
    @property
    def has_model(self) -> bool:
        return self._bundle is not None

    @property
    def bundle(self) -> ModelBundle:
        if self._bundle is None:
            raise NoModelError("no trained model yet — build one from GRID data on the Data & Model page")
        return self._bundle

    def _set_bundle(self, bundle: ModelBundle) -> None:
        with self._lock:
            self._bundle = bundle
            self._predictor = DraftPredictor(bundle)
            self._scouting = Scouting(bundle.store)

    @property
    def predictor(self) -> DraftPredictor:
        with self._lock:
            if self._predictor is None:
                self._predictor = DraftPredictor(self.bundle)
            return self._predictor

    @property
    def scouting(self) -> Scouting:
        with self._lock:
            if self._scouting is None:
                self._scouting = Scouting(self.bundle.store)
            return self._scouting

    def _knowledge_changed(self) -> None:
        with self._lock:
            self.bundle.invalidate_cache()
            self._predictor = None
            self._scouting = None

    def status(self) -> dict:
        if not self.has_model:
            return {"ready": False, "bundle_dir": str(self.bundle_dir)}
        b = self.bundle
        val = b.metrics.get("validation", {})
        ingame_val = b.metrics.get("ingame_validation", {})
        return {"ready": True, "bundle_dir": str(self.bundle_dir), "manifest": b.manifest,
                "validation": val, "ingame_validation": ingame_val, "store_games": b.store.n_games, "pending_games": len(self.pending_game_ids())}

    # ---- catalog --------------------------------------------------------------------------------
    def teams(self) -> list[TeamInfo]:
        b, kn = self.bundle, self.predictor.kn
        g = b.store.games
        out = []
        for tid in sorted(set(g.blue_team_id) | set(g.red_team_id)):
            mine = g[(g.blue_team_id == tid) | (g.red_team_id == tid)]
            league = mine.sort_values("started_at").league.dropna()
            out.append(TeamInfo(team_id=tid, name=b.store.team_name(tid),
                                league=league.iloc[-1] if len(league) else "?", games=len(mine),
                                elo=round(kn.team(tid).elo), last_played=f"{mine.started_at.max():%Y-%m-%d}"))
        return sorted(out, key=lambda t: (t.league, t.name.lower()))

    def champions(self) -> list[str]:
        return sorted(self.bundle.vocabs.champion_names())

    def default_roster(self, team_id: str) -> dict[str, str]:
        return dict(self.predictor.kn.team(team_id).last_roster)

    def roster_options(self, team_id: str) -> dict[str, list[tuple[str, str]]]:
        """Per role: (player id, label) for players who played that role for the team, most recent first,
        followed by every other known player of that role (for substitutes / transfers)."""
        b, kn = self.bundle, self.predictor.kn
        p = b.store.players.merge(b.store.games[["game_id", "started_at"]], on="game_id")
        options: dict[str, list[tuple[str, str]]] = {}
        for role in ROLES:
            mine = p[(p.team_id == team_id) & (p.role == role)].sort_values("started_at", ascending=False)
            ids = list(dict.fromkeys(mine.player_id))
            others = [pid for pid, ps in kn.players.items() if ps.main_role == role and pid not in ids]
            others.sort(key=lambda pid: b.store.player_name(pid).lower())
            options[role] = [(pid, f"{b.store.player_name(pid)} ({kn.player(pid).n} g)") for pid in ids + others]
        return options

    def player_name(self, pid: str | None) -> str:
        return self.bundle.store.player_name(pid) if pid else "—"

    def team_name(self, tid: str) -> str:
        return self.bundle.store.team_name(tid)

    # ---- live series ----------------------------------------------------------------------------
    def start_series(self, team_a: str, team_b: str, series_format: str,
                     roster_a: dict[str, str] | None = None, roster_b: dict[str, str] | None = None) -> SeriesSession:
        if team_a == team_b:
            raise DraftRuleError("pick two different teams")
        rosters = (roster_a or self.default_roster(team_a), roster_b or self.default_roster(team_b))
        session = SeriesSession(session_id=uuid.uuid4().hex[:10], team_ids=(team_a, team_b), rosters=rosters,
                                series=SeriesState(series_format))
        self.sessions[session.session_id] = session
        return session

    def set_roster(self, session: SeriesSession, team: int, role: str, player_id: str) -> None:
        rosters = [dict(session.rosters[0]), dict(session.rosters[1])]
        rosters[team][role] = player_id
        session.rosters = (rosters[0], rosters[1])

    def start_game(self, session: SeriesSession, blue_team: int, first_pick_team: int) -> DraftState:
        session.draft = session.series.new_game(first_pick_team=first_pick_team, blue_team=blue_team)
        session.ingame = []
        return session.draft

    # ---- in-game tracking -----------------------------------------------------------------------
    def add_ingame_state(self, session: SeriesSession, state: GameState) -> None:
        """Add (or replace) the snapshot for ``state.minute`` of the current game (teams in A/B order)."""
        if session.draft is None or not session.draft.is_complete:
            raise DraftRuleError("finish the draft before tracking the game")
        session.ingame = sorted([s for s in session.ingame if s.minute != state.minute] + [state],
                                key=lambda s: s.minute)

    def remove_last_ingame_state(self, session: SeriesSession) -> None:
        session.ingame = session.ingame[:-1]

    def impute_hidden_stats(self, minute: float, team: TeamState) -> TeamState:
        """Fill values a coach can't read off the broadcast (team XP, vision score) with the typical value at
        that minute in the data, keeping manual snapshots consistent with what the model was trained on."""
        t = self.bundle.store.timeline
        if not len(t):
            return team
        near = t[(t.minute - minute).abs() <= 1]
        if not len(near):
            near = t[t.minute == t.minute.max()]
        ratio = float((near.blue_xp / near.blue_gold.where(near.blue_gold > 0)).median())
        if team.xp <= 0:
            team.xp = team.gold * (ratio if ratio == ratio else 0.0)
        if team.vision <= 0:
            team.vision = float(near.blue_vision.median())
        return team

    def replay_feed(self, path: str | Path) -> list[ReplayGame]:
        """Run the draft and in-game models over every game of a GRID series feed (e.g. a just-played series)."""
        parsed = parse_series_file(path)
        timeline = pd.DataFrame(parsed.timeline)
        draft_rows = pd.DataFrame(parsed.draft)
        players = pd.DataFrame(parsed.players)
        ingame = InGamePredictor(self.bundle)
        out = []
        for g in sorted(parsed.games, key=lambda r: r["game_number"]):
            ids = (g["blue_team_id"], g["red_team_id"])
            idx = {ids[0]: 0, ids[1]: 1}
            rosters: tuple[dict, dict] = ({}, {})
            if len(players):
                for r in players[(players.game_id == g["game_id"]) & players.active].itertuples():
                    if r.role_game and r.team_id in idx:
                        rosters[idx[r.team_id]][r.role_game] = r.player_id
            actions = []
            if len(draft_rows):
                role_of = {} if not len(players) else dict(zip(players.champion[players.game_id == g["game_id"]],
                                                               players.role_game[players.game_id == g["game_id"]]))
                for d in draft_rows[draft_rows.game_id == g["game_id"]].sort_values("seq").itertuples():
                    if d.team_id in idx:
                        act = ActionType(d.action)
                        actions.append(DraftAction(idx[d.team_id], act, d.champion,
                                                   role_of.get(d.champion) if act is ActionType.PICK else None))
            fp = idx.get(g.get("first_pick_team_id"), 0)
            ctx = MatchContext(ids, rosters, g["game_number"], g.get("format"))
            prior = self.predictor.win_prob(ctx, DraftState(fp, 0, frozenset(), tuple(actions)))
            rows = timeline[timeline.game_id == g["game_id"]] if len(timeline) else timeline
            states = states_from_timeline(rows) if len(rows) else []
            out.append(ReplayGame(
                game_number=g["game_number"], team_names=(self.team_name(ids[0]), self.team_name(ids[1])),
                winner=idx[g["winner_team_id"]], draft_prob_a=prior, minutes=[s.minute for s in states],
                curve=ingame.curve(states, prior), gold_diff=[s.teams[0].gold - s.teams[1].gold for s in states]))
        return out

    def act(self, session: SeriesSession, champion: str, role: str | None = None) -> DraftState:
        if session.draft is None:
            raise DraftRuleError("start a game first")
        turn = session.draft.next_turn()
        if turn and turn[1] is ActionType.PICK and role is None:
            role = self.predictor.suggest_role(session.context(), session.draft, champion)
        session.draft = session.draft.apply(champion, role)
        return session.draft

    def undo(self, session: SeriesSession) -> None:
        if session.draft is not None:
            session.draft = session.draft.undo()

    def view(self, session: SeriesSession, top_k: int = 10) -> LiveView:
        names = (self.team_name(session.team_ids[0]), self.team_name(session.team_ids[1]))
        draft = session.draft
        if draft is None:
            return LiveView(names, session.series.format, session.series.score(), session.series.next_game_number,
                            None, None, None, [], [], sorted(session.series.fearless_locked()),
                            session.series.is_over)
        ctx = session.context()
        pred = self.predictor
        traj = pred.trajectory(ctx, draft)
        turn = draft.next_turn()
        ingame = InGamePredictor(self.bundle)
        curve = ingame.curve(session.ingame, traj[-1]) if draft.is_complete else []
        return LiveView(names, session.series.format, session.series.score(), session.series.next_game_number,
                        draft, (turn[0], turn[1].value) if turn else None, traj[-1], traj,
                        pred.recommend(ctx, draft, top_k) if turn else [], sorted(draft.locked),
                        session.series.is_over, ingame.available, [s.minute for s in session.ingame], curve)

    def preview_prematch(self, team_a: str, team_b: str, roster_a: dict[str, str], roster_b: dict[str, str],
                         blue_team: int = 0, first_pick_team: int = 0, series_format: str = "Bo3") -> float:
        ctx = MatchContext((team_a, team_b), (roster_a, roster_b), 1, series_format)
        return self.predictor.win_prob(ctx, DraftState(first_pick_team=first_pick_team, blue_team=blue_team))

    def record_result(self, session: SeriesSession, winner: int, save_to_knowledge: bool = True) -> None:
        """Close the current game. Optionally store it as a new match so team/player/champion statistics (and,
        after the next model update, the network) learn from it."""
        draft = session.draft
        if draft is None or not draft.is_complete:
            raise DraftRuleError("finish the draft before recording a result")
        game_number = session.series.next_game_number
        session.series.record(draft, winner)
        session.draft = None
        tracked, session.ingame = session.ingame, []
        if save_to_knowledge:
            with self._lock:
                gid = self.bundle.store.add_manual_game(
                    series_id=f"live-{session.session_id}", game_number=game_number, team_ids=session.team_ids,
                    rosters=session.rosters, draft=draft, winner=winner,
                    started_at=datetime.now(timezone.utc).isoformat(), event=session.event,
                    series_format=session.series.format, timeline=tracked)
                session.saved_game_ids.append(gid)
                self.bundle.save(self.bundle_dir)
                self._knowledge_changed()

    # ---- data & model maintenance ---------------------------------------------------------------
    def build_from_sources(self, grid_folder: str | Path, meta_folder: str | Path | None = None,
                           cfg: TrainConfig | None = None, progress: Progress | None = None) -> dict:
        """First-time setup: import GRID feeds (+ meta tables) and train a new model."""
        from draftcast.data.store import build_store

        store = build_store(grid_folder, meta_folder, progress=progress)
        bundle = train_new_bundle(store, cfg, progress=progress)
        bundle.save(self.bundle_dir)
        self._set_bundle(bundle)
        return self.status()

    def ingest(self, grid_folder: str | Path | None = None, meta_folder: str | Path | None = None,
               mode: str = "incremental", progress: Progress | None = None) -> dict:
        """Add new matches and adapt the model. mode: 'incremental' (fine-tune), 'full' (retrain), 'none'.

        Works on a copy of the knowledge base; live sessions keep using the current bundle until the new one
        is ready and swapped in."""
        with self._lock:  # record_result mutates the store under the same lock
            current = self.bundle
            store = current.store.copy()
        before = set(store.games.game_id)
        if grid_folder:
            n = store.ingest_grid_folder(grid_folder, progress=progress)
            if progress:
                progress(f"{n} new games from GRID feeds")
        if meta_folder:
            n = store.ingest_meta_folder(meta_folder)
            if progress:
                progress(f"{n} new games from meta tables")
        candidate = current.with_store(store)
        new_ids = (set(store.games.game_id) - before) | self._pending(candidate)
        return self._retrain(candidate, new_ids, mode, progress)

    def pending_game_ids(self) -> set[str]:
        """Games ingested after the data snapshot the network was last trained on."""
        return self._pending(self.bundle)

    @staticmethod
    def _pending(bundle: ModelBundle) -> set[str]:
        g = bundle.store.games
        snapshot = bundle.manifest.get("data_snapshot") or bundle.manifest.get("trained_at")
        if not snapshot:
            return set()
        return set(g.game_id[g.ingested_at > pd.Timestamp(snapshot)])

    def retrain(self, mode: str = "incremental", progress: Progress | None = None) -> dict:
        """Retrain on the current store, e.g. after results were recorded in the app."""
        with self._lock:
            current = self.bundle
            candidate = current.with_store(current.store.copy())
        return self._retrain(candidate, self._pending(candidate), mode, progress)

    def _retrain(self, candidate: ModelBundle, new_ids: set[str], mode: str, progress: Progress | None) -> dict:
        if mode == "full":
            fresh = train_new_bundle(candidate.store, progress=progress)
        elif mode == "incremental" and new_ids:
            fresh = update_bundle(candidate, new_ids, progress=progress)
        elif mode in ("incremental", "none"):
            fresh = extend_vocabulary(candidate)  # statistics refresh only; new entities start from UNK
        else:
            raise ValueError(f"unknown retrain mode {mode}")
        with self._lock:
            # carry over results recorded in the app while the update was running
            live = self.bundle.store
            missing = set(live.games.game_id) - set(fresh.store.games.game_id)
            if missing:
                fresh.store.add_games_from(live, missing)
                fresh.invalidate_cache()
            fresh.save(self.bundle_dir)
            self._set_bundle(fresh)
        return {"new_games": len(new_ids), "mode": mode, **self.status()}
