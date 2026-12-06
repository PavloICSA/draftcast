"""Convert MatchStore tables into chronological, series-aware GameRecords (team A = blue in stored games)."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import pandas as pd

from draftcast.data.store import MatchStore
from draftcast.domain.rules import ActionType, DRAFT_LENGTH


@dataclass
class PlayerGame:
    player_id: str
    team: int            # 0/1
    role: str | None
    champion: str | None
    won: bool
    perf: float | None   # role-normalised performance index (None when no in-game stats)


@dataclass
class GameRecord:
    game_id: str
    series_id: str
    game_number: int
    series_format: str | None
    time: pd.Timestamp
    team_ids: tuple[str, str]
    blue_team: int
    first_pick_team: int
    winner: int
    rosters: tuple[dict[str, str], dict[str, str]]
    actions: list[tuple[int, ActionType, str, str | None]]   # (team, type, champion, role) in draft order
    players: list[PlayerGame]
    locked: frozenset[str] = frozenset()                    # Fearless lockouts from earlier games of the series
    series_score: tuple[int, int] = (0, 0)                  # games won by (A, B) before this game

    @property
    def has_full_draft(self) -> bool:
        return len(self.actions) == DRAFT_LENGTH


@dataclass
class PerfNormalizer:
    """Per-role z-scoring of player-game stats into a single performance index."""
    stats: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    METRICS = ("kda", "gold_share", "damage_share", "kp")

    @staticmethod
    def _metrics(df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "kda": ((df.kills.astype(float) + df.assists.astype(float)) / df.deaths.astype(float).clip(lower=1)).map(math.log1p),
            "gold_share": df.gold_share.astype(float),
            "damage_share": df.damage_share.astype(float),
            "kp": df.kill_participation.astype(float) / 100.0,
        }, index=df.index)

    @classmethod
    def fit(cls, players: pd.DataFrame) -> "PerfNormalizer":
        df = players[players.active.astype(bool)].dropna(subset=["kills", "deaths", "assists", "role"])
        m = cls._metrics(df)
        m["role"] = df.role
        stats = {role: {k: (float(g[k].mean()), float(g[k].std() or 1.0)) for k in cls.METRICS}
                 for role, g in m.groupby("role")}
        return cls(stats)

    def transform(self, players: pd.DataFrame) -> pd.Series:
        out = pd.Series(index=players.index, dtype=float)
        has = players.kills.notna() & players.deaths.notna() & players.role.isin(self.stats.keys())
        if has.any():
            df = players[has]
            m = self._metrics(df)
            z = []
            for k in self.METRICS:
                mu = df.role.map({r: s[k][0] for r, s in self.stats.items()})
                sd = df.role.map({r: s[k][1] for r, s in self.stats.items()})
                z.append(((m[k] - mu) / sd).clip(-3, 3))
            out[has] = sum(z) / len(z)
        return out

    def to_json(self) -> dict:
        return self.stats

    @classmethod
    def from_json(cls, d: dict) -> "PerfNormalizer":
        return cls({r: {k: tuple(v) for k, v in m.items()} for r, m in d.items()})


def records_from_store(store: MatchStore, normalizer: PerfNormalizer) -> list[GameRecord]:
    games = store.games_sorted()
    draft = store.draft.sort_values(["game_id", "seq"])
    players = store.players.copy()
    players["perf"] = normalizer.transform(players)
    draft_by_game = {g: d for g, d in draft.groupby("game_id", sort=False)}
    players_by_game = {g: p for g, p in players.groupby("game_id", sort=False)}

    # A series follows Fearless if no champion was picked in more than one of its games; older or other-format
    # series (e.g. future imports of non-Fearless events) must not get lockouts.
    picks = players[players.active.astype(bool)].dropna(subset=["champion"]).merge(
        games[["game_id", "series_id"]], on="game_id")
    repeats = picks.drop_duplicates(["series_id", "game_id", "champion"]).groupby(["series_id", "champion"]).size()
    non_fearless = set(repeats[repeats > 1].index.get_level_values(0).astype(str))

    records: list[GameRecord] = []
    series_picks: dict[str, set[str]] = {}
    series_score: dict[str, list[int]] = {}
    series_first_team: dict[str, str] = {}
    for g in games.itertuples(index=False):
        team_ids = (str(g.blue_team_id), str(g.red_team_id))
        idx = {team_ids[0]: 0, team_ids[1]: 1}
        sid = str(g.series_id)
        # series scores are tracked against a fixed team so side swaps between games are handled
        anchor = series_first_team.setdefault(sid, team_ids[0])
        wins = series_score.setdefault(sid, [0, 0])
        score = (wins[0], wins[1]) if anchor == team_ids[0] else (wins[1], wins[0])

        d = draft_by_game.get(g.game_id)
        actions = []
        if d is not None:
            for a in d.itertuples(index=False):
                if a.team_id in idx and isinstance(a.champion, str):
                    actions.append((idx[a.team_id], ActionType(a.action), a.champion,
                                    a.role if isinstance(a.role, str) else None))
        p = players_by_game.get(g.game_id)
        rosters: tuple[dict[str, str], dict[str, str]] = ({}, {})
        pgs: list[PlayerGame] = []
        if p is not None:
            for r in p.itertuples(index=False):
                if r.team_id not in idx or not r.active:   # bench players did not play this game
                    continue
                t = idx[r.team_id]
                role = r.role if isinstance(r.role, str) else None
                if role:
                    rosters[t][role] = str(r.player_id)
                pgs.append(PlayerGame(str(r.player_id), t, role, r.champion if isinstance(r.champion, str) else None,
                                      bool(r.won), None if pd.isna(r.perf) else float(r.perf)))
        fp = g.first_pick_team_id
        first_pick = idx.get(str(fp), 0) if isinstance(fp, str) or (fp is not None and not pd.isna(fp)) else 0
        winner = idx[str(g.winner_team_id)]
        records.append(GameRecord(
            game_id=str(g.game_id), series_id=sid, game_number=int(g.game_number),
            series_format=g.format if isinstance(g.format, str) else None, time=g.started_at,
            team_ids=team_ids, blue_team=0, first_pick_team=first_pick, winner=winner, rosters=rosters,
            actions=actions, players=pgs, locked=frozenset() if sid in non_fearless else frozenset(series_picks.get(sid, set())),
            series_score=score))
        picked = {c for (_, at, c, _) in actions if at is ActionType.PICK} or {pg.champion for pg in pgs if pg.champion}
        series_picks.setdefault(sid, set()).update(picked)
        winner_id = team_ids[winner]
        wins[0 if winner_id == anchor else 1] += 1
    return records
