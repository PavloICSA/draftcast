"""KnowledgeState: everything known about teams, players and champions *as of a point in time*.

It is updated game by game in chronological order. Training reads it *before* applying each game (no leakage);
the live app reads it after the last known game. New results are just more ``update`` calls, which is what makes
the system extensible without the original dataset.

Tracked signals (all smoothed toward neutral priors so small samples do not dominate):
  * team: Elo rating, recent form, head-to-head vs each opponent, champion pool (picks/wins), ban habits,
    champions opponents ban against them (respect/fear);
  * player: games, win rate, performance index, role distribution (role correspondence), champion skill
    (games, wins, performance, recency) per champion;
  * champion: time-decayed pick/ban presence and win rate (meta), role distribution (flex & role fit).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

import pandas as pd

from draftcast.domain.rules import ROLES, ActionType
from draftcast.features.records import GameRecord

HALF_LIFE_DAYS = 120.0
ELO_K = 28.0
ELO_START = 1500.0


def smoothed_rate(wins: float, n: float, prior: float = 0.5, strength: float = 4.0) -> float:
    return (wins + prior * strength) / (n + strength)


@dataclass
class Decayed:
    """Exponentially time-decayed counter (half-life in days)."""
    value: float = 0.0
    t: float | None = None  # days since epoch of last update

    def at(self, now: float) -> float:
        if self.t is None:
            return 0.0
        return self.value * 0.5 ** (max(0.0, now - self.t) / HALF_LIFE_DAYS)

    def add(self, now: float, amount: float = 1.0) -> None:
        self.value = self.at(now) + amount
        self.t = now


@dataclass
class ChampSkill:
    n: int = 0
    wins: int = 0
    perf_sum: float = 0.0
    perf_n: int = 0
    recent: Decayed = field(default_factory=Decayed)

    @property
    def wr(self) -> float:
        return smoothed_rate(self.wins, self.n)

    @property
    def perf(self) -> float:
        return self.perf_sum / (self.perf_n + 2.0)  # shrunk toward 0


@dataclass
class PlayerStats:
    n: int = 0
    wins: int = 0
    perf_sum: float = 0.0
    perf_n: int = 0
    roles: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    champs: dict[str, ChampSkill] = field(default_factory=lambda: defaultdict(ChampSkill))
    recent: Decayed = field(default_factory=Decayed)

    def role_share(self, role: str | None) -> float:
        if not role or self.n == 0:
            return 0.0
        return self.roles.get(role, 0) / max(1, sum(self.roles.values()))

    @property
    def main_role(self) -> str | None:
        return max(self.roles, key=self.roles.get) if self.roles else None


@dataclass
class TeamStats:
    elo: float = ELO_START
    n: int = 0
    form: float = 0.5                      # EWMA of results
    champs_n: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    champs_w: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    bans: dict[str, Decayed] = field(default_factory=lambda: defaultdict(Decayed))         # bans BY team
    banned_vs: dict[str, Decayed] = field(default_factory=lambda: defaultdict(Decayed))    # bans AGAINST team
    games_decayed: Decayed = field(default_factory=Decayed)
    last_roster: dict[str, str] = field(default_factory=dict)
    last_time: float | None = None


@dataclass
class ChampStats:
    picks: Decayed = field(default_factory=Decayed)
    bans: Decayed = field(default_factory=Decayed)
    wins: Decayed = field(default_factory=Decayed)
    roles: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    n_picks: int = 0

    def role_share(self, role: str | None) -> float:
        total = sum(self.roles.values())
        return self.roles.get(role, 0) / total if role and total else 0.0


def to_days(ts: pd.Timestamp) -> float:
    return ts.timestamp() / 86400.0


class KnowledgeState:
    def __init__(self) -> None:
        self.teams: dict[str, TeamStats] = defaultdict(TeamStats)
        self.players: dict[str, PlayerStats] = defaultdict(PlayerStats)
        self.champs: dict[str, ChampStats] = defaultdict(ChampStats)
        self.h2h: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])  # (a, b) -> [a wins, games]
        self.games_decayed = Decayed()
        self.now: float = 0.0
        self.n_games = 0

    # ---- updates --------------------------------------------------------------------------------
    def update(self, rec: GameRecord) -> None:
        now = to_days(rec.time)
        self.now = max(self.now, now)
        self.n_games += 1
        self.games_decayed.add(now)
        a, b = rec.team_ids
        ta, tb = self.teams[a], self.teams[b]

        # Elo + form
        exp_a = 1.0 / (1.0 + 10 ** ((tb.elo - ta.elo) / 400.0))
        s_a = 1.0 if rec.winner == 0 else 0.0
        k_a = ELO_K * (1.5 if ta.n < 10 else 1.0)
        k_b = ELO_K * (1.5 if tb.n < 10 else 1.0)
        ta.elo += k_a * (s_a - exp_a)
        tb.elo -= k_b * (s_a - exp_a)
        for t, s in ((ta, s_a), (tb, 1 - s_a)):
            t.n += 1
            t.form = 0.8 * t.form + 0.2 * s
            t.games_decayed.add(now)
            t.last_time = now
        self.h2h[(a, b)][0] += int(s_a)
        self.h2h[(a, b)][1] += 1
        self.h2h[(b, a)][0] += int(1 - s_a)
        self.h2h[(b, a)][1] += 1
        for t_idx, tid in enumerate(rec.team_ids):
            if len(rec.rosters[t_idx]) == 5:
                self.teams[tid].last_roster = dict(rec.rosters[t_idx])

        # players and champions
        for pg in rec.players:
            team_id = rec.team_ids[pg.team]
            ps = self.players[pg.player_id]
            ps.n += 1
            ps.wins += int(pg.won)
            ps.recent.add(now)
            if pg.role:
                ps.roles[pg.role] += 1
            if pg.perf is not None:
                ps.perf_sum += pg.perf
                ps.perf_n += 1
            if pg.champion:
                cs = ps.champs[pg.champion]
                cs.n += 1
                cs.wins += int(pg.won)
                cs.recent.add(now)
                if pg.perf is not None:
                    cs.perf_sum += pg.perf
                    cs.perf_n += 1
                tm = self.teams[team_id]
                tm.champs_n[pg.champion] += 1
                tm.champs_w[pg.champion] += int(pg.won)
                ch = self.champs[pg.champion]
                ch.picks.add(now)
                ch.n_picks += 1
                if pg.won:
                    ch.wins.add(now)
                if pg.role:
                    ch.roles[pg.role] += 1

        for team, act, champ, _ in rec.actions:
            if act is ActionType.BAN:
                self.champs[champ].bans.add(now)
                self.teams[rec.team_ids[team]].bans[champ].add(now)
                self.teams[rec.team_ids[1 - team]].banned_vs[champ].add(now)

    # ---- queries (all safe for unknown ids) -----------------------------------------------------
    def team(self, tid: str | None) -> TeamStats:
        return self.teams.get(tid) or TeamStats() if tid else TeamStats()

    def player(self, pid: str | None) -> PlayerStats:
        return self.players.get(pid) or PlayerStats() if pid else PlayerStats()

    def champ(self, name: str | None) -> ChampStats:
        return self.champs.get(name) or ChampStats() if name else ChampStats()

    def skill(self, pid: str | None, champ: str | None) -> ChampSkill:
        ps = self.players.get(pid) if pid else None
        return ps.champs.get(champ) or ChampSkill() if ps and champ else ChampSkill()

    def h2h_record(self, a: str, b: str) -> tuple[int, int]:
        w, n = self.h2h.get((a, b), (0, 0))
        return w, n

    def champ_presence(self, champ: str) -> float:
        g = self.games_decayed.at(self.now)
        if g <= 0:
            return 0.0
        c = self.champ(champ)
        return min(1.0, (c.picks.at(self.now) + c.bans.at(self.now)) / g)

    def champ_winrate(self, champ: str) -> float:
        c = self.champ(champ)
        return smoothed_rate(c.wins.at(self.now), c.picks.at(self.now), strength=10.0)

    def team_ban_rate(self, tid: str, champ: str) -> float:
        t = self.team(tid)
        g = t.games_decayed.at(self.now)
        return min(1.0, t.bans[champ].at(self.now) / g) if g > 0 and champ in t.bans else 0.0

    def banned_against_rate(self, tid: str, champ: str) -> float:
        t = self.team(tid)
        g = t.games_decayed.at(self.now)
        return min(1.0, t.banned_vs[champ].at(self.now) / g) if g > 0 and champ in t.banned_vs else 0.0

    def team_champ(self, tid: str, champ: str) -> tuple[int, float]:
        t = self.team(tid)
        n = t.champs_n.get(champ, 0)
        return n, smoothed_rate(t.champs_w.get(champ, 0), n)

    def roster_best_skill(self, roster: dict[str, str], champ: str,
                          roles: list[str] | None = None) -> tuple[str | None, ChampSkill]:
        """Player of the roster (optionally restricted to ``roles``) with most games on ``champ``."""
        best_role, best = None, ChampSkill()
        for role, pid in roster.items():
            if roles is not None and role not in roles:
                continue
            s = self.skill(pid, champ)
            if s.n > best.n:
                best_role, best = role, s
        return best_role, best

    def most_likely_role(self, champ: str, open_roles: list[str]) -> str | None:
        if not open_roles:
            return None
        c = self.champ(champ)
        return max(open_roles, key=lambda r: (c.roles.get(r, 0), -ROLES.index(r)))

    def elo_win_prob(self, a: str, b: str) -> float:
        return 1.0 / (1.0 + 10 ** ((self.team(b).elo - self.team(a).elo) / 400.0))


def log_scaled(n: float, scale: float = 3.0) -> float:
    return math.log1p(max(0.0, n)) / scale
