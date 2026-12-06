"""Scouting analytics computed directly from the MatchStore (descriptive, complements the model).

Answers the coaching-staff questions: champion pools per player and role, team priority picks, ban habits
(by and against a team), best champion combinations, head-to-head history and the global meta.
"""
from __future__ import annotations

from itertools import combinations

import pandas as pd

from draftcast.data.store import MatchStore
from draftcast.domain.rules import ROLES


def _smoothed(wins: pd.Series, n: pd.Series, k: float = 4.0) -> pd.Series:
    return (wins + 0.5 * k) / (n + k)


class Scouting:
    def __init__(self, store: MatchStore) -> None:
        self.store = store
        g = store.games.sort_values("started_at")
        self.games = g
        p = store.players.merge(g[["game_id", "started_at", "blue_team_id", "red_team_id", "winner_team_id"]],
                                on="game_id")
        p["opponent_id"] = p.red_team_id.where(p.team_id == p.blue_team_id, p.blue_team_id)
        self.players = p[p.active]
        d = store.draft.merge(g[["game_id", "started_at", "blue_team_id", "red_team_id", "winner_team_id"]],
                              on="game_id")
        d["opponent_id"] = d.red_team_id.where(d.team_id == d.blue_team_id, d.blue_team_id)
        self.draft = d

    def _since(self, df: pd.DataFrame, days: int | None, team_id: str | None = None) -> pd.DataFrame:
        """Rows within ``days`` of the reference date: the team's own last game (leagues end at different
        times, so a global reference would empty the window for teams whose league has finished)."""
        if not days or df.empty:
            return df
        ref = self.games.started_at.max()
        if team_id is not None:
            mine = self.games[(self.games.blue_team_id == team_id) | (self.games.red_team_id == team_id)]
            if len(mine):
                ref = mine.started_at.max()
        return df[df.started_at >= ref - pd.Timedelta(days=days)]

    # ---- team-level -----------------------------------------------------------------------------
    def team_record(self, team_id: str) -> dict:
        g = self.games[(self.games.blue_team_id == team_id) | (self.games.red_team_id == team_id)]
        wins = int((g.winner_team_id == team_id).sum())
        return {"games": int(len(g)), "wins": wins, "winrate": wins / len(g) if len(g) else None,
                "last_played": g.started_at.max() if len(g) else None,
                "leagues": sorted(g.league.dropna().unique().tolist())}

    def player_pools(self, team_id: str, roster: dict[str, str], days: int | None = 365, top: int = 8) -> dict:
        """Per role: the rostered player's most played champions (any team), with games / WR / perf proxy."""
        p = self._since(self.players, days, team_id)
        out = {}
        for role in ROLES:
            pid = roster.get(role)
            if not pid:
                continue
            mine = p[p.player_id == pid]
            agg = mine.groupby("champion").agg(games=("won", "size"), wins=("won", "sum"),
                                               last=("started_at", "max")).reset_index()
            agg["winrate"] = agg.wins / agg.games
            agg["rating"] = _smoothed(agg.wins, agg.games) * (1 + agg.games.clip(upper=15) / 15)
            out[role] = {"player_id": pid, "player": self.store.player_name(pid),
                         "champions": agg.sort_values(["games", "winrate"], ascending=False).head(top)
                         .to_dict("records")}
        return out

    def priorities(self, team_id: str, days: int | None = 365, top: int = 10) -> dict[str, list[dict]]:
        d = self._since(self.draft, days, team_id)
        mine = d[d.team_id == team_id]
        n_games = max(1, mine.game_id.nunique())
        picks = mine[mine.action == "pick"].copy()
        picks["pick_no"] = picks.groupby("game_id").seq.rank()
        picks["won"] = picks.winner_team_id == team_id

        def table(df: pd.DataFrame, extra_win: bool = True) -> list[dict]:
            agg = df.groupby("champion").agg(count=("game_id", "size"))
            if extra_win:
                agg["winrate"] = df.groupby("champion").won.mean()
            agg["rate"] = agg["count"] / n_games
            return agg.sort_values("count", ascending=False).head(top).reset_index().to_dict("records")

        against = d[(d.opponent_id == team_id) & (d.action == "ban")]
        return {
            "most_picked": table(picks),
            "first_rotation": table(picks[picks.pick_no <= 2]),
            "bans_by_team": table(mine[mine.action == "ban"], extra_win=False),
            "bans_against_team": [{"champion": c, "count": int(n), "rate": n / n_games}
                                  for c, n in against.champion.value_counts().head(top).items()],
        }

    def best_combinations(self, team_id: str, opponent_id: str | None = None, days: int | None = 540,
                          min_games: int = 3, top: int = 10) -> list[dict]:
        """Champion pairs played together by the team (optionally vs one opponent), ranked by smoothed WR."""
        p = self._since(self.players, days, team_id)
        p = p[p.team_id == team_id]
        if opponent_id:
            p = p[p.opponent_id == opponent_id]
        rows = []
        for _, grp in p.groupby("game_id"):
            champs = sorted(zip(grp.role.fillna("?"), grp.champion.fillna("?")))
            won = bool(grp.won.iloc[0])
            for (r1, c1), (r2, c2) in combinations(champs, 2):
                rows.append((f"{c1} ({r1}) + {c2} ({r2})", won))
        if not rows:
            return []
        df = pd.DataFrame(rows, columns=["pair", "won"])
        agg = df.groupby("pair").won.agg(["size", "sum"]).rename(columns={"size": "games", "sum": "wins"})
        agg = agg[agg.games >= min_games]
        agg["winrate"] = agg.wins / agg.games
        agg["score"] = _smoothed(agg.wins, agg.games)
        return agg.sort_values(["score", "games"], ascending=False).head(top).reset_index().to_dict("records")

    def head_to_head(self, team_id: str, opponent_id: str) -> dict:
        g = self.games[((self.games.blue_team_id == team_id) & (self.games.red_team_id == opponent_id))
                       | ((self.games.blue_team_id == opponent_id) & (self.games.red_team_id == team_id))]
        games = []
        for r in g.sort_values("started_at", ascending=False).itertuples():
            picks = self.players[self.players.game_id == r.game_id]
            games.append({
                "date": r.started_at, "event": r.event, "game": int(r.game_number),
                "winner": self.store.team_name(r.winner_team_id),
                "team_picks": ", ".join(picks[picks.team_id == team_id].sort_values("role").champion.dropna()),
                "opponent_picks": ", ".join(picks[picks.team_id == opponent_id].sort_values("role").champion.dropna()),
            })
        wins = int((g.winner_team_id == team_id).sum())
        return {"games": int(len(g)), "wins": wins, "losses": int(len(g) - wins), "history": games}

    # ---- global ---------------------------------------------------------------------------------
    def meta(self, days: int | None = 120, top: int = 20) -> list[dict]:
        d = self._since(self.draft, days)
        n_games = max(1, d.game_id.nunique())
        p = self._since(self.players, days)
        picks = d[d.action == "pick"].champion.value_counts()
        bans = d[d.action == "ban"].champion.value_counts()
        wr = p.groupby("champion").won.mean()
        roles = p.groupby("champion").role.agg(lambda s: "/".join(s.value_counts().index[:2]))
        df = pd.DataFrame({"picks": picks, "bans": bans}).fillna(0).astype(int)
        df["presence"] = (df.picks + df.bans) / n_games
        df["ban_rate"] = df.bans / n_games
        df["winrate"] = wr
        df["roles"] = roles
        return df.sort_values("presence", ascending=False).head(top).reset_index(names="champion").to_dict("records")
