"""Parse GRID League of Legends series feeds (``*.jsonl.zst`` or plain ``*.jsonl``) into flat records.

One feed = one series. We stream every state update to collect laning-phase positions (for role inference) and
early gold snapshots, then read draft, rosters and results from the final ``seriesState``. Rolled-back or
unfinished games are dropped automatically because only finished games of the final state are emitted.
"""
from __future__ import annotations

import io
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import zstandard

from draftcast.data.timeline import TimelineRecorder

LANE_WINDOW_S = (90, 840)   # laning phase used for role evidence
GOLD_SNAPSHOT_S = 900       # 15:00


@dataclass
class ParsedSeries:
    games: list[dict] = field(default_factory=list)
    draft: list[dict] = field(default_factory=list)
    players: list[dict] = field(default_factory=list)
    timeline: list[dict] = field(default_factory=list)   # per-minute in-game snapshots (data/timeline.py)


def _open_lines(path: Path) -> Iterator[str]:
    if path.suffix == ".zst":
        with open(path, "rb") as fh:
            reader = zstandard.ZstdDecompressor().stream_reader(fh)
            yield from io.TextIOWrapper(reader, encoding="utf-8")
    else:
        with open(path, encoding="utf-8") as fh:
            yield from fh


def _is_full_state(state: dict) -> bool:
    """Full snapshots carry series metadata and per-game lifecycle flags; deltas carry only changed fields."""
    return "format" in state or any("started" in g for g in state.get("games") or [])


def _deep_merge(dst: dict, src: dict) -> None:
    """Merge a partial GRID state into a full one. Lists of objects with ids are merged element-wise by id."""
    for key, value in src.items():
        current = dst.get(key)
        if isinstance(value, dict) and isinstance(current, dict):
            _deep_merge(current, value)
        elif (isinstance(value, list) and isinstance(current, list) and value
              and all(isinstance(x, dict) and "id" in x for x in value)):
            by_id = {x.get("id"): x for x in current if isinstance(x, dict)}
            for item in value:
                if item["id"] in by_id:
                    _deep_merge(by_id[item["id"]], item)
                else:
                    current.append(item)
                    by_id[item["id"]] = item
        else:
            dst[key] = value


def _unit_kills(player: dict, kind: str) -> int:
    for u in player.get("unitKills") or []:
        if u.get("id") == kind or u.get("type") == kind:
            return int(u.get("count") or 0)
    return 0


def _lane_of(x: float, y: float) -> str | None:
    """Classify a Summoner's Rift position (0..~14900 on both axes) into a lane; None = jungle/base/river."""
    if (x < 2500 and y > 4500) or (y > 12300 and x < 10500):
        return "TOP"
    if (y < 2500 and x > 4500) or (x > 12300 and y < 10500):
        return "BOT"
    if abs(x - y) < 1800 and 3500 < x < 11500:
        return "MID"
    return None


def _iso_duration_seconds(value: str | None) -> float | None:
    if not value:
        return None
    m = re.fullmatch(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?", value)
    if not m:
        return None
    h, mi, s = (float(g) if g else 0.0 for g in m.groups())
    return h * 3600 + mi * 60 + s


def _format_label(fmt) -> str | None:
    if isinstance(fmt, dict):
        fmt = fmt.get("nameShortened") or fmt.get("name") or fmt.get("id")
    if not fmt:
        return None
    m = re.search(r"(\d+)", str(fmt))
    return f"Bo{m.group(1)}" if m else str(fmt)


class _LaneEvidence:
    """Accumulates laning-phase evidence per (game, player)."""

    def __init__(self) -> None:
        self.votes: dict[tuple[str, str], Counter] = {}
        self.samples: dict[str, list[dict[str, tuple[float, float]]]] = {}

    def observe(self, game: dict) -> None:
        snap: dict[str, tuple[float, float]] = {}
        for team in game.get("teams") or []:
            for p in team.get("players") or []:
                pos = p.get("position") or {}
                x, y = pos.get("x"), pos.get("y")
                if x is None or y is None:
                    continue
                snap[p["id"]] = (x, y)
                lane = _lane_of(x, y)
                if lane:
                    self.votes.setdefault((game["id"], p["id"]), Counter())[lane] += 1
        if snap:
            self.samples.setdefault(game["id"], []).append(snap)

    def mean_distance(self, game_id: str, a: str, b: str) -> float:
        ds = [((s[a][0] - s[b][0]) ** 2 + (s[a][1] - s[b][1]) ** 2) ** 0.5
              for s in self.samples.get(game_id, []) if a in s and b in s]
        return sum(ds) / len(ds) if ds else float("inf")


def infer_game_roles(team_players: list[dict], game_id: str, ev: _LaneEvidence) -> dict[str, str]:
    """Per-game role inference (noisy; refined later with each player's career profile).

    JNG = most jungle-camp kills; SUP = fewest lane minions of the rest; BOT = laner who stays closest to the
    support during laning (robust to lane swaps); MID vs TOP by net time spent in mid lane.
    """
    active = [p for p in team_players if p.get("participationStatus", "active") == "active"] or team_players
    if len(active) != 5:
        return {}
    jng = max(active, key=lambda p: _unit_kills(p, "unitKills-neutralMinion"))
    rest = [p for p in active if p is not jng]
    sup = min(rest, key=lambda p: _unit_kills(p, "unitKills-minion"))
    rest = [p for p in rest if p is not sup]
    bot = min(rest, key=lambda p: ev.mean_distance(game_id, p["id"], sup["id"]))
    a, b = [p for p in rest if p is not bot]
    va, vb = ev.votes.get((game_id, a["id"]), Counter()), ev.votes.get((game_id, b["id"]), Counter())
    mid, top = (a, b) if (va["MID"] - va["TOP"]) >= (vb["MID"] - vb["TOP"]) else (b, a)
    return {jng["id"]: "JNG", sup["id"]: "SUP", bot["id"]: "BOT", mid["id"]: "MID", top["id"]: "TOP"}


def parse_series_file(path: str | Path, event_meta: dict | None = None) -> ParsedSeries:
    """Parse one GRID series feed. ``event_meta`` may carry event/stage/league from an index file."""
    path = Path(path)
    event_meta = event_meta or {}
    last_state: dict | None = None
    evidence = _LaneEvidence()
    recorder = TimelineRecorder()
    gold15: dict[str, dict[str, float]] = {}

    for line in _open_lines(path):
        line = line.strip()
        if not line:
            continue
        envelope = json.loads(line)
        for event in envelope.get("events") or []:
            state = event.get("seriesState")
            if not state:
                continue
            # Most events carry only the fields that changed; accumulate them into a running full state.
            if last_state is None or _is_full_state(state):
                last_state = state
            else:
                _deep_merge(last_state, state)
            for game in last_state.get("games") or []:
                if not game.get("started") or game.get("finished"):
                    continue
                sec = (game.get("clock") or {}).get("currentSeconds") or 0
                recorder.observe(game, sec)
                if LANE_WINDOW_S[0] <= sec <= LANE_WINDOW_S[1]:
                    evidence.observe(game)
                if sec >= GOLD_SNAPSHOT_S and game["id"] not in gold15:
                    gold15[game["id"]] = {t["id"]: t.get("netWorth") or 0 for t in game.get("teams") or []}

    out = ParsedSeries()
    if last_state is None:
        return out
    series_id = str(last_state.get("id") or event_meta.get("series_id") or path.stem)
    fmt = _format_label(last_state.get("format")) or event_meta.get("format")

    for game in last_state.get("games") or []:
        teams = game.get("teams") or []
        if not game.get("finished") or len(teams) != 2 or not any(t.get("won") for t in teams):
            continue
        by_side = {t.get("side"): t for t in teams}
        blue, red = by_side.get("blue"), by_side.get("red")
        if blue is None or red is None:
            continue
        actions = sorted(game.get("draftActions") or [], key=lambda d: d.get("sequenceNumber", 0))
        first_pick = next((d["drafter"]["id"] for d in actions if d.get("type") == "pick"), None)
        winner = blue if blue.get("won") else red
        g15 = gold15.get(game["id"], {})
        out.games.append({
            "game_id": game["id"],
            "series_id": series_id,
            "game_number": int(game.get("sequenceNumber") or 0),
            "format": fmt,
            "event": event_meta.get("event"),
            "stage": event_meta.get("stage"),
            "started_at": game.get("startedAt"),
            "patch": (game.get("titleVersion") or {}).get("name"),
            "duration_s": _iso_duration_seconds(game.get("duration")),
            "blue_team_id": str(blue["id"]),
            "red_team_id": str(red["id"]),
            "blue_team_name": blue.get("name"),
            "red_team_name": red.get("name"),
            "first_pick_team_id": str(first_pick) if first_pick else None,
            "winner_team_id": str(winner["id"]),
            "gold_diff_15": (g15[blue["id"]] - g15[red["id"]]) if blue["id"] in g15 and red["id"] in g15 else None,
            "source": "grid",
        })
        out.timeline.extend(recorder.rows_for(game["id"]))
        for d in actions:
            out.draft.append({
                "game_id": game["id"],
                "seq": int(d.get("sequenceNumber") or 0),
                "action": d.get("type"),
                "team_id": str(d["drafter"]["id"]),
                "champion": (d.get("draftable") or {}).get("name"),
            })
        for team in teams:
            roles = infer_game_roles(team.get("players") or [], game["id"], evidence)
            team_gold = sum(p.get("totalMoneyEarned") or 0 for p in team["players"]) or 1
            team_dmg = sum(p.get("damageDealt") or 0 for p in team["players"]) or 1
            for p in team.get("players") or []:
                votes = evidence.votes.get((game["id"], p["id"]), Counter())
                out.players.append({
                    "game_id": game["id"],
                    "team_id": str(team["id"]),
                    "player_id": str(p["id"]),
                    "player_name": p.get("name"),
                    "active": p.get("participationStatus", "active") == "active",
                    "champion": (p.get("character") or {}).get("name"),
                    "role_game": roles.get(p["id"]),
                    "won": bool(team.get("won")),
                    "kills": p.get("kills"),
                    "deaths": p.get("deaths"),
                    "assists": p.get("killAssistsGiven"),
                    "gold_share": (p.get("totalMoneyEarned") or 0) / team_gold,
                    "damage_share": (p.get("damageDealt") or 0) / team_dmg,
                    "vision": p.get("visionScore"),
                    "kill_participation": p.get("killParticipation"),
                    "vote_top": votes["TOP"], "vote_mid": votes["MID"], "vote_bot": votes["BOT"],
                })
    return out
