"""Extract per-minute TeamState snapshots from streamed GRID game states."""
from __future__ import annotations

from draftcast.domain.ingame import BARON_BUFF_S, ELDER_BUFF_S, TeamState

_OBJECTIVE_FIELDS = {
    "slayDragon": "dragons", "slayElderDragon": "elders", "slayBaron": "barons", "slayRiftHerald": "heralds",
    "slayVoidGrub": "grubs", "slayRuinousAtakhan": "atakhans", "slayVoraciousAtakhan": "atakhans",
    "destroyTurretPlateTop": "plates", "destroyTurretPlateMid": "plates", "destroyTurretPlateBot": "plates",
}


def team_state_from_grid(game: dict, team: dict, now_s: float, buff_clock: dict) -> TeamState:
    """Build a TeamState for ``team`` from a GRID game state. ``buff_clock`` keeps, per (game, team, objective),
    the last count and the clock time it changed, to derive whether the Baron/Elder buff is active."""
    st = TeamState()
    st.gold = float(team.get("netWorth") or 0)
    st.kills = int(team.get("kills") or 0)
    st.vision = float(team.get("visionScore") or 0)
    players = team.get("players") or []
    st.xp = float(sum(p.get("experiencePoints") or 0 for p in players))
    st.alive = sum(1 for p in players if p.get("alive", True)) if players else 5
    st.respawn_s = float(sum((p.get("respawnClock") or {}).get("currentSeconds") or 0
                             for p in players if not p.get("alive", True)))
    for o in team.get("objectives") or []:
        name = _OBJECTIVE_FIELDS.get(o.get("type"))
        if name:
            setattr(st, name, getattr(st, name) + int(o.get("completionCount") or 0))
    side = team.get("side")
    for s in game.get("structures") or []:
        if s.get("side") == side or not s.get("destroyed"):
            continue
        if s.get("type") == "tower":
            st.towers += 1
            sid = str(s.get("id", ""))
            if "-base-" in sid:
                st.nexus_towers += 1
            elif sid.endswith("-2"):
                st.inner_towers += 1
            elif sid.endswith("-3"):
                st.inhib_towers += 1
        elif s.get("type") == "fortifier":          # GRID name for inhibitors (they respawn → "currently down")
            st.inhibitors += 1
    for objective, duration in (("barons", BARON_BUFF_S), ("elders", ELDER_BUFF_S)):
        key = (game.get("id"), team.get("id"), objective)
        count = getattr(st, objective)
        last_count, changed_at = buff_clock.get(key, (0, None))
        if count > last_count:
            buff_clock[key] = (count, now_s)
            changed_at = now_s
        active = changed_at is not None and now_s - changed_at <= duration
        setattr(st, f"{objective[:-1]}_active", active)
    return st


class TimelineRecorder:
    """Collects one snapshot per game minute while a feed is streamed."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[int, dict]] = {}
        self._buffs: dict = {}

    def observe(self, game: dict, sec: float) -> None:
        minute = int(sec // 60)
        teams = {t.get("side"): t for t in game.get("teams") or []}
        if minute < 1 or "blue" not in teams or "red" not in teams:
            return
        per_game = self.rows.setdefault(game["id"], {})
        # buff clocks must see every update, snapshots are taken at the first update of each minute
        states = {side: team_state_from_grid(game, teams[side], sec, self._buffs) for side in ("blue", "red")}
        if minute in per_game:
            return
        row = {"game_id": game["id"], "minute": minute, "second": float(sec)}
        for side, st in states.items():
            row.update({f"{side}_{k}": v for k, v in st.to_dict().items()})
        per_game[minute] = row

    def rows_for(self, game_id: str) -> list[dict]:
        return [self.rows[game_id][m] for m in sorted(self.rows.get(game_id, {}))]
