"""In-game state (pure domain): what each team has accumulated at a point of the game clock.

Following the patch-robust design argued in Vardakis et al. (2026), the state uses only fundamental MOBA signals
— resources (gold, XP), kills, map control (towers, inhibitors, plates), neutral objectives and their active
buffs, players alive — and no champion- or item-specific values, so it survives patches and new champions.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields

BARON_BUFF_S = 180     # Hand of Baron duration
ELDER_BUFF_S = 150     # Aspect of the Dragon duration


@dataclass
class TeamState:
    gold: float = 0.0          # net worth (inventory value + unspent gold)
    xp: float = 0.0            # sum of the five players' experience
    kills: int = 0
    towers: int = 0            # enemy towers destroyed (all tiers)
    inner_towers: int = 0      # enemy tier-2 towers destroyed
    inhib_towers: int = 0      # enemy tier-3 (inhibitor) towers destroyed
    nexus_towers: int = 0      # enemy nexus towers destroyed
    inhibitors: int = 0        # enemy inhibitors currently down
    plates: int = 0            # turret plates taken
    dragons: int = 0           # elemental drakes (4 = soul)
    elders: int = 0
    barons: int = 0
    heralds: int = 0
    grubs: int = 0
    atakhans: int = 0
    baron_active: bool = False
    elder_active: bool = False
    alive: int = 5             # players currently alive
    respawn_s: float = 0.0     # total seconds the team's dead players still have to wait
    vision: float = 0.0

    @classmethod
    def field_names(cls) -> list[str]:
        return [f.name for f in fields(cls)]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict, prefix: str = "") -> "TeamState":
        casts = {"bool": bool, "int": int, "float": float}
        kw = {}
        for f in fields(cls):
            v = d.get(prefix + f.name)
            if v is not None and v == v:  # skip None/NaN
                kw[f.name] = casts[f.type](v)
        return cls(**kw)


@dataclass
class GameState:
    """Snapshot of both teams at ``minute`` of the game clock (team A = index 0)."""
    minute: float
    teams: tuple[TeamState, TeamState]

    def swapped(self) -> "GameState":
        return GameState(self.minute, (self.teams[1], self.teams[0]))
