"""In-game feature encoding (shared by training and live inference).

Each team gets a perspective vector ``[own state, opponent state, own-minus-opponent resources, clock, prior]``.
Models score both perspectives with the same function and output ``f(view_A) - f(view_B)``, so predictions are
exactly side-consistent. The pre-game prior (logit of the pre-game win probability) enters with opposite signs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from draftcast.domain.ingame import GameState, TeamState

# scale per TeamState field so typical values are O(1)
_SCALE = {"gold": 1e4, "xp": 1e4, "kills": 10, "towers": 11, "inhibitors": 3, "plates": 15, "dragons": 4,
          "elders": 1, "barons": 1, "heralds": 1, "grubs": 6, "atakhans": 1, "baron_active": 1, "elder_active": 1,
          "alive": 5, "vision": 100, "inner_towers": 3, "inhib_towers": 3, "nexus_towers": 2, "respawn_s": 60}
FIELDS = TeamState.field_names()
assert set(FIELDS) == set(_SCALE), "every TeamState field needs a scale"
N_INGAME_FEAT = 2 * len(FIELDS) + 4 + 2   # own, opp, 4 diffs, clock, prior
MAX_MINUTES = 60


def _scaled(st: TeamState) -> list[float]:
    d = st.to_dict()
    return [float(d[f]) / _SCALE[f] for f in FIELDS]


def perspective(own: TeamState, opp: TeamState, minute: float, prior_logit: float) -> list[float]:
    diffs = [(own.gold - opp.gold) / 5000.0, (own.xp - opp.xp) / 5000.0, (own.kills - opp.kills) / 5.0,
             (own.towers - opp.towers) / 3.0]
    return _scaled(own) + _scaled(opp) + diffs + [minute / 30.0, prior_logit / 2.0]


def encode_state(state: GameState, prior_logit_a: float) -> np.ndarray:
    """[2, N_INGAME_FEAT]: team A's and team B's perspective of one snapshot."""
    a, b = state.teams
    return np.array([perspective(a, b, state.minute, prior_logit_a),
                     perspective(b, a, state.minute, -prior_logit_a)], dtype=np.float32)


def states_from_timeline(rows: pd.DataFrame) -> list[GameState]:
    """Timeline rows of one game (blue = team A) → chronological GameStates."""
    out = []
    for r in rows.sort_values("minute").to_dict("records"):
        out.append(GameState(float(r["minute"]), (TeamState.from_dict(r, "blue_"), TeamState.from_dict(r, "red_"))))
    return out


def encode_sequence(states: list[GameState], prior_logit_a: float) -> np.ndarray:
    """[T, 2, N_INGAME_FEAT] for a game's snapshots (T ≤ MAX_MINUTES)."""
    states = states[:MAX_MINUTES]
    if not states:
        return np.zeros((0, 2, N_INGAME_FEAT), dtype=np.float32)
    return np.stack([encode_state(s, prior_logit_a) for s in states])
