"""Store-level role refinement.

Per-game role inference from positions is ~85% accurate (lane swaps, roams). Pro players almost never change
role, so each player's career role distribution is a strong prior: we pick, per team-game, the role permutation
that maximises ``3 * career_share + per_game_agreement``. Validated at ~99.4% per-player consistency.
"""
from __future__ import annotations

from itertools import permutations

import pandas as pd

from draftcast.domain.rules import ROLES

_PERMS = list(permutations(ROLES))


def refine_roles(players: pd.DataFrame) -> pd.Series:
    """Return the final role per row of ``players`` (index-aligned). Needs columns
    game_id, team_id, player_id, role_game, active."""
    known = players.dropna(subset=["role_game"])
    share = (known.groupby("player_id").role_game.value_counts(normalize=True)
             .unstack(fill_value=0.0).reindex(columns=list(ROLES), fill_value=0.0))
    share_map = share.to_dict("index")
    result = pd.Series(index=players.index, dtype=object)

    for _, team in players[players.active].groupby(["game_id", "team_id"], sort=False):
        if len(team) != 5:
            result.loc[team.index] = team.role_game
            continue
        pids, game_roles = team.player_id.tolist(), team.role_game.tolist()
        priors = [share_map.get(pid, {}) for pid in pids]
        best = max(_PERMS, key=lambda perm: sum(3 * pr.get(r, 0.0) + (r == g)
                                                for pr, g, r in zip(priors, game_roles, perm)))
        result.loc[team.index] = list(best)
    return result


def career_main_role(players: pd.DataFrame) -> dict[str, str]:
    """Most frequent final role per player id."""
    df = players.dropna(subset=["role"])
    return df.groupby("player_id").role.agg(lambda s: s.value_counts().index[0]).to_dict()
