"""Tournament draft rules for League of Legends (pure domain logic, no I/O, no ML).

Current pro rules modelled here:
  * Standard tournament draft: 20 actions — ban phase 1 (3 bans each), pick phase 1 (B1 R1 R2 B2 B3 R3),
    ban phase 2 (2 bans each, second-pick team first), pick phase 2 (R4 B4 B5 R5) — expressed in terms of the
    *first-pick* team and *second-pick* team.
  * First selection (2026+): the team with first selection chooses either map side OR first pick, so side and
    pick order are independent inputs. (Through 2025 blue side always picked first.)
  * Fearless draft: a champion picked by either team in an earlier game of the series cannot be picked by
    anyone for the rest of the series. Bans do not lock champions. No reset in a deciding game.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterable

ROLES: tuple[str, ...] = ("TOP", "JNG", "MID", "BOT", "SUP")


class ActionType(str, Enum):
    BAN = "ban"
    PICK = "pick"


class Drafter(str, Enum):
    FIRST = "first"    # team holding first pick
    SECOND = "second"  # team holding second pick


_F, _S, _B, _P = Drafter.FIRST, Drafter.SECOND, ActionType.BAN, ActionType.PICK

#: The 20-step tournament draft, indexed 0..19.
DRAFT_SEQUENCE: tuple[tuple[Drafter, ActionType], ...] = (
    (_F, _B), (_S, _B), (_F, _B), (_S, _B), (_F, _B), (_S, _B),   # ban phase 1
    (_F, _P), (_S, _P), (_S, _P), (_F, _P), (_F, _P), (_S, _P),   # pick phase 1
    (_S, _B), (_F, _B), (_S, _B), (_F, _B),                       # ban phase 2
    (_S, _P), (_F, _P), (_F, _P), (_S, _P),                       # pick phase 2
)
DRAFT_LENGTH = len(DRAFT_SEQUENCE)

SERIES_FORMATS = {"Bo1": 1, "Bo3": 3, "Bo5": 5}


class DraftRuleError(ValueError):
    """Raised when an action violates the draft rules."""


@dataclass(frozen=True)
class DraftAction:
    team: int                 # 0 = team A, 1 = team B
    action: ActionType
    champion: str
    role: str | None = None   # picks only: role the champion is played in


@dataclass(frozen=True)
class DraftState:
    """Immutable state of one game's draft. Team indices are 0 (A) and 1 (B)."""

    first_pick_team: int
    blue_team: int
    locked: frozenset[str] = frozenset()        # Fearless lockouts carried from earlier games
    actions: tuple[DraftAction, ...] = ()

    def __post_init__(self) -> None:
        if self.first_pick_team not in (0, 1) or self.blue_team not in (0, 1):
            raise DraftRuleError("team indices must be 0 or 1")

    # ---- derived properties -------------------------------------------------------------------
    @property
    def step(self) -> int:
        return len(self.actions)

    @property
    def is_complete(self) -> bool:
        return self.step >= DRAFT_LENGTH

    def team_of(self, drafter: Drafter) -> int:
        return self.first_pick_team if drafter is Drafter.FIRST else 1 - self.first_pick_team

    def next_turn(self) -> tuple[int, ActionType] | None:
        """(acting team, action type) for the next step, or None when the draft is over."""
        if self.is_complete:
            return None
        drafter, act = DRAFT_SEQUENCE[self.step]
        return self.team_of(drafter), act

    def used_champions(self) -> set[str]:
        return {a.champion for a in self.actions}

    def unavailable(self) -> set[str]:
        return self.used_champions() | set(self.locked)

    def picks(self, team: int) -> list[DraftAction]:
        return [a for a in self.actions if a.team == team and a.action is ActionType.PICK]

    def bans(self, team: int) -> list[DraftAction]:
        return [a for a in self.actions if a.team == team and a.action is ActionType.BAN]

    def open_roles(self, team: int) -> list[str]:
        taken = {a.role for a in self.picks(team)}
        return [r for r in ROLES if r not in taken]

    def side_of(self, team: int) -> str:
        return "blue" if team == self.blue_team else "red"

    # ---- transitions --------------------------------------------------------------------------
    def is_legal(self, champion: str) -> bool:
        return not self.is_complete and champion not in self.unavailable()

    def legal_champions(self, catalog: Iterable[str]) -> list[str]:
        blocked = self.unavailable()
        return [c for c in catalog if c not in blocked] if not self.is_complete else []

    def apply(self, champion: str, role: str | None = None) -> "DraftState":
        turn = self.next_turn()
        if turn is None:
            raise DraftRuleError("draft is already complete")
        team, act = turn
        if champion in self.locked:
            raise DraftRuleError(f"{champion} is locked by Fearless draft (picked earlier in the series)")
        if champion in self.used_champions():
            raise DraftRuleError(f"{champion} was already picked or banned in this game")
        if act is ActionType.PICK:
            open_roles = self.open_roles(team)
            if role is None:
                raise DraftRuleError("a pick must be assigned to a role")
            if role not in open_roles:
                raise DraftRuleError(f"role {role} is not open for this team (open: {open_roles})")
        else:
            role = None
        return replace(self, actions=self.actions + (DraftAction(team, act, champion, role),))

    def undo(self) -> "DraftState":
        return replace(self, actions=self.actions[:-1]) if self.actions else self


@dataclass
class GameResult:
    draft: DraftState
    winner: int  # 0 = A, 1 = B


@dataclass
class SeriesState:
    """A series between team A and team B under Fearless rules."""

    format: str = "Bo3"
    games: list[GameResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.format not in SERIES_FORMATS:
            raise DraftRuleError(f"unknown series format {self.format}")

    @property
    def max_games(self) -> int:
        return SERIES_FORMATS[self.format]

    @property
    def wins_needed(self) -> int:
        return self.max_games // 2 + 1

    def score(self) -> tuple[int, int]:
        a = sum(1 for g in self.games if g.winner == 0)
        return a, len(self.games) - a

    @property
    def is_over(self) -> bool:
        return max(self.score()) >= self.wins_needed

    @property
    def next_game_number(self) -> int:
        return len(self.games) + 1

    def fearless_locked(self) -> frozenset[str]:
        """Every champion picked (not banned) by either team in previous games."""
        return frozenset(a.champion for g in self.games for a in g.draft.actions if a.action is ActionType.PICK)

    def new_game(self, first_pick_team: int, blue_team: int) -> DraftState:
        if self.is_over:
            raise DraftRuleError("series is already decided")
        return DraftState(first_pick_team=first_pick_team, blue_team=blue_team, locked=self.fearless_locked())

    def record(self, draft: DraftState, winner: int) -> None:
        if not draft.is_complete:
            raise DraftRuleError("cannot record a result for an incomplete draft")
        if winner not in (0, 1):
            raise DraftRuleError("winner must be 0 or 1")
        self.games.append(GameResult(draft, winner))
