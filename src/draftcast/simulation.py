"""Draft simulation engine: machine vs machine, fully manual and semi-manual series under tournament rules.

Rules applied (see ``domain/rules.py``): 20-step tournament draft, Fearless across the series (picked champions
are locked for both teams), and *first selection*: in game 1 the user sets first pick and side; from game 2 the
loser of the previous game has first selection and chooses either a side or a pick order, the opponent then
chooses the other.

Machine drafting ("engine"):
  * one-ply — PUCT score of the draft network: win-probability gain + pro-likelihood prior (picks), or the
    opponent's denied gain (bans);
  * two-ply counterpick search (``strength="strong"``) — for the best candidate picks, look at the opponent's best
    reply and keep the candidate whose *worst case* is best (minimax), i.e. the strongest counterpick that is not
    itself easily countered;
  * ``variety`` samples among the top candidates (softmax over scores, seeded) so repeated simulations differ.
The machine's choice of side / pick order uses the same minimax over pre-draft win probabilities.
"""
from __future__ import annotations

import math
import random
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from draftcast.domain.rules import ROLES, ActionType, DraftRuleError, DraftState
from draftcast.orchestrator.service import DraftcastService, SeriesSession


class Mode(str, Enum):
    AUTO = "auto"          # machine drafts both teams and simulates results
    MANUAL = "manual"      # user drafts both teams
    SEMI = "semi"          # user drafts one team, machine counter-drafts the other


class Outcome(str, Enum):
    SIMULATE = "simulate"  # winner drawn at random with the predicted probability
    FAVOURITE = "favourite"  # the team the model favours wins
    USER = "user"          # result entered by the user


@dataclass
class EngineSettings:
    strength: str = "strong"        # "fast" (one-ply) or "strong" (two-ply counterpick search)
    variety: float = 0.0            # 0 = always the top choice; >0 = softmax temperature over the top candidates
    outcome: str = Outcome.SIMULATE.value
    seed: int | None = None


@dataclass
class StepRecord:
    step: int
    team: int
    action: str
    champion: str
    role: str | None
    player: str | None
    by: str                         # "machine" | "user"
    win_prob_a: float               # after this action
    engine_choice: str | None = None    # what the engine would have done (user moves)
    engine_role: str | None = None
    engine_value: float | None = None   # acting team's win prob after the engine's choice
    chosen_value: float | None = None   # acting team's win prob after the actual choice


@dataclass
class GameRecord:
    number: int
    blue_team: int
    first_pick_team: int
    selection_team: int | None      # team that had first selection (None in game 1: set by the user)
    selection_note: str
    pre_draft_prob_a: float
    steps: list[StepRecord] = field(default_factory=list)
    final_prob_a: float | None = None
    trajectory: list[float] = field(default_factory=list)
    winner: int | None = None
    outcome_source: str | None = None


@dataclass
class SimulationReport:
    id: str
    name: str
    created_at: str
    mode: str
    series_format: str
    team_ids: tuple[str, str]
    team_names: tuple[str, str]
    rosters: tuple[dict[str, str], dict[str, str]]                 # role -> player id
    roster_names: tuple[dict[str, str], dict[str, str]]            # role -> player name
    user_team: int | None
    engine: EngineSettings
    model_version: str
    games: list[GameRecord] = field(default_factory=list)
    series_win_prob_a: float | None = None

    @property
    def score(self) -> tuple[int, int]:
        a = sum(1 for g in self.games if g.winner == 0)
        return a, sum(1 for g in self.games if g.winner == 1)

    @property
    def winner(self) -> int | None:
        need = {"Bo1": 1, "Bo3": 2, "Bo5": 3}[self.series_format]
        a, b = self.score
        return 0 if a >= need else 1 if b >= need else None


def series_win_probability(game_probs: list[float], series_format: str) -> float:
    """P(team A wins the series) given per-game win probabilities (missing games reuse the mean)."""
    n = {"Bo1": 1, "Bo3": 3, "Bo5": 5}[series_format]
    need = n // 2 + 1
    probs = list(game_probs) or [0.5]
    mean = sum(probs) / len(probs)
    probs = (probs + [mean] * n)[:n]
    memo: dict[tuple[int, int], float] = {}

    def p(a: int, b: int) -> float:
        if a == need:
            return 1.0
        if b == need:
            return 0.0
        if (a, b) not in memo:
            q = probs[a + b]
            memo[(a, b)] = q * p(a + 1, b) + (1 - q) * p(a, b + 1)
        return memo[(a, b)]

    return p(0, 0)


class DraftSimulator:
    """A series being simulated. The UI drives it turn by turn; machine turns are played automatically."""

    def __init__(self, svc: DraftcastService, mode: Mode, team_a: str, team_b: str, series_format: str,
                 rosters: tuple[dict[str, str], dict[str, str]] | None = None, first_pick_team: int = 0,
                 blue_team: int = 0, user_team: int | None = None, engine: EngineSettings | None = None,
                 name: str | None = None) -> None:
        if mode is Mode.SEMI and user_team not in (0, 1):
            raise DraftRuleError("semi-manual mode needs the user's team (0 = A, 1 = B)")
        self.svc, self.mode = svc, mode
        self.engine = engine or EngineSettings()
        self.rng = random.Random(self.engine.seed)
        self.session: SeriesSession = svc.start_series(team_a, team_b, series_format,
                                                       *(rosters or (None, None)))
        r = self.session.rosters
        names = (svc.team_name(team_a), svc.team_name(team_b))
        self.report = SimulationReport(
            id=uuid.uuid4().hex[:12],
            name=name or f"{names[0]} vs {names[1]} ({series_format}, {mode.value})",
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), mode=mode.value,
            series_format=series_format, team_ids=(team_a, team_b), team_names=names,
            rosters=tuple({role: r[t][role] for role in ROLES if role in r[t]} for t in (0, 1)),
            roster_names=tuple({role: svc.player_name(r[t][role]) for role in ROLES if role in r[t]} for t in (0, 1)),
            user_team=user_team, engine=self.engine,
            model_version=str(svc.bundle.manifest.get("trained_at") or svc.bundle.manifest.get("saved_at")))
        self._first_game = (first_pick_team, blue_team)

    # ---------------------------------------------------------------------------------------- control
    def controller(self, team: int) -> str:
        if self.mode is Mode.AUTO:
            return "machine"
        if self.mode is Mode.MANUAL:
            return "user"
        return "user" if team == self.report.user_team else "machine"

    @property
    def game(self) -> GameRecord | None:
        g = self.report.games
        return g[-1] if g and g[-1].winner is None else None

    @property
    def series_over(self) -> bool:
        return self.report.winner is not None

    def turn(self) -> tuple[int, str] | None:
        if self.session.draft is None:
            return None
        t = self.session.draft.next_turn()
        return (t[0], t[1].value) if t else None

    @property
    def draft_complete(self) -> bool:
        return self.session.draft is not None and self.session.draft.is_complete

    # ---------------------------------------------------------------------------------------- game setup
    def selection_team(self) -> int | None:
        """Team with first selection for the next game (None for game 1, which the user configures)."""
        played = [g for g in self.report.games if g.winner is not None]
        return None if not played else 1 - played[-1].winner

    def suggest_selection(self, selector: int) -> tuple[int, int, str]:
        """Minimax over pre-draft win probability: (first_pick_team, blue_team, explanation)."""
        ctx = self.session.context()
        locked = self.session.series.fearless_locked()

        def p_sel(fp: int, blue: int) -> float:
            p_a = self.svc.predictor.win_prob(ctx, DraftState(first_pick_team=fp, blue_team=blue, locked=locked))
            return p_a if selector == 0 else 1 - p_a

        opp = 1 - selector
        options = []
        for side in (selector, opp):          # selector picks a side, opponent picks the pick order
            fp = min((selector, opp), key=lambda f: p_sel(f, side))
            options.append((p_sel(fp, side), fp, side,
                            f"chose {'blue' if side == selector else 'red'} side"))
        for fp in (selector, opp):            # selector picks the pick order, opponent picks the side
            side = min((selector, opp), key=lambda s: p_sel(fp, s))
            options.append((p_sel(fp, side), fp, side, f"chose {'first' if fp == selector else 'second'} pick"))
        best = max(options, key=lambda o: o[0])
        return best[1], best[2], best[3]

    def start_next_game(self, first_pick_team: int | None = None, blue_team: int | None = None) -> GameRecord:
        if self.series_over:
            raise DraftRuleError("the series is decided")
        if self.game is not None:
            raise DraftRuleError("finish the current game first")
        selector = self.selection_team()
        note = "set by the user"
        if selector is None:
            fp, blue = (first_pick_team, blue_team) if first_pick_team is not None else self._first_game
        else:
            fp, blue, how = self.suggest_selection(selector)
            note = f"{self.report.team_names[selector]} (lost the previous game) {how}"
            if self.controller(selector) == "user" and first_pick_team is not None and blue_team is not None:
                fp, blue, note = first_pick_team, blue_team, f"{self.report.team_names[selector]} — user's choice"
        self.svc.start_game(self.session, blue_team=blue, first_pick_team=fp)
        view = self.svc.view(self.session, top_k=1)
        game = GameRecord(number=len(self.report.games) + 1, blue_team=blue, first_pick_team=fp,
                          selection_team=selector, selection_note=note, pre_draft_prob_a=view.win_prob_a)
        self.report.games.append(game)
        return game

    # ---------------------------------------------------------------------------------------- moves
    def recommendations(self, top_k: int = 8):
        return self.svc.view(self.session, top_k=top_k).recommendations

    def _value_after(self, team: int, champion: str, role: str | None) -> float:
        ctx, draft = self.session.context(), self.session.draft
        p_a = self.svc.predictor.win_prob(ctx, draft.apply(champion, role))
        return p_a if team == 0 else 1 - p_a

    def engine_move(self) -> tuple[str, str | None, float]:
        """(champion, role, acting team's win probability after the move) chosen by the engine."""
        ctx, draft = self.session.context(), self.session.draft
        team, act = draft.next_turn()
        recs = self.svc.predictor.recommend(ctx, draft, top_k=8)
        if not recs:
            raise DraftRuleError("no legal champion left")
        scored = [(r.score, r.champion, r.role if act is ActionType.PICK else None) for r in recs]
        nxt = draft.apply(recs[0].champion, recs[0].role if act is ActionType.PICK else None).next_turn()
        if (self.engine.strength == "strong" and act is ActionType.PICK and nxt is not None and nxt[0] != team):
            scored = []
            for r in recs[:5]:                       # two-ply: assume the opponent answers with its best move
                after = draft.apply(r.champion, r.role)
                replies = self.svc.predictor.recommend(ctx, after, top_k=1)
                if replies and replies[0].action == ActionType.PICK.value:
                    worst = 1 - replies[0].q        # opponent's best reply → our remaining win probability
                elif replies:                        # opponent bans next: its best ban denies our next pick
                    worst = self._p(team, self.svc.predictor.win_prob(ctx, after.apply(replies[0].champion)))
                else:
                    worst = self._p(team, self.svc.predictor.win_prob(ctx, after))
                scored.append((worst + self.svc.predictor.c_puct * r.prior, r.champion, r.role))
            scored.sort(reverse=True)
        champ, role = self._pick(scored)
        return champ, role, self._value_after(team, champ, role)

    @staticmethod
    def _p(team: int, p_a: float) -> float:
        return p_a if team == 0 else 1 - p_a

    def _pick(self, scored: list[tuple[float, str, str | None]]) -> tuple[str, str | None]:
        if self.engine.variety <= 0 or len(scored) == 1:
            return scored[0][1], scored[0][2]
        top = scored[:3]
        weights = [math.exp((s - top[0][0]) / max(self.engine.variety, 1e-3)) for s, _, _ in top]
        _, champ, role = self.rng.choices(top, weights=weights)[0]
        return champ, role

    def _record(self, team: int, act: str, champ: str, role: str | None, by: str, **extra) -> StepRecord:
        self.svc.act(self.session, champ, role)
        draft = self.session.draft
        actual = draft.actions[-1]
        view_p = self.svc.predictor.win_prob(self.session.context(), draft)
        rec = StepRecord(step=draft.step, team=team, action=act, champion=actual.champion, role=actual.role,
                         player=self.svc.player_name(self.session.rosters[team].get(actual.role)) if actual.role else None,
                         by=by, win_prob_a=view_p, **extra)
        self.game.steps.append(rec)
        return rec

    def play_machine_turns(self) -> list[StepRecord]:
        """Play every consecutive machine-controlled action; stops at a user turn or when the draft ends."""
        out = []
        while (t := self.turn()) is not None and self.controller(t[0]) == "machine":
            champ, role, value = self.engine_move()
            out.append(self._record(t[0], t[1], champ, role, "machine", engine_choice=champ, engine_role=role,
                                    engine_value=value, chosen_value=value))
        if self.draft_complete:
            self._close_draft()
        return out

    def user_move(self, champion: str, role: str | None = None) -> StepRecord:
        t = self.turn()
        if t is None:
            raise DraftRuleError("the draft is complete")
        if self.controller(t[0]) != "user":
            raise DraftRuleError("it is the machine's turn")
        team, act = t
        if act == ActionType.PICK.value and role is None:
            role = self.svc.predictor.suggest_role(self.session.context(), self.session.draft, champion)
        if not self.session.draft.is_legal(champion):
            raise DraftRuleError(f"{champion} is not available (already used or Fearless-locked)")
        e_champ, e_role, e_value = self.engine_move()
        chosen = self._value_after(team, champion, role if act == ActionType.PICK.value else None)
        rec = self._record(team, act, champion, role, "user", engine_choice=e_champ, engine_role=e_role,
                           engine_value=e_value, chosen_value=chosen)
        if self.draft_complete:
            self._close_draft()
        return rec

    def undo(self) -> None:
        """Undo back to (and including) the last user move, so the user can redo it."""
        g = self.game
        if g is None or not g.steps:
            return
        g.final_prob_a, g.trajectory = None, []
        while g.steps:
            rec = g.steps.pop()
            self.svc.undo(self.session)
            if rec.by == "user" or self.mode is Mode.AUTO:
                break

    def _close_draft(self) -> None:
        view = self.svc.view(self.session, top_k=1)
        self.game.final_prob_a, self.game.trajectory = view.win_prob_a, view.trajectory

    # ---------------------------------------------------------------------------------------- results
    def finish_game(self, winner: int | None = None, outcome: str | None = None,
                    add_to_knowledge: bool = False) -> GameRecord:
        """Close the current game. Only a real result entered by the user can be added to the knowledge base
        (``add_to_knowledge``); simulated results never change the data the models learn from."""
        g = self.game
        if g is None or not self.draft_complete:
            raise DraftRuleError("finish the draft first")
        outcome = outcome or (Outcome.USER.value if winner is not None else self.engine.outcome)
        if outcome == Outcome.SIMULATE.value:
            winner = 0 if self.rng.random() < g.final_prob_a else 1
        elif outcome == Outcome.FAVOURITE.value:
            winner = 0 if g.final_prob_a >= 0.5 else 1
        elif winner not in (0, 1):
            raise DraftRuleError("enter the winner")
        g.winner, g.outcome_source = winner, outcome
        self.svc.record_result(self.session, winner,
                               save_to_knowledge=add_to_knowledge and outcome == Outcome.USER.value)
        self.report.series_win_prob_a = series_win_probability(
            [x.final_prob_a for x in self.report.games if x.final_prob_a is not None], self.report.series_format)
        return g

    def run_auto(self, progress=None) -> SimulationReport:
        """Machine vs machine: draft and simulate every game until the series is decided."""
        while not self.series_over:
            g = self.start_next_game()
            if progress:
                progress(f"Game {g.number}: drafting…")
            self.play_machine_turns()
            self.finish_game(outcome=self.engine.outcome)
            if progress:
                progress(f"Game {g.number}: {self.report.team_names[g.winner]} wins "
                         f"(model gave {self.report.team_names[0]} {g.final_prob_a:.0%})")
        return self.report

    # ---------------------------------------------------------------------------------------- resume
    @classmethod
    def resume(cls, svc: DraftcastService, report: SimulationReport) -> "DraftSimulator":
        """Rebuild a live simulator from a saved report (replays every recorded action and result)."""
        sim = cls(svc, Mode(report.mode), report.team_ids[0], report.team_ids[1], report.series_format,
                  rosters=report.rosters, user_team=report.user_team, engine=report.engine, name=report.name)
        sim.report.id, sim.report.created_at = report.id, report.created_at
        for g in report.games:
            svc.start_game(sim.session, blue_team=g.blue_team, first_pick_team=g.first_pick_team)
            sim.report.games.append(GameRecord(g.number, g.blue_team, g.first_pick_team, g.selection_team,
                                               g.selection_note, g.pre_draft_prob_a))
            for s in g.steps:
                svc.act(sim.session, s.champion, s.role)
                sim.game.steps.append(s)
            if sim.draft_complete:
                sim._close_draft()
            if g.winner is not None:
                sim.finish_game(winner=g.winner, outcome=Outcome.USER.value)
                sim.report.games[-1].outcome_source = g.outcome_source
        return sim
