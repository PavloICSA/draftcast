"""Live inference on a ModelBundle: win probability, its trajectory over the draft, and pick/ban advice.

Recommendations follow AlphaZero's PUCT idea with a one-ply lookahead:
    score(action) = Q(action) + c_puct * P(action)
* Q for a pick = acting team's win probability after picking the champion in its best plausible role.
* Q for a ban  = how much the opponent's win probability would rise if *they* got the champion next
  (denial value) — i.e. ban what hurts you most.
* P = policy-head probability (how likely a pro team in this spot is to take that action), which keeps advice
  inside realistic, comfortable choices and captures priority picks, ban habits and pools.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from draftcast.domain.ingame import GameState
from draftcast.domain.rules import ROLES, ActionType, DraftState
from draftcast.features.ingame import encode_sequence
from draftcast.features.encoder import DraftEncoder, MatchContext
from draftcast.model.bundle import ModelBundle
from draftcast.model.calibration import StageTemperature
from draftcast.model.network import candidate_inputs

MIN_ROLE_SHARE = 0.05


@dataclass
class Recommendation:
    champion: str
    action: str                 # "pick" or "ban"
    role: str | None            # role it would be played in (picks: acting team; bans: opponent)
    q: float                    # pick: acting team's win prob after the pick; ban: opponent's win prob if they got it
    delta: float                # pick: change of acting team's win prob; ban: opponent's gain that the ban denies
    prior: float                # policy probability
    score: float
    player_id: str | None
    player_games: int
    player_winrate: float
    team_games: int
    presence: float
    note: str


class DraftPredictor:
    def __init__(self, bundle: ModelBundle, c_puct: float = 0.08) -> None:
        self.bundle = bundle
        self.net = bundle.net.eval()
        self.encoder = DraftEncoder(bundle.vocabs)
        self.kn = bundle.knowledge
        self.c_puct = c_puct
        self.champions = bundle.vocabs.champion_names()
        self.calib = StageTemperature.from_json(bundle.calibration.get("draft"))

    # ---- low-level helpers ----------------------------------------------------------------------
    def _tensorize(self, row_sets: list[list[tuple]]) -> dict[str, torch.Tensor]:
        encs = [self.encoder.pack(rows) for rows in row_sets]
        width = max(e.n_tokens for e in encs)
        def stack(name: str) -> torch.Tensor:
            return torch.as_tensor(np.stack([getattr(e, name)[:width] for e in encs]))

        x = {k: stack(k) for k in ("tok_type", "champ", "player", "team", "role", "side")}
        x["num"] = stack("num")
        x["mask"] = x["tok_type"] > 0
        return x

    @torch.no_grad()
    def _values(self, row_sets: list[list[tuple]], steps: list[int] | int, batch: int = 512) -> np.ndarray:
        """Calibrated P(team A wins) for each row set; ``steps`` = draft step(s) the states correspond to."""
        out = []
        for s in range(0, len(row_sets), batch):
            out.append(self.net.value_logit(self._tensorize(row_sets[s:s + batch])).numpy())
        logits = np.concatenate(out) if out else np.zeros(0)
        steps_arr = np.broadcast_to(np.asarray(steps), logits.shape)
        temps = np.array([self.calib.temperature(int(k)) for k in steps_arr])
        return 1.0 / (1.0 + np.exp(-logits / temps))

    @staticmethod
    def _with_step(rows: list[tuple], step: int) -> list[tuple]:
        cls = rows[0]
        feats = list(cls[7])
        feats[0] = step / 20.0
        return [cls[:7] + (feats,)] + rows[1:]

    # ---- public API -----------------------------------------------------------------------------
    def win_prob(self, ctx: MatchContext, draft: DraftState) -> float:
        """P(team A wins) given everything visible now."""
        return float(self._values([self.encoder.rows(self.kn, ctx, draft)], draft.step)[0])

    def trajectory(self, ctx: MatchContext, draft: DraftState) -> list[float]:
        """P(team A wins) after 0, 1, ..., draft.step actions."""
        row_sets = []
        for k in range(draft.step + 1):
            partial = DraftState(draft.first_pick_team, draft.blue_team, draft.locked, draft.actions[:k])
            row_sets.append(self.encoder.rows(self.kn, ctx, partial))
        return [float(v) for v in self._values(row_sets, list(range(draft.step + 1)))]

    @torch.no_grad()
    def policy(self, ctx: MatchContext, draft: DraftState) -> dict[str, float]:
        """Probability that a pro team would take each legal champion at the next step."""
        turn = draft.next_turn()
        if turn is None:
            return {}
        team, act = turn
        x = self._tensorize([self.encoder.rows(self.kn, ctx, draft)])
        cand = torch.as_tensor(np.stack([self.encoder.candidate_feats(self.kn, ctx, 0),
                                         self.encoder.candidate_feats(self.kn, ctx, 1)])).unsqueeze(0)
        share, skill = self.encoder.role_tables(self.kn, ctx)
        open_roles = torch.tensor([[[r in draft.open_roles(t) for r in ROLES] for t in (0, 1)]])
        acting = torch.tensor([team])
        inputs = candidate_inputs(cand, torch.as_tensor(share).unsqueeze(0), torch.as_tensor(skill).unsqueeze(0),
                                  acting, open_roles)
        blocked = draft.unavailable()
        legal = torch.tensor([[i >= 2 and name not in blocked for i, name in enumerate(self.bundle.vocabs.champions.items)]])
        _, sa, sb = self.net(x)
        logits = self.net.policy_from_states(sa, sb, acting, torch.tensor([int(act is ActionType.PICK)]), inputs, legal)
        probs = torch.softmax(logits, dim=-1)[0].numpy()
        return {name: float(probs[i]) for i, name in enumerate(self.bundle.vocabs.champions.items)
                if i >= 2 and legal[0, i]}

    def plausible_roles(self, ctx: MatchContext, team: int, champ: str, open_roles: list[str]) -> list[str]:
        cs = self.kn.champ(champ)
        roles = [r for r in open_roles
                 if cs.role_share(r) >= MIN_ROLE_SHARE or self.kn.skill(ctx.rosters[team].get(r), champ).n > 0]
        return roles or open_roles

    def recommend(self, ctx: MatchContext, draft: DraftState, top_k: int = 10) -> list[Recommendation]:
        turn = draft.next_turn()
        if turn is None:
            return []
        team, act = turn
        prior = self.policy(ctx, draft)
        legal = [c for c in self.champions if c in prior]
        base = self._with_step(self.encoder.rows(self.kn, ctx, draft), draft.step + 1)
        mover = team if act is ActionType.PICK else 1 - team       # whose pick we simulate
        open_roles = draft.open_roles(mover)
        pick_index = len(draft.picks(mover))

        candidates, row_sets = [], []
        for champ in legal:
            for role in self.plausible_roles(ctx, mover, champ, open_roles):
                candidates.append((champ, role))
                row_sets.append(base + [self.encoder.pick_row(self.kn, ctx, mover, champ, role, pick_index,
                                                              draft.step)])
        if not candidates:
            return []
        p_a = self._values(row_sets, draft.step + 1)
        p_mover = p_a if mover == 0 else 1.0 - p_a
        now_a = self.win_prob(ctx, draft)
        now_mover = now_a if mover == 0 else 1.0 - now_a

        best: dict[str, tuple[float, str]] = {}
        for (champ, role), v in zip(candidates, p_mover):
            if champ not in best or v > best[champ][0]:
                best[champ] = (float(v), role)
        max_prior = max(prior.values()) if prior else 1.0
        recs = []
        for champ, (q, role) in best.items():
            delta = q - now_mover
            p = prior.get(champ, 0.0)
            score = delta + self.c_puct * (p / max_prior)
            recs.append(self._describe(ctx, mover, champ, role, act, q, delta, p, score))
        recs.sort(key=lambda r: r.score, reverse=True)
        return recs[:top_k]

    def _describe(self, ctx: MatchContext, team: int, champ: str, role: str, act: ActionType, q: float,
                  delta: float, prior: float, score: float) -> Recommendation:
        pid = ctx.rosters[team].get(role)
        sk = self.kn.skill(pid, champ)
        tc_n, _ = self.kn.team_champ(ctx.team_ids[team], champ)
        presence = self.kn.champ_presence(champ)
        name = self.bundle.store.player_name(pid) if pid else role
        parts = [f"{name}: {sk.n} games" + (f", {sk.wr:.0%} WR" if sk.n else "")]
        if tc_n:
            parts.append(f"team {tc_n} games")
        parts.append(f"meta presence {presence:.0%}")
        if act is ActionType.BAN:
            parts.insert(0, "deny")
        return Recommendation(champion=champ, action=act.value, role=role, q=q, delta=delta, prior=prior,
                              score=score, player_id=pid, player_games=sk.n, player_winrate=sk.wr,
                              team_games=tc_n, presence=presence, note=" · ".join(parts))

    def suggest_role(self, ctx: MatchContext, draft: DraftState, champ: str) -> str | None:
        turn = draft.next_turn()
        if turn is None or turn[1] is not ActionType.PICK:
            return None
        team = turn[0]
        open_roles = draft.open_roles(team)
        if not open_roles:
            return None
        cs = self.kn.champ(champ)
        return max(open_roles, key=lambda r: (self.kn.skill(ctx.rosters[team].get(r), champ).n * 0.5
                                              + cs.role_share(r) * 10, -ROLES.index(r)))



class InGamePredictor:
    """Minute-by-minute win probability from in-game state, starting from a pre-game prior."""

    def __init__(self, bundle: ModelBundle) -> None:
        self.net = bundle.ingame
        self.calib = StageTemperature.from_json(bundle.calibration.get("ingame"))

    @property
    def available(self) -> bool:
        return self.net is not None

    @torch.no_grad()
    def curve(self, states: list[GameState], prior_prob_a: float) -> list[float]:
        """P(team A wins) after each snapshot in ``states`` (chronological)."""
        if self.net is None or not states:
            return []
        p = min(max(prior_prob_a, 1e-4), 1 - 1e-4)
        seq = encode_sequence(sorted(states, key=lambda s: s.minute), math.log(p / (1 - p)))
        x = torch.as_tensor(seq).unsqueeze(0)
        mask = torch.ones(1, len(seq), dtype=torch.bool)
        logits = self.net(x, mask)[0].numpy()
        minutes = [s.minute for s in sorted(states, key=lambda s: s.minute)][: len(logits)]
        return [float(1 / (1 + math.exp(-z / self.calib.temperature(int(m))))) for z, m in zip(logits, minutes)]
