"""Training data: replay history chronologically, encode each full-draft game with knowledge *prior* to it,
and serve (game, draft-prefix) samples so one network learns live win probability at every draft step."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from draftcast.domain.rules import DRAFT_LENGTH, ActionType, DraftAction, DraftState
from draftcast.features.encoder import ROLE_INDEX, T_MAX, DraftEncoder, MatchContext
from draftcast.features.knowledge import KnowledgeState
from draftcast.features.records import GameRecord
from draftcast.model.network import candidate_inputs

TOKEN_KEYS = ("tok_type", "champ", "player", "team", "role", "side", "step")


def context_of(rec: GameRecord) -> MatchContext:
    return MatchContext(team_ids=rec.team_ids, rosters=rec.rosters, game_number=rec.game_number,
                        series_format=rec.series_format, series_score=rec.series_score)


def draft_of(rec: GameRecord) -> DraftState:
    actions = tuple(DraftAction(t, a, c, r) for (t, a, c, r) in rec.actions)
    return DraftState(first_pick_team=rec.first_pick_team, blue_team=rec.blue_team, locked=rec.locked,
                      actions=actions)


@dataclass
class TrainingSet:
    tokens: dict[str, torch.Tensor]   # each [G, T]
    num: torch.Tensor                 # [G, T, F]
    cand: torch.Tensor                # [G, 2, C, FC]
    role_share: torch.Tensor          # [G, C, 5]
    role_skill: torch.Tensor          # [G, 2, 5, C]
    act_role: torch.Tensor            # [G, 20] role index (0 = none/ban, 1..5)
    base_legal: torch.Tensor          # [G, C] champions not Fearless-locked (and not PAD/UNK)
    act_champ: torch.Tensor           # [G, 20]
    act_team: torch.Tensor            # [G, 20]
    act_type: torch.Tensor            # [G, 20] 0 ban / 1 pick
    n_actions: torch.Tensor           # [G]
    label: torch.Tensor               # [G] 1.0 if team A won
    elo_prob: np.ndarray              # [G] Elo-only baseline P(A wins)
    times: pd.DatetimeIndex
    game_ids: list[str]

    def __len__(self) -> int:
        return len(self.game_ids)

    def batch(self, games: torch.Tensor, ks: torch.Tensor, device: torch.device | str = "cpu") -> dict:
        """Samples = (game index, number of visible draft actions k in 0..20)."""
        tok = {k: v[games] for k, v in self.tokens.items()}
        step = tok.pop("step")
        mask = (tok["tok_type"] > 0) & ((step < 0) | (step < ks.unsqueeze(1)))
        num = self.num[games].clone()
        num[:, 0, 0] = ks.float() / DRAFT_LENGTH               # CLS: draft progress
        # trim trailing padding: tokens are packed at the front, so cut at the longest real sequence
        width = int((tok["tok_type"] > 0).sum(1).max())
        out = {k: v[:, :width] for k, v in tok.items()}
        out.update(num=num[:, :width], mask=mask[:, :width])

        has_next = ks < self.n_actions[games]
        kk = ks.clamp(max=DRAFT_LENGTH - 1)
        acting = self.act_team[games, kk]
        act_type = self.act_type[games, kk]
        target = self.act_champ[games, kk]
        legal = self.base_legal[games].clone()
        used = self.act_champ[games]                           # [B, 20]
        visible = torch.arange(DRAFT_LENGTH).unsqueeze(0) < ks.unsqueeze(1)
        legal.scatter_(1, torch.where(visible, used, torch.zeros_like(used)), False)
        legal[:, 0] = False
        legal[torch.arange(len(games)), target] |= has_next    # data is ground truth even if rules were bent
        # roles still open for each team given the visible picks
        roles = torch.where(visible, self.act_role[games], torch.zeros_like(used))            # [B, 20]
        teams = self.act_team[games]
        filled = torch.zeros(len(games), 2, 6, dtype=torch.bool)
        filled[torch.arange(len(games)).unsqueeze(1).expand_as(roles), teams, roles] = True
        open_roles = ~filled[:, :, 1:]
        cand = candidate_inputs(self.cand[games], self.role_share[games], self.role_skill[games], acting, open_roles)
        out_policy = {"acting": acting, "act_type": act_type, "cand": cand,
                      "legal": legal, "target": target, "has_next": has_next}
        def to_dev(d: dict) -> dict:
            return {k: v.to(device) for k, v in d.items()}

        return {"x": to_dev(out), "policy": to_dev(out_policy), "y": self.label[games].to(device)}


def build_training_set(records: list[GameRecord], encoder: DraftEncoder,
                       progress=None) -> tuple[TrainingSet, KnowledgeState]:
    kn = KnowledgeState()
    V = encoder.vocabs
    C = len(V.champions)
    toks = {k: [] for k in TOKEN_KEYS}
    nums, cands, legals, a_c, a_t, a_y, n_act, labels, elo, times, ids = ([] for _ in range(11))
    shares, skills, a_r = [], [], []
    for i, rec in enumerate(records):
        if rec.has_full_draft and all(len(r) == 5 for r in rec.rosters):
            kn.now = max(kn.now, rec.time.timestamp() / 86400.0)
            ctx, draft = context_of(rec), draft_of(rec)
            enc = encoder.encode(kn, ctx, draft)
            for k in TOKEN_KEYS:
                toks[k].append(getattr(enc, k))
            nums.append(enc.num)
            cands.append(np.stack([encoder.candidate_feats(kn, ctx, 0), encoder.candidate_feats(kn, ctx, 1)]))
            share, skill = encoder.role_tables(kn, ctx)
            shares.append(share)
            skills.append(skill)
            a_r.append([ROLE_INDEX.get(r, 0) if a is ActionType.PICK else 0 for (_, a, _, r) in rec.actions])
            legal = np.ones(C, dtype=bool)
            legal[:2] = False
            for c in rec.locked:
                legal[V.champions.get(c)] = False
            legals.append(legal)
            a_c.append([V.champions.get(c) for (_, _, c, _) in rec.actions])
            a_t.append([t for (t, _, _, _) in rec.actions])
            a_y.append([int(a is ActionType.PICK) for (_, a, _, _) in rec.actions])
            n_act.append(len(rec.actions))
            labels.append(float(rec.winner == 0))
            elo.append(kn.elo_win_prob(*rec.team_ids))
            times.append(rec.time)
            ids.append(rec.game_id)
        kn.update(rec)
        if progress and (i + 1) % 400 == 0:
            progress(f"encoded {i + 1}/{len(records)} games")
    ts = TrainingSet(
        tokens={k: torch.as_tensor(np.stack(v)) for k, v in toks.items()},
        num=torch.as_tensor(np.stack(nums)), cand=torch.as_tensor(np.stack(cands)),
        role_share=torch.as_tensor(np.stack(shares)), role_skill=torch.as_tensor(np.stack(skills)),
        act_role=torch.as_tensor(a_r, dtype=torch.long),
        base_legal=torch.as_tensor(np.stack(legals)), act_champ=torch.as_tensor(a_c, dtype=torch.long),
        act_team=torch.as_tensor(a_t, dtype=torch.long), act_type=torch.as_tensor(a_y, dtype=torch.long),
        n_actions=torch.as_tensor(n_act, dtype=torch.long), label=torch.as_tensor(labels, dtype=torch.float32),
        elo_prob=np.array(elo), times=pd.DatetimeIndex(times), game_ids=ids)
    assert ts.tokens["tok_type"].shape[1] == T_MAX
    return ts, kn


def replay_knowledge(records: list[GameRecord]) -> KnowledgeState:
    kn = KnowledgeState()
    for rec in records:
        kn.update(rec)
    return kn
