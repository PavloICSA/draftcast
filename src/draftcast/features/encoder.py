"""Turn (match context, draft state, knowledge) into fixed-size token tensors for the neural network.

The same encoder serves training and live inference, guaranteeing identical feature semantics.

Token layout (max ``T_MAX`` tokens, padded):
    CLS | TEAM×2 | PLAYER×10 | action tokens (PICK/BAN, in draft order) | LOCKED (Fearless, one per team)
Every token has categorical ids (type, champion, player, team, role, side) and ``N_FEAT`` numeric features.
``side`` is 0 for team A, 1 for team B, 2 for neutral; the network is made exactly antisymmetric by evaluating
the side-swapped input, so P(A wins) + P(B wins) = 1 by construction. All numeric features are therefore
expressed *relative to the token's own team*.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field

import numpy as np

from draftcast.domain.rules import DRAFT_LENGTH, ROLES, ActionType, DraftState
from draftcast.features.knowledge import KnowledgeState, log_scaled

PAD, UNK = 0, 1
TOK_CLS, TOK_TEAM, TOK_PLAYER, TOK_PICK, TOK_BAN, TOK_LOCKED = 1, 2, 3, 4, 5, 6
N_TOKEN_TYPES = 7
SIDE_A, SIDE_B, SIDE_NEUTRAL = 0, 1, 2
LOCKED_PER_TEAM = 8                 # Fearless: the locked champions that hurt each roster's pools the most
T_MAX = 1 + 2 + 10 + DRAFT_LENGTH + 2 * LOCKED_PER_TEAM
N_FEAT = 12
N_CAND_FEAT = 8                     # per team; the policy head sees [acting team, opponent] = 16
N_DYN_FEAT = 4                      # draft-dependent candidate features (open-role fit/skill, own + opponent)
ROLE_INDEX = {r: i + 1 for i, r in enumerate(ROLES)}  # 0 = no role


class Vocab:
    """String id -> index with PAD=0 / UNK=1. Append-only so trained embeddings stay valid when it grows."""

    def __init__(self, items: list[str] | None = None) -> None:
        self.items: list[str] = ["<pad>", "<unk>"]
        self.index: dict[str, int] = {}
        for it in items or []:
            self.add(it)

    def add(self, item: str) -> int:
        if item not in self.index:
            self.index[item] = len(self.items)
            self.items.append(item)
        return self.index[item]

    def get(self, item: str | None) -> int:
        return self.index.get(item, UNK) if item is not None else PAD

    def __len__(self) -> int:
        return len(self.items)

    def __contains__(self, item: str) -> bool:
        return item in self.index


@dataclass
class Vocabs:
    champions: Vocab = field(default_factory=Vocab)
    players: Vocab = field(default_factory=Vocab)
    teams: Vocab = field(default_factory=Vocab)

    def sizes(self) -> tuple[int, int, int]:
        return len(self.champions), len(self.players), len(self.teams)

    def to_json(self) -> str:
        return json.dumps({k: getattr(self, k).items[2:] for k in ("champions", "players", "teams")})

    @classmethod
    def from_json(cls, s: str) -> "Vocabs":
        d = json.loads(s)
        return cls(Vocab(d["champions"]), Vocab(d["players"]), Vocab(d["teams"]))

    def extend(self, champions, players, teams) -> None:
        for c in sorted(champions):
            self.champions.add(c)
        for p in sorted(players):
            self.players.add(p)
        for t in sorted(teams):
            self.teams.add(t)

    def champion_names(self) -> list[str]:
        return self.champions.items[2:]


@dataclass(frozen=True)
class MatchContext:
    """Everything about a game that is known before the draft starts (besides the DraftState)."""
    team_ids: tuple[str, str]
    rosters: tuple[dict[str, str], dict[str, str]]    # role -> player id, per team
    game_number: int = 1
    series_format: str | None = None
    series_score: tuple[int, int] = (0, 0)


@dataclass
class Encoded:
    """Tensors for one draft state (or a full game, with ``step`` enabling prefix masking)."""
    tok_type: np.ndarray
    champ: np.ndarray
    player: np.ndarray
    team: np.ndarray
    role: np.ndarray
    side: np.ndarray
    step: np.ndarray       # draft step of action tokens, -1 for always-visible tokens
    num: np.ndarray        # [T, N_FEAT]
    n_tokens: int


def _logit(p: float) -> float:
    p = min(max(p, 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _fmt_onehot(fmt: str | None) -> list[float]:
    return [float(fmt == "Bo1"), float(fmt == "Bo3"), float(fmt == "Bo5")]


class DraftEncoder:
    def __init__(self, vocabs: Vocabs) -> None:
        self.vocabs = vocabs

    # ---- token feature builders -----------------------------------------------------------------
    def _team_feats(self, kn: KnowledgeState, ctx: MatchContext, draft: DraftState, t: int) -> list[float]:
        tid, opp = ctx.team_ids[t], ctx.team_ids[1 - t]
        ts = kn.team(tid)
        w, n = kn.h2h_record(tid, opp)
        h2h = (w + 2.0) / (n + 4.0)
        return [(ts.elo - 1500.0) / 200.0, ts.form - 0.5, log_scaled(ts.n, 5.0),
                float(draft.blue_team == t), float(draft.first_pick_team == t),
                ctx.series_score[t] / 3.0, h2h - 0.5, log_scaled(n), ctx.game_number / 5.0,
                (kn.elo_win_prob(tid, opp) - 0.5) * 2.0, _logit(kn.elo_win_prob(tid, opp)) / 2.0, 0.0]

    def _player_feats(self, kn: KnowledgeState, pid: str, role: str) -> list[float]:
        ps = kn.player(pid)
        deep = sum(1 for s in ps.champs.values() if s.n >= 3)
        return [log_scaled(ps.n, 5.0), (ps.wins + 2.0) / (ps.n + 4.0) - 0.5, ps.perf_sum / (ps.perf_n + 2.0),
                ps.role_share(role), log_scaled(deep), log_scaled(ps.recent.at(kn.now), 4.0),
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    def pick_feats(self, kn: KnowledgeState, ctx: MatchContext, t: int, champ: str, role: str | None,
                   pick_index: int) -> list[float]:
        tid = ctx.team_ids[t]
        pid = ctx.rosters[t].get(role) if role else None
        if pid is None and role is None:  # role unknown: attribute to the most experienced player
            best_role, _ = kn.roster_best_skill(ctx.rosters[t], champ)
            pid = ctx.rosters[t].get(best_role) if best_role else None
        sk = kn.skill(pid, champ)
        tc_n, tc_wr = kn.team_champ(tid, champ)
        return [log_scaled(sk.n), sk.wr - 0.5, sk.perf, log_scaled(sk.recent.at(kn.now)),
                log_scaled(tc_n), tc_wr - 0.5, kn.champ_winrate(champ) - 0.5, kn.champ_presence(champ),
                kn.champ(champ).role_share(role), kn.player(pid).role_share(role), pick_index / 5.0,
                kn.banned_against_rate(tid, champ)]  # how often opponents ban it vs this team (respect)

    def ban_feats(self, kn: KnowledgeState, ctx: MatchContext, t: int, champ: str, ban_index: int) -> list[float]:
        tid, opp = ctx.team_ids[t], ctx.team_ids[1 - t]
        _, opp_sk = kn.roster_best_skill(ctx.rosters[1 - t], champ)
        opp_tc_n, opp_tc_wr = kn.team_champ(opp, champ)
        return [kn.champ_presence(champ), kn.champ_winrate(champ) - 0.5, log_scaled(opp_sk.n), opp_sk.wr - 0.5,
                log_scaled(opp_tc_n), opp_tc_wr - 0.5, ban_index / 5.0, kn.team_ban_rate(tid, champ),
                kn.banned_against_rate(opp, champ), 0.0, 0.0, 0.0]

    def locked_feats(self, kn: KnowledgeState, ctx: MatchContext, t: int, champ: str) -> list[float]:
        _, sk = kn.roster_best_skill(ctx.rosters[t], champ)
        tc_n, tc_wr = kn.team_champ(ctx.team_ids[t], champ)
        return [kn.champ_presence(champ), log_scaled(sk.n), sk.wr - 0.5, log_scaled(tc_n), tc_wr - 0.5,
                log_scaled(sk.recent.at(kn.now)), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    # ---- main entry points ----------------------------------------------------------------------
    def encode(self, kn: KnowledgeState, ctx: MatchContext, draft: DraftState) -> Encoded:
        return self.pack(self.rows(kn, ctx, draft))

    def rows(self, kn: KnowledgeState, ctx: MatchContext, draft: DraftState) -> list[tuple]:
        """Token rows (type, champ, player, team, role, side, step, feats). Order is irrelevant to the network
        (no positional encoding), so hypothetical actions can simply be appended with ``pick_row``/``ban_row``."""
        V = self.vocabs
        rows: list[tuple] = []
        rows.append((TOK_CLS, PAD, PAD, PAD, 0, SIDE_NEUTRAL, -1,
                     [draft.step / DRAFT_LENGTH, ctx.game_number / 5.0, *_fmt_onehot(ctx.series_format),
                      len(draft.locked) / 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
        for t in (0, 1):
            rows.append((TOK_TEAM, PAD, PAD, V.teams.get(ctx.team_ids[t]), 0, t, -1,
                         self._team_feats(kn, ctx, draft, t)))
        for t in (0, 1):
            for role in ROLES:
                pid = ctx.rosters[t].get(role)
                rows.append((TOK_PLAYER, PAD, V.players.get(pid) if pid else UNK, PAD, ROLE_INDEX[role], t, -1,
                             self._player_feats(kn, pid, role) if pid else [0.0] * N_FEAT))
        counters = {(0, ActionType.PICK): 0, (1, ActionType.PICK): 0, (0, ActionType.BAN): 0, (1, ActionType.BAN): 0}
        for step, a in enumerate(draft.actions):
            idx = counters[(a.team, a.action)]
            counters[(a.team, a.action)] += 1
            if a.action is ActionType.PICK:
                rows.append(self.pick_row(kn, ctx, a.team, a.champion, a.role, idx, step))
            else:
                rows.append(self.ban_row(kn, ctx, a.team, a.champion, idx, step))
        for t in (0, 1):
            for champ in self.most_painful_locks(kn, ctx, t, draft.locked):
                rows.append((TOK_LOCKED, V.champions.get(champ), PAD, PAD, 0, t, -1,
                             self.locked_feats(kn, ctx, t, champ)))
        return rows

    @staticmethod
    def most_painful_locks(kn: KnowledgeState, ctx: MatchContext, t: int, locked) -> list[str]:
        """Fearless-locked champions ranked by how much of team ``t``'s experience they remove."""
        scored = []
        for champ in locked:
            _, sk = kn.roster_best_skill(ctx.rosters[t], champ)
            tc_n, _ = kn.team_champ(ctx.team_ids[t], champ)
            if sk.n + tc_n > 0:
                scored.append((sk.n + 0.5 * tc_n, champ))
        return [c for _, c in sorted(scored, reverse=True)[:LOCKED_PER_TEAM]]

    def pick_row(self, kn: KnowledgeState, ctx: MatchContext, t: int, champ: str, role: str | None,
                 pick_index: int, step: int) -> tuple:
        pid = ctx.rosters[t].get(role) if role else None
        return (TOK_PICK, self.vocabs.champions.get(champ), self.vocabs.players.get(pid) if pid else UNK, PAD,
                ROLE_INDEX.get(role, 0), t, step, self.pick_feats(kn, ctx, t, champ, role, pick_index))

    def ban_row(self, kn: KnowledgeState, ctx: MatchContext, t: int, champ: str, ban_index: int,
                step: int) -> tuple:
        return (TOK_BAN, self.vocabs.champions.get(champ), PAD, PAD, 0, t, step,
                self.ban_feats(kn, ctx, t, champ, ban_index))

    @staticmethod
    def pack(rows: list[tuple]) -> Encoded:
        n = len(rows)

        def arr(i: int) -> np.ndarray:
            return np.array([r[i] for r in rows] + [0] * (T_MAX - n), dtype=np.int64)

        num = np.zeros((T_MAX, N_FEAT), dtype=np.float32)
        num[:n] = np.array([r[7] for r in rows], dtype=np.float32)
        step = np.full(T_MAX, -1, dtype=np.int64)
        step[:n] = [r[6] for r in rows]
        side = np.array([r[5] for r in rows] + [SIDE_NEUTRAL] * (T_MAX - n), dtype=np.int64)
        return Encoded(arr(0), arr(1), arr(2), arr(3), arr(4), side, step, num, n)

    def candidate_feats(self, kn: KnowledgeState, ctx: MatchContext, t: int) -> np.ndarray:
        """[C, N_CAND_FEAT] features of every vocab champion from team ``t``'s perspective (policy head input)."""
        tid = ctx.team_ids[t]
        out = np.zeros((len(self.vocabs.champions), N_CAND_FEAT), dtype=np.float32)
        roster = ctx.rosters[t]
        for i, champ in enumerate(self.vocabs.champions.items):
            if i < 2:
                continue
            _, sk = kn.roster_best_skill(roster, champ)
            tc_n, tc_wr = kn.team_champ(tid, champ)
            out[i] = (log_scaled(sk.n), sk.wr - 0.5, log_scaled(tc_n), tc_wr - 0.5,
                      kn.team_ban_rate(tid, champ), kn.banned_against_rate(tid, champ),
                      kn.champ_presence(champ), kn.champ_winrate(champ) - 0.5)
        return out

    def role_tables(self, kn: KnowledgeState, ctx: MatchContext) -> tuple[np.ndarray, np.ndarray]:
        """Static inputs of the draft-dependent candidate features.

        role_share [C, 5]: share of each champion's pro games played in each role (role fit / flex).
        role_skill [2, 5, C]: experience (log games) of each team's player in each role on each champion.
        """
        C = len(self.vocabs.champions)
        share = np.zeros((C, len(ROLES)), dtype=np.float32)
        skill = np.zeros((2, len(ROLES), C), dtype=np.float32)
        for i, champ in enumerate(self.vocabs.champions.items):
            if i < 2:
                continue
            cs = kn.champ(champ)
            share[i] = [cs.role_share(r) for r in ROLES]
            for t in (0, 1):
                for j, role in enumerate(ROLES):
                    pid = ctx.rosters[t].get(role)
                    if pid:
                        skill[t, j, i] = log_scaled(kn.skill(pid, champ).n)
        return share, skill
