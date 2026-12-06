"""DraftNet — a value/policy transformer over draft tokens (AlphaZero-style two-headed network).

* Value head: P(team A wins | match context, draft so far). Defined as ``sigmoid(f(x) - f(swap(x)))`` where
  ``swap`` exchanges team A and B, so predictions are exactly side-consistent (P(A) + P(B) = 1).
* Policy head: distribution over the next draft action's champion for the acting team (what a pro team would
  pick/ban), conditioned on the board via the transformer state and on per-champion team/player features.
  Recommendations combine both heads, as in AlphaZero's PUCT (value + prior).

Self-attention over champion/player/team tokens learns synergies (same-side tokens), counters (cross-side
tokens), comfort (pick token × player token) and Fearless pool depletion (locked tokens).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

from draftcast.features.encoder import N_CAND_FEAT, N_DYN_FEAT, N_FEAT, N_TOKEN_TYPES, SIDE_NEUTRAL, UNK


@dataclass
class NetConfig:
    n_champions: int
    n_players: int
    n_teams: int
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.3
    id_dropout: float = 0.4     # prob. of replacing player/team ids by UNK in training: curbs memorisation of
                                # identities and teaches the UNK embedding used for brand-new players/teams
    value_trunk_grad: float = 0.2  # scale of value-loss gradients entering the shared transformer; the richer
                                   # policy signal (20 actions/game) shapes representations, the 1-bit outcome
                                   # signal mostly trains the value head

    def to_dict(self) -> dict:
        return asdict(self)


class _ScaleGrad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scale):
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad * ctx.scale, None


def _scale_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    return x if scale == 1.0 else _ScaleGrad.apply(x, scale)


def _mlp(d_in: int, d_hidden: int, d_out: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_hidden, d_out))


class DraftNet(nn.Module):
    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.champ_emb = nn.Embedding(cfg.n_champions, d, padding_idx=0)
        self.player_emb = nn.Embedding(cfg.n_players, d, padding_idx=0)
        self.team_emb = nn.Embedding(cfg.n_teams, d, padding_idx=0)
        self.role_emb = nn.Embedding(6, d)
        self.type_emb = nn.Embedding(N_TOKEN_TYPES, d)
        self.side_emb = nn.Embedding(3, d)
        self.num_proj = nn.Linear(N_FEAT, d)
        self.norm_in = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, dim_feedforward=2 * d, dropout=cfg.dropout,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm_out = nn.LayerNorm(d)
        self.value_head = _mlp(2 * d, d, 1, cfg.dropout)
        # Wide path: per-token-type linear score of the numeric features, summed over team A's tokens. After the
        # antisymmetric difference it equals sum_A - sum_B, i.e. a logistic model on interpretable features
        # (Elo, form, comfort, ...). The transformer only has to learn the residual (synergy, counters, ...).
        self.wide_w = nn.Embedding(N_TOKEN_TYPES, N_FEAT)
        self.wide_b = nn.Embedding(N_TOKEN_TYPES, 1)
        nn.init.zeros_(self.wide_w.weight)
        nn.init.zeros_(self.wide_b.weight)
        self.act_type_emb = nn.Embedding(2, d)   # 0 = ban, 1 = pick
        self.policy_query = _mlp(2 * d, d, d, cfg.dropout)
        self.cand_mlp = _mlp(2 * N_CAND_FEAT + N_DYN_FEAT + 1, 32, 1, 0.0)
        # Champion-identity priors drift with the meta; start them small so time-decayed features lead.
        self.emb_gate = nn.Parameter(torch.tensor(0.1))

    # ---- vocabulary growth (extensibility) ------------------------------------------------------
    @torch.no_grad()
    def grow(self, n_champions: int, n_players: int, n_teams: int) -> None:
        """Enlarge embedding tables for newly seen entities; new rows start from the learned UNK embedding."""
        for attr, n_new, cfg_key in (("champ_emb", n_champions, "n_champions"), ("player_emb", n_players, "n_players"),
                                     ("team_emb", n_teams, "n_teams")):
            old: nn.Embedding = getattr(self, attr)
            if n_new <= old.num_embeddings:
                continue
            new = nn.Embedding(n_new, old.embedding_dim, padding_idx=0).to(old.weight.device)
            new.weight[: old.num_embeddings] = old.weight
            new.weight[old.num_embeddings:] = old.weight[UNK] + 0.01 * torch.randn_like(new.weight[old.num_embeddings:])
            setattr(self, attr, new)
            setattr(self.cfg, cfg_key, n_new)

    # ---- encoding -------------------------------------------------------------------------------
    def _embed(self, b: dict[str, torch.Tensor], side: torch.Tensor) -> torch.Tensor:
        player, team = b["player"], b["team"]
        if self.training and self.cfg.id_dropout > 0:
            drop = torch.rand_like(player, dtype=torch.float) < self.cfg.id_dropout
            player = torch.where(drop & (player > 0), torch.full_like(player, UNK), player)
            drop = torch.rand_like(team, dtype=torch.float) < self.cfg.id_dropout
            team = torch.where(drop & (team > 0), torch.full_like(team, UNK), team)
        x = (self.champ_emb(b["champ"]) + self.player_emb(player) + self.team_emb(team) + self.role_emb(b["role"])
             + self.type_emb(b["tok_type"]) + self.side_emb(side) + self.num_proj(b["num"]))
        return self.norm_in(x)

    def _state(self, b: dict[str, torch.Tensor], side: torch.Tensor) -> torch.Tensor:
        """Pooled board representation [B, 2d]: CLS output + masked mean of all tokens."""
        h = self.encoder(self._embed(b, side), src_key_padding_mask=~b["mask"])
        h = self.norm_out(h)
        m = b["mask"].unsqueeze(-1).float()
        mean = (h * m).sum(1) / m.sum(1).clamp(min=1.0)
        return torch.cat([h[:, 0], mean], dim=-1)

    @staticmethod
    def _swap(side: torch.Tensor) -> torch.Tensor:
        return torch.where(side == SIDE_NEUTRAL, side, 1 - side)

    # ---- heads ----------------------------------------------------------------------------------
    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One batched pass over the board as-is and side-swapped.

        Returns (value logit of P(A wins), state from A's perspective, state from B's perspective). The value is
        antisymmetric: f(x) - f(swap(x)). The two states are reused by the policy head.
        """
        side = b["side"]
        both = {k: torch.cat([v, v]) for k, v in b.items() if k != "side"}
        both_side = torch.cat([side, self._swap(side)])
        states = self._state(both, both_side)
        f = self.value_head(_scale_grad(states, self.cfg.value_trunk_grad)).squeeze(-1) + self._wide(both, both_side)
        n = side.shape[0]
        return f[:n] - f[n:], states[:n], states[n:]

    def _wide(self, b: dict[str, torch.Tensor], side: torch.Tensor) -> torch.Tensor:
        per_token = (b["num"] * self.wide_w(b["tok_type"])).sum(-1) + self.wide_b(b["tok_type"]).squeeze(-1)
        own = (b["mask"] & (side == 0)).float()
        return (per_token * own).sum(1)

    def value_logit(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.forward(b)[0]

    def policy_from_states(self, state_a: torch.Tensor, state_b: torch.Tensor, acting: torch.Tensor,
                           act_type: torch.Tensor, cand: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        """Logits over the champion vocab for the next action.

        The board is read from the acting team's perspective (A's state if A acts, the swapped state if B acts),
        so a single query network serves both teams. acting: [B] 0/1; act_type: [B] 0=ban 1=pick;
        cand: [B, C, 2*N_CAND_FEAT + N_DYN_FEAT] per-champion features (acting team, opponent, draft-dependent,
        see ``candidate_inputs``); legal: [B, C] bool.
        """
        state = torch.where(acting.unsqueeze(1) == 0, state_a, state_b)
        d = self.cfg.d_model
        q = self.policy_query(torch.cat([state[:, :d] + self.act_type_emb(act_type), state[:, d:]], dim=-1))
        emb_score = self.emb_gate * (q @ self.champ_emb.weight.T) / d ** 0.5                # [B, C]
        t = act_type.float().view(-1, 1, 1).expand(-1, cand.shape[1], 1)
        feat_score = self.cand_mlp(torch.cat([cand, t], dim=-1)).squeeze(-1)               # [B, C]
        return (emb_score + feat_score).masked_fill(~legal, float("-inf"))

    def policy_logits(self, b: dict[str, torch.Tensor], acting: torch.Tensor, act_type: torch.Tensor,
                      cand: torch.Tensor, legal: torch.Tensor) -> torch.Tensor:
        _, sa, sb = self.forward(b)
        return self.policy_from_states(sa, sb, acting, act_type, cand, legal)


def candidate_inputs(cand: torch.Tensor, role_share: torch.Tensor, role_skill: torch.Tensor,
                     acting: torch.Tensor, open_roles: torch.Tensor) -> torch.Tensor:
    """Assemble policy-head candidate features (shared by training and live inference).

    cand: [B, 2, C, N_CAND_FEAT] static per-team features; role_share: [B, C, 5]; role_skill: [B, 2, 5, C];
    acting: [B]; open_roles: [B, 2, 5] bool (roles each team has not filled yet).
    Returns [B, C, 2*N_CAND_FEAT + N_DYN_FEAT]: (acting team, opponent, open-role fit/skill for both).
    """
    ar = torch.arange(acting.shape[0], device=acting.device)
    dyn = []
    for team in (acting, 1 - acting):
        open_ = open_roles[ar, team].float()                                    # [B, 5]
        dyn.append((role_share * open_.unsqueeze(1)).sum(-1))                   # fit to open roles [B, C]
        dyn.append((role_skill[ar, team] * open_.unsqueeze(-1)).amax(1))        # open-role player skill [B, C]
    return torch.cat([cand[ar, acting], cand[ar, 1 - acting], torch.stack(dyn, dim=-1)], dim=-1)
