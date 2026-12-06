"""In-game win model: P(team A wins | game state so far), updated every game minute.

Architecture follows the temporal-transformer approach of Vardakis et al. (2026, Entertainment Computing 57,
101091): a *causal* transformer over the sequence of minute snapshots (so the prediction at minute t only sees
minutes ≤ t), with patch-robust team-level inputs (resources, objectives, map state — no champion/item ids).
A linear "wide" path on the same inputs keeps the model well-calibrated with ~1.7k training games, and the
output is antisymmetric (f(view A) − f(view B)) so P(A) + P(B) = 1.

The pre-game prior enters as an input feature (logit of the pre-game win probability), so the curve starts at
the draft model's estimate and is progressively overridden by what happens on the map.
"""
from __future__ import annotations

import copy
import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from draftcast.features.ingame import MAX_MINUTES, N_INGAME_FEAT


@dataclass
class InGameConfig:
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    dropout: float = 0.2
    epochs: int = 40
    patience: int = 6
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 64
    seed: int = 11

    def to_dict(self) -> dict:
        return asdict(self)


class InGameNet(nn.Module):
    def __init__(self, cfg: InGameConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.inp = nn.Sequential(nn.Linear(N_INGAME_FEAT, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Embedding(MAX_MINUTES, d)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 2 * d, cfg.dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        self.wide = nn.Linear(N_INGAME_FEAT, 1, bias=False)

    def _score(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [B, T, F] one team's perspective → per-minute score [B, T] (causal)."""
        T = x.shape[1]
        h = self.inp(x) + self.pos.weight[:T]
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=x.device), 1)
        h = self.enc(h, mask=causal, src_key_padding_mask=~mask)
        return self.head(h).squeeze(-1) + self.wide(x).squeeze(-1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x [B, T, 2, F], mask [B, T] → logit of P(team A wins) at every minute [B, T]."""
        return self._score(x[:, :, 0], mask) - self._score(x[:, :, 1], mask)


@dataclass
class InGameData:
    x: np.ndarray        # [G, T, 2, F]
    mask: np.ndarray     # [G, T]
    y: np.ndarray        # [G] 1.0 if team A won
    game_ids: list[str]


def _loss(net: InGameNet, x, m, y) -> torch.Tensor:
    logit = net(x, m)
    target = y.unsqueeze(1).expand_as(logit)
    return F.binary_cross_entropy_with_logits(logit[m], target[m])


def fit(data: InGameData, train_idx: np.ndarray, cfg: InGameConfig, epochs: int | None = None,
        val_idx: np.ndarray | None = None, progress=None) -> tuple[InGameNet, int]:
    """Train; with ``val_idx`` early-stops on validation log-loss and returns the best epoch count."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    net = InGameNet(cfg)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    X, M, Y = torch.as_tensor(data.x), torch.as_tensor(data.mask), torch.as_tensor(data.y)
    best, best_state, best_epoch, bad = math.inf, None, epochs or cfg.epochs, 0
    for epoch in range(1, (epochs or cfg.epochs) + 1):
        net.train()
        order = torch.as_tensor(rng.permutation(train_idx))
        for s in range(0, len(order), cfg.batch_size):
            b = order[s:s + cfg.batch_size]
            loss = _loss(net, X[b], M[b], Y[b])
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if val_idx is not None and len(val_idx):
            net.eval()
            with torch.no_grad():
                vl = float(_loss(net, X[val_idx], M[val_idx], Y[val_idx]))
            if progress:
                progress(f"in-game epoch {epoch}: val log-loss {vl:.4f}")
            if vl < best - 1e-4:
                best, best_state, best_epoch, bad = vl, copy.deepcopy(net.state_dict()), epoch, 0
            else:
                bad += 1
                if bad >= cfg.patience:
                    break
    if best_state is not None:
        net.load_state_dict(best_state)
    return net.eval(), best_epoch


@torch.no_grad()
def predict(net: InGameNet, x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """P(team A wins) per minute, [G, T] (NaN where no snapshot)."""
    p = torch.sigmoid(net(torch.as_tensor(x), torch.as_tensor(mask))).numpy()
    return np.where(mask, p, np.nan)


def evaluate(net: InGameNet, data: InGameData, idx: np.ndarray,
             minutes=(5, 10, 15, 20, 25, 30, 35), n_boot: int = 0, calib=None) -> dict:
    """Full metric report at each game minute (one prediction per game still running), plus the share of games
    where the model is ≥ 80% sure and its accuracy on those."""
    from draftcast.model.metrics import report

    p = predict(net, data.x[idx], data.mask[idx])
    y = data.y[idx]
    out = {}
    for m in minutes:
        sel = data.mask[idx, m - 1]
        if sel.sum() < 10:
            continue
        pp, yy = p[sel, m - 1], y[sel]
        if calib is not None:
            pp = calib.apply_probs(pp, m)
        conf = np.abs(pp - 0.5) >= 0.3   # model says ≥ 80% for one side
        out[str(m)] = {**report(yy, pp, n_boot=n_boot),
                       "confident_share": round(float(conf.mean()), 4),
                       "confident_accuracy": round(float(((pp[conf] > .5) == (yy[conf] > .5)).mean()), 4)
                       if conf.any() else None}
    return out


def build_ingame_data(store, records, prior_override: dict[str, float] | None = None) -> InGameData:
    """Sequences for every game with a timeline. Prior = pre-game Elo logit computed from earlier games only
    (leakage-free); live inference may substitute the draft model's pre-game estimate."""
    from draftcast.features.ingame import encode_sequence, states_from_timeline
    from draftcast.features.knowledge import KnowledgeState

    kn = KnowledgeState()
    prior: dict[str, float] = {}
    for rec in records:
        p = kn.elo_win_prob(*rec.team_ids)
        prior[rec.game_id] = math.log(p / (1 - p))
        kn.update(rec)
    games = store.games_sorted()
    by_game = {g: d for g, d in store.timeline.groupby("game_id")} if len(store.timeline) else {}
    games = games[games.game_id.isin(by_game.keys()) & games.game_id.isin(prior.keys())]
    G = len(games)
    x = np.zeros((G, MAX_MINUTES, 2, N_INGAME_FEAT), np.float32)
    mask = np.zeros((G, MAX_MINUTES), bool)
    for i, gid in enumerate(games.game_id):
        seq = encode_sequence(states_from_timeline(by_game[gid]), (prior_override or {}).get(gid, prior[gid]))
        x[i, :len(seq)] = seq
        mask[i, :len(seq)] = True
    y = (games.winner_team_id == games.blue_team_id).to_numpy(dtype=np.float32)
    return InGameData(x, mask, y, list(games.game_id))


def fit_ingame_calibration(net: InGameNet, data: InGameData, idx: np.ndarray):
    """Temperature per 5-minute band from out-of-sample predictions on ``idx``."""
    from draftcast.model.calibration import StageTemperature

    with torch.no_grad():
        logits = net(torch.as_tensor(data.x[idx]), torch.as_tensor(data.mask[idx])).numpy()
    m = data.mask[idx]
    minutes = np.broadcast_to(np.arange(1, MAX_MINUTES + 1), m.shape)[m]
    y = np.broadcast_to(data.y[idx][:, None], m.shape)[m]
    return StageTemperature(band=5).fit(logits[m], y, minutes)


def train_ingame(store, records, cfg: InGameConfig | None = None, val_fraction: float = 0.2,
                 eval_priors: dict[str, float] | None = None, inner_priors: dict[str, float] | None = None,
                 calibrate: bool = False, progress=None) -> tuple[InGameNet | None, dict]:
    """Time-split validation (epochs chosen on an inner split of the training period, so the held-out games
    are never used for model selection), then a refit on all games.

    Training uses the leakage-free Elo prior. ``eval_priors`` (game id → pre-game logit from a draft model trained
    on the training period only) evaluates the held-out games the way the app runs: starting from the draft
    model's estimate."""
    cfg = cfg or InGameConfig()
    data = build_ingame_data(store, records)
    G = len(data.game_ids)
    if G < 50:
        return None, {"skipped": f"only {G} games with in-game timelines"}
    n_val = int(G * val_fraction)
    tr, va = np.arange(G - n_val), np.arange(G - n_val, G)
    n_in = max(1, int(len(tr) * 0.15))
    probe, epochs = fit(data, tr[:-n_in], cfg, val_idx=tr[-n_in:], progress=progress)
    # calibrate in the deployed setting (draft-model prior) on the inner split, never on the held-out games
    inner_data = build_ingame_data(store, records, inner_priors) if inner_priors else data
    calibration = fit_ingame_calibration(probe, inner_data, tr[-n_in:])
    net, _ = fit(data, tr, cfg, epochs=epochs)
    eval_data = build_ingame_data(store, records, eval_priors) if eval_priors else data
    from draftcast.model.calibration import StageTemperature

    applied = calibration if calibrate else StageTemperature()
    metrics = {"n_games": int(n_val), "epochs": int(epochs), "prior": "draft model" if eval_priors else "Elo",
               "calibration_applied": calibrate,
               "by_minute": evaluate(net, eval_data, va, n_boot=1000, calib=applied),
               ("calibrated" if not calibrate else "uncalibrated"):
                   evaluate(net, eval_data, va, calib=None if calibrate else calibration),
               "by_minute_elo_prior": evaluate(net, data, va, calib=applied),
               "calibration": applied.to_json()}
    if progress:
        progress("in-game held-out accuracy: " + ", ".join(f"{m}m {v['accuracy']:.1%}"
                                                          for m, v in metrics["by_minute"].items()))
    final, _ = fit(data, np.arange(G), cfg, epochs=epochs)
    return final, metrics
