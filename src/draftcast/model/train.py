"""Training, evaluation and incremental fine-tuning of DraftNet."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from draftcast.domain.rules import DRAFT_LENGTH
from draftcast.model.dataset import TrainingSet
from draftcast.model.metrics import report as metric_report
from draftcast.model.network import DraftNet

EVAL_STEPS = (0, 6, 12, 16, 20)   # pre-draft, after ban phase 1, after pick phase 1, after ban phase 2, final


@dataclass
class TrainConfig:
    epochs: int = 40
    policy_epochs: int = 30
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 0.02
    policy_weight: float = 0.5
    patience: int = 6
    val_fraction: float = 0.2
    recency_half_life_days: float = 365.0  # sample weight halves every year back (meta drift)
    calibrate: bool = False                # temperature scaling; evaluated in every build, off by default
                                           # because it did not improve held-out log-loss (see the report)
    prefixes_per_game: int = 7             # random draft prefixes (0..20 visible actions) sampled per game/epoch
    seed: int = 7
    device: str = "auto"                   # "auto" = Apple GPU (mps) / CUDA when available, else CPU

    def resolve_device(self) -> torch.device:
        if self.device != "auto":
            return torch.device(self.device)
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def to_dict(self) -> dict:
        return asdict(self)


def _recency_weights(ts: TrainingSet, idx: np.ndarray, half_life: float) -> torch.Tensor:
    t = ts.times[idx]
    age = (t.max() - t).days.to_numpy().astype(float)
    w = 0.5 ** (age / half_life)
    return torch.as_tensor(w / w.mean(), dtype=torch.float32)


def _epoch_samples(idx: np.ndarray, per_game: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Stratified prefixes: each game gets ``per_game`` distinct draft lengths covering early→late steps."""
    games = np.repeat(idx, per_game)
    edges = np.linspace(0, DRAFT_LENGTH + 1, per_game + 1)
    lo, hi = np.floor(edges[:-1]).astype(int), np.maximum(np.floor(edges[1:]).astype(int), np.floor(edges[:-1]).astype(int) + 1)
    ks = np.concatenate([rng.integers(lo, hi) for _ in idx]) if len(idx) else np.zeros(0, dtype=int)
    order = rng.permutation(len(games))
    return games[order], ks[order]


def run_epochs(net: DraftNet, ts: TrainingSet, train_idx: np.ndarray, cfg: TrainConfig, epochs: int,
               val_idx: np.ndarray | None = None, progress=None) -> dict:
    """Train ``net`` in place. With ``val_idx`` uses early stopping on value log-loss and restores the best
    weights. Returns the history and the best epoch."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    dev = cfg.resolve_device()
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) * cfg.prefixes_per_game / cfg.batch_size)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(1, epochs * steps_per_epoch),
                                                pct_start=0.15)
    w_all = torch.zeros(len(ts))
    w_all[train_idx] = _recency_weights(ts, train_idx, cfg.recency_half_life_days)
    history, best, best_state, best_epoch, bad = [], math.inf, None, epochs, 0
    for epoch in range(1, epochs + 1):
        net.train()
        t0 = time.time()
        games, ks = _epoch_samples(train_idx, cfg.prefixes_per_game, rng)
        tot_v = tot_p = 0.0
        for s in range(0, len(games), cfg.batch_size):
            g = torch.as_tensor(games[s:s + cfg.batch_size])
            k = torch.as_tensor(ks[s:s + cfg.batch_size])
            b = ts.batch(g, k, dev)
            w = w_all[g].to(dev)
            v_logit, state_a, state_b = net(b["x"])
            v_loss = (F.binary_cross_entropy_with_logits(v_logit, b["y"], reduction="none") * w).mean()
            p = b["policy"]
            loss = v_loss
            if p["has_next"].any():
                sel = p["has_next"]
                logits = net.policy_from_states(state_a[sel], state_b[sel], p["acting"][sel], p["act_type"][sel],
                                                p["cand"][sel], p["legal"][sel])
                p_loss = F.cross_entropy(logits, p["target"][sel])
                loss = loss + cfg.policy_weight * p_loss
                tot_p += float(p_loss.detach()) * len(g)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_v += float(v_loss) * len(g)
        rec = {"epoch": epoch, "train_value_loss": tot_v / len(games), "train_policy_loss": tot_p / len(games),
               "seconds": round(time.time() - t0, 1)}
        if val_idx is not None and len(val_idx):
            m = evaluate(net, ts, val_idx, device=dev, steps=(0, 10, 20), policy=False)
            rec["val_value_logloss"] = m["value"]["mean_logloss"]
            rec["val_auc_final"] = m["value"]["by_step"]["20"]["auc"]
            if rec["val_value_logloss"] < best - 1e-4:
                best, best_state, best_epoch, bad = rec["val_value_logloss"], copy.deepcopy(net.state_dict()), epoch, 0
            else:
                bad += 1
        history.append(rec)
        if progress:
            progress(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
        if val_idx is not None and bad >= cfg.patience:
            break
    if best_state is not None:
        net.load_state_dict(best_state)
    net.to("cpu").eval()
    return {"history": history, "best_epoch": best_epoch}


POLICY_PARAM_PREFIXES = ("policy_query", "cand_mlp", "act_type_emb", "emb_gate")


def _policy_batches(ts: TrainingSet, idx: np.ndarray, batch_size: int, rng: np.random.Generator | None):
    games = np.repeat(idx, DRAFT_LENGTH)
    ks = np.tile(np.arange(DRAFT_LENGTH), len(idx))
    order = rng.permutation(len(games)) if rng is not None else np.arange(len(games))
    for s in range(0, len(order), batch_size):
        sel = order[s:s + batch_size]
        yield torch.as_tensor(games[sel]), torch.as_tensor(ks[sel])


def _policy_loss(net: DraftNet, b: dict) -> torch.Tensor | None:
    p = b["policy"]
    sel = p["has_next"]
    if not sel.any():
        return None
    _, sa, sb = net({k: v[sel] for k, v in b["x"].items()})
    logits = net.policy_from_states(sa, sb, p["acting"][sel], p["act_type"][sel], p["cand"][sel], p["legal"][sel])
    return F.cross_entropy(logits, p["target"][sel])


@torch.no_grad()
def policy_val_loss(net: DraftNet, ts: TrainingSet, idx: np.ndarray, device) -> float:
    net.eval()
    tot, n = 0.0, 0
    for g, k in _policy_batches(ts, idx, 1024, None):
        loss = _policy_loss(net, ts.batch(g, k, device))
        if loss is not None:
            tot += float(loss) * len(g)
            n += len(g)
    return tot / max(1, n)


def run_policy_phase(net: DraftNet, ts: TrainingSet, train_idx: np.ndarray, cfg: TrainConfig, epochs: int,
                     val_idx: np.ndarray | None = None, progress=None) -> dict:
    """Phase 2: train only the policy-specific parameters on every draft step (trunk and value head frozen).
    The policy has ~20x more supervision than the outcome, and freezing the trunk keeps value calibration."""
    dev = cfg.resolve_device()
    net.to(dev)
    params = [p for n, p in net.named_parameters() if n.startswith(POLICY_PARAM_PREFIXES)]
    frozen = {n: p.requires_grad for n, p in net.named_parameters()}
    for n, p in net.named_parameters():
        p.requires_grad = n.startswith(POLICY_PARAM_PREFIXES)
    opt = torch.optim.AdamW(params, lr=cfg.lr * 0.5, weight_decay=cfg.weight_decay)
    rng = np.random.default_rng(cfg.seed + 1)
    history, best, best_state, best_epoch, bad = [], math.inf, None, epochs, 0
    try:
        for epoch in range(1, epochs + 1):
            net.train()
            net.encoder.eval()  # frozen trunk: deterministic features (and MPS attention has no dropout kernel)
            t0, tot, n = time.time(), 0.0, 0
            for g, k in _policy_batches(ts, train_idx, cfg.batch_size * 2, rng):
                loss = _policy_loss(net, ts.batch(g, k, dev))
                if loss is None:
                    continue
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss) * len(g)
                n += len(g)
            rec = {"policy_epoch": epoch, "train_policy_loss": tot / max(1, n), "seconds": round(time.time() - t0, 1)}
            if val_idx is not None and len(val_idx):
                rec["val_policy_loss"] = policy_val_loss(net, ts, val_idx, dev)
                if rec["val_policy_loss"] < best - 1e-4:
                    best, best_state, best_epoch, bad = rec["val_policy_loss"], copy.deepcopy(net.state_dict()), epoch, 0
                else:
                    bad += 1
            history.append(rec)
            if progress:
                progress(" | ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
            if val_idx is not None and bad >= cfg.patience:
                break
    finally:
        for n_, p in net.named_parameters():
            p.requires_grad = frozen[n_]
    if best_state is not None:
        net.load_state_dict(best_state)
    net.to("cpu").eval()
    return {"history": history, "best_epoch": best_epoch}


@torch.no_grad()
def predict_values(net: DraftNet, ts: TrainingSet, idx: np.ndarray, k: int, device="cpu",
                   batch_size: int = 512) -> np.ndarray:
    net.eval()
    out = []
    for s in range(0, len(idx), batch_size):
        g = torch.as_tensor(idx[s:s + batch_size])
        b = ts.batch(g, torch.full_like(g, k), device)
        out.append(torch.sigmoid(net.value_logit(b["x"])).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def _value_metrics(y: np.ndarray, p: np.ndarray, n_boot: int = 0) -> dict:
    return metric_report(y, p, n_boot=n_boot)


@torch.no_grad()
def evaluate(net: DraftNet, ts: TrainingSet, idx: np.ndarray, device="cpu", steps=EVAL_STEPS,
             policy: bool = True, n_boot: int = 0, calib=None) -> dict:
    y = ts.label[idx].numpy()
    def probs(k: int) -> np.ndarray:
        p = predict_values(net, ts, idx, k, device)
        return calib.apply_probs(p, k) if calib is not None else p

    by_step = {str(k): _value_metrics(y, probs(k), n_boot) for k in steps}
    res = {"n_games": int(len(idx)),
           "value": {"by_step": by_step, "mean_logloss": float(np.mean([m["logloss"] for m in by_step.values()]))},
           "baselines": {"elo_only": _value_metrics(y, ts.elo_prob[idx], n_boot),
                         "always_team_a": _value_metrics(y, np.full(len(y), float(ts.label.numpy().mean())))}}
    if policy:
        res["policy"] = _policy_metrics(net, ts, idx, device)
    return res


@torch.no_grad()
def _policy_metrics(net: DraftNet, ts: TrainingSet, idx: np.ndarray, device="cpu") -> dict:
    net.eval()
    hits = {"ban": [0, 0, 0], "pick": [0, 0, 0]}  # top1, top5, n
    for k in range(DRAFT_LENGTH):
        for s in range(0, len(idx), 512):
            g = torch.as_tensor(idx[s:s + 512])
            b = ts.batch(g, torch.full_like(g, k), device)
            p = b["policy"]
            logits = net.policy_logits(b["x"], p["acting"], p["act_type"], p["cand"], p["legal"])
            top5 = logits.topk(5, dim=1).indices
            tgt = p["target"].unsqueeze(1)
            for name, flag in (("ban", 0), ("pick", 1)):
                sel = (p["act_type"] == flag) & p["has_next"]
                if sel.any():
                    hits[name][0] += int((top5[sel, :1] == tgt[sel]).sum())
                    hits[name][1] += int((top5[sel] == tgt[sel]).any(1).sum())
                    hits[name][2] += int(sel.sum())
    return {name: {"top1": round(h[0] / max(1, h[2]), 4), "top5": round(h[1] / max(1, h[2]), 4), "n": h[2]}
            for name, h in hits.items()}


def time_split(ts: TrainingSet, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(ts.times.values, kind="stable")
    n_val = int(len(order) * val_fraction)
    return np.sort(order[: len(order) - n_val]), np.sort(order[len(order) - n_val:])
