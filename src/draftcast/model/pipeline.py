"""Model-layer use cases: train a bundle from scratch, or adapt an existing bundle to newly ingested matches."""
from __future__ import annotations

import copy
import math
import logging
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np

from draftcast.data.store import MatchStore
from draftcast.features.encoder import DraftEncoder, Vocabs
from draftcast.features.records import PerfNormalizer, records_from_store
from draftcast.model.bundle import ModelBundle
from draftcast.model.dataset import build_training_set
from draftcast.model.calibration import StageTemperature
from draftcast.model.ingame_model import InGameConfig, build_ingame_data, train_ingame
from draftcast.model.ingame_model import fit as fit_ingame
from draftcast.model.network import DraftNet, NetConfig
from draftcast.model.train import TrainConfig, evaluate, predict_values, run_epochs, run_policy_phase, time_split

log = logging.getLogger(__name__)


def _say(progress, msg: str) -> None:
    log.info(msg)
    if progress:
        progress(msg)


def _extend_vocabs(vocabs: Vocabs, store: MatchStore) -> None:
    g = store.games
    vocabs.extend(store.catalog.champions, set(store.players.player_id.dropna()),
                  set(g.blue_team_id.dropna()) | set(g.red_team_id.dropna()))


def extend_vocabulary(bundle: ModelBundle) -> ModelBundle:
    """New bundle whose vocabularies (and embedding tables, initialised from UNK) cover every entity in its
    store, without training. The input bundle is left untouched."""
    out = ModelBundle(net=copy.deepcopy(bundle.net), vocabs=Vocabs.from_json(bundle.vocabs.to_json()),
                      normalizer=bundle.normalizer, store=bundle.store, metrics=bundle.metrics,
                      manifest=dict(bundle.manifest), ingame=bundle.ingame,
                         calibration=bundle.calibration)
    _extend_vocabs(out.vocabs, out.store)
    out.net.grow(*out.vocabs.sizes())
    return out


def fit_draft_calibration(net: DraftNet, ts, idx: np.ndarray) -> StageTemperature:
    logits, ys, stages = [], [], []
    y = ts.label[idx].numpy()
    for k in range(21):
        p = np.clip(predict_values(net, ts, idx, k), 1e-6, 1 - 1e-6)
        logits.append(np.log(p / (1 - p)))
        ys.append(y)
        stages.append(np.full(len(idx), k))
    return StageTemperature(band=3).fit(np.concatenate(logits), np.concatenate(ys), np.concatenate(stages))


def train_new_bundle(store: MatchStore, cfg: TrainConfig | None = None, progress=None) -> ModelBundle:
    """Full training: time-split validation to choose epochs and measure honest accuracy, then refit on all
    games with the chosen schedule."""
    cfg = cfg or TrainConfig()
    _say(progress, f"preparing features for {store.n_games} games")
    vocabs = Vocabs()
    _extend_vocabs(vocabs, store)
    # validation run: everything fitted on the training period only (no look-ahead into held-out games)
    cutoff = store.games.started_at.quantile(1 - cfg.val_fraction)
    train_games = set(store.games.game_id[store.games.started_at < cutoff])
    val_normalizer = PerfNormalizer.fit(store.players[store.players.game_id.isin(train_games)])
    ts, _ = build_training_set(records_from_store(store, val_normalizer), DraftEncoder(vocabs), progress=progress)
    train_idx, val_idx = time_split(ts, cfg.val_fraction)
    _say(progress, f"{len(ts)} full drafts; validating on the {len(val_idx)} most recent "
                   f"(from {ts.times[val_idx].min():%Y-%m-%d})")

    # model selection (epochs) and calibration on an inner split of the training period; the held-out games
    # are touched only for the final evaluation
    n_inner = max(1, int(len(train_idx) * 0.15))
    inner_tr, inner_va = train_idx[:-n_inner], train_idx[-n_inner:]
    probe = DraftNet(NetConfig(*vocabs.sizes()))
    joint = run_epochs(probe, ts, inner_tr, cfg, cfg.epochs, val_idx=inner_va, progress=progress)
    pol = run_policy_phase(probe, ts, inner_tr, cfg, cfg.policy_epochs, val_idx=inner_va, progress=progress)
    calibration = fit_draft_calibration(probe, ts, inner_va)
    inner_p = (calibration if cfg.calibrate else StageTemperature()).apply_probs(
        predict_values(probe, ts, inner_va, 20), 20)
    inner_priors = {ts.game_ids[i]: math.log(max(p, 1e-4) / max(1 - p, 1e-4)) for i, p in zip(inner_va, inner_p)}
    _say(progress, "draft-model temperatures by step: " + ", ".join(f"{k}:{t:.2f}"
                                                                    for k, t in calibration.temps.items()))
    net = DraftNet(NetConfig(*vocabs.sizes()))
    run_epochs(net, ts, train_idx, cfg, joint["best_epoch"], progress=progress)
    run_policy_phase(net, ts, train_idx, cfg, pol["best_epoch"], progress=progress)
    applied = calibration if cfg.calibrate else StageTemperature()
    metrics = evaluate(net, ts, val_idx, n_boot=1000, calib=applied)
    metrics["calibration_applied"] = cfg.calibrate
    metrics["calibrated" if not cfg.calibrate else "uncalibrated"] = evaluate(
        net, ts, val_idx, steps=(0, 20), policy=False,
        calib=calibration if not cfg.calibrate else None)["value"]["by_step"]
    val_p = applied.apply_probs(predict_values(net, ts, val_idx, 20), 20)
    val_priors = {ts.game_ids[i]: math.log(max(p, 1e-4) / max(1 - p, 1e-4)) for i, p in zip(val_idx, val_p)}
    _say(progress, f"held-out final-draft AUC {metrics['value']['by_step']['20']['auc']} "
                   f"(Elo baseline {metrics['baselines']['elo_only']['auc']})")

    _say(progress, "refitting on all games")
    normalizer = PerfNormalizer.fit(store.players)
    ts, _ = build_training_set(records_from_store(store, normalizer), DraftEncoder(vocabs), progress=progress)
    all_idx = np.arange(len(ts))
    final = DraftNet(NetConfig(*vocabs.sizes()))
    run_epochs(final, ts, all_idx, cfg, joint["best_epoch"], progress=progress)
    run_policy_phase(final, ts, all_idx, cfg, pol["best_epoch"], progress=progress)

    _say(progress, "training the in-game (minute-by-minute) win model")
    ingame, ingame_metrics = train_ingame(store, records_from_store(store, normalizer), eval_priors=val_priors,
                                          inner_priors=inner_priors, calibrate=cfg.calibrate, progress=progress)

    return ModelBundle(
        net=final, vocabs=vocabs, normalizer=normalizer, store=store, ingame=ingame,
        calibration={"draft": applied.to_json(), "ingame": ingame_metrics.pop("calibration", None)},
        metrics={"validation": metrics, "ingame_validation": ingame_metrics,
                 "history": {"joint": joint["history"], "policy": pol["history"]}},
        manifest={"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": "full",
                  "train_config": cfg.to_dict(), "joint_epochs": joint["best_epoch"],
                  "policy_epochs": pol["best_epoch"], "data_snapshot": store.snapshot, "updates": []})


def update_bundle(bundle: ModelBundle, new_game_ids: set[str], cfg: TrainConfig | None = None,
                  epochs: int = 6, progress=None) -> ModelBundle:
    """Incremental adaptation after new matches were merged into ``bundle.store``. Returns a new bundle.

    New teams/players/champions get fresh embedding rows (initialised from the learned UNK embedding), the
    knowledge state is replayed with the new results, and the network is fine-tuned briefly at a lower learning
    rate on all games (recency weighting emphasises the new ones). Before fine-tuning we score the new games
    with the old weights, which is an honest out-of-sample check on genuinely unseen matches.
    """
    cfg = cfg or TrainConfig(**{k: v for k, v in bundle.manifest.get("train_config", {}).items()
                                if k in TrainConfig.__dataclass_fields__})
    # never mutate the bundle that may be serving live predictions: work on copies and return a new bundle
    bundle = ModelBundle(net=copy.deepcopy(bundle.net), vocabs=Vocabs.from_json(bundle.vocabs.to_json()),
                         normalizer=bundle.normalizer, store=bundle.store, metrics=dict(bundle.metrics),
                         manifest=dict(bundle.manifest), ingame=bundle.ingame,
                         calibration=bundle.calibration)
    store = bundle.store
    _extend_vocabs(bundle.vocabs, store)
    bundle.net.grow(*bundle.vocabs.sizes())
    records = records_from_store(store, bundle.normalizer)
    ts, _ = build_training_set(records, DraftEncoder(bundle.vocabs), progress=progress)
    new_idx = np.array([i for i, g in enumerate(ts.game_ids) if g in new_game_ids], dtype=int)
    update_info: dict = {"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                         "new_games": len(new_game_ids), "new_full_drafts": int(len(new_idx))}
    if len(new_idx) >= 10:
        pre = evaluate(bundle.net, ts, new_idx, steps=(0, 20), policy=False)
        update_info["before_update_on_new_games"] = pre["value"]["by_step"]
        update_info["elo_on_new_games"] = pre["baselines"]["elo_only"]
        _say(progress, f"old model on the {len(new_idx)} new games: final-draft accuracy "
                       f"{pre['value']['by_step']['20']['accuracy']}")

    all_idx = np.arange(len(ts))
    ft_cfg = replace(cfg, lr=cfg.lr * 0.3)
    run_epochs(bundle.net, ts, all_idx, ft_cfg, epochs, progress=progress)
    run_policy_phase(bundle.net, ts, all_idx, ft_cfg, max(2, epochs // 2), progress=progress)
    # the in-game model is small: retrain it on all timelines (fixed epochs from the last full validation)
    if len(store.timeline):
        epochs = bundle.metrics.get("ingame_validation", {}).get("epochs")
        data = build_ingame_data(store, records)
        if epochs and len(data.game_ids) >= 50:
            bundle.ingame, _ = fit_ingame(data, np.arange(len(data.game_ids)), InGameConfig(), epochs=epochs)
        elif not epochs:
            bundle.ingame, bundle.metrics["ingame_validation"] = train_ingame(store, records, progress=progress)
            bundle.calibration = {**bundle.calibration,
                                  "ingame": bundle.metrics["ingame_validation"].pop("calibration", None)}
    bundle.invalidate_cache()
    bundle.manifest = {**bundle.manifest, "mode": "incremental", "data_snapshot": store.snapshot,
                       "updates": [*bundle.manifest.get("updates", []), update_info]}
    _say(progress, "model updated")
    return bundle
