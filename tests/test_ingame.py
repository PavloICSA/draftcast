"""In-game state extraction, model invariants and service flow."""
import numpy as np
import torch

from draftcast.data.grid_reader import _deep_merge, parse_series_file
from draftcast.domain.ingame import GameState, TeamState
from draftcast.features.ingame import N_INGAME_FEAT, encode_sequence
from draftcast.model.ingame_model import InGameConfig, InGameNet


def test_partial_states_are_accumulated_by_id():
    full = {"games": [{"id": "g", "teams": [{"id": "t1", "kills": 1, "players": [{"id": "p", "alive": True}]}]}]}
    _deep_merge(full, {"games": [{"id": "g", "teams": [{"id": "t1", "players": [{"id": "p", "alive": False}]}]}]})
    team = full["games"][0]["teams"][0]
    assert team["kills"] == 1 and team["players"][0]["alive"] is False


def test_timeline_has_every_minute(grid_root):
    ps = parse_series_file(grid_root / "lol" / "events_2781249_grid.jsonl.zst")
    for g in ps.games:
        minutes = [r["minute"] for r in ps.timeline if r["game_id"] == g["game_id"]]
        assert minutes == list(range(1, len(minutes) + 1))
        assert len(minutes) >= g["duration_s"] // 60 - 1
    last = [r for r in ps.timeline if r["game_id"] == ps.games[0]["game_id"]][-1]
    winner_side = "blue" if ps.games[0]["winner_team_id"] == ps.games[0]["blue_team_id"] else "red"
    loser_side = "red" if winner_side == "blue" else "blue"
    assert last[f"{winner_side}_towers"] > last[f"{loser_side}_towers"]


def _states(n=12, lead=0.0):
    return [GameState(float(m), (TeamState(gold=2000 * m + lead * m, kills=m // 3), TeamState(gold=2000 * m)))
            for m in range(1, n + 1)]


def test_ingame_net_is_antisymmetric_and_causal():
    net = InGameNet(InGameConfig()).eval()
    seq = encode_sequence(_states(lead=300), 0.4)
    seq_sw = encode_sequence([s.swapped() for s in _states(lead=300)], -0.4)
    x = torch.as_tensor(np.stack([seq, seq_sw]))
    mask = torch.ones(2, len(seq), dtype=torch.bool)
    with torch.no_grad():
        p = torch.sigmoid(net(x, mask))
        assert torch.allclose(p[0] + p[1], torch.ones(len(seq)), atol=1e-5)
        # causal: changing the future must not change earlier predictions
        x2 = x.clone()
        x2[:, 8:] += 1.0
        p2 = torch.sigmoid(net(x2, mask))
    assert torch.allclose(p[:, :8], p2[:, :8], atol=1e-5)
    assert seq.shape[-1] == N_INGAME_FEAT


def test_service_ingame_tracking_and_replay(bundle_copy, grid_root):
    from draftcast.domain.rules import ActionType
    from draftcast.orchestrator.service import DraftcastService

    svc = DraftcastService(bundle_copy)
    if svc.bundle.ingame is None:
        import pytest
        pytest.skip("bundle has no in-game model; rebuild it")
    teams = {t.name: t.team_id for t in svc.teams()}
    s = svc.start_series(teams["T1"], next(t for n, t in teams.items() if n.startswith("Gen.G")), "Bo3")
    svc.start_game(s, 0, 0)
    while (v := svc.view(s, top_k=1)).next_turn:
        r = v.recommendations[0]
        svc.act(s, r.champion, r.role if r.action == ActionType.PICK.value else None)
    ahead = [GameState(float(m), (svc.impute_hidden_stats(m, TeamState(gold=2100 * m + 400 * m, kills=m // 2,
                                                                       towers=m // 6, dragons=m // 9)),
                                  svc.impute_hidden_stats(m, TeamState(gold=2100 * m))))
             for m in (5, 10, 15, 20, 25)]
    for st in ahead:
        svc.add_ingame_state(s, st)
    v = svc.view(s)
    assert len(v.ingame_curve) == 5
    assert v.ingame_curve[-1] > 0.8 > v.win_prob_a, "a large, growing lead should dominate the draft prior"
    n_before = len(svc.bundle.store.timeline)
    svc.record_result(s, winner=0)
    assert len(svc.bundle.store.timeline) == n_before + 5      # tracked snapshots are kept for retraining

    games = svc.replay_feed(grid_root / "lol" / "events_2781249_grid.jsonl.zst")
    assert len(games) == 2 and all(len(g.curve) == len(g.minutes) > 20 for g in games)
    assert all((g.curve[-1] > 0.5) == (g.winner == 0) for g in games)
