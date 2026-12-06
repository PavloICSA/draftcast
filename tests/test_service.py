"""End-to-end through the orchestrator on a copy of the trained bundle."""
import pytest

from draftcast.domain.rules import ActionType, DraftRuleError
from draftcast.orchestrator.service import DraftcastService


def _teams(svc):
    by_name = {t.name: t.team_id for t in svc.teams()}
    return by_name["T1"], next(tid for n, tid in by_name.items() if n.startswith("Gen.G"))


def _play_game(svc, session):
    while True:
        view = svc.view(session, top_k=5)
        if view.next_turn is None:
            return view
        assert 0.0 < view.win_prob_a < 1.0
        assert view.recommendations, "recommendations expected at every step"
        rec = view.recommendations[0]
        svc.act(session, rec.champion, rec.role if rec.action == ActionType.PICK.value else None)


def test_full_fearless_series(bundle_copy):
    svc = DraftcastService(bundle_copy)
    a, b = _teams(svc)
    session = svc.start_series(a, b, "Bo3")
    n_games_before = svc.bundle.store.n_games

    svc.start_game(session, blue_team=0, first_pick_team=1)
    view = _play_game(svc, session)
    assert len(view.trajectory) == 21
    picked_g1 = {x.champion for x in view.draft.actions if x.action is ActionType.PICK}
    svc.record_result(session, winner=0)

    draft2 = svc.start_game(session, blue_team=1, first_pick_team=0)
    assert draft2.locked == picked_g1
    with pytest.raises(DraftRuleError):
        svc.act(session, next(iter(picked_g1)))
    view2 = svc.view(session)
    assert not {r.champion for r in view2.recommendations} & picked_g1, "never recommend locked champions"

    assert svc.bundle.store.n_games == n_games_before + 1
    assert svc.status()["pending_games"] == 1
    # the recorded game is persisted in the bundle and survives a reload
    assert DraftcastService(bundle_copy).bundle.store.n_games == n_games_before + 1


def test_scouting_answers(bundle_copy):
    svc = DraftcastService(bundle_copy)
    a, b = _teams(svc)
    sc = svc.scouting
    pools = sc.player_pools(a, svc.default_roster(a))
    assert set(pools) == {"TOP", "JNG", "MID", "BOT", "SUP"}
    pr = sc.priorities(a)
    assert pr["most_picked"] and pr["bans_by_team"] and pr["bans_against_team"]
    assert sc.head_to_head(a, b)["games"] > 0
    assert sc.meta(days=120)[0]["presence"] > 0.3
