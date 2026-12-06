"""Simulation engine, save/load and the application facade (needs the trained bundle)."""
import json

import pytest
from fakes import fake_web

from draftcast.app import DraftcastApp
from draftcast.domain.rules import ActionType, DraftRuleError
from draftcast.save_load import SimulationStore, report_markdown
from draftcast.simulation import EngineSettings, Mode, Outcome, series_win_probability


@pytest.fixture
def app(bundle_copy, tmp_path):
    web, _ = fake_web(tmp_path)
    return DraftcastApp(bundle_copy, simulations_dir=tmp_path / "sims", web=web, settings_path=tmp_path / "s.json")


def _teams(app):
    t = {x.name: x.team_id for x in app.teams()}
    return t["T1"], next(v for k, v in t.items() if k.startswith("Gen.G"))


def test_series_probability_dp():
    assert series_win_probability([0.5], "Bo1") == 0.5
    assert abs(series_win_probability([0.6, 0.6, 0.6], "Bo3") - (0.36 + 2 * 0.6 * 0.4 * 0.6)) < 1e-9
    assert series_win_probability([0.7], "Bo5") > 0.8          # missing games reuse the mean


def test_auto_series_respects_rules(app):
    a, b = _teams(app)
    sim = app.new_simulation(Mode.AUTO, a, b, "Bo5", first_pick_team=1, blue_team=0,
                             engine=EngineSettings(strength="fast", seed=3))
    r = sim.run_auto()
    assert r.winner is not None and max(r.score) == 3
    picks = [s.champion for g in r.games for s in g.steps if s.action == "pick"]
    assert len(picks) == len(set(picks)), "Fearless: no champion picked twice in a series"
    assert all(len(g.steps) == 20 for g in r.games)
    g1 = r.games[0]
    assert (g1.first_pick_team, g1.blue_team) == (1, 0) and g1.steps[0].team == 1
    for prev, g in zip(r.games, r.games[1:]):
        assert g.selection_team == 1 - prev.winner, "loser of the previous game has first selection"
    assert 0 < r.series_win_prob_a < 1


def test_favourite_outcome_is_deterministic(app):
    a, b = _teams(app)
    r = app.new_simulation(Mode.AUTO, a, b, "Bo1", engine=EngineSettings(strength="fast",
                                                                          outcome=Outcome.FAVOURITE.value)).run_auto()
    g = r.games[0]
    assert g.winner == (0 if g.final_prob_a >= 0.5 else 1)


def test_semi_manual_counterdrafts_and_compares(app):
    a, b = _teams(app)
    sim = app.new_simulation(Mode.SEMI, a, b, "Bo3", first_pick_team=1, blue_team=1, user_team=0,
                             engine=EngineSettings(strength="strong"))
    sim.start_next_game()
    sim.play_machine_turns()                              # team B (machine) bans first
    assert sim.turn()[0] == 0 and len(sim.game.steps) == 1
    with pytest.raises(DraftRuleError):
        sim.user_move(sim.game.steps[0].champion)         # already banned
    while (t := sim.turn()) is not None:
        rec = sim.recommendations(3)
        # deliberately play the engine's *third* suggestion so comparisons are non-trivial
        choice = rec[min(2, len(rec) - 1)]
        sim.user_move(choice.champion, choice.role if t[1] == ActionType.PICK.value else None)
        sim.play_machine_turns()
    user = [s for s in sim.game.steps if s.by == "user"]
    assert len(user) == 10 and all(s.engine_choice and s.engine_value is not None for s in user)
    assert all(s.team == 0 for s in user) and all(s.by == "machine" for s in sim.game.steps if s.team == 1)
    sim.finish_game(winner=1)
    fp, blue, note = sim.suggest_selection(sim.selection_team())
    assert fp in (0, 1) and blue in (0, 1) and note


def test_manual_undo_and_save_resume(app, tmp_path):
    a, b = _teams(app)
    sim = app.new_simulation(Mode.MANUAL, a, b, "Bo3")
    sim.start_next_game()
    sim.user_move("Azir")
    sim.user_move("Vi")
    sim.undo()
    assert [s.champion for s in sim.game.steps] == ["Azir"]
    while (t := sim.turn()) is not None:
        rec = sim.recommendations(1)[0]
        sim.user_move(rec.champion, rec.role if t[1] == "pick" else None)
    sim.finish_game(winner=0)
    sim.start_next_game(first_pick_team=1, blue_team=0)    # B lost and is user-controlled: its choice is kept
    assert (sim.game.first_pick_team, sim.game.blue_team) == (1, 0)
    first_legal = next(c for c in app.champion_names() if sim.session.draft.is_legal(c))
    sim.user_move(first_legal)
    path = app.save_simulation(sim, "my manual test")
    assert json.loads(path.read_text())["schema_version"] == 1
    listed = app.saved_simulations()
    assert listed[0].name == "my manual test" and not listed[0].complete and listed[0].score == (1, 0)
    resumed = app.resume_simulation(listed[0].id)
    assert resumed.report.score == (1, 0) and resumed.game.number == 2 and resumed.session.draft.step == 1
    game1_picks = {s.champion for s in sim.report.games[0].steps if s.action == "pick"}
    assert resumed.session.draft.locked == game1_picks      # Fearless state restored exactly
    md = report_markdown(app.load_simulation(listed[0].id))
    assert "## Game 1" in md and "Result:" in md


def test_store_skips_damaged_files_and_rejects_future_schema(tmp_path):
    store = SimulationStore(tmp_path)
    (tmp_path / "broken.json").write_text("{not json")
    (tmp_path / "future.json").write_text(json.dumps({"schema_version": 99}))
    assert store.list() == []


def test_catalog_has_every_champion_and_official_roster_mapping(app):
    names = app.champion_names()
    assert len(names) >= 173 and "Teemo" in names and "Azir" in names and "" not in names
    a, _ = _teams(app)
    profile = app.official_team(a).data
    roster = app.roster_from_official(a, profile)
    assert roster["MID"] == app.default_roster(a)["MID"] or app.player_name(roster["MID"]) == "Faker"
    assert roster["BOT"] == "lp:Peyz" or app.player_name(roster["BOT"]).lower() == "peyz"
    sim = app.new_simulation(Mode.AUTO, a, _teams(app)[1], "Bo1", rosters=(roster, app.default_roster(_teams(app)[1])),
                             engine=EngineSettings(strength="fast"))
    assert sim.run_auto().winner is not None                # unknown (new) players are handled


def test_only_real_results_can_enter_the_knowledge_base(app):
    a, b = _teams(app)
    n0 = app.service.bundle.store.n_games
    for outcome, add, expected in ((Outcome.SIMULATE.value, True, 0), (Outcome.USER.value, False, 0),
                                   (Outcome.USER.value, True, 1)):
        sim = app.new_simulation(Mode.MANUAL, a, b, "Bo1", engine=EngineSettings(strength="fast"))
        sim.start_next_game()
        while (t := sim.turn()) is not None:
            r = sim.recommendations(1)[0]
            sim.user_move(r.champion, r.role if t[1] == "pick" else None)
        sim.finish_game(winner=0 if outcome == Outcome.USER.value else None, outcome=outcome, add_to_knowledge=add)
        assert app.service.bundle.store.n_games == n0 + expected
        n0 = app.service.bundle.store.n_games
