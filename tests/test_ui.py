"""Simulated user clicking through the app (NiceGUI user simulation, no browser; web sources faked)."""
import asyncio

import pytest
from fakes import fake_web
from nicegui import ui
from nicegui.testing import User

import draftcast.ui.shell as shell
from draftcast.app import DraftcastApp


async def wait_see(user: User, text: str | None = None, marker: str | None = None, seconds: float = 30) -> None:
    for _ in range(int(seconds / 0.25)):
        try:
            await user.should_see(text, marker=marker, retries=1)
            return
        except AssertionError:
            await asyncio.sleep(0.25)
    await user.should_see(text, marker=marker)


@pytest.fixture
def app(bundle_copy, tmp_path):
    web, _ = fake_web(tmp_path)
    a = DraftcastApp(bundle_copy, simulations_dir=tmp_path / "sims", web=web, settings_path=tmp_path / "settings.json")
    shell._app = a
    ui.page("/")(shell._welcome_page)
    ui.page("/app")(shell._main_page)
    return a


def _teams(app):
    t = {x.name: x.team_id for x in app.teams()}
    return t["T1"], next(v for k, v in t.items() if k.startswith("Gen.G"))


async def test_welcome_then_skip_tour(user: User, app) -> None:
    await user.open("/")
    await user.should_see("Draftcast")
    await wait_see(user, "Would you like a short tour", seconds=5)
    user.find(marker="skip-tour").click()
    await wait_see(user, marker="menu-simulator")
    await user.should_see("Draft simulator")


async def test_guided_tour_walks_every_section(user: User, app) -> None:
    await user.open("/app?tour=1")
    await user.should_see("Tour 1/7")
    expected = ["Draft simulator", "Draft simulator", "Current meta", "Team info", "League of Legends news",
                "About Draftcast", "Terms & conditions"]
    for i, title in enumerate(expected):
        await wait_see(user, title, seconds=10)
        await user.should_see(f"Tour {i + 1}/7")
        user.find(marker="tour-next").click()
    await user.should_not_see(marker="tour-card")
    assert app.settings.tour_completed


async def test_menu_pages_render_with_web_data(user: User, app) -> None:
    await user.open("/app")
    user.find(marker="menu-meta").click()
    await wait_see(user, "Current patch: 16.23.1")
    await user.should_see("League of Legends Patch 26.23 Notes")
    await user.should_see("Champions not yet seen in pro play")
    user.find(marker="menu-news").click()
    await wait_see(user, "Worlds 2026 recap")
    user.find(marker="menu-teams").click()
    await wait_see(user, "Choose a team")
    user.find(marker="team-select").elements.pop().set_value(_teams(app)[0])
    await wait_see(user, "Current official roster")
    await wait_see(user, "T1 (T1) · Korea · South Korea")   # header of the official roster card
    for key, text in (("about", "Accuracy on recent games"), ("terms", "No betting"), ("contact", "Send feedback")):
        user.find(marker=f"menu-{key}").click()
        await wait_see(user, text)


async def test_machine_simulation_save_and_reopen(user: User, app) -> None:
    a, b = _teams(app)
    await user.open("/app")
    user.find(marker="sim-team-a").elements.pop().set_value(a)
    await wait_see(user, marker="sim-team-b")
    user.find(marker="sim-team-b").elements.pop().set_value(b)
    await wait_see(user, marker="sim-start")
    user.find(marker="sim-start").click()
    await wait_see(user, "wins the series", seconds=60)
    user.find(marker="report-save").click()
    await wait_see(user, "Saved “T1 vs Gen.G Esports (Bo3, auto)”")
    user.find(marker="sim-saved").click()
    saved = app.saved_simulations()
    assert len(saved) == 1 and saved[0].complete
    await wait_see(user, marker=f"open-{saved[0].id}")
    user.find(marker=f"open-{saved[0].id}").click()
    await wait_see(user, "wins the series")


async def test_semi_manual_game_through_the_ui(user: User, app) -> None:
    a, b = _teams(app)
    await user.open("/app")
    user.find(marker="sim-mode").elements.pop().set_value("semi")
    await wait_see(user, "You draft your team")
    user.find(marker="sim-team-a").elements.pop().set_value(a)
    await wait_see(user, marker="sim-team-b")
    user.find(marker="sim-team-b").elements.pop().set_value(b)
    await wait_see(user, marker="sim-start")
    user.find(marker="sim-start").click()
    await wait_see(user, "Click a suggestion", seconds=30)
    session = next(iter(app.service.sessions.values()))
    for _ in range(10):                                   # the user drafts team A; the engine answers for B
        for _ in range(240):                              # wait for the user's turn
            turn = session.draft.next_turn()
            if turn and turn[0] == 0:
                break
            await asyncio.sleep(0.25)
        step = session.draft.step
        champ = next(c for c in app.champion_names() if session.draft.is_legal(c))
        await wait_see(user, marker=f"champ-{champ}", seconds=30)
        user.find(marker=f"champ-{champ}").click()
        for _ in range(240):                              # the move (and the engine's reply) runs in the background
            if session.draft.step > step:
                break
            await asyncio.sleep(0.25)
    await wait_see(user, marker="result-sim", seconds=30)
    user.find(marker="result-sim").click()
    await wait_see(user, marker="start-game", seconds=10)
    await user.should_see("Game 2")
