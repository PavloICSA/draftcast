"""App shell: welcome screen → optional tour prompt → main window with the menu and an inline guided tour."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from nicegui import app as ng_app
from nicegui import ui

from draftcast.app import DraftcastApp
from draftcast.config import APP_INFO
from draftcast.ui.theme import CSS, MUTED

log = logging.getLogger(__name__)
_app: DraftcastApp | None = None


@dataclass(frozen=True)
class MenuItem:
    key: str
    label: str
    icon: str


MENU = [MenuItem("simulator", "Draft simulator", "sports_esports"), MenuItem("meta", "Current meta", "insights"),
        MenuItem("teams", "Team info", "groups"), MenuItem("news", "LoL news", "newspaper"),
        MenuItem("about", "About", "info"), MenuItem("terms", "Terms & conditions", "gavel"),
        MenuItem("contact", "Contact", "mail")]

TOUR = [
    ("simulator", "Draft simulator",
     "The heart of the app. Pick two teams and a series format, then choose a mode: Machine vs machine (the engine "
     "drafts both teams under tournament + Fearless rules and simulates every game), Manual (you draft both teams "
     "step by step and get win chances for each game) or Semi-manual (you draft your team, the engine "
     "counter-drafts the other and compares your choices with its own)."),
    ("simulator", "Save and load",
     "Every simulation can be saved. Open 'Saved simulations' in the simulator to reopen a report, continue an "
     "unfinished manual series, rename or delete it."),
    ("meta", "Current meta",
     "The current patch and its official patch notes (Riot), how often each champion is picked and banned in pro "
     "play, and which champions are new to the model."),
    ("teams", "Team info",
     "Record, rating, champion pools per player, priority picks, ban habits and best champion pairs — plus the "
     "team's current official roster from Leaguepedia, which you can load into the simulator."),
    ("news", "LoL news", "The latest official League of Legends news, with links to the full articles."),
    ("about", "About",
     "How the models work, how accurate they are on games they never saw, and where you add new match data so the "
     "models keep learning."),
    ("terms", "Terms & contact", "Data licences and conditions of use, and how to reach the team. Enjoy!"),
]


# ============================================================================== welcome + tour prompt
def _welcome_page() -> None:
    ui.add_css(CSS)
    ui.query("body").style("margin:0")
    ask = _app.settings.ask_for_tour
    with ui.column().classes("dc-hero items-center justify-center gap-4"):
        ui.label(APP_INFO["name"]).classes("text-6xl dc-title")
        ui.label(APP_INFO["tagline"]).classes("text-xl opacity-90")
        ui.label("League of Legends · Fearless draft · live win probability").classes("text-sm opacity-70")
        prompt = ui.column().classes("items-center gap-3 mt-6")
        prompt.set_visibility(False)
        with prompt:
            ui.label("Would you like a short tour of the app? (about a minute)").classes("text-lg")
            dont_ask = ui.checkbox("Don't ask again").props("dark")
            with ui.row().classes("gap-3"):
                ui.button("Take the tour", icon="explore",
                          on_click=lambda: _enter(tour=True, dont_ask=dont_ask.value)).props("color=white text-color=indigo")
                ui.button("Skip", on_click=lambda: _enter(tour=False, dont_ask=dont_ask.value)) \
                    .props("flat color=white").mark("skip-tour")
        loading = ui.label("Loading models…").classes("text-sm opacity-70 mt-6")

    def advance() -> None:
        loading.set_visibility(False)
        if ask:
            prompt.set_visibility(True)
        else:
            ui.navigate.to("/app")

    ui.timer(1.8, advance, once=True)


def _enter(tour: bool, dont_ask: bool) -> None:
    if dont_ask:
        _app.settings.ask_for_tour = False
        _app.save_settings()
    ui.navigate.to("/app?tour=1" if tour else "/app")


# ============================================================================== main window
class MainWindow:
    def __init__(self, tour: bool) -> None:
        self.page = "simulator"
        self.tour_step: int | None = 0 if tour else None
        self.buttons: dict[str, ui.button] = {}
        from draftcast.ui.info_views import AboutView, ContactView, MetaView, NewsView, TeamsView, TermsView
        from draftcast.ui.simulator_view import SimulatorView
        self.views = {"simulator": SimulatorView, "meta": MetaView, "teams": TeamsView, "news": NewsView,
                      "about": AboutView, "terms": TermsView, "contact": ContactView}
        self._instances: dict = {}
        self.build()

    def build(self) -> None:
        ui.add_css(CSS)
        ui.colors(primary="#4f46e5")
        with ui.header(elevated=False).classes("items-center justify-between bg-white text-black border-b"):
            ui.label(APP_INFO["name"]).classes("text-xl dc-title").style("color:#312e81")
            with ui.row().classes("items-center gap-2"):
                ui.label(APP_INFO["tagline"]).classes("text-sm dc-muted")
                ui.button("Tour", icon="explore", on_click=self.start_tour).props("flat dense")
        with ui.left_drawer(value=True, fixed=True, bordered=True).props("width=230 behavior=desktop") \
                .classes("bg-white"):
            for item in MENU:
                self.buttons[item.key] = ui.button(item.label, icon=item.icon, on_click=lambda k=item.key: self.go(k)) \
                    .props("flat align=left no-caps").classes("w-full dc-menu-item").mark(f"menu-{item.key}")
            ui.space()
            ui.label(f"v{APP_INFO['version']}").classes("text-xs dc-muted mt-6")
        self.content = ui.column().classes("w-full gap-3")
        self.render()

    def go(self, key: str) -> None:
        self.page = key
        self.render()

    def start_tour(self) -> None:
        self.tour_step = 0
        self.page = TOUR[0][0]
        self.render()

    def _tour_nav(self, delta: int | None) -> None:
        if delta is None or self.tour_step + delta >= len(TOUR):
            self.tour_step = None
            _app.settings.tour_completed = True
            _app.save_settings()
        else:
            self.tour_step = max(0, self.tour_step + delta)
            self.page = TOUR[self.tour_step][0]
        self.render()

    def render(self) -> None:
        for key, btn in self.buttons.items():
            btn.classes(add="dc-menu-active" if key == self.page else "", remove="" if key == self.page else "dc-menu-active")
        self.content.clear()
        with self.content:
            if self.tour_step is not None:
                key, title, text = TOUR[self.tour_step]
                with ui.card().classes("w-full dc-tour dc-card").mark("tour-card"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(f"Tour {self.tour_step + 1}/{len(TOUR)} · {title}").classes("dc-title text-indigo-900")
                        ui.button("Skip tour", on_click=lambda: self._tour_nav(None)).props("flat dense")
                    ui.label(text)
                    with ui.row().classes("gap-2"):
                        if self.tour_step > 0:
                            ui.button("Back", on_click=lambda: self._tour_nav(-1)).props("outline dense")
                        last = self.tour_step == len(TOUR) - 1
                        ui.button("Finish" if last else "Next", on_click=lambda: self._tour_nav(1)) \
                            .props("dense").mark("tour-next")
                    ui.label("The page below is live — try it while you read.").classes("text-xs dc-muted")
            if not _app.ready and self.page in ("simulator", "meta", "teams"):
                with ui.card().classes("w-full"):
                    ui.label("No trained model found.").classes("text-lg dc-title")
                    ui.label("Open About → Model & data to build one from GRID match data.").style(f"color:{MUTED}")
                return
            if self.page not in self._instances:
                self._instances[self.page] = self.views[self.page](_app)
            self._instances[self.page].mount()


def _main_page(tour: str = "") -> None:
    MainWindow(tour=tour == "1")


def run(bundle_dir: Path, native: bool = True, port: int = 8765) -> None:
    global _app
    _app = DraftcastApp(bundle_dir)
    log.info("starting UI (model loaded: %s)", _app.ready)
    ui.page("/")(_welcome_page)
    ui.page("/app")(_main_page)
    ng_app.native.window_args["min_size"] = (1100, 720)
    ui.run(title=APP_INFO["name"], native=native, window_size=(1440, 920) if native else None, port=port,
           reload=False, show=not native, show_welcome_message=False, favicon="🎮")
