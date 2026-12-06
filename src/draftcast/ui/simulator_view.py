"""Draft simulator: setup → (machine run | manual / semi-manual draft board) → report; saved simulations."""
from __future__ import annotations

import logging

from nicegui import run, ui

from draftcast.app import DraftcastApp
from draftcast.domain.rules import DRAFT_LENGTH, ROLES, ActionType, DraftRuleError
from draftcast.save_load import report_markdown
from draftcast.simulation import DraftSimulator, EngineSettings, Mode, Outcome, SimulationReport
from draftcast.ui.ingame import InGameTracker
from draftcast.ui.theme import BLUE, RED, ROLE_ICONS, line_chart, pct, signed_pct, simple_table, \
    source_note, win_bar

log = logging.getLogger(__name__)

MODE_TEXT = {
    Mode.AUTO.value: ("Machine vs machine", "Choose the teams and who picks first. The engine drafts both teams "
                      "under tournament and Fearless rules and simulates every game until the series is decided."),
    Mode.MANUAL.value: ("Manual", "You draft both teams, ban by ban and pick by pick, for every game, and get the "
                        "win chances of each team. Enter real results or let the model simulate them."),
    Mode.SEMI.value: ("Semi-manual", "You draft your team; the engine drafts the opponent with the strongest "
                      "counter-picks it can find and compares every one of your choices with its own."),
}


class SimulatorView:
    def __init__(self, app: DraftcastApp) -> None:
        self.app = app
        self.screen = "setup"
        self.sim: DraftSimulator | None = None
        self.report: SimulationReport | None = None
        self.busy = ""
        # setup form
        self.mode = Mode.AUTO.value
        self.team_a: str | None = None
        self.team_b: str | None = None
        self.series_format = "Bo3"
        self.first_pick = 0
        self.blue = 0
        self.user_team = 0
        self.rosters: list[dict[str, str]] = [{}, {}]
        self.roster_notes = ["", ""]
        self.strength = "strong"
        self.variety = True
        self.outcome = Outcome.SIMULATE.value
        # draft input
        self.search = ""
        self.role: str | None = None
        self.next_fp = 0
        self.next_blue = 0
        self.save_name = ""
        self.add_to_knowledge = False

    # ------------------------------------------------------------------------------------------------ frame
    def mount(self) -> None:
        self.root = ui.column().classes("w-full gap-3")
        self.render()

    def render(self) -> None:
        if self.root.is_deleted:      # the user navigated away during a background step
            return
        self.root.clear()
        with self.root:
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Draft simulator").classes("text-2xl dc-title")
                with ui.row().classes("gap-2"):
                    ui.button("New simulation", icon="add", on_click=self._new).props(
                        "flat" if self.screen != "setup" else "").mark("sim-new")
                    ui.button("Saved simulations", icon="folder_open", on_click=lambda: self._show("saved")) \
                        .props("flat" if self.screen != "saved" else "").mark("sim-saved")
            if self.busy:
                with ui.card().classes("w-full items-center"):
                    ui.spinner(size="lg")
                    ui.label(self.busy)
                return
            {"setup": self._setup, "draft": self._draft, "report": self._report, "saved": self._saved}[self.screen]()

    def _show(self, screen: str) -> None:
        self.screen = screen
        self.render()

    def _new(self) -> None:
        self.sim, self.report = None, None
        self._show("setup")

    # ------------------------------------------------------------------------------------------------ setup
    def _teams(self) -> dict[str, str]:
        return {t.team_id: f"{t.name} · {t.league}" for t in self.app.teams()}

    def _setup(self) -> None:
        teams = self._teams()
        with ui.card().classes("w-full dc-card"):
            ui.label("1 · Mode").classes("dc-title")
            ui.toggle({k: v[0] for k, v in MODE_TEXT.items()}, value=self.mode,
                      on_change=lambda e: self._set("mode", e.value)).mark("sim-mode")
            ui.label(MODE_TEXT[self.mode][1]).classes("dc-muted")
        with ui.card().classes("w-full dc-card"):
            ui.label("2 · Teams and series").classes("dc-title")
            with ui.row().classes("w-full items-end gap-4"):
                ui.select(teams, label="Team A", with_input=True, value=self.team_a,
                          on_change=lambda e: self._set_team(0, e.value)).classes("w-80").mark("sim-team-a")
                ui.select(teams, label="Team B", with_input=True, value=self.team_b,
                          on_change=lambda e: self._set_team(1, e.value)).classes("w-80").mark("sim-team-b")
                with ui.column().classes("gap-0"):
                    ui.label("Series").classes("text-xs dc-muted")
                    ui.toggle(["Bo1", "Bo3", "Bo5"], value=self.series_format,
                              on_change=lambda e: setattr(self, "series_format", e.value))
            if self.team_a and self.team_b:
                a, b = self.app.team_name(self.team_a), self.app.team_name(self.team_b)
                with ui.row().classes("items-end gap-8 mt-2"):
                    with ui.column().classes("gap-0"):
                        ui.label("Starts the pick-ban phase (first pick, game 1)").classes("text-xs dc-muted")
                        ui.toggle({0: a, 1: b}, value=self.first_pick,
                                  on_change=lambda e: setattr(self, "first_pick", e.value))
                    with ui.column().classes("gap-0"):
                        ui.label("Blue side (game 1)").classes("text-xs dc-muted")
                        ui.toggle({0: a, 1: b}, value=self.blue, on_change=lambda e: setattr(self, "blue", e.value))
                    if self.mode == Mode.SEMI.value:
                        with ui.column().classes("gap-0"):
                            ui.label("Your team").classes("text-xs dc-muted")
                            ui.toggle({0: a, 1: b}, value=self.user_team,
                                      on_change=lambda e: setattr(self, "user_team", e.value))
                ui.label("From game 2 the loser of the previous game has first selection (side or pick order); "
                         "the opponent chooses the other. Fearless: champions picked earlier in the series are "
                         "locked for both teams.").classes("text-xs dc-muted")
        if self.team_a and self.team_b and self.team_a != self.team_b:
            with ui.card().classes("w-full dc-card"):
                ui.label("3 · Lineups").classes("dc-title")
                with ui.row().classes("w-full gap-8 items-start"):
                    for t, tid in enumerate((self.team_a, self.team_b)):
                        self._roster_editor(t, tid)
            with ui.card().classes("w-full dc-card"):
                ui.label("4 · Engine").classes("dc-title")
                with ui.row().classes("items-end gap-8"):
                    with ui.column().classes("gap-0"):
                        ui.label("Machine drafting").classes("text-xs dc-muted")
                        ui.toggle({"strong": "Strong (counter-pick search)", "fast": "Fast"}, value=self.strength,
                                  on_change=lambda e: setattr(self, "strength", e.value))
                    ui.checkbox("Variety (vary between top choices)", value=self.variety,
                                on_change=lambda e: setattr(self, "variety", e.value))
                    if self.mode == Mode.AUTO.value:
                        with ui.column().classes("gap-0"):
                            ui.label("Game results").classes("text-xs dc-muted")
                            ui.toggle({Outcome.SIMULATE.value: "Simulate (by probability)",
                                       Outcome.FAVOURITE.value: "Favourite wins"}, value=self.outcome,
                                      on_change=lambda e: setattr(self, "outcome", e.value))
            ui.button("Start simulation", icon="play_arrow", on_click=self._start).props("size=lg") \
                .mark("sim-start")
        elif self.team_a and self.team_a == self.team_b:
            ui.label("Pick two different teams.").style("color:#b45309")

    def _set(self, attr: str, value) -> None:
        setattr(self, attr, value)
        self.render()

    def _set_team(self, t: int, team_id: str | None) -> None:
        if t == 0:
            self.team_a = team_id
        else:
            self.team_b = team_id
        self.rosters[t] = self.app.default_roster(team_id) if team_id else {}
        self.roster_notes[t] = "Latest lineup in the match data" if team_id else ""
        self.render()

    def _roster_editor(self, t: int, team_id: str) -> None:
        options = self.app.roster_options(team_id)
        with ui.column().classes("gap-1"):
            ui.label(self.app.team_name(team_id)).classes("dc-title")
            for role in ROLES:
                opts = dict(options.get(role, []))
                current = self.rosters[t].get(role)
                if current and current not in opts:
                    opts[current] = self.app.player_name(current) if not current.startswith("lp:") else \
                        f"{current[3:]} (new to the model)"
                ui.select(opts, label=f"{ROLE_ICONS[role]} {role}", with_input=True, value=current,
                          on_change=lambda e, r=role, tt=t: self.rosters[tt].__setitem__(r, e.value)) \
                    .classes("w-64").props("dense")
            ui.button("Load current official roster", icon="cloud_download",
                      on_click=lambda tt=t, tid=team_id: self._load_official(tt, tid)).props("flat dense no-caps")
            if self.roster_notes[t]:
                source_note(self.roster_notes[t])

    async def _load_official(self, t: int, team_id: str) -> None:
        fetched = await run.io_bound(self.app.official_team, team_id)
        if fetched.data is None:
            self.roster_notes[t] = f"Official roster not found · {fetched.info.message}"
        else:
            self.rosters[t] = {**self.rosters[t], **self.app.roster_from_official(team_id, fetched.data)}
            self.roster_notes[t] = f"Official roster ({fetched.data.name}) · {fetched.info.message}"
        self.render()

    async def _start(self) -> None:
        missing = [f"{'A' if t == 0 else 'B'} {r}" for t in (0, 1) for r in ROLES if not self.rosters[t].get(r)]
        if missing:
            self._notify("Missing players: " + ", ".join(missing), "warning")
            return
        engine = EngineSettings(strength=self.strength, variety=0.02 if self.variety else 0.0, outcome=self.outcome)
        try:
            self.sim = self.app.new_simulation(Mode(self.mode), self.team_a, self.team_b, self.series_format,
                                               (dict(self.rosters[0]), dict(self.rosters[1])), self.first_pick,
                                               self.blue, self.user_team if self.mode == Mode.SEMI.value else None,
                                               engine)
        except DraftRuleError as exc:
            self._notify(str(exc), "negative")
            return
        self.save_name = self.sim.report.name
        if self.mode == Mode.AUTO.value:
            self.busy = "The engine is drafting and simulating the series…"
            self.render()
            try:
                await run.io_bound(self.sim.run_auto)
            finally:
                self.busy = ""
            self.report = self.sim.report
            self._show("report")
        else:
            await self._start_game()

    # ------------------------------------------------------------------------------------------------ draft
    async def _start_game(self, fp: int | None = None, blue: int | None = None) -> None:
        sim = self.sim
        try:
            sim.start_next_game(fp, blue)
        except DraftRuleError as exc:
            self._notify(str(exc), "negative")
            return
        await self._machine()
        self._show("draft")

    async def _machine(self) -> None:
        t = self.sim.turn()
        if t is not None and self.sim.controller(t[0]) == "machine":
            self.busy = "The engine is drafting…"
            self.render()
            try:
                await run.io_bound(self.sim.play_machine_turns)
            finally:
                self.busy = ""

    def _draft(self) -> None:
        sim, r = self.sim, self.sim.report
        a, b = r.team_names
        g = sim.game
        with ui.row().classes("w-full items-center justify-between"):
            sa, sb = r.score
            ui.label(f"{a}  {sa} – {sb}  {b}").classes("text-xl dc-title")
            with ui.row().classes("items-center gap-2"):
                ui.badge(f"{MODE_TEXT[r.mode][0]} · {r.series_format} · Fearless", color="indigo")
                ui.button("Save", icon="save", on_click=self._save).props("outline dense")
        if g is None:
            self._between_games()
            return
        d = sim.session.draft
        p_a = g.steps[-1].win_prob_a if g.steps else g.pre_draft_prob_a
        col = [BLUE if d.side_of(t) == "blue" else RED for t in (0, 1)]
        win_bar(a, b, p_a, col[0], col[1])
        with ui.row().classes("w-full no-wrap items-start gap-3"):
            self._team_column(0, col[0])
            with ui.column().classes("grow gap-3").style("min-width: 480px"):
                if sim.draft_complete:
                    self._result_entry()
                else:
                    self._turn_panel()
                if g.steps:
                    line_chart(f"{a} win probability through the draft", ["start"] +
                               [f"{s.step}:{s.champion}" for s in g.steps],
                               [round(100 * g.pre_draft_prob_a, 1)] + [round(100 * s.win_prob_a, 1) for s in g.steps])
            self._team_column(1, col[1])

    def _team_column(self, t: int, color: str) -> None:
        sim, d = self.sim, self.sim.session.draft
        turn = sim.turn()
        who = "you" if sim.controller(t) == "user" and sim.mode is Mode.SEMI else sim.controller(t)
        with ui.card().classes("gap-1 dc-card").style(f"width: 270px; border-top: 4px solid {color}"):
            ui.label(sim.report.team_names[t]).classes("dc-title")
            ui.label(f"{d.side_of(t)} side · {'first' if d.first_pick_team == t else 'second'} pick · {who}") \
                .classes("text-xs").style(f"color:{color}")
            bans = d.bans(t)
            ui.label("Bans").classes("text-xs dc-muted mt-1")
            with ui.row().classes("gap-1"):
                for i in range(5):
                    active = turn == (t, "ban") and i == len(bans)
                    ui.label(bans[i].champion if i < len(bans) else "—") \
                        .classes("dc-slot dc-ban text-xs" + (" dc-slot-active" if active else ""))
            ui.label("Picks").classes("text-xs dc-muted mt-1")
            picks = {x.role: x.champion for x in d.picks(t)}
            for role in ROLES:
                with ui.row().classes("dc-slot w-full items-center justify-between no-wrap"):
                    ui.label(f"{ROLE_ICONS[role]} {self.app.player_name(sim.session.rosters[t].get(role))}") \
                        .classes("text-sm")
                    ui.label(picks.get(role, "")).classes("text-sm dc-title")

    def _turn_panel(self) -> None:
        sim, d = self.sim, self.sim.session.draft
        t, act = sim.turn()
        name = sim.report.team_names[t]
        phase = ("Ban phase 1" if d.step < 6 else "Pick phase 1" if d.step < 12 else
                 "Ban phase 2" if d.step < 16 else "Pick phase 2")
        with ui.row().classes("items-center gap-3"):
            ui.label(f"Step {d.step + 1}/{DRAFT_LENGTH} · {phase}").classes("dc-muted")
            ui.label(f"{name} — {act.upper()}").classes("text-lg dc-title")
            ui.button("Undo", icon="undo", on_click=self._undo).props("flat dense")
        recs = sim.recommendations(6)
        if recs:
            is_pick = act == ActionType.PICK.value
            rows = [{"champion": x.champion, "role": x.role or "", "q": pct(x.q, 1), "delta": signed_pct(x.delta),
                     "prior": pct(x.prior, 0), "note": x.note} for x in recs]
            table = simple_table(rows, [("champion", "Engine suggests"), ("role", "Role" if is_pick else "Their role"),
                                        ("q", "Win % after" if is_pick else "Their win % if they get it"),
                                        ("delta", "Δ" if is_pick else "Denied"), ("prior", "Pro likelihood"),
                                        ("note", "Why")])
            table.classes("w-full")
            table.on("rowClick", lambda e: self._user_move(e.args[1]["champion"], e.args[1]["role"] or None
                                                           if is_pick else None))
            ui.label("Click a suggestion, or choose any champion below.").classes("text-xs dc-muted")
        unavailable = d.unavailable()
        legal = [c for c in self.app.champion_names() if c not in unavailable]
        with ui.card().classes("w-full dc-card"):
            with ui.row().classes("w-full items-center gap-3"):
                ui.input("Search champion", value=self.search, on_change=lambda e: self._filter(e.value)) \
                    .props("dense clearable").classes("w-56")
                if act == ActionType.PICK.value:
                    ui.select({None: "auto", **{r: f"{r} · {self.app.player_name(sim.session.rosters[t].get(r))}"
                                                for r in d.open_roles(t)}}, label="Player / role",
                              value=self.role, on_change=lambda e: setattr(self, "role", e.value)).classes("w-56")
                ui.label(f"{len(legal)} available").classes("dc-muted")
            self._grid(legal)
            if d.locked:
                ui.label("Fearless-locked: " + ", ".join(sorted(d.locked))).classes("text-xs dc-muted")

    @ui.refreshable_method
    def _grid(self, legal: list[str]) -> None:
        q = (self.search or "").lower()
        with ui.row().classes("gap-1 mt-1").style("max-height: 240px; overflow-y: auto"):
            for champ in (c for c in legal if q in c.lower()):
                ui.button(champ, on_click=lambda c=champ: self._user_move(c, self.role)) \
                    .props("outline dense no-caps").classes("dc-champ").mark(f"champ-{champ}")

    def _filter(self, value: str | None) -> None:
        self.search = value or ""
        self._grid.refresh()

    async def _user_move(self, champion: str, role: str | None) -> None:
        if self.busy:
            return
        if not self.sim.session.draft.is_legal(champion):
            self._notify(f"{champion} is not available (already used or Fearless-locked)", "negative")
            return

        def move_and_reply() -> None:      # engine comparison + the engine's reply run off the UI thread
            self.sim.user_move(champion, role)
            self.sim.play_machine_turns()

        self.busy = "Evaluating your choice and the engine's reply…"
        self.render()
        try:
            await run.io_bound(move_and_reply)
        except DraftRuleError as exc:
            self._notify(str(exc), "negative")
        finally:
            self.busy = ""
        self.search, self.role = "", None
        self.render()

    def _undo(self) -> None:
        self.sim.undo()
        self.render()

    def _result_entry(self) -> None:
        sim, g = self.sim, self.sim.game
        a, b = sim.report.team_names
        with ui.card().classes("w-full dc-card"):
            ui.label(f"Draft complete — {a} {pct(g.final_prob_a, 1)} · {b} {pct(1 - g.final_prob_a, 1)}") \
                .classes("text-lg dc-title")
            ui.label("Enter the real result, or let the model decide.").classes("dc-muted")
            ui.checkbox("Add real results to the knowledge base (the models learn from them at the next update)",
                        value=self.add_to_knowledge, on_change=lambda e: setattr(self, "add_to_knowledge", e.value))
            with ui.row().classes("gap-2"):
                ui.button(f"{a} won", on_click=lambda: self._finish(0)).mark("result-a")
                ui.button(f"{b} won", on_click=lambda: self._finish(1)).mark("result-b")
                ui.button("Simulate result", icon="casino", on_click=lambda: self._finish(None, Outcome.SIMULATE.value)) \
                    .props("outline").mark("result-sim")
                ui.button("Favourite wins", on_click=lambda: self._finish(None, Outcome.FAVOURITE.value)).props("outline")
            if self.app.service.bundle.ingame is not None:
                with ui.expansion("Track this game live (in-game win probability)", icon="monitoring").classes("w-full"):
                    InGameTracker(self.app.service, sim.session, self.app.service.view(sim.session, top_k=1),
                                  self.render)

    def _finish(self, winner: int | None, outcome: str | None = None) -> None:
        sim = self.sim
        sim.finish_game(winner, outcome, add_to_knowledge=self.add_to_knowledge)
        g = sim.report.games[-1]
        self._notify(f"Game {g.number}: {sim.report.team_names[g.winner]} wins", "positive")
        if sim.series_over:
            self.report = sim.report
            self._show("report")
        else:
            selector = sim.selection_team()
            self.next_fp, self.next_blue, _ = sim.suggest_selection(selector)
            self.render()

    def _between_games(self) -> None:
        sim = self.sim
        selector = sim.selection_team()
        n = len(sim.report.games) + 1
        with ui.card().classes("w-full dc-card"):
            ui.label(f"Game {n}").classes("text-lg dc-title")
            if selector is None:
                ui.button(f"Start game {n}", on_click=lambda: self._start_game()).mark("start-game")
                return
            a, b = sim.report.team_names
            sel = sim.report.team_names[selector]
            if sim.controller(selector) == "user":
                ui.label(f"{sel} lost the previous game and has first selection (engine suggestion preselected).") \
                    .classes("dc-muted")
                with ui.row().classes("items-end gap-6"):
                    with ui.column().classes("gap-0"):
                        ui.label("First pick").classes("text-xs dc-muted")
                        ui.toggle({0: a, 1: b}, value=self.next_fp, on_change=lambda e: setattr(self, "next_fp", e.value))
                    with ui.column().classes("gap-0"):
                        ui.label("Blue side").classes("text-xs dc-muted")
                        ui.toggle({0: a, 1: b}, value=self.next_blue,
                                  on_change=lambda e: setattr(self, "next_blue", e.value))
                    ui.button(f"Start game {n}", on_click=lambda: self._start_game(self.next_fp, self.next_blue)) \
                        .mark("start-game")
            else:
                ui.label(f"{sel} lost the previous game and has first selection — the engine will choose.") \
                    .classes("dc-muted")
                ui.button(f"Start game {n}", on_click=lambda: self._start_game()).mark("start-game")
            if sim.report.games:
                self._games_summary(sim.report)

    # ------------------------------------------------------------------------------------------------ report
    def _save(self) -> None:
        target = self.sim.report if self.sim else self.report
        path = self.app.save_simulation(target, self.save_name or None)
        self._notify(f"Saved “{target.name}”", "positive")
        log.info("saved simulation to %s", path)

    def _export(self, r: SimulationReport) -> None:
        from draftcast.config import APP_HOME
        exports_dir = APP_HOME / "exports"
        exports_dir.mkdir(parents=True, exist_ok=True)
        path = exports_dir / f"{r.id}.md"
        path.write_text(report_markdown(r), encoding="utf-8")
        self._notify(f"Exported to {path}", "positive")
        log.info("exported simulation to %s", path)

    def _notify(self, message: str, kind: str = "info") -> None:
        """Notify from any handler, even if the element that triggered it was re-rendered meanwhile."""
        if not self.root.is_deleted:
            with self.root:
                ui.notify(message, type=kind)

    def _report(self) -> None:
        r = self.report
        a, b = r.team_names
        sa, sb = r.score
        with ui.card().classes("w-full dc-card"):
            with ui.row().classes("w-full items-end justify-between"):
                ui.input("Name", value=self.save_name or r.name,
                         on_change=lambda e: setattr(self, "save_name", e.value)).classes("w-[520px]")
                with ui.row().classes("gap-2"):
                    ui.button("Save", icon="save", on_click=self._save).mark("report-save")
                    ui.button("Export", icon="download",
                              on_click=lambda: self._export(r)).props("outline")
                    if self.sim is not None and not self.sim.series_over and r.mode != Mode.AUTO.value:
                        ui.button("Continue", icon="play_arrow", on_click=lambda: self._show("draft")).props("outline")
            ui.label(f"{MODE_TEXT[r.mode][0]} · {r.series_format} · created {r.created_at[:16].replace('T', ' ')} UTC"
                     f" · model {r.model_version[:10]}").classes("text-xs dc-muted")
            ui.label(f"{a}  {sa} – {sb}  {b}" + (f" · {r.team_names[r.winner]} wins the series"
                                                  if r.winner is not None else " · in progress")) \
                .classes("text-2xl dc-title mt-2")
            if r.series_win_prob_a is not None:
                ui.label("Series win probability (from the drafted games)").classes("text-xs dc-muted")
                win_bar(a, b, r.series_win_prob_a)
            with ui.row().classes("gap-10 mt-1"):
                for t in (0, 1):
                    ui.label(f"{r.team_names[t]}: " + " · ".join(f"{role} {n}" for role, n in r.roster_names[t].items())) \
                        .classes("text-sm")
        self._games_summary(r, detailed=True)

    def _games_summary(self, r: SimulationReport, detailed: bool = False) -> None:
        a, b = r.team_names
        for g in r.games:
            title = (f"Game {g.number}: " + (f"{r.team_names[g.winner]} wins" if g.winner is not None else "in progress")
                     + f" · before draft {a} {pct(g.pre_draft_prob_a, 1)}"
                     + (f" → after draft {pct(g.final_prob_a, 1)}" if g.final_prob_a is not None else ""))
            with ui.expansion(title, value=detailed and g.number == 1).classes("w-full bg-white dc-card"):
                ui.label(f"Blue side: {r.team_names[g.blue_team]} · first pick: {r.team_names[g.first_pick_team]}"
                         f" · {g.selection_note}" + (f" · result: {g.outcome_source}" if g.outcome_source else "")) \
                    .classes("text-sm dc-muted")
                rows = []
                for t in (0, 1):
                    bans = ", ".join(s.champion for s in g.steps if s.team == t and s.action == "ban")
                    picks = {s.role: s for s in g.steps if s.team == t and s.action == "pick"}
                    rows.append({"team": r.team_names[t], "bans": bans or "—",
                                 **{role: (f"{picks[role].champion} ({picks[role].player})" if role in picks else "—")
                                    for role in ROLES}})
                simple_table(rows, [("team", "Team"), ("bans", "Bans")] + [(x, x) for x in ROLES]).classes("w-full")
                if detailed and g.steps:
                    line_chart(f"{a} win probability through the draft", ["start"] +
                               [f"{s.step}:{s.champion}" for s in g.steps],
                               [round(100 * g.pre_draft_prob_a, 1)] + [round(100 * s.win_prob_a, 1) for s in g.steps],
                               height=200)
                user_steps = [s for s in g.steps if s.by == "user" and s.engine_choice]
                if detailed and user_steps:
                    comp = [{"step": s.step, "team": r.team_names[s.team], "action": s.action,
                             "choice": s.champion, "choice_v": pct(s.chosen_value, 1), "engine": s.engine_choice,
                             "engine_v": pct(s.engine_value, 1),
                             "diff": signed_pct((s.chosen_value or 0) - (s.engine_value or 0))} for s in user_steps]
                    ui.label("Your choices vs the engine (acting team's win probability after the move)") \
                        .classes("dc-title mt-2")
                    simple_table(comp, [("step", "Step"), ("team", "Team"), ("action", "Action"),
                                        ("choice", "Your choice"), ("choice_v", "Win %"), ("engine", "Engine"),
                                        ("engine_v", "Win %"), ("diff", "Difference")]).classes("w-full")

    # ------------------------------------------------------------------------------------------------ saved
    def _saved(self) -> None:
        items = self.app.saved_simulations()
        if not items:
            ui.label("No saved simulations yet. Run one and press Save.").classes("dc-muted")
            return
        for s in items:
            with ui.card().classes("w-full dc-card"):
                with ui.row().classes("w-full items-center justify-between no-wrap"):
                    with ui.column().classes("gap-0"):
                        ui.label(s.name).classes("dc-title")
                        ui.label(f"{MODE_TEXT[s.mode][0]} · {s.series_format} · {s.team_names[0]} {s.score[0]} – "
                                 f"{s.score[1]} {s.team_names[1]} · {'complete' if s.complete else 'in progress'} · "
                                 f"{s.created_at[:16].replace('T', ' ')} UTC").classes("text-xs dc-muted")
                    with ui.row().classes("gap-1"):
                        ui.button("Open", icon="description", on_click=lambda i=s.id: self._open(i)) \
                            .props("flat dense").mark(f"open-{s.id}")
                        if not s.complete and s.mode != Mode.AUTO.value:
                            ui.button("Continue", icon="play_arrow", on_click=lambda i=s.id: self._resume(i)) \
                                .props("flat dense").mark(f"resume-{s.id}")
                        ui.button(icon="delete", on_click=lambda i=s.id, n=s.name: self._delete(i, n)) \
                            .props("flat dense color=negative").mark(f"delete-{s.id}")

    def _open(self, sim_id: str) -> None:
        try:
            self.report, self.sim = self.app.load_simulation(sim_id), None
        except Exception as exc:
            self._notify(f"Could not open: {exc}", "negative")
            return
        self.save_name = self.report.name
        self._show("report")

    async def _resume(self, sim_id: str) -> None:
        self.busy = "Restoring the simulation…"
        self.render()
        try:
            self.sim = await run.io_bound(self.app.resume_simulation, sim_id)
        except Exception as exc:
            self._notify(f"Could not continue: {exc}", "negative")
            self.sim = None
        finally:
            self.busy = ""
        if self.sim:
            self.report, self.save_name = self.sim.report, self.sim.report.name
            await self._machine()
            self._show("draft")
        else:
            self.render()

    def _delete(self, sim_id: str, name: str) -> None:
        self.app.delete_simulation(sim_id)
        self._notify(f"Deleted “{name}”")
        self.render()
