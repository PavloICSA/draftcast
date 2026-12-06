"""Information pages: current meta, team info, LoL news, about (incl. model & data), terms, contact."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from nicegui import background_tasks, run, ui

from draftcast.app import DraftcastApp
from draftcast.config import APP_HOME, APP_INFO, LOG_FILE
from draftcast.domain.rules import ROLES
from draftcast.ui.data_page import DataPanel
from draftcast.ui.theme import ROLE_ICONS, ROLE_NAMES, open_external, pct, simple_table, source_note


class _AsyncView:
    """Shows a spinner, loads data in a worker thread, then renders. Data is kept between visits."""

    def __init__(self, app: DraftcastApp) -> None:
        self.app = app
        self.data = None
        self.error = ""

    def mount(self) -> None:
        self.root = ui.column().classes("w-full gap-3")
        if self.data is None:
            with self.root:
                ui.spinner(size="lg")
                ui.label("Loading…").classes("dc-muted")
            background_tasks.create(self.reload())
        else:
            self.render()

    def load(self, refresh: bool):  # pragma: no cover - overridden
        raise NotImplementedError

    async def reload(self, refresh: bool = False) -> None:
        try:
            self.data = await run.io_bound(self.load, refresh)
            self.error = ""
        except Exception as exc:  # show the problem instead of a blank page
            self.error = str(exc)
        self.render()

    def render(self) -> None:
        if self.root.is_deleted:      # the user navigated away while data was loading
            return
        self.root.clear()
        with self.root:
            if self.error:
                ui.label(f"Could not load this page: {self.error}").style("color:#b91c1c")
            elif self.data is not None:
                self.content()

    def content(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError


# ================================================================================================ meta
class MetaView(_AsyncView):
    days = 120

    def load(self, refresh: bool):
        if refresh:
            self.app.champion_catalog(refresh=True)
        return self.app.meta_overview(days=self.days)

    def content(self) -> None:
        m = self.data
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("Current meta").classes("text-2xl dc-title")
            ui.button("Refresh", icon="refresh", on_click=lambda: self.reload(True)).props("flat")
        with ui.card().classes("w-full dc-card"):
            ui.label(f"Current patch: {m.patch}").classes("text-lg dc-title")
            source_note(m.patch_info.message, m.patch_info.status in ("live", "cache"))
            if m.patch_notes:
                n = m.patch_notes
                ui.label(f"{n.title} · {n.published_at[:10]}").classes("dc-title mt-2")
                if n.summary:
                    ui.label(n.summary)
                ui.button("Read the official patch notes", icon="open_in_new",
                          on_click=lambda: open_external(n.url)).props("flat no-caps")
        with ui.card().classes("w-full dc-card"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Pro meta — most contested champions").classes("text-lg dc-title")
                ui.toggle({60: "60 days", 120: "120 days", 365: "1 year"}, value=self.days,
                          on_change=lambda e: self._days(e.value))
            ui.label(f"Presence = (picks + bans) / games · {m.data_window} · source: GRID match data in the "
                     "knowledge base").classes("text-xs dc-muted")
            simple_table(m.pro_meta, [("champion", "Champion"), ("roles", "Roles"), ("presence", "Presence"),
                                      ("ban_rate", "Ban rate"), ("picks", "Picks"), ("bans", "Bans"),
                                      ("winrate", "Win rate")],
                         fmt={"presence": pct, "ban_rate": pct, "winrate": pct}).classes("w-full")
        with ui.card().classes("w-full dc-card"):
            ui.label(f"Champions not yet seen in pro play ({len(m.unseen_champions)})").classes("dc-title")
            ui.label("Available in every draft; the model has no pro history for them yet, so its advice about "
                     "them is cautious.").classes("text-xs dc-muted")
            ui.label(", ".join(m.unseen_champions) or "—")

    async def _days(self, days: int) -> None:
        self.days = days
        await self.reload()


# ================================================================================================ teams
class TeamsView:
    def __init__(self, app: DraftcastApp) -> None:
        self.app = app
        self.team: str | None = None
        self.opponent: str | None = None
        self.official = None

    def mount(self) -> None:
        self.root = ui.column().classes("w-full gap-3")
        self.render()

    def render(self) -> None:
        if self.root.is_deleted:
            return
        self.root.clear()
        with self.root:
            ui.label("Team info").classes("text-2xl dc-title")
            teams = {t.team_id: f"{t.name} · {t.league}" for t in self.app.teams()}
            with ui.row().classes("items-end gap-4"):
                ui.select(teams, label="Team", with_input=True, value=self.team,
                          on_change=lambda e: self._pick(e.value)).classes("w-80").mark("team-select")
                ui.select({None: "—", **teams}, label="Head-to-head against (optional)", with_input=True,
                          value=self.opponent, on_change=lambda e: self._opp(e.value)).classes("w-80")
            if not self.team:
                ui.label("Choose a team to see its record, champion pools, priorities and current official roster.") \
                    .classes("dc-muted")
                return
            self._official()
            self._stats()

    def _pick(self, team_id: str | None) -> None:
        self.team, self.official = team_id, None
        self.render()
        if team_id:
            background_tasks.create(self._fetch())

    def _opp(self, team_id: str | None) -> None:
        self.opponent = team_id
        self.render()

    async def _fetch(self, refresh: bool = False) -> None:
        self.official = await run.io_bound(self.app.official_team, self.team, refresh)
        self.render()

    def _official(self) -> None:
        with ui.card().classes("w-full dc-card"):
            with ui.row().classes("w-full items-center justify-between"):
                ui.label("Current official roster").classes("text-lg dc-title")
                ui.button("Refresh", icon="refresh", on_click=lambda: self._fetch(True)).props("flat dense")
            f = self.official
            if f is None:
                ui.spinner()
                return
            if f.data is None:
                source_note(f"Not found on Leaguepedia · {f.info.message}", False)
                return
            p = f.data
            ui.label(f"{p.name} ({p.short}) · {p.region} · {p.location}").classes("dc-title")
            rows = [{"role": f"{ROLE_ICONS[r.role]} {ROLE_NAMES[r.role]}", "player": r.player, "country": r.country,
                     "status": "substitute" if r.substitute else "starter"} for r in p.roster]
            simple_table(rows, [("role", "Role"), ("player", "Player"), ("country", "Country"), ("status", "Status")])
            with ui.row().classes("items-center gap-2"):
                source_note(f.info.message + " · CC BY-SA")
                ui.button("Open on Leaguepedia", icon="open_in_new", on_click=lambda: open_external(p.url)) \
                    .props("flat dense no-caps")

    def _stats(self) -> None:
        s = self.app.team_stats(self.team)
        rec = s["record"]
        with ui.card().classes("w-full dc-card"):
            ui.label(f"In the match data: {rec['games']} games · {pct(rec['winrate'])} win rate · rating "
                     f"{s['elo']:.0f} · last played {rec['last_played']:%Y-%m-%d}").classes("dc-title")
            ui.label("Lineup in the latest game: " + " · ".join(f"{r} {n}" for r, n in s["roster"].items())) \
                .classes("text-sm")
        with ui.card().classes("w-full dc-card"):
            ui.label("Champion pools (last year)").classes("text-lg dc-title")
            with ui.row().classes("w-full gap-3 no-wrap items-start").style("overflow-x: auto"):
                for role in ROLES:
                    pool = s["pools"].get(role)
                    if not pool:
                        continue
                    with ui.column().classes("gap-1").style("min-width: 210px"):
                        ui.label(f"{ROLE_ICONS[role]} {pool['player']}").classes("dc-title")
                        simple_table(pool["champions"][:6], [("champion", "Champion"), ("games", "G"),
                                                             ("winrate", "WR")], fmt={"winrate": pct})
        pr = s["priorities"]
        with ui.row().classes("w-full gap-3 items-start"):
            simple_table(pr["first_rotation"][:8], [("champion", "Champion"), ("count", "#"), ("winrate", "WR")],
                         title="Priority picks", fmt={"winrate": pct})
            simple_table(pr["bans_by_team"][:8], [("champion", "Champion"), ("rate", "Rate")],
                         title="They ban", fmt={"rate": pct})
            simple_table(pr["bans_against_team"][:8], [("champion", "Champion"), ("rate", "Rate")],
                         title="Banned against them", fmt={"rate": pct})
        if s["combos"]:
            simple_table(s["combos"][:10], [("pair", "Best champion pairs"), ("games", "Games"), ("winrate", "WR")],
                         fmt={"winrate": pct}).classes("w-full")
        if self.opponent and self.opponent != self.team:
            h = self.app.head_to_head(self.team, self.opponent)
            ui.label(f"Head-to-head vs {self.app.team_name(self.opponent)}: {h['wins']}–{h['losses']} "
                     f"({h['games']} games)").classes("text-lg dc-title")
            if h["history"]:
                simple_table(h["history"][:15], [("date", "Date"), ("event", "Event"), ("winner", "Winner"),
                                                 ("team_picks", "Their picks"), ("opponent_picks", "Opponent picks")],
                             fmt={"date": lambda d: f"{d:%Y-%m-%d}"}).classes("w-full")


# ================================================================================================ news
class NewsView(_AsyncView):
    def load(self, refresh: bool):
        return self.app.news(refresh)

    def content(self) -> None:
        f = self.data
        with ui.row().classes("w-full items-center justify-between"):
            ui.label("League of Legends news").classes("text-2xl dc-title")
            ui.button("Refresh", icon="refresh", on_click=lambda: self.reload(True)).props("flat")
        source_note(f.info.message, f.info.status in ("live", "cache"))
        if not f.data:
            ui.label("No news available right now.").classes("dc-muted")
        for n in f.data[:30]:
            with ui.card().classes("w-full dc-card"):
                with ui.row().classes("w-full items-start justify-between no-wrap"):
                    with ui.column().classes("gap-0"):
                        ui.label(n.title).classes("dc-title")
                        ui.label(f"{n.published_at[:10]} · {n.category}").classes("text-xs dc-muted")
                        if n.summary:
                            ui.label(n.summary).classes("text-sm mt-1")
                    ui.button("Open", icon="open_in_new", on_click=lambda u=n.url: open_external(u)) \
                        .props("flat dense no-caps")


# ================================================================================================ about
class AboutView:
    def __init__(self, app: DraftcastApp) -> None:
        self.app = app

    def mount(self) -> None:
        ui.label(f"About {APP_INFO['name']}").classes("text-2xl dc-title")
        with ui.card().classes("w-full dc-card"):
            ui.markdown(
                f"**{APP_INFO['name']} {APP_INFO['version']}** helps coaching staff prepare drafts: it simulates "
                "series under tournament and Fearless rules, predicts win chances during the draft and during the "
                "game, and recommends picks, bans and counter-picks.\n\n"
                "**How it works.** A *draft model* (a transformer with a value head for the win probability and a "
                "policy head for what pro teams would pick or ban) reads both teams, all ten players, their skill on "
                "each champion, role fit, Elo rating, form, head-to-head and the draft so far. An *in-game model* "
                "(a causal temporal transformer) updates the probability minute by minute from gold, XP, kills, "
                "towers, objectives and buffs. The engine searches counter-picks two moves deep.\n\n"
                "**Standalone.** Everything runs locally from a small model bundle; the original match data is not "
                "needed. Web pages (meta, team info, news) fetch public data when online and work from a cache "
                "when not.")
        st = self.app.service.status()
        if st.get("ready"):
            val, ig = st.get("validation") or {}, st.get("ingame_validation") or {}
            rows = []
            for k, label in (("0", "Before the draft"), ("20", "After the draft")):
                m = val.get("value", {}).get("by_step", {}).get(k)
                if m:
                    rows.append({"stage": label, "auc": m["auc"], "acc": pct(m["accuracy"], 1), "f1": m["f1"],
                                 "brier": m["brier"]})
            for k in ("10", "20", "30"):
                m = ig.get("by_minute", {}).get(k)
                if m:
                    rows.append({"stage": f"In game, minute {k}", "auc": m["auc"], "acc": pct(m["accuracy"], 1),
                                 "f1": m["f1"], "brier": m["brier"]})
            with ui.card().classes("w-full dc-card"):
                ui.label("Accuracy on recent games the models never saw").classes("text-lg dc-title")
                simple_table(rows, [("stage", "Stage"), ("auc", "ROC AUC"), ("acc", "Accuracy"), ("f1", "F1"),
                                    ("brier", "Brier")])
                ui.label("Full report with confidence intervals: About → Model & data, or `draftcast report`.") \
                    .classes("text-xs dc-muted")
        with ui.card().classes("w-full dc-card"):
            ui.label("Data sources").classes("text-lg dc-title")
            ui.markdown("- Match data: **GRID** esports data (Sky's The Limit 2026 hackathon licence)\n"
                        "- Champions and patches: **Riot Data Dragon**\n"
                        "- News and patch notes: **leagueoflegends.com**\n"
                        "- Current rosters: **Leaguepedia** (CC BY-SA)")
        with ui.expansion("Model & data — status, full metrics, add new matches, retrain", icon="model_training") \
                .classes("w-full bg-white dc-card"):
            DataPanel(self.app.service, on_model_changed=lambda: ui.notify("Model updated — reopen pages to refresh"))


class TermsView:
    def __init__(self, app: DraftcastApp) -> None:
        self.app = app

    def mount(self) -> None:
        ui.label("Terms & conditions").classes("text-2xl dc-title")
        with ui.card().classes("w-full dc-card"):
            ui.markdown(f"""
**1. Purpose.** {APP_INFO['name']} is a draft-preparation and analysis tool built for the Sky's The Limit 2026
hackathon (Cloud9 × JetBrains). Predictions are statistical estimates, not guarantees.

**2. Match data.** Match data is provided by GRID and licensed **only for building, demonstrating and judging
hackathon projects during the hackathon**. It may not be redistributed or used commercially, and the model bundle
derived from it is covered by the same licence. Do not commit data or bundles to public repositories.

**3. No betting or commercial use.** The app and its predictions must not be used for betting, gambling or any
commercial purpose.

**4. Third-party content.** Champion names, patch data and news belong to Riot Games, Inc. *{APP_INFO['name']} isn't
endorsed by Riot Games and doesn't reflect the views or opinions of Riot Games or anyone officially involved in
producing or managing Riot Games properties. Riot Games, and all associated properties are trademarks or registered
trademarks of Riot Games, Inc.* Roster data comes from Leaguepedia under CC BY-SA 3.0; links point to the original
pages.

**5. Privacy.** Everything runs on your computer. No data is ever sent to any server. All simulations,
settings, the champion cache and exported reports are stored locally (i.e. `~/.draftcast` on
macOS/Linux or `%USERPROFILE%\\.draftcast` on Windows). The app only requests public pages from the sources
listed under About.

**6. No warranty.** The software is provided “as is”, without warranty of any kind.
""")


class ContactView:
    def __init__(self, app: DraftcastApp) -> None:
        self.app = app
        self.message = ""
        self.email = ""

    def mount(self) -> None:
        ui.label("Contact").classes("text-2xl dc-title")
        with ui.card().classes("w-full dc-card"):
            ui.label(APP_INFO["team"]).classes("dc-title")
            ui.label(f"E-mail: {APP_INFO['email']}")
            if APP_INFO.get("website"):
                ui.button(APP_INFO["website"], icon="open_in_new",
                          on_click=lambda: open_external(APP_INFO["website"])).props("flat no-caps")
        with ui.card().classes("w-full dc-card"):
            ui.label("Send feedback or report a problem").classes("text-lg dc-title")
            ui.label("Feedback is saved on this computer (no data is sent anywhere); include the log file if you "
                     f"report a problem: {LOG_FILE}").classes("text-xs dc-muted")
            ui.input("Your e-mail (optional)", on_change=lambda e: setattr(self, "email", e.value)).classes("w-96")
            ui.textarea("Message", on_change=lambda e: setattr(self, "message", e.value)).classes("w-full")
            ui.button("Send feedback", icon="send", on_click=self._save).mark("feedback-save")

    def _save(self) -> None:
        if not (self.message or "").strip():
            ui.notify("Please write a message first", type="warning")
            return
        path = APP_HOME / "feedback.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                 "email": self.email, "message": self.message}) + "\n")
        ui.notify(f"Thank you! Saved to {path}", type="positive")
