"""In-game tracker: manual snapshots after the draft → minute-by-minute win probability."""
from __future__ import annotations

from dataclasses import fields

from nicegui import ui

from draftcast.domain.ingame import GameState, TeamState
from draftcast.orchestrator.service import DraftcastService, LiveView, SeriesSession
from draftcast.ui.theme import BLUE, MUTED, RED, pct

# fields a coach can read off the broadcast; XP and vision are imputed by the service when left empty
_BASIC = [("gold", "Gold (net worth)"), ("kills", "Kills"), ("towers", "Towers taken"),
          ("inner_towers", "  of which tier 2"), ("inhib_towers", "  of which tier 3"),
          ("nexus_towers", "  nexus towers"), ("inhibitors", "Inhibitors down"), ("dragons", "Drakes"),
          ("grubs", "Void grubs"), ("heralds", "Heralds"), ("atakhans", "Atakhan"), ("barons", "Barons"),
          ("elders", "Elders"), ("alive", "Players alive")]
_ADVANCED = [("plates", "Turret plates"), ("respawn_s", "Respawn seconds (dead players)"),
             ("xp", "Team XP (blank = typical)"), ("vision", "Vision score (blank = typical)")]
_FLAGS = [("baron_active", "Baron buff active"), ("elder_active", "Elder buff active")]


def curve_chart(title: str, minutes: list[float], probs_a: list[float], prior_a: float | None,
                name_a: str, color: str = BLUE, extra: dict | None = None) -> None:
    xs = (["pre-game"] if prior_a is not None else []) + [f"{m:g}'" for m in minutes]
    ys = ([round(100 * prior_a, 1)] if prior_a is not None else []) + [round(100 * p, 1) for p in probs_a]
    series = [{"name": f"{name_a} win %", "type": "line", "data": ys, "smooth": True, "areaStyle": {"opacity": .12},
               "lineStyle": {"color": color}, "itemStyle": {"color": color},
               "markLine": {"silent": True, "symbol": "none", "data": [{"yAxis": 50}]}}]
    y_axes = [{"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}}]
    if extra:
        series.append(extra)
        y_axes.append({"type": "value", "name": "gold diff", "position": "right", "splitLine": {"show": False}})
    ui.echart({"title": {"text": title, "textStyle": {"fontSize": 13}}, "tooltip": {"trigger": "axis"},
               "legend": {"top": 0, "right": 10}, "grid": {"left": 45, "right": 55, "top": 40, "bottom": 30},
               "xAxis": {"type": "category", "data": xs}, "yAxis": y_axes, "series": series}) \
        .classes("w-full").style("height: 280px")


class InGameTracker:
    """Shown under a completed draft: enter snapshots, see the win curve update."""

    def __init__(self, service: DraftcastService, session: SeriesSession, view: LiveView, on_change) -> None:
        self.svc, self.session, self.view, self.on_change = service, session, view, on_change
        last = session.ingame[-1] if session.ingame else None
        self.minute = (last.minute + 1) if last else 10
        self.values = [last.teams[t].to_dict() if last else TeamState().to_dict() for t in (0, 1)]
        if not last:
            for v in self.values:
                v["xp"], v["vision"] = 0.0, 0.0
        self.render()

    def render(self) -> None:
        v, (a, b) = self.view, self.view.team_names
        d = v.draft
        cols = [BLUE if d.blue_team == t else RED for t in (0, 1)]
        with ui.card().classes("w-full"):
            ui.label("In-game win probability").classes("text-lg dc-title")
            if not v.ingame_available:
                ui.label("This model bundle has no in-game model yet — rebuild or update it on Data & Model.") \
                    .style(f"color:{MUTED}")
                return
            if v.ingame_curve:
                p = v.ingame_curve[-1]
                ui.label(f"At {v.ingame_minutes[-1]:g}': {a} {pct(p, 1)} — {b} {pct(1 - p, 1)} "
                         f"(draft model before the game: {a} {pct(v.win_prob_a, 1)})").classes("text-md dc-title")
                curve_chart(f"{a} win probability during the game", v.ingame_minutes, v.ingame_curve, v.win_prob_a,
                            a, cols[0])
            else:
                ui.label("Enter the game state at any minute (copy it from the broadcast/observer). Each snapshot "
                         "updates the curve; values carry over so you only change what moved.").style(f"color:{MUTED}")
            with ui.row().classes("items-end gap-4"):
                ui.number("Game minute", value=self.minute, min=1, max=60, step=1,
                          on_change=lambda e: setattr(self, "minute", e.value)).classes("w-32")
                ui.button("Add snapshot", icon="add_chart", on_click=self._add).props("color=primary")
                if self.session.ingame:
                    ui.button("Remove last", icon="undo", on_click=self._remove).props("flat")
            with ui.grid(columns=3).classes("items-center gap-x-4 gap-y-0 mt-2"):
                ui.label("")
                ui.label(a).classes("dc-title").style(f"color:{cols[0]}")
                ui.label(b).classes("dc-title").style(f"color:{cols[1]}")
                for key, label in _BASIC:
                    self._row(key, label)
                for key, label in _FLAGS:
                    ui.label(label)
                    for t in (0, 1):
                        ui.checkbox(value=bool(self.values[t][key]),
                                    on_change=lambda e, t=t, k=key: self.values[t].__setitem__(k, e.value))
            with ui.expansion("More stats (optional)"):
                with ui.grid(columns=3).classes("items-center gap-x-4 gap-y-0"):
                    for key, label in _ADVANCED:
                        self._row(key, label)

    def _row(self, key: str, label: str) -> None:
        ui.label(label)
        for t in (0, 1):
            ui.number(value=self.values[t][key] or None, min=0, format="%.0f",
                      on_change=lambda e, t=t, k=key: self.values[t].__setitem__(k, e.value or 0)) \
                .props("dense").classes("w-28").mark(f"ingame-{key}-{t}")

    def _add(self) -> None:
        types = {f.name: f.type for f in fields(TeamState)}
        casts = {"bool": bool, "int": int, "float": float}
        teams = []
        for t in (0, 1):
            st = TeamState(**{k: casts[types[k]](v or 0) for k, v in self.values[t].items()})
            teams.append(self.svc.impute_hidden_stats(float(self.minute or 1), st))
        try:
            self.svc.add_ingame_state(self.session, GameState(float(self.minute or 1), (teams[0], teams[1])))
        except Exception as exc:
            ui.notify(str(exc), type="negative")
            return
        self.on_change()

    def _remove(self) -> None:
        self.svc.remove_last_ingame_state(self.session)
        self.on_change()
