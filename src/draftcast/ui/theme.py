"""Shared UI constants, CSS and small widgets. System fonts only; no external assets."""
from __future__ import annotations

import webbrowser

from nicegui import ui

BLUE = "#2563eb"
RED = "#dc2626"
ACCENT = "#4f46e5"
MUTED = "#64748b"
ROLE_ICONS = {"TOP": "⬆", "JNG": "🌲", "MID": "◆", "BOT": "➹", "SUP": "✚"}
ROLE_NAMES = {"TOP": "Top", "JNG": "Jungle", "MID": "Mid", "BOT": "Bot", "SUP": "Support"}

CSS = """
body, .q-btn, .q-field, .q-table, .q-tab { font-family: system-ui, -apple-system, "Segoe UI", Roboto,
  "Helvetica Neue", Arial, sans-serif !important; }
body { background: #f8fafc; }
.dc-title { font-weight: 650; letter-spacing: .01em; }
.dc-muted { color: #64748b; }
.dc-card { border-radius: 10px; }
.dc-slot { min-height: 30px; border-radius: 6px; padding: 3px 10px; background: #eef2f7; }
.dc-slot-active { outline: 2px solid #f59e0b; }
.dc-ban { text-decoration: line-through; opacity: .8; }
.dc-champ { min-width: 108px; font-size: 12px; }
.dc-menu-item { border-radius: 8px; }
.dc-menu-active { background: #e0e7ff !important; color: #3730a3 !important; font-weight: 650; }
.dc-tour { border-left: 5px solid #4f46e5; background: #eef2ff; }
.dc-hero { min-height: 100vh; width: 100%;
  background: linear-gradient(135deg, #1e1b4b 0%, #312e81 45%, #0f766e 100%); color: white; }
"""


def pct(x: float | None, digits: int = 0) -> str:
    return "—" if x is None else f"{100 * x:.{digits}f}%"


def signed_pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:+.1f} pp"


def open_external(url: str) -> None:
    """Open a link in the system browser (works in the native window too)."""
    if url:
        webbrowser.open(url)


def source_note(text: str, ok: bool = True) -> None:
    ui.label(text).classes("text-xs").style(f"color:{MUTED if ok else '#b45309'}")


def simple_table(rows: list[dict], columns: list[tuple[str, str]], fmt: dict | None = None, title: str | None = None,
                 dense: bool = True):
    fmt = fmt or {}
    data = []
    for i, r in enumerate(rows):
        row = {k: (fmt[k](r.get(k)) if k in fmt and r.get(k) is not None else r.get(k)) for k, _ in columns}
        row["_id"] = i
        data.append(row)
    t = ui.table(rows=data, columns=[{"name": k, "label": lbl, "field": k, "align": "left", "sortable": True}
                                     for k, lbl in columns], row_key="_id", title=title)
    t.props("flat bordered" + (" dense" if dense else ""))
    return t


def win_bar(name_a: str, name_b: str, p_a: float, color_a: str = BLUE, color_b: str = RED) -> None:
    with ui.row().classes("w-full items-center no-wrap gap-2"):
        ui.label(f"{name_a} {pct(p_a, 1)}").classes("dc-title").style(f"color:{color_a}; min-width: 210px")
        with ui.element("div").classes("w-full").style(
                f"height: 16px; border-radius: 8px; overflow: hidden; display: flex; background:{color_b}"):
            ui.element("div").style(f"width:{100 * p_a:.1f}%; background:{color_a}; height:100%")
        ui.label(f"{pct(1 - p_a, 1)} {name_b}").classes("dc-title text-right").style(
            f"color:{color_b}; min-width: 210px")


def line_chart(title: str, labels: list[str], values_pct: list[float], height: int = 220) -> None:
    ui.echart({"title": {"text": title, "textStyle": {"fontSize": 12, "fontWeight": "normal"}},
               "tooltip": {"trigger": "axis"}, "grid": {"left": 40, "right": 16, "top": 34, "bottom": 46},
               "xAxis": {"type": "category", "data": labels, "axisLabel": {"rotate": 40, "fontSize": 10}},
               "yAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
               "series": [{"type": "line", "data": values_pct, "smooth": True, "symbolSize": 4,
                           "lineStyle": {"color": ACCENT}, "itemStyle": {"color": ACCENT},
                           "markLine": {"silent": True, "symbol": "none", "data": [{"yAxis": 50}]}}]}) \
        .classes("w-full").style(f"height:{height}px")
