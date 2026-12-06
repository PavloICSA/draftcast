"""Data & Model screen: model status/accuracy, first-time build, adding new matches and retraining."""
from __future__ import annotations

import queue
from typing import Callable

from nicegui import run, ui

from draftcast.orchestrator.service import DraftcastService
from draftcast.ui.theme import MUTED, pct


class DataPanel:
    def __init__(self, service: DraftcastService, on_model_changed: Callable[[], None]) -> None:
        self.svc = service
        self.on_model_changed = on_model_changed
        self.messages: queue.Queue[str] = queue.Queue()
        self.busy = False
        self.grid_path = ""
        self.meta_path = ""
        self.mode = "incremental"
        self.render()
        self.log = ui.log(max_lines=400).classes("w-full").style("height: 220px")
        ui.timer(0.5, self._drain)

    def _drain(self) -> None:
        while not self.messages.empty():
            self.log.push(self.messages.get_nowait())

    @ui.refreshable_method
    def render(self) -> None:
        st = self.svc.status()
        with ui.card().classes("w-full"):
            ui.label("Model").classes("text-xl dc-title")
            if not st["ready"]:
                ui.label(f"No model at {st['bundle_dir']}. Build one from the GRID folders below.")
            else:
                m = st["manifest"]
                ui.label(f"{m.get('n_games')} games · {m.get('n_teams')} teams · {m.get('n_players')} players · "
                         f"{m.get('n_champions')} champions · data {str(m.get('data_from'))[:10]} → "
                         f"{str(m.get('data_to'))[:10]}")
                ui.label(f"Trained {str(m.get('trained_at'))[:19]} ({m.get('mode')}), "
                         f"{len(m.get('updates', []))} incremental update(s) · "
                         f"{st.get('pending_games', 0)} game(s) waiting for the next update · "
                         f"bundle: {st['bundle_dir']}").style(f"color:{MUTED}")
                self._render_metrics(st.get("validation") or {})
                self._render_ingame_metrics(st.get("ingame_validation") or {})

        with ui.card().classes("w-full"):
            ui.label("Data sources").classes("text-xl dc-title")
            ui.label("GRID folder = a folder of series feeds (*.jsonl.zst, optional series.csv), e.g. "
                     ".../stl-hackathon-2026-grid-starter/lol. Meta folder = GRID meta tables (names, extra games). "
                     "Re-importing is safe: games are de-duplicated by id.").style(f"color:{MUTED}")
            with ui.row().classes("w-full items-end gap-4"):
                ui.input("GRID feeds folder", value=self.grid_path,
                         on_change=lambda e: setattr(self, "grid_path", e.value)).classes("w-[520px]")
                ui.input("Meta folder (optional)", value=self.meta_path,
                         on_change=lambda e: setattr(self, "meta_path", e.value)).classes("w-[520px]")
            with ui.row().classes("items-center gap-4 mt-2"):
                if not st["ready"]:
                    ui.button("Build model", icon="model_training", on_click=self._build).props("color=primary")
                else:
                    ui.toggle({"incremental": "Fine-tune (fast)", "full": "Full retrain", "none": "Stats only"},
                              value=self.mode, on_change=lambda e: setattr(self, "mode", e.value))
                    ui.button("Add data & update", icon="cloud_upload", on_click=self._ingest).props("color=primary")
                    ui.button("Update model with recorded games", icon="refresh",
                              on_click=self._retrain).props("outline")
                if self.busy:
                    ui.spinner(size="lg")
                    ui.label("working… (see log)")

    def _render_metrics(self, val: dict) -> None:
        if not val:
            return
        rows = []
        labels = {"0": "before draft", "6": "after ban phase 1", "12": "after pick phase 1",
                  "16": "after ban phase 2", "20": "full draft"}
        for step, m in val["value"]["by_step"].items():
            rows.append({"stage": labels.get(step, step), "auc": m["auc"], "acc": pct(m["accuracy"], 1),
                         "logloss": m["logloss"]})
        e = val["baselines"]["elo_only"]
        rows.append({"stage": "Elo-only baseline", "auc": e["auc"], "acc": pct(e["accuracy"], 1),
                     "logloss": e["logloss"]})
        ui.label(f"Held-out validation on the {val['n_games']} most recent games (never seen in training):") \
            .classes("mt-2")
        ui.table(rows=rows, row_key="stage", columns=[
            {"name": "stage", "label": "Stage", "field": "stage", "align": "left"},
            {"name": "auc", "label": "AUC", "field": "auc"},
            {"name": "acc", "label": "Accuracy", "field": "acc"},
            {"name": "logloss", "label": "Log-loss", "field": "logloss"}]).props("dense flat bordered")
        if "policy" in val:
            p = val["policy"]
            ui.label(f"Draft-behaviour model: the actual next pick is in its top-5 {pct(p['pick']['top5'], 1)} of "
                     f"the time, the actual next ban {pct(p['ban']['top5'], 1)}.").style(f"color:{MUTED}")

    def _render_ingame_metrics(self, val: dict) -> None:
        if not val.get("by_minute"):
            return
        ui.label(f"In-game model, same held-out games (starting from the {val.get('prior', 'draft model')} "
                 "estimate):").classes("mt-2")
        rows = [{"minute": f"{m}'", "games": v["n"], "acc": pct(v["accuracy"], 1),
                 "share": pct(v.get("confident_share"), 0),
                 "cacc": pct(v.get("confident_accuracy"), 1) if v.get("confident_accuracy") is not None else "—"}
                for m, v in val["by_minute"].items()]
        ui.table(rows=rows, row_key="minute", columns=[
            {"name": "minute", "label": "Minute", "field": "minute", "align": "left"},
            {"name": "games", "label": "Games still running", "field": "games"},
            {"name": "acc", "label": "Accuracy", "field": "acc"},
            {"name": "share", "label": "Model ≥80% sure", "field": "share"},
            {"name": "cacc", "label": "Accuracy when ≥80% sure", "field": "cacc"}]).props("dense flat bordered")

    # ---- background jobs -------------------------------------------------------------------------
    async def _job(self, fn, *args, **kwargs) -> None:
        if self.busy:
            return
        self.busy = True
        self.render.refresh()
        try:
            result = await run.io_bound(fn, *args, progress=self.messages.put, **kwargs)
            self.messages.put(f"done: {result.get('new_games', '')} new games" if isinstance(result, dict) else "done")
            ui.notify("Model updated", type="positive")
            self.on_model_changed()
        except Exception as exc:  # surface any failure to the coach instead of crashing the UI
            self.messages.put(f"ERROR: {exc}")
            ui.notify(f"Failed: {exc}", type="negative", multi_line=True)
        finally:
            self.busy = False
            self.render.refresh()

    async def _build(self) -> None:
        if not self.grid_path:
            ui.notify("Enter the GRID feeds folder", type="warning")
            return
        await self._job(self.svc.build_from_sources, self.grid_path.strip(), self.meta_path.strip() or None)

    async def _ingest(self) -> None:
        if not self.grid_path and not self.meta_path:
            ui.notify("Enter a GRID and/or meta folder", type="warning")
            return
        await self._job(self.svc.ingest, self.grid_path.strip() or None, self.meta_path.strip() or None, self.mode)

    async def _retrain(self) -> None:
        await self._job(self.svc.retrain, "incremental" if self.mode == "none" else self.mode)
