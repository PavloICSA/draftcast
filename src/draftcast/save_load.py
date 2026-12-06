"""Save / load draft simulations as versioned JSON files (one file per simulation).

Files live in ``~/.draftcast/simulations`` (override with ``DRAFTCAST_HOME``). Writes are atomic (temp file +
rename). ``schema_version`` lets future versions migrate old files; unknown fields are ignored on load.
"""
from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from draftcast.config import APP_HOME
from draftcast.simulation import EngineSettings, GameRecord, SimulationReport, StepRecord

log = logging.getLogger(__name__)
SCHEMA_VERSION = 1
DEFAULT_DIR = APP_HOME / "simulations"


@dataclass
class SavedSummary:
    id: str
    name: str
    created_at: str
    mode: str
    series_format: str
    team_names: tuple[str, str]
    score: tuple[int, int]
    complete: bool
    path: Path


def _take(cls, d: dict):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in d.items() if k in names})


def report_to_dict(r: SimulationReport) -> dict:
    return {"schema_version": SCHEMA_VERSION, **asdict(r)}


def report_from_dict(d: dict) -> SimulationReport:
    version = int(d.get("schema_version", 1))
    if version > SCHEMA_VERSION:
        raise ValueError(f"file was written by a newer Draftcast (schema {version})")
    games = []
    for g in d.get("games", []):
        steps = [_take(StepRecord, s) for s in g.get("steps", [])]
        games.append(_take(GameRecord, {**g, "steps": steps}))
    return _take(SimulationReport, {
        **d, "games": games, "engine": _take(EngineSettings, d.get("engine") or {}),
        "team_ids": tuple(d["team_ids"]), "team_names": tuple(d["team_names"]),
        "rosters": tuple(d["rosters"]), "roster_names": tuple(d["roster_names"])})


class SimulationStore:
    def __init__(self, directory: str | Path = DEFAULT_DIR) -> None:
        self.dir = Path(directory)

    def _path(self, sim_id: str) -> Path:
        if not sim_id.isalnum():
            raise ValueError("invalid simulation id")
        return self.dir / f"{sim_id}.json"

    def save(self, report: SimulationReport) -> Path:
        self.dir.mkdir(parents=True, exist_ok=True)
        path = self._path(report.id)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(report_to_dict(report), ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(path)
        return path

    def load(self, sim_id: str) -> SimulationReport:
        return report_from_dict(json.loads(self._path(sim_id).read_text(encoding="utf-8")))

    def delete(self, sim_id: str) -> None:
        self._path(sim_id).unlink(missing_ok=True)

    def rename(self, sim_id: str, name: str) -> None:
        r = self.load(sim_id)
        r.name = name.strip() or r.name
        self.save(r)

    def list(self) -> list[SavedSummary]:
        out = []
        for p in sorted(self.dir.glob("*.json")) if self.dir.exists() else []:
            try:
                r = report_from_dict(json.loads(p.read_text(encoding="utf-8")))
            except Exception as exc:  # a damaged file must not hide the others
                log.warning("skipping unreadable simulation %s: %s", p, exc)
                continue
            out.append(SavedSummary(r.id, r.name, r.created_at, r.mode, r.series_format, r.team_names, r.score,
                                    r.winner is not None, p))
        return sorted(out, key=lambda s: s.created_at, reverse=True)


def report_markdown(r: SimulationReport) -> str:
    """Plain-text report (for export / sharing)."""
    a, b = r.team_names
    lines = [f"# {r.name}", "", f"Mode: {r.mode} · {r.series_format} · created {r.created_at[:16]} · "
             f"model {r.model_version[:19]}", ""]
    if r.series_win_prob_a is not None:
        lines.append(f"Series win probability: {a} {r.series_win_prob_a:.1%} — {b} {1 - r.series_win_prob_a:.1%}")
    sa, sb = r.score
    lines += [f"Score: {a} {sa} – {sb} {b}" + (f" · winner {r.team_names[r.winner]}" if r.winner is not None else ""),
              "", "Lineups:"]
    for t in (0, 1):
        lines.append(f"- {r.team_names[t]}: " + ", ".join(f"{role} {name}" for role, name in r.roster_names[t].items()))
    for g in r.games:
        lines += ["", f"## Game {g.number}", f"Blue: {r.team_names[g.blue_team]} · first pick: "
                  f"{r.team_names[g.first_pick_team]} · {g.selection_note}",
                  f"Before draft: {a} {g.pre_draft_prob_a:.1%}" +
                  (f" · after draft: {a} {g.final_prob_a:.1%}" if g.final_prob_a is not None else "")]
        for t in (0, 1):
            bans = [s.champion for s in g.steps if s.team == t and s.action == "ban"]
            picks = [f"{s.champion} ({s.role} {s.player or ''})".replace(" )", ")") for s in g.steps
                     if s.team == t and s.action == "pick"]
            lines.append(f"- {r.team_names[t]} bans: {', '.join(bans) or '—'}; picks: {', '.join(picks) or '—'}")
        user_steps = [s for s in g.steps if s.by == "user" and s.engine_choice and s.engine_value is not None]
        if user_steps:
            lost = sum(max(0.0, s.engine_value - s.chosen_value) for s in user_steps if s.chosen_value is not None)
            lines.append(f"- Engine comparison: {sum(s.champion == s.engine_choice for s in user_steps)}/"
                         f"{len(user_steps)} user choices matched the engine; total win probability left on the "
                         f"table vs engine choices: {lost:.1%}")
        if g.winner is not None:
            lines.append(f"- Result: {r.team_names[g.winner]} wins ({g.outcome_source})")
    return "\n".join(lines) + "\n"
