"""Command-line entry point.

    draftcast build   --grid <lol folder> [--meta <meta folder>]   # import data + train a new model bundle
    draftcast ingest  [--grid <folder>] [--meta <folder>] [--mode incremental|full|none]
    draftcast retrain [--mode incremental|full]
    draftcast status
    draftcast report  [--out report.md]                           # full held-out metric report
    draftcast app     [--browser] [--port 8765]                    # launch the desktop app
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from draftcast.config import APP_HOME, DEFAULT_BUNDLE_DIR, LOG_FILE


def _setup_logging(verbose: bool) -> None:
    APP_HOME.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(LOG_FILE), logging.StreamHandler(sys.stderr)])


def _summary(status: dict) -> str:
    if not status.get("ready"):
        return f"no model at {status['bundle_dir']}"
    m, v = status["manifest"], status.get("validation", {})
    lines = [f"bundle: {status['bundle_dir']}",
             f"games: {m.get('n_games')} ({m.get('data_from', '')[:10]} → {m.get('data_to', '')[:10]}), "
             f"teams {m.get('n_teams')}, players {m.get('n_players')}, champions {m.get('n_champions')}",
             f"pending (not yet trained): {status.get('pending_games', 0)}"]
    if v:
        lines.append(f"held-out validation on {v['n_games']} most recent games:")
        for step, mm in v["value"]["by_step"].items():
            lines.append(f"  after {step:>2} draft actions: AUC {mm['auc']}  accuracy {mm['accuracy']}  "
                         f"log-loss {mm['logloss']}")
        e = v["baselines"]["elo_only"]
        lines.append(f"  Elo-only baseline:        AUC {e['auc']}  accuracy {e['accuracy']}  log-loss {e['logloss']}")
        if "policy" in v:
            p = v["policy"]
            lines.append(f"  next pick in top-5: {p['pick']['top5']:.1%}   next ban in top-5: {p['ban']['top5']:.1%}")
    iv = status.get("ingame_validation") or {}
    if iv.get("by_minute"):
        lines.append(f"in-game model on the same held-out games (prior: {iv.get('prior')}):")
        for m, mm in iv["by_minute"].items():
            conf = (f"  | ≥80% sure in {mm['confident_share']:.0%} of games → right {mm['confident_accuracy']:.1%}"
                    if mm.get("confident_accuracy") is not None else "")
            lines.append(f"  minute {m:>2}: accuracy {mm['accuracy']:.1%} (n={mm['n']}){conf}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="draftcast", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_DIR, help="model bundle directory")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="import GRID data and train a new model")
    b.add_argument("--grid", type=Path, required=True, help="folder with GRID LoL feeds (e.g. .../lol)")
    b.add_argument("--meta", type=Path, help="GRID meta folder (team/player names, extra games)")
    b.add_argument("--epochs", type=int, default=None)
    i = sub.add_parser("ingest", help="add new matches and adapt the model")
    i.add_argument("--grid", type=Path)
    i.add_argument("--meta", type=Path)
    i.add_argument("--mode", choices=["incremental", "full", "none"], default="incremental")
    r = sub.add_parser("retrain", help="retrain on the current knowledge store")
    r.add_argument("--mode", choices=["incremental", "full"], default="incremental")
    sub.add_parser("status", help="show model coverage and validation metrics")
    rp = sub.add_parser("report", help="full held-out metric report (AUC, F1, R², calibration, CIs, …)")
    rp.add_argument("--out", type=Path, help="write the Markdown report here (default: <bundle>/metrics_report.md)")
    a = sub.add_parser("app", help="launch the desktop app")
    a.add_argument("--browser", action="store_true", help="open in a browser tab instead of a native window")
    a.add_argument("--port", type=int, default=8765)
    args = ap.parse_args(argv)
    _setup_logging(args.verbose)

    if args.cmd == "app":
        from draftcast.ui.shell import run
        run(args.bundle, native=not args.browser, port=args.port)
        return 0

    from draftcast.model.train import TrainConfig
    from draftcast.orchestrator.service import DraftcastService

    service = DraftcastService(args.bundle)
    if args.cmd == "build":
        cfg = TrainConfig(epochs=args.epochs) if args.epochs else None
        print(_summary(service.build_from_sources(args.grid, args.meta, cfg=cfg, progress=print)))
    elif args.cmd == "ingest":
        if not args.grid and not args.meta:
            ap.error("ingest needs --grid and/or --meta")
        res = service.ingest(args.grid, args.meta, args.mode, progress=print)
        print(f"added {res['new_games']} games")
        print(_summary(res))
    elif args.cmd == "retrain":
        print(_summary(service.retrain(args.mode, progress=print)))
    elif args.cmd == "report":
        from draftcast.orchestrator.reporting import markdown_report

        st = service.status()
        if not st.get("ready"):
            ap.error(f"no model at {args.bundle}")
        text = markdown_report(st)
        out = args.out or args.bundle / "metrics_report.md"
        out.write_text(text)
        (out.with_suffix(".json")).write_text(json.dumps({"draft": st.get("validation"),
                                                          "ingame": st.get("ingame_validation")}, indent=1))
        print(text)
        print(f"written to {out} (+ .json)")
    elif args.cmd == "status":
        print(_summary(service.status()))
        if service.has_model and service.bundle.manifest.get("updates"):
            print(json.dumps(service.bundle.manifest["updates"][-1], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
