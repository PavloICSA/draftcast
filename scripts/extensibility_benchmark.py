"""Does adding new data make the model better on *future* games? And does it run without the training data?

Protocol (chronological, like a real season):
  P1 = oldest 60% of series → train an initial bundle
  P2 = next 20%            → "new data a coach receives"
  P3 = newest 20%          → future games, used only for evaluation

  A. static      : P1 bundle, never updated
  B. incremental : P1 bundle + `ingest(P2, mode="incremental")` (fine-tune, vocabulary growth)
  C. full        : P1 bundle + `ingest(P2, mode="full")` (retrain from scratch on P1+P2)

Each bundle then predicts every P3 game from its GRID feed (draft model after the full draft, in-game model at
10 and 20 minutes). Before predicting, every copied source feed is deleted, so predictions come from the bundles
alone. Only the public service API is used.

Usage: .venv/bin/python scripts/extensibility_benchmark.py ../stl-hackathon-2026-grid-starter [--quick]
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from draftcast.model.metrics import report
from draftcast.model.train import TrainConfig
from draftcast.orchestrator.service import DraftcastService


def subset(root: Path, rows: list[dict], dst: Path) -> Path:
    dst.mkdir(parents=True)
    with open(dst / "series.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            shutil.copy(root / r["file"], dst / Path(r["file"]).name)
            w.writerow(r)
    return dst


def evaluate(svc: DraftcastService, feeds: list[Path]) -> dict:
    y, p_draft, p10, y10, p20, y20 = [], [], [], [], [], []
    for f in feeds:
        for g in svc.replay_feed(f):
            y.append(float(g.winner == 0))
            p_draft.append(g.draft_prob_a)
            for minute, ps, ys in ((10, p10, y10), (20, p20, y20)):
                if len(g.curve) >= minute:
                    ps.append(g.curve[minute - 1])
                    ys.append(float(g.winner == 0))
    keys = ("n", "auc", "accuracy", "f1", "logloss", "brier", "r2")
    pick = lambda m: {k: m[k] for k in keys}  # noqa: E731
    return {"full draft": pick(report(np.array(y), np.array(p_draft), n_boot=0)),
            "minute 10": pick(report(np.array(y10), np.array(p10), n_boot=0)),
            "minute 20": pick(report(np.array(y20), np.array(p20), n_boot=0))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_root", type=Path)
    ap.add_argument("--quick", action="store_true", help="short training schedule (smoke test)")
    args = ap.parse_args()
    with open(args.data_root / "lol" / "series.csv", newline="") as fh:
        rows = sorted(csv.DictReader(fh), key=lambda r: r["scheduled_start"])
    n = len(rows)
    p1, p2, p3 = rows[: int(n * .6)], rows[int(n * .6): int(n * .8)], rows[int(n * .8):]
    cfg = TrainConfig(epochs=4, policy_epochs=2, patience=2) if args.quick else None
    tmp = Path(tempfile.mkdtemp(prefix="draftcast-bench-"))
    results, timings = {}, {}
    try:
        d1, d2 = subset(args.data_root, p1, tmp / "p1"), subset(args.data_root, p2, tmp / "p2")
        d3 = subset(args.data_root, p3, tmp / "p3")
        print(f"P1 {len(p1)} series ({p1[0]['scheduled_start'][:10]}…{p1[-1]['scheduled_start'][:10]}), "
              f"P2 {len(p2)} (…{p2[-1]['scheduled_start'][:10]}), P3 {len(p3)} (…{p3[-1]['scheduled_start'][:10]})")
        t = time.time()
        base = DraftcastService(tmp / "bundle_static")
        base.build_from_sources(d1, None, cfg=cfg)
        timings["initial build (P1)"] = time.time() - t
        for name in ("incremental", "full"):
            shutil.copytree(tmp / "bundle_static", tmp / f"bundle_{name}")
            svc = DraftcastService(tmp / f"bundle_{name}")
            t = time.time()
            res = svc.ingest(grid_folder=d2, mode=name)
            timings[f"ingest P2 ({name})"] = time.time() - t
            print(f"{name}: +{res['new_games']} games, {len(svc.teams())} teams known")

        # standalone: remove every training feed before predicting the future
        held = tmp / "held_out_p3"
        shutil.move(str(d3), held)
        shutil.rmtree(d1)
        shutil.rmtree(d2)
        p3_feeds = sorted(held.glob("*.jsonl.zst"))   # P3 feeds are inputs to *predict*, not training data
        for name in ("static", "incremental", "full"):
            svc = DraftcastService(tmp / f"bundle_{name}")
            results[name] = evaluate(svc, p3_feeds)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print("\nAccuracy on future games (P3), same games for every variant:")
    for stage in ("full draft", "minute 10", "minute 20"):
        print(f"\n  {stage} (n={results['static'][stage]['n']})")
        print("    variant      " + "  ".join(f"{k:>8}" for k in ("auc", "accuracy", "f1", "logloss", "brier", "r2")))
        for name, r in results.items():
            m = r[stage]
            print(f"    {name:12s} " + "  ".join(f"{m[k]:8.3f}" for k in ("auc", "accuracy", "f1", "logloss", "brier", "r2")))
    print("\nTimings:", {k: f"{v:.0f}s" for k, v in timings.items()})
    Path("extensibility_benchmark.json").write_text(json.dumps({"results": results, "timings": timings}, indent=1))


if __name__ == "__main__":
    main()
