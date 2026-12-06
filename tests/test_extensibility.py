"""Extensibility + standalone: train a small model on a subset of feeds, ingest unseen feeds incrementally,
then reload the bundle with the source data gone."""
import csv
import shutil
from pathlib import Path

import pytest

from draftcast.domain.rules import DraftState
from draftcast.features.encoder import MatchContext
from draftcast.model.train import TrainConfig
from draftcast.orchestrator.service import DraftcastService


def _subset(grid_root: Path, dst: Path, rows: list[dict]) -> Path:
    dst.mkdir(parents=True)
    with open(dst / "series.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            shutil.copy(grid_root / r["file"], dst / Path(r["file"]).name)
            w.writerow(r)
    return dst


@pytest.mark.slow
def test_incremental_ingest_and_standalone_reload(tmp_path, grid_root):
    with open(grid_root / "lol" / "series.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))
    lck = [r for r in rows if r["event"].startswith("LCK")]
    lec = [r for r in rows if r["event"].startswith("LEC")]
    first = _subset(grid_root, tmp_path / "first", lck[:60])
    second = _subset(grid_root, tmp_path / "second", lec[:25])   # brand-new teams, players and league

    svc = DraftcastService(tmp_path / "bundle")
    svc.build_from_sources(first, None, cfg=TrainConfig(epochs=3, policy_epochs=2, patience=2))
    n_teams_before = len(svc.teams())
    vocab_before = svc.bundle.vocabs.sizes()

    res = svc.ingest(grid_folder=second, mode="incremental")
    assert res["new_games"] >= 25
    assert len(svc.teams()) > n_teams_before
    assert all(a > b for a, b in zip(svc.bundle.vocabs.sizes()[1:], vocab_before[1:]))
    update = svc.bundle.manifest["updates"][-1]
    assert update["new_full_drafts"] > 0 and "before_update_on_new_games" in update
    assert svc.status()["pending_games"] == 0

    # standalone: delete every source file, reload from the bundle alone and predict for a new-league team
    shutil.rmtree(first)
    shutil.rmtree(second)
    svc2 = DraftcastService(tmp_path / "bundle")
    lec_team = next(t for t in svc2.teams() if t.league == "LEC")
    lck_team = next(t for t in svc2.teams() if t.league == "LCK")
    ctx = MatchContext((lec_team.team_id, lck_team.team_id),
                       (svc2.default_roster(lec_team.team_id), svc2.default_roster(lck_team.team_id)))
    p = svc2.predictor.win_prob(ctx, DraftState(0, 0))
    assert 0.0 < p < 1.0


def test_grid_feed_upgrades_meta_only_game(tmp_path, grid_root):
    from draftcast.data.store import MatchStore

    with open(grid_root / "lol" / "series.csv", newline="") as fh:
        rows = list(csv.DictReader(fh))[:4]
    store = MatchStore()
    store.ingest_grid_folder(_subset(grid_root, tmp_path / "a", rows[:2]))
    added_from_meta = store.ingest_meta_folder(grid_root / "meta")      # everything else, results only
    assert added_from_meta > 1000
    n = store.n_games
    added = store.ingest_grid_folder(_subset(grid_root, tmp_path / "b", rows[2:]))
    assert added >= 2 and store.n_games == n                            # replaced, not duplicated
    upgraded = store.games[store.games.series_id.isin([r["series_id"] for r in rows[2:]])]
    assert set(upgraded.source) == {"grid"}
    assert store.draft.game_id.isin(upgraded.game_id).sum() == 20 * len(upgraded)


def test_runs_standalone_with_training_data_unreadable(grid_root):
    """Exercise the models inside an OS sandbox that denies every read of the GRID dataset (macOS)."""
    import subprocess
    import sys

    from draftcast.config import DEFAULT_BUNDLE_DIR

    if shutil.which("sandbox-exec") is None or not (DEFAULT_BUNDLE_DIR / "manifest.json").exists():
        pytest.skip("needs macOS sandbox-exec and a built bundle")
    script = """
from pathlib import Path
from draftcast.config import DEFAULT_BUNDLE_DIR
from draftcast.domain.ingame import GameState, TeamState
from draftcast.domain.rules import ActionType
from draftcast.orchestrator.service import DraftcastService
try:
    Path(r'%s').read_text(); raise SystemExit('data readable: sandbox inactive')
except PermissionError:
    pass
svc = DraftcastService(DEFAULT_BUNDLE_DIR)
t = [x.team_id for x in svc.teams()]
s = svc.start_series(t[0], t[1], 'Bo3'); svc.start_game(s, 0, 0)
while (v := svc.view(s, top_k=1)).next_turn:
    r = v.recommendations[0]; svc.act(s, r.champion, r.role if r.action == ActionType.PICK.value else None)
svc.add_ingame_state(s, GameState(15, (TeamState(gold=33000, kills=6), TeamState(gold=29000, kills=2))))
assert 0 < svc.view(s).ingame_curve[-1] < 1
print('STANDALONE-OK')
""" % (grid_root / "lol" / "series.csv")
    profile = f'(version 1)(allow default)(deny file-read* (subpath "{grid_root}"))'
    out = subprocess.run(["sandbox-exec", "-p", profile, sys.executable, "-W", "ignore", "-c", script],
                         capture_output=True, text=True, timeout=300)
    assert "STANDALONE-OK" in out.stdout, out.stderr[-2000:]
