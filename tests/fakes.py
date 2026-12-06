"""Offline stand-ins for the web sources (canned responses), shared by tests."""
from __future__ import annotations

import json
from draftcast.api import WebCache, WebData
from draftcast.app import SNAPSHOT_FILE

NEWS_HTML = """<html><body><script id="__NEXT_DATA__" type="application/json">%s</script></body></html>""" % json.dumps({
    "props": {"pageProps": {"page": {"blades": [{"items": [
        {"title": "League of Legends Patch 26.23 Notes", "publishedAt": "2026-11-18T18:00:00.000Z",
         "action": {"type": "weblink", "payload": {"url": "/en-us/news/game-updates/patch-26-23-notes/"}},
         "category": {"title": "Game Updates"}, "description": {"type": "html", "body": "<p>Balance changes.</p>"}},
        {"title": "Worlds 2026 recap", "publishedAt": "2026-11-20T18:00:00.000Z",
         "action": {"type": "weblink", "payload": {"url": "https://www.leagueoflegends.com/en-us/news/esports/x"}},
         "category": {"title": "Esports"}, "description": {"type": "html", "body": "What a final."}},
        {"title": "Sign In", "action": {"type": "weblink", "payload": {"url": "en-us/"}}}]}]}}}})


def _champions_json() -> bytes:
    snap = json.loads(SNAPSHOT_FILE.read_text(encoding="utf-8"))
    return json.dumps({"version": snap["version"], "data": {
        c["key"]: {"id": c["key"], "name": c["name"], "title": c["title"], "tags": c["tags"]}
        for c in snap["champions"]}}).encode()


class FakeFetch:
    """Callable replacing ``api.http_get``; set ``offline = True`` to simulate no network."""

    def __init__(self) -> None:
        self.offline = False
        self.calls: list[str] = []

    def __call__(self, url: str, params: dict | None = None) -> bytes:
        self.calls.append(url)
        if self.offline:
            raise OSError("network unreachable")
        if url.endswith("versions.json"):
            return b'["16.23.1", "16.22.1"]'
        if url.endswith("champion.json"):
            return _champions_json()
        if "leagueoflegends.com" in url:
            return NEWS_HTML.encode()
        if "fandom.com" in url:
            table = params["tables"]
            if table == "Teams":
                return json.dumps({"cargoquery": [{"title": {"Name": "T1", "Short": "T1", "Region": "Korea",
                                                             "Location": "South Korea", "OverviewPage": "T1"}}]}).encode()
            if table == "Players":
                rows = [("Doran", "Top"), ("Oner", "Jungle"), ("Faker", "Mid"), ("Peyz", "Bot"), ("Keria", "Support"),
                        ("Tom", "Coach")]
                return json.dumps({"cargoquery": [{"title": {"ID": n, "Role": r, "Country": "South Korea",
                                                             "IsSubstitute": "0"}} for n, r in rows]}).encode()
            return b'{"cargoquery": []}'
        raise OSError(f"unexpected url {url}")


def fake_web(tmp_path) -> tuple[WebData, FakeFetch]:
    fetch = FakeFetch()
    return WebData(WebCache(tmp_path / "cache"), fetch), fetch
