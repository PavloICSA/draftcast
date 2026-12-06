"""Clients for free, open web sources (official where available) with an on-disk cache and offline fallback.

Sources
  * Riot Data Dragon (official, no key)  — current patch and the complete champion list
                                            https://ddragon.leagueoflegends.com
  * leagueoflegends.com news (official)  — latest articles incl. patch notes (parsed from the page's embedded
                                            JSON, the same data the site renders)
  * Leaguepedia Cargo API (CC BY-SA)     — current team rosters and team details
                                            https://lol.fandom.com/api.php — rate-limited for anonymous use,
                                            hence aggressive caching and at most three requests per team

Every call returns ``Fetched(data, info)``; ``info`` tells the UI whether data is live, cached (and how old) or
unavailable. Nothing here is needed for predictions — the app keeps working offline.
"""
from __future__ import annotations

import json
import logging
import re
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar

from draftcast.config import APP_HOME

log = logging.getLogger(__name__)
T = TypeVar("T")

USER_AGENT = "Draftcast/0.2 (LoL draft assistant; hackathon project)"
TIMEOUT_S = 12
CACHE_DIR = APP_HOME / "cache"
DDRAGON = "https://ddragon.leagueoflegends.com"
NEWS_URL = "https://www.leagueoflegends.com/en-us/news/"
LEAGUEPEDIA = "https://lol.fandom.com/api.php"
LEAGUEPEDIA_ROLES = {"Top": "TOP", "Jungle": "JNG", "Mid": "MID", "Bot": "BOT", "Support": "SUP"}


# ----------------------------------------------------------------------------------------------------- model
@dataclass
class FetchInfo:
    source: str
    status: str                 # "live" | "cache" | "stale-cache" | "unavailable"
    fetched_at: str | None = None
    error: str | None = None

    @property
    def message(self) -> str:
        when = f" ({self.fetched_at[:16].replace('T', ' ')} UTC)" if self.fetched_at else ""
        return {"live": f"Live from {self.source}",
                "cache": f"From {self.source}, cached{when}",
                "stale-cache": f"Offline — showing data from {self.source} cached{when}",
                "unavailable": f"{self.source} is unreachable and nothing is cached yet"}[self.status] + \
            (f" · {self.error}" if self.error and self.status != "live" else "")


@dataclass
class Fetched(Generic[T]):
    data: T
    info: FetchInfo


@dataclass
class Champion:
    name: str
    key: str           # Data Dragon id (e.g. "MonkeyKing" for Wukong)
    title: str
    tags: list[str] = field(default_factory=list)


@dataclass
class NewsItem:
    title: str
    url: str
    published_at: str
    category: str
    summary: str


@dataclass
class RosterEntry:
    player: str
    role: str          # TOP/JNG/MID/BOT/SUP
    country: str = ""
    substitute: bool = False


@dataclass
class TeamProfile:
    name: str
    short: str
    region: str
    location: str
    page: str
    roster: list[RosterEntry]

    @property
    def url(self) -> str:
        return "https://lol.fandom.com/wiki/" + urllib.parse.quote(self.page.replace(" ", "_"))


# ----------------------------------------------------------------------------------------------------- infra
class WebCache:
    def __init__(self, directory: Path = CACHE_DIR) -> None:
        self.dir = directory

    def _path(self, key: str) -> Path:
        return self.dir / (re.sub(r"[^A-Za-z0-9_.-]+", "_", key) + ".json")

    def get(self, key: str) -> tuple[Any, float] | None:
        p = self._path(key)
        if not p.exists():
            return None
        try:
            d = json.loads(p.read_text(encoding="utf-8"))
            return d["data"], float(d["ts"])
        except (ValueError, KeyError, OSError):
            return None

    def put(self, key: str, data: Any) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self._path(key).with_suffix(".tmp")
        tmp.write_text(json.dumps({"ts": time.time(), "data": data}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._path(key))


def http_get(url: str, params: dict | None = None) -> bytes:
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:  # noqa: S310 - fixed https endpoints
        return resp.read()


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="minutes")


class _Source:
    name = "web"

    def __init__(self, cache: WebCache, fetch: Callable[..., bytes] = http_get) -> None:
        self.cache, self.fetch = cache, fetch

    def _cached(self, key: str, ttl_s: float, produce: Callable[[], Any], decode: Callable[[Any], T],
                encode: Callable[[T], Any], fallback: T, force: bool = False) -> Fetched[T]:
        hit = self.cache.get(key)
        if hit and not force and time.time() - hit[1] < ttl_s:
            return Fetched(decode(hit[0]), FetchInfo(self.name, "cache", _iso(hit[1])))
        try:
            value = produce()
            self.cache.put(key, encode(value))
            return Fetched(value, FetchInfo(self.name, "live", _iso(time.time())))
        except Exception as exc:  # network, rate limit, format change: never break the app
            log.warning("%s fetch failed for %s: %s", self.name, key, exc)
            if hit:
                return Fetched(decode(hit[0]), FetchInfo(self.name, "stale-cache", _iso(hit[1]), str(exc)[:120]))
            return Fetched(fallback, FetchInfo(self.name, "unavailable", None, str(exc)[:120]))


# ----------------------------------------------------------------------------------------------------- sources
class DataDragon(_Source):
    name = "Riot Data Dragon"

    def latest_version(self) -> Fetched[str]:
        return self._cached("ddragon_version", 6 * 3600,
                            lambda: json.loads(self.fetch(f"{DDRAGON}/api/versions.json"))[0],
                            str, str, "")

    def champions(self, force: bool = False) -> Fetched[list[Champion]]:
        def produce() -> list[Champion]:
            version = json.loads(self.fetch(f"{DDRAGON}/api/versions.json"))[0]
            data = json.loads(self.fetch(f"{DDRAGON}/cdn/{version}/data/en_US/champion.json"))["data"]
            return sorted((Champion(v["name"], v["id"], v.get("title", ""), list(v.get("tags", [])))
                           for v in data.values()), key=lambda c: c.name)
        return self._cached("ddragon_champions", 24 * 3600, produce,
                            lambda d: [Champion(**c) for c in d], lambda v: [asdict(c) for c in v], [], force)


class LolNews(_Source):
    name = "leagueoflegends.com"

    @staticmethod
    def parse(html: str) -> list[NewsItem]:
        m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', html, re.S)
        if not m:
            raise ValueError("news page format changed (no embedded data)")
        items: list[NewsItem] = []

        def walk(o: Any) -> None:
            if isinstance(o, dict):
                if isinstance(o.get("title"), str) and o.get("publishedAt"):
                    action = o.get("action") or {}
                    url = (action.get("payload") or {}).get("url", "") if isinstance(action, dict) else ""
                    if url and not url.startswith("http"):
                        url = "https://www.leagueoflegends.com/" + url.lstrip("/")
                    desc = o.get("description") or {}
                    body = desc.get("body", "") if isinstance(desc, dict) else str(desc)
                    cat = o.get("category") or {}
                    items.append(NewsItem(o["title"].strip(), url, str(o["publishedAt"]),
                                          cat.get("title", "") if isinstance(cat, dict) else str(cat),
                                          re.sub(r"<[^>]+>", "", body).strip()[:300]))
                    return
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)

        walk(json.loads(m.group(1)))
        seen, out = set(), []
        for it in sorted(items, key=lambda i: i.published_at, reverse=True):
            if it.title not in seen and it.url:
                seen.add(it.title)
                out.append(it)
        if not out:
            raise ValueError("no articles found")
        return out

    def latest(self, force: bool = False) -> Fetched[list[NewsItem]]:
        return self._cached("lol_news", 3600, lambda: self.parse(self.fetch(NEWS_URL).decode("utf-8", "replace")),
                            lambda d: [NewsItem(**n) for n in d], lambda v: [asdict(n) for n in v], [], force)

    def latest_patch_notes(self) -> Fetched[NewsItem | None]:
        news = self.latest()
        notes = next((n for n in news.data if re.search(r"patch .*notes", n.title, re.I)), None)
        return Fetched(notes, news.info)


class Leaguepedia(_Source):
    name = "Leaguepedia"

    def _cargo(self, tables: str, fields: str, where: str, limit: int = 50) -> list[dict]:
        raw = self.fetch(LEAGUEPEDIA, {"action": "cargoquery", "format": "json", "tables": tables, "fields": fields,
                                       "where": where, "limit": str(limit)})
        d = json.loads(raw)
        if "error" in d:
            raise RuntimeError(d["error"].get("info", d["error"].get("code", "API error")))
        return [r["title"] for r in d.get("cargoquery", [])]

    @staticmethod
    def _q(s: str) -> str:
        return s.replace('"', '\\"')

    @staticmethod
    def name_variants(name: str) -> list[str]:
        """Broadcast names often carry suffixes Leaguepedia omits ("Gen.G Esports" → "Gen.G")."""
        variants = [name.strip()]
        stripped = re.sub(r"\s+(e-?sports|esports club|gaming|team|club)$", "", name.strip(), flags=re.I)
        if stripped and stripped.lower() != name.strip().lower():
            variants.append(stripped)
        return variants

    def _resolve(self, name: str) -> dict | None:
        names = self.name_variants(name)
        where = " OR ".join(f'Name="{self._q(n)}" OR Short="{self._q(n)}" OR OverviewPage="{self._q(n)}"' for n in names)
        rows = self._cargo("Teams", "Name,Short,Region,Location,OverviewPage", where, 5)
        if rows:
            exact = [r for r in rows if r.get("Name", "").lower() == names[0].lower()]
            return (exact or rows)[0]
        redirect = self._cargo("TeamRedirects", "AllName,_pageName=Page", f'AllName="{self._q(name)}"', 1)
        if redirect:
            rows = self._cargo("Teams", "Name,Short,Region,Location,OverviewPage",
                               f'OverviewPage="{self._q(redirect[0]["Page"])}"', 1)
            return rows[0] if rows else None
        return None

    def team(self, name: str, force: bool = False) -> Fetched[TeamProfile | None]:
        def produce() -> TeamProfile | None:
            t = self._resolve(name)
            if not t:
                return None
            page = t.get("OverviewPage") or t["Name"]
            players = self._cargo("Players", "ID,Role,Country,IsSubstitute",
                                  f'Team="{self._q(page)}" AND IsRetired="No"', 40)
            roster = [RosterEntry(p["ID"], LEAGUEPEDIA_ROLES[p["Role"]], p.get("Country") or "",
                                  str(p.get("IsSubstitute")) == "1")
                      for p in players if p.get("Role") in LEAGUEPEDIA_ROLES]
            return TeamProfile(t["Name"], t.get("Short") or "", t.get("Region") or "", t.get("Location") or "",
                               page, sorted(roster, key=lambda r: (list(LEAGUEPEDIA_ROLES.values()).index(r.role),
                                                                   r.substitute, r.player.lower())))

        def decode(d):
            if not d:
                return None
            return TeamProfile(**{**d, "roster": [RosterEntry(**r) for r in d["roster"]]})

        return self._cached(f"lp_team_{name}", 12 * 3600, produce, decode,
                            lambda v: asdict(v) if v else None, None, force)


class WebData:
    """Facade used by the application layer."""

    def __init__(self, cache: WebCache | None = None, fetch: Callable[..., bytes] = http_get) -> None:
        cache = cache or WebCache()
        self.ddragon = DataDragon(cache, fetch)
        self.news = LolNews(cache, fetch)
        self.leaguepedia = Leaguepedia(cache, fetch)
