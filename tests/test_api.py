import json

from fakes import NEWS_HTML, fake_web

from draftcast.api import LolNews


def test_news_parser_extracts_articles_and_absolute_links():
    items = LolNews.parse(NEWS_HTML)
    assert [i.title for i in items] == ["Worlds 2026 recap", "League of Legends Patch 26.23 Notes"]
    assert items[1].url == "https://www.leagueoflegends.com/en-us/news/game-updates/patch-26-23-notes/"
    assert items[1].summary == "Balance changes." and items[1].category == "Game Updates"


def test_live_then_cached_then_stale_offline(tmp_path):
    web, fetch = fake_web(tmp_path)
    first = web.ddragon.champions()
    assert first.info.status == "live" and len(first.data) >= 170
    n_calls = len(fetch.calls)
    second = web.ddragon.champions()
    assert second.info.status == "cache" and len(fetch.calls) == n_calls       # served from cache, no request
    fetch.offline = True
    stale = web.ddragon.champions(force=True)
    assert stale.info.status == "stale-cache" and len(stale.data) == len(first.data)
    assert "Offline" in stale.info.message


def test_unavailable_without_cache_never_raises(tmp_path):
    web, fetch = fake_web(tmp_path)
    fetch.offline = True
    news = web.news.latest()
    assert news.data == [] and news.info.status == "unavailable"
    assert web.leaguepedia.team("T1").data is None


def test_leaguepedia_team_and_rate_limit_handling(tmp_path):
    web, fetch = fake_web(tmp_path)
    t = web.leaguepedia.team("T1").data
    assert t.name == "T1" and [r.role for r in t.roster] == ["TOP", "JNG", "MID", "BOT", "SUP"]  # coach dropped
    assert t.url.endswith("/wiki/T1")

    def limited(url, params=None):
        return json.dumps({"error": {"code": "ratelimited", "info": "You've exceeded your rate limit."}}).encode()

    web.leaguepedia.fetch = limited
    again = web.leaguepedia.team("T1", force=True)
    assert again.info.status == "stale-cache" and "rate limit" in again.info.message and again.data.name == "T1"


def test_team_name_variants():
    from draftcast.api import Leaguepedia
    assert Leaguepedia.name_variants("Gen.G Esports") == ["Gen.G Esports", "Gen.G"]
    assert Leaguepedia.name_variants("T1") == ["T1"]
    assert Leaguepedia.name_variants("Team Liquid") == ["Team Liquid"]
