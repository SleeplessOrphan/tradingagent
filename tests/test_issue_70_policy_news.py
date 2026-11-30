"""Task 70: tariff and chip export announcements from the Federal Register, dated by their publication date.

Expected module: research/policy_news.py (run as `python -m research.policy_news`) with
  SEARCH_WORDS   a list of strings at the top of the file holding every search word: tariff, duty, Section 232,
                 Section 301, semiconductor, export controls, advanced computing (any letter case).
  RESULTS        Path of the results folder (research/results); tests point it at a temporary folder.
  parse(answer)  -> DataFrame. `answer` is one decoded JSON answer (a dict) of the Federal Register documents API
                 (https://www.federalregister.gov/api/v1/documents.json). An answer with no documents (empty
                 "results", or no "results" key at all, as the API sends when nothing matches) gives an empty table
                 that still has the columns.
  load(path)     -> the same table, read from a saved JSON answer file (str or Path).
  known_by(table, day) -> rows whose publication_date is on or before `day` (str, date or Timestamp). It must also
                 work on the table read back from the saved CSV (dates as text), must not change the table it is
                 given, and returns the same columns.
  main()         downloads with urllib.request.urlopen (called with a urllib.request.Request carrying a generic
                 User-Agent), waits between pages with time.sleep (the module does `import time` and
                 `import urllib.request`), and saves RESULTS/policy_news.csv and RESULTS/policy_news.md.
                 It may be called with no arguments (tests also set sys.argv to just the program name).

Table columns (others may be added): title, doc_type, agency, publication_date, signing_date, url, topic.
  doc_type        the API "type", e.g. "Presidential Document", "Rule", "Notice" (any letter case).
  agency          the agency names joined into one text (the API "name", or "raw_name" when "name" is missing).
  publication_date, signing_date   real dates (datetime64); signing_date is empty (NaT) when not given.
  url             the API "html_url".
  topic           "tariff" or "chips", from word matching on the title and abstract only (not "excerpts"),
                  ignoring letter case. A document matching both stays ONE row (its topic must name at least one).
One row per document: a document listed twice (same document_number) is one row; a document with no publication
date is left out (it can never be dated by when it became public); a document with none of the words is left out.

The saved samples are tests/fixtures/issue_70/page1.json and page2.json (made-up documents in the API's format).
page1.json alone gives 6 documents:
  2099-00001  tariff  Presidential Document, signed 2025-04-02, published 2025-04-07 (listed twice)
  2099-00002  chips   Rule, published 2025-01-16 (words only in the abstract; two agencies)
  2099-00003  tariff  Notice, published 2024-05-28 ("section 301" only in the abstract)
  2099-00008  both    Presidential Document, signed 2025-10-15, published 2025-10-20 (agency has only raw_name)
  2099-00009  tariff  Presidential Document, signed 2018-03-08, published 2018-03-15 ("section 232" in the abstract)
  2099-00010  tariff  Notice, published 2024-02-12 ("Duty" in the title)
  left out: 2099-00004 (wildlife), 2099-00005 ("export trade", "cloud computing"; "tariff" only in excerpts),
            2099-00007 (chip words but no publication date).
page2.json repeats 2099-00002 and adds 2099-00012 (chips, "Export Controls" in the title, published 2024-12-05)
and 2099-00013 (fisheries, left out). Both pages together: 7 documents.
"""
from __future__ import annotations

import datetime
import io
import json
import re
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pandas as pd
import pytest

from research import policy_news as pn   # expected module: research/policy_news.py

SAMPLE = Path(__file__).parent / "fixtures" / "issue_70"
PAGE1 = SAMPLE / "page1.json"
PAGE2 = SAMPLE / "page2.json"
COLS = ["title", "doc_type", "agency", "publication_date", "signing_date", "url", "topic"]
BASE = "https://www.federalregister.gov/documents/"

URL = {
    "2099-00001": BASE + "2025/04/07/2099-00001/regulating-imports-with-a-reciprocal-tariff",
    "2099-00002": BASE + "2025/01/16/2099-00002/additional-restrictions-on-items",
    "2099-00003": BASE + "2024/05/28/2099-00003/notice-of-modification-of-action",
    "2099-00004": BASE + "2025/03/10/2099-00004/endangered-and-threatened-wildlife",
    "2099-00005": BASE + "2025/02/03/2099-00005/export-trade-certificate-of-review",
    "2099-00007": BASE + "2099-00007/semiconductor-export-controls-clarification",
    "2099-00008": BASE + "2025/10/20/2099-00008/adjusting-imports-of-semiconductors",
    "2099-00009": BASE + "2018/03/15/2099-00009/adjusting-imports-of-steel",
    "2099-00010": BASE + "2024/02/12/2099-00010/certain-steel-nails",
    "2099-00012": BASE + "2024/12/05/2099-00012/refinements-to-controls",
    "2099-00013": BASE + "2025/06/02/2099-00013/fisheries-of-the-exclusive-economic-zone",
}
PAGE1_KEPT = ["2099-00001", "2099-00002", "2099-00003", "2099-00008", "2099-00009", "2099-00010"]
BOTH_KEPT = PAGE1_KEPT + ["2099-00012"]
LEFT_OUT = ["2099-00004", "2099-00005", "2099-00007", "2099-00013"]


@pytest.fixture(scope="module")
def table():
    return pn.load(PAGE1)


def _row(t, doc):
    r = t[t["url"] == URL[doc]]
    assert len(r) == 1, doc
    return r.iloc[0]


def _docs(t):
    inv = {u: d for d, u in URL.items()}
    return sorted(inv[u] for u in t["url"])


# ---------- loading the saved sample ----------

def test_columns_and_one_row_per_document(table):
    assert set(COLS) <= set(table.columns)
    assert len(table) == 6
    assert _docs(table) == sorted(PAGE1_KEPT)       # the duplicate 2099-00001 is one row
    assert table["url"].is_unique
    assert pd.api.types.is_datetime64_any_dtype(table["publication_date"])
    assert pd.api.types.is_datetime64_any_dtype(table["signing_date"])
    assert table["publication_date"].notna().all()


def test_load_accepts_str_path_and_parse_accepts_answer(table):
    t1 = pn.load(str(PAGE1))
    t2 = pn.parse(json.loads(PAGE1.read_text()))
    assert _docs(t1) == _docs(t2) == _docs(table)


def test_values_of_a_presidential_document(table):
    r = _row(table, "2099-00001")
    assert r["title"].startswith("Regulating Imports With a Reciprocal Tariff")
    assert str(r["doc_type"]).lower() == "presidential document"
    assert "executive office of the president" in str(r["agency"]).lower()
    assert r["publication_date"] == pd.Timestamp("2025-04-07")
    assert r["signing_date"] == pd.Timestamp("2025-04-02")
    assert r["url"] == URL["2099-00001"]
    assert r["topic"] == "tariff"


def test_values_of_a_rule_with_two_agencies_and_no_signing_date(table):
    r = _row(table, "2099-00002")
    assert str(r["doc_type"]).lower() == "rule"
    assert "Commerce Department" in r["agency"] and "Industry and Security Bureau" in r["agency"]
    assert r["publication_date"] == pd.Timestamp("2025-01-16")
    assert pd.isna(r["signing_date"])
    assert r["topic"] == "chips"           # chip words only in the abstract, in capitals


def test_notice_type_and_missing_signing_key(table):
    r = _row(table, "2099-00003")          # the answer has no "signing_date" key at all for this one
    assert str(r["doc_type"]).lower() == "notice"
    assert "trade representative" in str(r["agency"]).lower()
    assert pd.isna(r["signing_date"])
    assert r["publication_date"] == pd.Timestamp("2024-05-28")


def test_tariff_words(table):
    assert _row(table, "2099-00001")["topic"] == "tariff"   # "Tariff" in the title
    assert _row(table, "2099-00003")["topic"] == "tariff"   # "section 301" in the abstract
    assert _row(table, "2099-00009")["topic"] == "tariff"   # "section 232" in the abstract
    assert _row(table, "2099-00010")["topic"] == "tariff"   # "Duty" in the title


def test_document_matching_both_topics_is_one_row(table):
    r = _row(table, "2099-00008")
    topic = str(r["topic"]).lower()
    assert "tariff" in topic or "chips" in topic
    # its only agency entry has a raw_name but no name
    assert "executive office of the president" in str(r["agency"]).lower()
    assert r["signing_date"] == pd.Timestamp("2025-10-15")


def test_topics_are_tariff_or_chips(table):
    single = table[table["url"] != URL["2099-00008"]]
    assert set(single["topic"]) == {"tariff", "chips"}


def test_documents_about_something_else_are_left_out(table):
    urls = set(table["url"])
    for doc in ("2099-00004", "2099-00005"):
        assert URL[doc] not in urls, doc
    titles = " ".join(table["title"]).lower()
    assert "wildlife" not in titles and "export trade certificate" not in titles


def test_document_without_publication_date_is_left_out(table):
    assert URL["2099-00007"] not in set(table["url"])


def test_empty_answers_give_empty_table_with_columns():
    for answer in ({"count": 0, "results": []}, {"count": 0, "description": "nothing found"}):
        t = pn.parse(answer)
        assert t.empty
        assert set(COLS) <= set(t.columns)


def test_single_document_answer():
    data = json.loads(PAGE1.read_text())
    t = pn.parse({"count": 1, "total_pages": 1, "results": [data["results"][2]]})
    assert len(t) == 1 and t.iloc[0]["url"] == URL["2099-00003"] and t.iloc[0]["topic"] == "tariff"


def test_only_other_documents_gives_empty_table():
    data = json.loads(PAGE2.read_text())
    t = pn.parse({"count": 1, "total_pages": 1, "results": [data["results"][2]]})   # fisheries only
    assert t.empty and set(COLS) <= set(t.columns)


def test_search_words_list_at_top():
    words = [str(w).lower() for w in pn.SEARCH_WORDS]
    for w in ("tariff", "duty", "section 232", "section 301", "semiconductor", "export controls",
              "advanced computing"):
        assert w in words, w


# ---------- known_by: nothing before it became public ----------

def test_known_by_hides_document_signed_earlier_until_published(table):
    # 2099-00001 was signed on 2 April 2025 but only published on 7 April 2025
    for day in ("2025-04-02", "2025-04-03", "2025-04-06"):
        assert URL["2099-00001"] not in set(pn.known_by(table, day)["url"]), day
    assert URL["2099-00001"] not in set(pn.known_by(table, pd.Timestamp("2025-04-06 23:59"))["url"])
    assert URL["2099-00001"] in set(pn.known_by(table, "2025-04-07")["url"])   # boundary: same day counts
    assert URL["2099-00001"] in set(pn.known_by(table, "2025-05-01")["url"])
    # 2099-00008: signed 15 October 2025, published 20 October 2025
    assert URL["2099-00008"] not in set(pn.known_by(table, datetime.date(2025, 10, 15))["url"])
    assert URL["2099-00008"] in set(pn.known_by(table, datetime.date(2025, 10, 20))["url"])


def test_known_by_other_days_and_types(table):
    assert pn.known_by(table, "2018-03-14").empty
    assert _docs(pn.known_by(table, "2018-03-15")) == ["2099-00009"]
    assert _docs(pn.known_by(table, pd.Timestamp("2024-05-28"))) == ["2099-00003", "2099-00009", "2099-00010"]
    assert _docs(pn.known_by(table, datetime.date(2025, 1, 16))) == \
        ["2099-00002", "2099-00003", "2099-00009", "2099-00010"]
    assert len(pn.known_by(table, "2030-01-01")) == len(table)
    assert len(pn.known_by(table, "2000-01-01")) == 0


def test_known_by_keeps_columns_does_not_change_table_and_handles_empty(table):
    before = table.copy()
    out = pn.known_by(table, "2025-02-01")
    pd.testing.assert_frame_equal(table, before)
    assert list(out.columns) == list(table.columns)
    assert pn.known_by(table.iloc[0:0], "2025-02-01").empty


def test_known_by_on_table_read_back_from_csv(table, tmp_path):
    f = tmp_path / "t.csv"
    table.to_csv(f, index=False)
    back = pd.read_csv(f)                         # dates come back as text
    assert URL["2099-00001"] not in set(pn.known_by(back, "2025-04-06")["url"])
    assert URL["2099-00001"] in set(pn.known_by(back, "2025-04-07")["url"])
    assert len(pn.known_by(back, "2024-05-28")) == 3


# ---------- python -m research.policy_news ----------

def _page_of(url: str) -> int:
    m = re.search(r"[?&]page=(\d+)", url)
    return int(m.group(1)) if m else 1


@pytest.fixture
def offline(tmp_path, monkeypatch):
    monkeypatch.setattr(pn, "RESULTS", tmp_path)
    monkeypatch.setattr(sys, "argv", ["policy_news"])
    sleeps = []
    monkeypatch.setattr(pn.time, "sleep", lambda s=0, *a, **k: sleeps.append(s))
    return tmp_path, sleeps


def test_main_saves_csv_and_plain_summary(offline, monkeypatch):
    out, sleeps = offline
    pages = {1: PAGE1.read_bytes(), 2: PAGE2.read_bytes()}
    empty = json.dumps({"count": 13, "total_pages": 2, "results": []}).encode()
    seen = []

    def fake(req, *a, **k):
        url = getattr(req, "full_url", req)
        seen.append(req)
        return io.BytesIO(pages.get(_page_of(url), empty))

    monkeypatch.setattr(pn.urllib.request, "urlopen", fake)
    assert pn.main() in (None, 0)

    saved = pd.read_csv(out / "policy_news.csv")
    assert set(COLS) <= set(saved.columns)
    assert len(saved) == 7                                    # one row per document across both pages
    assert sorted(saved["url"]) == sorted(URL[d] for d in BOTH_KEPT)
    for d in LEFT_OUT:
        assert URL[d] not in set(saved["url"]), d
    assert pd.to_datetime(saved["publication_date"]).notna().all()
    chips = saved[saved["url"] == URL["2099-00012"]].iloc[0]
    assert chips["topic"] == "chips"                           # "Export Controls" in the title
    assert pd.Timestamp(chips["publication_date"]) == pd.Timestamp("2024-12-05")

    # it asked the Federal Register documents API, from January 2018, for signing dates too
    urls = [urllib.parse.unquote(getattr(r, "full_url", r)) for r in seen]
    assert urls and all("federalregister.gov/api/v1/documents" in u for u in urls)
    assert any("2018" in u for u in urls)
    assert any("signing_date" in u for u in urls)
    assert any(_page_of(u) == 2 for u in urls)                 # it went on to the second page
    # a generic User-Agent naming the project only, no email or personal name
    for req in seen:
        ua = req.get_header("User-agent") or ""
        assert ua and "@" not in ua and "kirsten" not in ua.lower()
    # waits politely between pages
    assert len(seen) >= 2
    assert sum(1 for s in sleeps if s and s > 0) >= len(seen) - 1

    md = (out / "policy_news.md").read_text().lower()
    assert "federal register" in md
    assert "government" in md and any(w in md for w in ("official", "journal", "daily"))
    assert "publication date" in md
    assert any(w in md for w in ("future", "look-ahead", "lookahead", "peek", "known", "became public",
                                 "made public", "before it"))
    assert "tariff" in md and "chip" in md
    assert "quarter" in md and "2024" in md and "2025" in md


def test_main_unreachable_site_writes_plain_message(offline, monkeypatch):
    out, _ = offline

    def boom(*a, **k):
        raise urllib.error.URLError("no network")

    monkeypatch.setattr(pn.urllib.request, "urlopen", boom)
    assert pn.main() in (None, 0)                              # no crash, no error exit
    md = (out / "policy_news.md").read_text().lower()
    assert any(w in md for w in ("could not", "unreachable", "unable", "not reach", "couldn't"))
    assert not (out / "policy_news.csv").exists() or len(pd.read_csv(out / "policy_news.csv")) == 0


def test_main_survives_an_error_page(offline, monkeypatch):
    out, _ = offline
    monkeypatch.setattr(pn.urllib.request, "urlopen",
                        lambda *a, **k: io.BytesIO(b"<html>Service unavailable</html>"))
    assert pn.main() in (None, 0)
    assert (out / "policy_news.md").exists()


def test_runs_as_a_module():
    src = Path(pn.__file__).read_text()
    assert 'if __name__ == "__main__"' in src or "if __name__ == '__main__'" in src
