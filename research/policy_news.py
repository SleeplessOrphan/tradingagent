"""Tariff and chip export announcements from the Federal Register, dated by when they became public.

The Federal Register is the US government's official daily journal: every presidential order, rule and notice
is printed there, free, with its publication date. Orders are often signed days before they are printed, so a
later study must read this table through `known_by` (publication date, never signing date) to avoid peeking.

Run:  python -m research.policy_news
"""
from __future__ import annotations

import datetime
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

# Every search word lives here. The first group marks a document as "tariff", the second as "chips".
TARIFF_WORDS = ["tariff", "duty", "section 232", "section 301"]
CHIP_WORDS = ["semiconductor", "export controls", "advanced computing"]
SEARCH_WORDS = TARIFF_WORDS + CHIP_WORDS
# "Major" tariff announcements: a presidential document always is; otherwise the title needs one of the BIG words
# and none of the ROUTINE words (anti-dumping reviews, countervailing duties and five-year/sunset reviews happen
# all the time). A title that only matched "duty" (hours of duty, jury duty) has no big word, so it is not major.
MAJOR_DOC_TYPE = "Presidential Document"
MAJOR_WORDS = [r"section\s+232", r"section\s+301", r"reciprocal", r"tariffs?"]
ROUTINE_WORDS = [r"anti-?\s?dumping", r"countervailing", r"five[-\s]year", r"sunset"]

RESULTS = Path(__file__).parent / "results"
API = "https://www.federalregister.gov/api/v1/documents.json"
START = datetime.date(2018, 1, 1)
FIELDS = ["title", "type", "abstract", "document_number", "html_url", "publication_date", "signing_date",
          "agencies"]
PER_PAGE = 1000  # the API's largest page
# Generic on purpose: names the project only, no personal details.
USER_AGENT = "tradingagent-research/1.0 (paper trading research project)"
PAUSE_SECONDS = 1.0
COLUMNS = ["title", "doc_type", "agency", "publication_date", "signing_date", "url", "topic", "document_number"]


def _pattern(words: list[str]) -> re.Pattern:
    # Whole-word start so "duty" does not match inside another word, while plurals ("tariffs",
    # "semiconductors", "duties") still count.
    alts = [r"dut(?:y|ies)" if w == "duty" else re.escape(w).replace(r"\ ", r"\s+") for w in words]
    return re.compile(r"\b(?:" + "|".join(alts) + ")", re.IGNORECASE)


TOPICS = {"tariff": _pattern(TARIFF_WORDS), "chips": _pattern(CHIP_WORDS)}


_MAJOR = re.compile(r"\b(?:" + "|".join(MAJOR_WORDS) + r")\b", re.IGNORECASE)
_ROUTINE = re.compile(r"\b(?:" + "|".join(ROUTINE_WORDS) + r")", re.IGNORECASE)


def is_major_tariff(table: pd.DataFrame) -> pd.Series:
    """True for each row that is a major tariff announcement (see the word lists at the top of the file)."""
    title = table["title"].fillna("").astype(str)
    kind = table["doc_type"].fillna("").astype(str)
    major = kind.eq(MAJOR_DOC_TYPE) | (title.str.contains(_MAJOR) & ~title.str.contains(_ROUTINE))
    return major.astype(bool)


def _empty() -> pd.DataFrame:
    out = pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
    for c in ("publication_date", "signing_date"):
        out[c] = pd.Series(dtype="datetime64[ns]")
    return out[COLUMNS]


def _topic(doc: dict) -> str | None:
    # Title and abstract only: the API's "excerpts" match the full text, which is far too loose.
    text = f"{doc.get('title') or ''} {doc.get('abstract') or ''}"
    found = [name for name, pat in TOPICS.items() if pat.search(text)]
    return "+".join(found) or None


def _agency(doc: dict) -> str:
    names = [a.get("name") or a.get("raw_name") or "" for a in doc.get("agencies") or []]
    return "; ".join(n for n in names if n)


def parse(answer: dict) -> pd.DataFrame:
    """Turn one decoded API answer into one row per tariff or chips document that has a publication date."""
    rows, seen = [], set()
    for doc in answer.get("results") or []:
        key = doc.get("document_number") or doc.get("html_url")
        topic = _topic(doc)
        if not doc.get("publication_date") or not topic or key in seen:
            continue
        seen.add(key)
        rows.append({
            "title": doc.get("title") or "", "doc_type": doc.get("type") or "", "agency": _agency(doc),
            "publication_date": doc["publication_date"], "signing_date": doc.get("signing_date"),
            "url": doc.get("html_url") or "", "topic": topic, "document_number": doc.get("document_number"),
        })
    if not rows:
        return _empty()
    out = pd.DataFrame(rows, columns=COLUMNS)
    out["publication_date"] = pd.to_datetime(out["publication_date"])
    out["signing_date"] = pd.to_datetime(out["signing_date"])
    return out.dropna(subset=["publication_date"]).reset_index(drop=True)


def load(path) -> pd.DataFrame:
    """Read a saved JSON API answer file."""
    return parse(json.loads(Path(path).read_text()))


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Rows already published on `day` (publication date on or before it). The signing date is ignored on purpose."""
    published = pd.to_datetime(table["publication_date"])
    return table[published <= pd.Timestamp(day)].copy()


def _quarters(start: datetime.date, end: datetime.date):
    for q in pd.period_range(pd.Period(start, "Q"), pd.Period(end, "Q"), freq="Q"):
        yield q.start_time.date(), min(q.end_time.date(), end)


def _url(word: str, start: datetime.date, end: datetime.date, page: int) -> str:
    term = f'"{word}"' if " " in word else word
    params = [("conditions[term]", term),
              ("conditions[publication_date][gte]", start.isoformat()),
              ("conditions[publication_date][lte]", end.isoformat()),
              ("per_page", str(PER_PAGE)), ("page", str(page)), ("order", "oldest")]
    params += [("fields[]", f) for f in FIELDS]
    return API + "?" + urllib.parse.urlencode(params)


def _fetch(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode())


def download(today: datetime.date | None = None) -> pd.DataFrame:
    """Ask the API for every search word, one quarter at a time (keeps each search small), every page."""
    today = today or datetime.date.today()
    frames, calls = [], 0
    for word in SEARCH_WORDS:
        for start, end in _quarters(START, today):
            page, pages = 1, 1
            while page <= pages:
                if calls:
                    time.sleep(PAUSE_SECONDS)  # be polite to the free service
                calls += 1
                answer = _fetch(_url(word, start, end, page))
                if not isinstance(answer, dict):
                    raise ValueError("the answer was not a list of documents")
                frames.append(parse(answer))
                pages = int(answer.get("total_pages") or 1)
                page += 1
    frames = [f for f in frames if not f.empty]
    if not frames:
        return _empty()
    table = pd.concat(frames, ignore_index=True)
    table = table.drop_duplicates(subset=["document_number", "url"]).sort_values("publication_date")
    return table.reset_index(drop=True)


def summary(table: pd.DataFrame, error: str | None = None, today: datetime.date | None = None) -> str:
    today = today or datetime.date.today()
    lines = [
        "# Tariff and chip export announcements (Federal Register)", "",
        "The **Federal Register** is the US government's official daily journal. Every presidential order, "
        "new rule and official notice is printed there, free, with the date it was printed (its "
        "**publication date**).", "",
        "We date each announcement by its publication date, not the day it was signed. An order can be signed "
        "days before it is printed, and only the printed copy is certain to be public, so using the publication "
        "date stops a later study from peeking into the future.", "",
        "A document counts as **tariff** news if its title or summary mentions a tariff, a duty, Section 232 or "
        "Section 301, and as **chip** news if it mentions semiconductors, export controls or advanced "
        "computing. One document can be both.", "",
        "A tariff announcement is **major** if it is a presidential document, or its title mentions Section "
        "232, Section 301, \"reciprocal\" or \"tariff\" and is not a routine anti-dumping, countervailing "
        "duty or five-year (sunset) review notice. Notices that only matched the word \"duty\" (such as "
        "\"hours of duty\") are not major.", "",
    ]
    if error:
        lines += [f"The Federal Register could not be reached, so nothing new was saved this time ({error}).", ""]
        return "\n".join(lines)
    lines += [f"In total {len(table)} announcements were found since January 2018.", "",
              "## Announcements per quarter since 2024", "",
              "| Quarter | Tariff | Major tariff | Chips |", "| --- | --- | --- | --- |"]
    quarter = pd.to_datetime(table["publication_date"]).dt.to_period("Q")
    topic = table["topic"].astype(str)
    major = topic.str.contains("tariff") & is_major_tariff(table)
    for q in pd.period_range(pd.Period("2024Q1"), pd.Period(today, "Q"), freq="Q"):
        in_q = quarter == q
        tariff = int((in_q & topic.str.contains("tariff")).sum())
        chips = int((in_q & topic.str.contains("chips")).sum())
        n_major = int((in_q & major).sum())
        lines.append(f"| {q.year} quarter {q.quarter} | {tariff} | {n_major} | {chips} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    try:
        table = download()
    except (urllib.error.URLError, OSError, ValueError) as e:
        # Keep any earlier CSV: half a download would quietly leave gaps in the dates.
        (RESULTS / "policy_news.md").write_text(summary(_empty(), error=str(e)))
        return
    table.to_csv(RESULTS / "policy_news.csv", index=False, date_format="%Y-%m-%d")
    (RESULTS / "policy_news.md").write_text(summary(table))


if __name__ == "__main__":
    main()
