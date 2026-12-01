"""Congress members' stock trades, dated by the day they became public.

Why: a member can publish a trade up to 45 days after making it, so a later study must only use it from its
PUBLISHED date. `known_by` enforces that.
"""
from __future__ import annotations

import json
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from agent.config import TRAIN_UNIVERSE

# Free community copies of the official disclosures, tried in order for each chamber (the first one that gives
# usable rows wins). Change the addresses here if they move.
SOURCES = [
    ("House", "https://house-stock-watcher-data.s3-us-west-2.amazonaws.com/data/all_transactions.json"),
    ("House", "https://raw.githubusercontent.com/timothycarambat/house-stock-watcher-data/master/data/all_transactions.json"),
    ("Senate", "https://senate-stock-watcher-data.s3-us-west-2.amazonaws.com/aggregate/all_transactions.json"),
    ("Senate", "https://raw.githubusercontent.com/timothycarambat/senate-stock-watcher-data/master/aggregate/all_transactions.json"),
]
TEST_START = pd.Timestamp("2024-01-01")  # real option prices start here
FILES = {"House": "house.json", "Senate": "senate.json"}
COLUMNS = ["person", "chamber", "ticker", "trade_date", "published_date", "side", "amount_low", "amount_high"]
USER_AGENT = "tradingagent-research (paper trading contest project)"  # generic, no personal details
PAUSE = 0.5  # seconds between requests, to be polite to the host
RESULTS = Path(__file__).parent / "results"


def _date(value):
    # The two files mix ISO (2024-01-05) and US (01/20/2024) dates.
    s = str(value or "").strip()
    fmt = "%Y-%m-%d" if re.match(r"\d{4}-", s) else "%m/%d/%Y"
    return pd.to_datetime(s, format=fmt, errors="coerce")


def _side(kind):
    k = str(kind or "").lower()
    if "purchase" in k:
        return "buy"
    if "sale" in k or "sell" in k:
        return "sell"
    return None  # exchanges and the like are not a clear buy or sell


def _amount(text):
    nums = [int(n.replace(",", "")) for n in re.findall(r"\d[\d,]*", str(text or ""))]
    if not nums:
        return None, None
    # "$50,000,001 +" has no upper end.
    return nums[0], (nums[1] if len(nums) > 1 else None)


def _rows(records, chamber):
    for r in records:
        ticker = re.sub(r"<[^>]*>", "", str(r.get("ticker") or "")).strip().upper()
        side = _side(r.get("type"))
        if not re.fullmatch(r"[A-Z][A-Z.\-]*", ticker) or side is None:
            continue  # "--", "N/A" or empty: not a stock we can trade
        low, high = _amount(r.get("amount"))
        yield {
            "person": (r.get("representative") or r.get("senator") or "").strip(),
            "chamber": chamber, "ticker": ticker, "trade_date": _date(r.get("transaction_date")),
            "published_date": _date(r.get("disclosure_date")), "side": side,
            "amount_low": low, "amount_high": high,
        }


def load(path, tickers=None) -> pd.DataFrame:
    """Trades from a folder holding house.json and/or senate.json (Stock Watcher format)."""
    rows = []
    for chamber, name in FILES.items():
        f = Path(path) / name
        if f.exists():
            rows += _rows(json.loads(f.read_text()), chamber)
    t = pd.DataFrame(rows, columns=COLUMNS)
    t["trade_date"] = pd.to_datetime(t["trade_date"])
    t["published_date"] = pd.to_datetime(t["published_date"])
    t = t.dropna(subset=["trade_date", "published_date"]).drop_duplicates()
    if tickers is not None:
        t = t[t["ticker"].isin({str(x).upper() for x in tickers})]
    return t.reset_index(drop=True)


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Rows already public on `day` (published date on or before it)."""
    return table[pd.to_datetime(table["published_date"]) <= pd.Timestamp(day)].copy()


def _download(url: str, dest: Path) -> tuple[bool, str, tuple | None]:
    """Try one address. Returns (worked, plain-English reason, (first, last) published date)."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            body = r.read()
        data = json.loads(body)
        # An error page or a changed format must count as a failure, not crash the run.
        if not isinstance(data, list) or not all(isinstance(x, dict) for x in data):
            return False, "not in the expected shape", None
        days = pd.Series([x["published_date"] for x in _rows(data, "")]).dropna()
        if days.empty:
            return False, "no usable trades in it", None
        dest.write_bytes(body)
        return True, "worked", (days.min(), days.max())
    except urllib.error.HTTPError as e:
        if e.code in (404, 410):
            return False, "not found", None
        if e.code in (401, 403, 429):
            return False, "refused (the site would not let us in)", None
        return False, "the site had a problem (code %s)" % e.code, None
    except (OSError, urllib.error.URLError) as e:
        slow = isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError)
        return False, "timed out" if slow else "could not connect", None
    except (ValueError, AttributeError):
        return False, "not in the expected shape", None
    finally:
        time.sleep(PAUSE)


def _summary(t: pd.DataFrame, missing: list[str], tried=(), last=None) -> str:
    lines = [
        "# Congress members' trades",
        "",
        "A disclosed trade is a stock trade that a member of Congress has to report publicly. The report can "
        "come up to 45 days after the trade, so nobody outside could have known about it on the trade date. "
        "Each row is therefore dated by its published date (the disclosure date), and a study must only use "
        "a trade from that day on.",
        "",
        "## Downloads",
        "",
    ]
    for chamber, url, ok, reason, span in tried:
        text = ("worked, covers trades published %s to %s" % (span[0].date(), span[1].date())) if ok \
            else "failed: " + reason
        lines.append("- %s: %s: %s" % (chamber, url, text))
    lines.append("")
    if missing:
        lines += ["Could not reach: %s. Those trades are missing." % ", ".join(missing), ""]
    if last is not None and last < TEST_START:
        lines += ["The data that loaded ends before January 2024 (last published date %s), which is before our "
                  "test period, so this signal cannot be tested on real option prices yet." % last.date(), ""]
    if t.empty:
        return "\n".join(lines + ["No trades were saved."]) + "\n"
    delay = (t["published_date"] - t["trade_date"]).dt.days
    lines += [
        "Found %d trades in %d of our %d tickers." % (len(t), t["ticker"].nunique(), len(TRAIN_UNIVERSE)),
        "The typical delay between trade and publication is %d days (median); the longest was %d days."
        % (round(delay.median()), delay.max()),
        "",
        "| Ticker | Trades |", "| --- | --- |",
    ]
    counts = t["ticker"].value_counts()
    lines += ["| %s | %d |" % (k, counts[k]) for k in sorted(counts.index)]
    return "\n".join(lines) + "\n"


def main() -> None:
    missing, tried, lasts = [], [], []
    RESULTS.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for chamber in FILES:
            got = False
            for c, url in SOURCES:
                if c != chamber:
                    continue
                ok, reason, span = _download(url, Path(tmp) / FILES[chamber])
                tried.append((chamber, url, ok, reason, span))
                if ok:
                    got = True
                    lasts.append(span[1])
                    break
            if not got:
                missing.append(chamber)
        t = load(tmp, tickers=TRAIN_UNIVERSE)
    if len(missing) == len(FILES):
        t = t.iloc[0:0]  # nothing downloaded: say so rather than save an empty table
        (RESULTS / "politician_trades.csv").unlink(missing_ok=True)  # don't leave an older table that disagrees
    else:
        t.to_csv(RESULTS / "politician_trades.csv", index=False)
    (RESULTS / "politician_trades.md").write_text(_summary(t, missing, tried, max(lasts) if lasts else None))
    print("saved %d trades" % len(t))


if __name__ == "__main__":
    main()
