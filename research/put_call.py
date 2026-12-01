"""Daily put/call ratio from Cboe's free market statistics (aim A2, unusual options activity).

A put is a bet that a price falls, a call a bet that it rises. The put/call ratio is puts bought per call bought.
A day's final figures only exist after the close, so each row carries a `public_date` (the next trading day) and
later studies must read the table through `known_by` so they never peek ahead.

Two kinds of source: the old archive csv files (they stop in 2019) and Cboe's daily market statistics page
(one answer per trading day). The archive is tried first; if it doesn't reach 2024 the daily page is used.

Run:  python -m research.put_call
"""
from __future__ import annotations

import csv
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from agent.events import NYSECalendar

# Old archive files, no key (total first, then equity-only). They stop in 2019.
SOURCES = [
    "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv",
    "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv",
]
# First and last day each archive file covered when last checked (the report uses the dates actually found).
ARCHIVE_COVERAGE = {
    SOURCES[0]: ("2003-10-17", "2019-10-04"),
    SOURCES[1]: ("2006-11-01", "2019-10-04"),
}
# Cboe's free daily market statistics, one answer per trading day; {date} is filled with e.g. 2024-01-02.
DAILY_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/market_statistics/{date}.json"
MAX_FAILS = 10        # stop the daily fetch after this many bad days in a row
RESULTS = Path(__file__).parent / "results"
USER_AGENT = "tradingagent-research (public paper-trading project)"
PAUSE = 2.0           # seconds between requests
FIRST_DAY = pd.Timestamp("2024-01-01")
WINDOW = 20           # days the spike is measured against
COLUMNS = ["trade_date", "public_date", "total_pc", "equity_pc", "put_volume", "call_volume", "spike"]
_EMPTY = ["date", "call", "put", "pc"]


def _read(text: str) -> pd.DataFrame:
    """Rows of one Cboe csv as date, call, put, pc (numbers may be missing); empty if the text isn't that shape."""
    lines = (text or "").splitlines()
    start = next((i for i, l in enumerate(lines) if l.strip().upper().startswith("DATE,")), None)
    if start is None:
        return pd.DataFrame(columns=_EMPTY)
    rows = list(csv.reader(lines[start:]))
    head = [h.strip().upper() for h in rows[0]]
    if "P/C RATIO" not in head:
        return pd.DataFrame(columns=_EMPTY)
    body = [(r + [""] * len(head))[:len(head)] for r in rows[1:]]
    df = pd.DataFrame(body, columns=head)
    nan = pd.Series(np.nan, index=df.index)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["DATE"], format="%m/%d/%Y", errors="coerce"),
        "call": pd.to_numeric(df["CALL"], errors="coerce") if "CALL" in df else nan,
        "put": pd.to_numeric(df["PUT"], errors="coerce") if "PUT" in df else nan,
        "pc": pd.to_numeric(df["P/C RATIO"], errors="coerce"),
    })
    out = out.dropna(subset=["date", "pc"]).drop_duplicates("date").sort_values("date")
    return out.reset_index(drop=True)


def _next_trading_day(days: pd.Series) -> pd.Series:
    hol = NYSECalendar().holidays("2000-01-01", "2035-12-31").values.astype("datetime64[D]")
    nxt = np.busday_offset(days.values.astype("datetime64[D]"), 1, roll="forward", holidays=hol)
    return pd.Series(pd.to_datetime(nxt), index=days.index)


def _finish(t: pd.DataFrame) -> pd.DataFrame:
    """Add public_date and spike to a table with trade_date, total_pc, equity_pc, put_volume, call_volume."""
    t = t.sort_values("trade_date").reset_index(drop=True)
    t["public_date"] = _next_trading_day(t["trade_date"])
    # shift(1): today is never part of its own average
    avg = t["equity_pc"].shift(1).rolling(WINDOW).mean()
    t["spike"] = t["equity_pc"] / avg
    return t[COLUMNS].reset_index(drop=True)


def parse(total_csv: str, equity_csv: str) -> pd.DataFrame:
    """One row per trading day from Cboe's total and equity-only files. Junk gives an empty table."""
    tot, eq = _read(total_csv), _read(equity_csv)
    if tot.empty or eq.empty:
        return pd.DataFrame(columns=COLUMNS)
    t = tot.merge(eq[["date", "pc"]].rename(columns={"pc": "equity_pc"}), on="date", how="inner")
    if t.empty:
        return pd.DataFrame(columns=COLUMNS)
    t = t.rename(columns={"date": "trade_date", "pc": "total_pc", "put": "put_volume", "call": "call_volume"})
    return _finish(t)


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Only the rows already public on `day`."""
    return table[pd.to_datetime(table["public_date"]) <= pd.Timestamp(day)].copy()


def _get(url: str, first: list) -> str:
    """One polite request: wait before every request except the very first one."""
    if first:
        first.clear()
    else:
        time.sleep(PAUSE)
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode("utf-8", errors="replace")


def _ratios(node, found: dict) -> None:
    """Walk any JSON for entries named '... PUT/CALL RATIO'; keep the first TOTAL and EQUITY numbers."""
    if isinstance(node, dict):
        name = node.get("name")
        if isinstance(name, str) and "PUT/CALL RATIO" in name.upper():
            for key in ("total", "equity"):
                if key.upper() in name.upper() and key not in found:
                    try:
                        v = float(node.get("value"))
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v) and v > 0:
                        found[key] = v
        for v in node.values():
            _ratios(v, found)
    elif isinstance(node, list):
        for v in node:
            _ratios(v, found)


def parse_daily(text: str) -> tuple[float, float] | None:
    """(total, equity) put/call ratios from one daily answer, or None if it doesn't hold both."""
    found: dict = {}
    try:
        _ratios(json.loads(text), found)
    except (ValueError, RecursionError):
        return None
    return (found["total"], found["equity"]) if len(found) == 2 else None


def from_daily(rows: list[tuple]) -> pd.DataFrame:
    """Table from (trade_date, total, equity) tuples fetched one day at a time."""
    if not rows:
        return pd.DataFrame(columns=COLUMNS)
    t = pd.DataFrame(rows, columns=["trade_date", "total_pc", "equity_pc"])
    t["trade_date"] = pd.to_datetime(t["trade_date"])
    t["put_volume"] = np.nan
    t["call_volume"] = np.nan
    return _finish(t)


def _try_archive(first: list) -> tuple[pd.DataFrame, str]:
    """(table from 2024 onwards, plain-English note) from the old archive files."""
    try:
        table = parse(*[_get(u, first) for u in SOURCES])
    except Exception:
        return pd.DataFrame(columns=COLUMNS), "The old archive files could not be reached."
    if table.empty:
        return table, "The old archive files were empty or in a layout we could not read."
    last = pd.Timestamp(table["trade_date"].max())
    if last < FIRST_DAY:
        return pd.DataFrame(columns=COLUMNS), (
            f"The old archive files stop before January 2024 (their last day is {last:%Y-%m-%d}), "
            "so they cannot cover our test period.")
    return table[pd.to_datetime(table["trade_date"]) >= FIRST_DAY].reset_index(drop=True), ""


def _try_daily(first: list) -> tuple[pd.DataFrame, str]:
    """Fetch Cboe's daily page one weekday at a time, FIRST_DAY to yesterday; stop after MAX_FAILS bad days in a row."""
    rows, skipped, run, refused, stop = [], 0, 0, 0, ""
    end = pd.Timestamp.today().normalize() - pd.Timedelta(days=1)
    for day in pd.bdate_range(FIRST_DAY, end):
        iso = f"{day:%Y-%m-%d}"
        try:
            got = parse_daily(_get(DAILY_URL.format(date=iso), first))
            skipped += got is None
        except urllib.error.HTTPError:
            refused += 1
            got = None
        except Exception:
            got = None
        if got is None:
            run += 1
            if run >= MAX_FAILS:
                stop = f"The daily fetch stopped after {MAX_FAILS} bad days in a row (at {iso}). "
                break
        else:
            run = 0
            rows.append((day, *got))
    note = ""
    if skipped:
        note += f"{skipped} daily answers were skipped because they had no usable total and equity ratios. "
    if not rows:
        note += ("The daily page refused our requests. " if refused
                 else "The daily page could not be reached or gave nothing usable. ")
    return from_daily(rows), note + stop


EXPLAIN = """A **put** is a bet that a price will fall. A **call** is a bet that a price will rise. The **put/call
ratio** is how many puts were bought for every call bought that day: above 1 means more people were betting on a
fall, below 1 more on a rise. The **spike** compares a day's equity-only ratio with its average over the 20 days
before it, so 2.0 means twice the usual share of put buying. Each day's figures are only final after the close,
so we treat them as public on the next trading day.
"""


def _report(body: str) -> str:
    return f"# Put/call ratio from Cboe\n\n{EXPLAIN}\n{body}\n"


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path, md_path = RESULTS / "put_call.csv", RESULTS / "put_call.md"
    csv_path.unlink(missing_ok=True)
    first: list = [True]
    table, notes = _try_archive(first)
    source = "the old Cboe archive files"
    if table.empty:
        archive_note = notes
        table, notes = _try_daily(first)
        source = "Cboe's daily market statistics page (daily answers, one per trading day)"
        notes = f"{archive_note} {notes}".strip()
    if table.empty:
        md_path.write_text(_report(
            "We could not use the data this time, so nothing was saved. " + notes +
            " It will be tried again on the next run."))
        return
    table.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
    top = table.dropna(subset=["spike"]).nlargest(10, "spike")
    lines = ["| Trade day | Public from | Equity put/call | Spike |", "| --- | --- | --- | --- |"]
    for _, r in top.iterrows():
        lines.append(f"| {r['trade_date']:%Y-%m-%d} | {r['public_date']:%Y-%m-%d} | {r['equity_pc']:.2f} "
                     f"| {r['spike']:.2f} |")
    body = (f"Source used: {source}. {len(table)} trading days from {table['trade_date'].min():%Y-%m-%d} to "
            f"{table['trade_date'].max():%Y-%m-%d}. {notes}\n\n"
            "The 10 biggest spikes since 2024:\n\n" + "\n".join(lines))
    md_path.write_text(_report(body))


if __name__ == "__main__":
    main()
