"""Daily put/call ratio from Cboe's free market statistics (aim A2, unusual options activity).

A put is a bet that a price falls, a call a bet that it rises. The put/call ratio is puts bought per call bought.
A day's final figures only exist after the close, so each row carries a `public_date` (the next trading day) and
later studies must read the table through `known_by` so they never peek ahead.

Run:  python -m research.put_call
"""
from __future__ import annotations

import csv
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from agent.events import NYSECalendar

# Free files, no key. Kept in one list so they are easy to change (total first, then equity-only).
SOURCES = [
    "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/totalpc.csv",
    "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/equitypc.csv",
]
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


def parse(total_csv: str, equity_csv: str) -> pd.DataFrame:
    """One row per trading day from Cboe's total and equity-only files. Junk gives an empty table."""
    tot, eq = _read(total_csv), _read(equity_csv)
    if tot.empty or eq.empty:
        return pd.DataFrame(columns=COLUMNS)
    t = tot.merge(eq[["date", "pc"]].rename(columns={"pc": "equity_pc"}), on="date", how="inner")
    if t.empty:
        return pd.DataFrame(columns=COLUMNS)
    t = t.rename(columns={"date": "trade_date", "pc": "total_pc", "put": "put_volume", "call": "call_volume"})
    t["public_date"] = _next_trading_day(t["trade_date"])
    # shift(1): today is never part of its own average
    avg = t["equity_pc"].shift(1).rolling(WINDOW).mean()
    t["spike"] = t["equity_pc"] / avg
    return t[COLUMNS].reset_index(drop=True)


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Only the rows already public on `day`."""
    return table[pd.to_datetime(table["public_date"]) <= pd.Timestamp(day)].copy()


def _download() -> list[str]:
    texts = []
    for i, url in enumerate(SOURCES):
        if i:
            time.sleep(PAUSE)
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=60) as r:
            texts.append(r.read().decode("utf-8", errors="replace"))
    return texts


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
    try:
        table = parse(*_download())
        table = table[pd.to_datetime(table["trade_date"]) >= FIRST_DAY]
    except Exception:  # unreachable, blocked or odd answer: say so plainly
        md_path.write_text(_report(
            f"We could not get the data this time (the Cboe source was unreachable or refused)."
            "Nothing was saved. It will be tried again on the next run."))
        return
    if table.empty:
        md_path.write_text(_report(
            "We could not use the data: the answer was not in the expected shape, so there is no data to show. "
            "Nothing was saved."))
        return
    table.to_csv(csv_path, index=False, date_format="%Y-%m-%d")
    top = table.dropna(subset=["spike"]).nlargest(10, "spike")
    lines = ["| Trade day | Public from | Equity put/call | Spike |", "| --- | --- | --- | --- |"]
    for _, r in top.iterrows():
        lines.append(f"| {r['trade_date']:%Y-%m-%d} | {r['public_date']:%Y-%m-%d} | {r['equity_pc']:.2f} "
                     f"| {r['spike']:.2f} |")
    body = (f"{len(table)} trading days from {table['trade_date'].min():%Y-%m-%d} to "
            f"{table['trade_date'].max():%Y-%m-%d}.\n\nThe 10 biggest spikes since 2024:\n\n" + "\n".join(lines))
    md_path.write_text(_report(body))


if __name__ == "__main__":
    main()
