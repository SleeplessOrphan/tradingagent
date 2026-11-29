"""Download the free public data behind agent/signals.py into data/signals/ (research only).

    python -m agent.signals_fetch            # everything it can reach; each source is best-effort
    python -m agent.signals_fetch --only insider,volume

Sources (all free and public; dates are when the information became PUBLIC):
  insider  - SEC "Insider Transactions Data Sets" (Form 3/4/5, quarterly zips, sec.gov). Public domain.
  trends   - Google Trends weekly search interest (pytrends). Best-effort: Google often refuses robots.
  posts    - Trump's Truth Social posts, from the public auto-updating archive (stilesdata.com). Best-effort.
  volume   - daily call / put volume per stock, summed from the saved real option bars (data/wide_options/).
             Derived from Alpaca data, so option_volume.csv is NOT committed to the public repo.
politician_trades.csv is written by hand from news reports of the OGE filings (see its `source` column).
"""
from __future__ import annotations

import argparse
import html
import io
import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd

from .config import ROOT
from .signals import SIG_DIR

UA = {"User-Agent": "TradingAgent Research admin@example.com",   # SEC asks for "name contact" (generic)
      "Accept-Encoding": "gzip, deflate"}
NAMES = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AMD", "AVGO", "ORCL", "NFLX")


def _get(url: str, tries: int = 4, **kw):
    import requests
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=120, **kw)
            if r.status_code == 200:
                return r
            print(f"  {url}: HTTP {r.status_code}")
            if r.status_code in (403, 404):
                return None
        except Exception as e:  # noqa: BLE001
            print(f"  {url}: {type(e).__name__}: {e}")
        time.sleep(2 + 3 * k)
    return None


def _quarters(first="2022Q1", last=None):
    last = last or str(pd.Timestamp.today().to_period("Q") - 1)
    return [str(q).lower() for q in pd.period_range(first, last, freq="Q")]


def insider() -> dict:
    """Per filing date: how many different companies had an officer/director buy on the open market (code P,
    at least $10k), and per watchlist-type stock every open-market buy and sale with the 10b5-1 plan box."""
    mkt, names, got = [], [], []
    for q in _quarters():
        url = f"https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{q}_form345.zip"
        r = _get(url)
        if r is None:
            continue
        z = zipfile.ZipFile(io.BytesIO(r.content))
        rd = lambda n: pd.read_csv(z.open(next(f for f in z.namelist() if f.upper().endswith(n))), sep="\t",  # noqa: E731
                                   dtype=str, on_bad_lines="skip", low_memory=False)
        sub, tr, own = rd("SUBMISSION.TSV"), rd("NONDERIV_TRANS.TSV"), rd("REPORTINGOWNER.TSV")
        sub = sub[sub["DOCUMENT_TYPE"].isin(["4", "4/A"])]
        rel = own.groupby("ACCESSION_NUMBER")["RPTOWNER_RELATIONSHIP"].apply(lambda s: ",".join(s.dropna()))
        t = tr[tr["TRANS_CODE"].isin(["P", "S"])].merge(sub, on="ACCESSION_NUMBER")
        t["rel"] = t["ACCESSION_NUMBER"].map(rel).fillna("")
        t["value"] = pd.to_numeric(t["TRANS_SHARES"], errors="coerce") * pd.to_numeric(t["TRANS_PRICEPERSHARE"], errors="coerce")
        t["date"] = pd.to_datetime(t["FILING_DATE"], format="mixed", errors="coerce").dt.normalize()
        insiders = t["rel"].str.contains("Director|Officer", case=False)
        p = t[(t["TRANS_CODE"] == "P") & insiders & (t["value"] >= 10_000)]
        mkt.append(p.groupby("date")["ISSUERCIK"].nunique().rename("companies_buying").reset_index())
        plan = t.get("AFF10B5ONE", pd.Series("", index=t.index)).fillna("").astype(str).str.lower().isin(["1", "true", "y"])
        t["plan"] = plan
        sym = t["ISSUERTRADINGSYMBOL"].fillna("").str.upper().str.strip()
        n = t[sym.isin(NAMES)].assign(symbol=sym)
        names.append(n[["date", "symbol", "TRANS_CODE", "value", "plan", "rel"]].rename(columns={"TRANS_CODE": "code"}))
        got.append(q)
        print(f"  insider {q}: {len(p)} insider buys, {len(n)} rows on our names")
        time.sleep(0.5)
    if not mkt:
        return {"insider": "no SEC data reached"}
    m = pd.concat(mkt).groupby("date")["companies_buying"].sum().reset_index().sort_values("date")
    m.to_csv(SIG_DIR / "insider_market.csv", index=False)
    pd.concat(names).sort_values("date").to_csv(SIG_DIR / "insider_names.csv", index=False)
    return {"insider": {"quarters": got, "days": len(m)}}


def trends() -> dict:
    try:
        from pytrends.request import TrendReq
    except ImportError:
        return {"trends": "pytrends not installed"}
    terms = ["stock market crash", "buy the dip", "nvidia stock"]
    try:
        pt = TrendReq(hl="en-US", tz=300, timeout=(10, 30), retries=3, backoff_factor=2)
        pt.build_payload(terms, timeframe="today 5-y", geo="US")
        d = pt.interest_over_time()
    except Exception as e:  # noqa: BLE001
        return {"trends": f"failed: {type(e).__name__}: {str(e)[:200]}"}
    if d is None or d.empty:
        return {"trends": "empty"}
    d = d.drop(columns=[c for c in ("isPartial",) if c in d]).reset_index()
    d.to_csv(SIG_DIR / "google_trends.csv", index=False)
    return {"trends": {"weeks": len(d)}}


def trends_daily(term: str = "stock market crash", start: str = "2022-06-01", days: int = 240, step: int = 180,
                 tries: int = 4) -> dict:
    """Daily US search interest, stitched from overlapping windows of `days` (Google only gives daily figures
    for windows under ~9 months, each scaled 0-100 on its own). Each new window is rescaled so that its overlap
    with what is already stitched has the same average."""
    try:
        from pytrends.request import TrendReq
    except ImportError:
        return {"trends_daily": "pytrends not installed"}
    pt = TrendReq(hl="en-US", tz=300, timeout=(10, 30), retries=3, backoff_factor=2)
    end = pd.Timestamp.today().normalize()
    out, a, windows = None, pd.Timestamp(start), 0
    while a < end:
        b = min(a + pd.Timedelta(days=days), end)
        d = None
        for k in range(tries):
            try:
                pt.build_payload([term], timeframe=f"{a.date()} {b.date()}", geo="US")
                d = pt.interest_over_time()
                break
            except Exception as e:  # noqa: BLE001
                print(f"  trends {a.date()}..{b.date()}: {type(e).__name__}: {str(e)[:120]}")
                time.sleep(20 * (k + 1))
        if d is None or d.empty:
            return {"trends_daily": f"failed at {a.date()}"}
        s = d[term].astype(float)
        if out is None:
            out = s
        else:
            ov = out.index.intersection(s.index)
            m_old, m_new = out.loc[ov].mean(), s.loc[ov].mean()
            scale = (m_old / m_new) if m_new > 0 else 1.0
            out = pd.concat([out, s[s.index > out.index.max()] * scale])
        windows += 1
        if b >= end:
            break
        a = a + pd.Timedelta(days=step)
        time.sleep(3)
    f = out.rename(term).rename_axis("date").reset_index()
    f[term] = f[term].round(3)
    f.to_csv(SIG_DIR / "google_trends_daily.csv", index=False)
    return {"trends_daily": {"days": len(f), "first": str(f["date"].min().date()), "last": str(f["date"].max().date()),
                             "windows": windows}}


def posts() -> dict:
    r = _get("https://stilesdata.com/trump-truth-social-archive/truth_archive.json")
    if r is None:
        return {"posts": "archive not reached"}
    try:
        rows = r.json()
    except ValueError:
        return {"posts": "archive not JSON"}
    out = []
    for p in rows:
        txt = html.unescape(re.sub("<[^>]+>", " ", str(p.get("content") or "")))
        ts = pd.to_datetime(p.get("created_at"), utc=True, errors="coerce")
        if pd.isna(ts):
            continue
        et = ts.tz_convert("America/New_York")
        day = et.normalize().tz_localize(None)
        if et.hour >= 16:                      # after the close: counts for the next trading day
            day = day + pd.offsets.BDay(1)
        elif day.weekday() >= 5:
            day = day + pd.offsets.BDay(1)
        out.append({"date": day, "tariff": int(bool(re.search(r"\btariff", txt, re.I)))})
    d = pd.DataFrame(out)
    if d.empty:
        return {"posts": "no posts parsed"}
    g = d.groupby("date").agg(posts=("tariff", "size"), tariff_posts=("tariff", "sum")).reset_index()
    g.to_csv(SIG_DIR / "trump_posts.csv", index=False)
    return {"posts": {"days": len(g), "first": str(g["date"].min().date()), "last": str(g["date"].max().date()),
                      "tariff_posts": int(g["tariff_posts"].sum())}}


def volume(src: Path = ROOT / "data" / "wide_options") -> dict:
    files = sorted(src.glob("bars_*.csv.gz"))
    if not files:
        return {"volume": "no saved option bars"}
    out = []
    for f in files:
        sym = f.name[5:-7]
        b = pd.read_csv(f, usecols=["occ", "date", "v"])
        b["kind"] = b["occ"].str[len(sym) + 6]
        g = b.pivot_table(index="date", columns="kind", values="v", aggfunc="sum").fillna(0)
        out.append(pd.DataFrame({"date": g.index, "symbol": sym, "call_v": g.get("C", 0).values, "put_v": g.get("P", 0).values}))
    d = pd.concat(out)
    d.to_csv(SIG_DIR / "option_volume.csv", index=False)
    return {"volume": {"names": len(files), "rows": len(d)}}


SOURCES = {"insider": insider, "trends": trends, "trends_daily": trends_daily, "posts": posts, "volume": volume}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    SIG_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    for k, fn in SOURCES.items():
        if a.only and k not in a.only.split(","):
            continue
        print("fetching", k)
        try:
            report.update(fn())
        except Exception as e:  # noqa: BLE001
            report[k] = f"failed: {type(e).__name__}: {str(e)[:300]}"
        print(" ", report.get(k))
    (SIG_DIR / "fetch_report.json").write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
