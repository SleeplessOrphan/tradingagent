"""Company insider purchases (SEC Form 4), dated by when they became public.

Why: a later study must only use a purchase from its FILING date, not its trade date, because
some filings arrive weeks late. `known_by` enforces that.
"""
from __future__ import annotations

import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

from agent.config import TRAIN_UNIVERSE

COLUMNS = ["ticker", "trade_date", "filing_date", "role", "shares", "value"]
URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/%s_form345.zip"
USER_AGENT = "tradingagent-research (paper trading contest project)"  # generic, no personal details
PAUSE = 0.5  # seconds between requests; SEC allows at most 10 per second
RESULTS = Path(__file__).parent / "results"
NAMES = ("SUBMISSION.tsv", "REPORTINGOWNER.tsv", "NONDERIV_TRANS.tsv")


def _read_all(path) -> dict[str, pd.DataFrame]:
    path = Path(path)
    out = {}
    if path.is_dir():
        for n in NAMES:
            out[n] = pd.read_csv(path / n, sep="\t", dtype=str, keep_default_na=False)
    else:
        with zipfile.ZipFile(path) as zf:
            for n in NAMES:
                with zf.open(n) as f:
                    out[n] = pd.read_csv(f, sep="\t", dtype=str, keep_default_na=False)
    return out


def _role(rel: str) -> str:
    r = (rel or "").lower()
    parts = [label for key, label in (("director", "director"), ("officer", "officer"),
                                      ("ten", "10% owner")) if key in r]
    return ", ".join(parts) or "other"


def load(path, tickers=None) -> pd.DataFrame:
    """Open-market purchases (code P) from a folder of the three .tsv files or a quarter zip."""
    d = _read_all(path)
    sub = d["SUBMISSION.tsv"]
    # Amendments (4/A) restate a purchase already filed, so keeping them would count it twice.
    sub = sub[sub["DOCUMENT_TYPE"].isin(["4"]) & (sub["ISSUERTRADINGSYMBOL"].str.strip() != "")]
    sub = sub[["ACCESSION_NUMBER", "FILING_DATE", "ISSUERTRADINGSYMBOL"]]
    trn = d["NONDERIV_TRANS.tsv"]
    trn = trn[trn["TRANS_CODE"] == "P"].drop_duplicates()
    own = d["REPORTINGOWNER.tsv"].copy()
    own["role"] = own["RPTOWNER_RELATIONSHIP"].map(_role)
    # One row per filing, so two owners on one trade don't double count it.
    own = own.groupby("ACCESSION_NUMBER", as_index=False)["role"].agg(
        lambda s: ", ".join(dict.fromkeys(", ".join(s).split(", "))))
    m = trn.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER", how="left")
    shares = pd.to_numeric(m["TRANS_SHARES"], errors="coerce")
    price = pd.to_numeric(m["TRANS_PRICEPERSHARE"], errors="coerce")
    t = pd.DataFrame({
        "ticker": m["ISSUERTRADINGSYMBOL"].str.strip().str.upper(),
        "trade_date": pd.to_datetime(m["TRANS_DATE"], format="%d-%b-%Y", errors="coerce"),
        "filing_date": pd.to_datetime(m["FILING_DATE"], format="%d-%b-%Y", errors="coerce"),
        "role": m["role"].fillna("other"),
        "shares": shares,
        "value": shares * price,
    })
    t = t.dropna(subset=["trade_date", "filing_date"])
    if tickers is not None:
        t = t[t["ticker"].isin({str(x).upper() for x in tickers})]
    return t.reset_index(drop=True)[COLUMNS]


def known_by(table: pd.DataFrame, day) -> pd.DataFrame:
    """Rows already public on `day` (filing date on or before it)."""
    return table[pd.to_datetime(table["filing_date"]) <= pd.Timestamp(day)].copy()


def _quarters(start=(2023, 4)):
    today = date.today()
    y, q = start
    while (y, q) <= (today.year, (today.month - 1) // 3 + 1):
        yield "%dq%d" % (y, q)
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)


def _download(q: str, dest: Path) -> Path | None:
    req = urllib.request.Request(URL % q, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None  # quarter not published yet
        raise  # 403/429/500 must not look like "no purchases"
    finally:
        time.sleep(PAUSE)
    return dest


def _summary(t: pd.DataFrame) -> str:
    lines = [
        "# Insider purchases",
        "",
        "An insider purchase is when a company's own director, officer or 10% owner buys its shares on the "
        "open market and reports it to the SEC (Form 4). Each row is dated by its filing date, the day it "
        "became public, which can be weeks after the trade.",
        "",
        "Found %d purchases in %d of our %d tickers." % (len(t), t["ticker"].nunique(), len(TRAIN_UNIVERSE)),
        "",
        "| Ticker | Purchases |", "| --- | --- |",
    ]
    counts = t["ticker"].value_counts()
    lines += ["| %s | %d |" % (k, counts.get(k, 0)) for k in sorted(set(TRAIN_UNIVERSE) | set(counts.index))]
    return "\n".join(lines) + "\n"


def main() -> None:
    frames = []
    with tempfile.TemporaryDirectory() as tmp:
        for q in _quarters():
            z = _download(q, Path(tmp) / (q + ".zip"))
            if z:
                frames.append(load(z, tickers=TRAIN_UNIVERSE))
    if not frames:
        raise SystemExit("No quarter could be downloaded; nothing saved.")
    t = pd.concat(frames, ignore_index=True)
    RESULTS.mkdir(exist_ok=True)
    t.to_csv(RESULTS / "insider_buys.csv", index=False)
    (RESULTS / "insider_buys.md").write_text(_summary(t))
    print("saved %d purchases" % len(t))


if __name__ == "__main__":
    main()
