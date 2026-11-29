"""raw close / adjusted close per day for the Databento years (research, branch cache-real)."""
import gzip
from pathlib import Path

import pandas as pd
import yfinance as yf

root = Path("data/databento_options")
cols = {}
for sp in sorted(root.glob("spot_*.csv.gz")):
    sym = sp.name[5:-7]
    raw = pd.read_csv(sp, index_col="date", parse_dates=True)["close"]
    adj = yf.Ticker(sym).history(start="2014-12-01", end="2024-03-01", auto_adjust=True)["Close"]
    adj.index = adj.index.tz_localize(None).normalize()
    cols[sym] = (raw / adj.reindex(raw.index)).dropna().round(6)
    print(sym, cols[sym].iloc[[0, -1]].to_dict())
pd.DataFrame(cols).to_csv(root / "factors.csv.gz", index_label="date", compression="gzip")
