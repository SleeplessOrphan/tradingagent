"""Download data for the emerging-tech and outside-the-box ideas (Kirsten, 30 Nov 2026). Research only.

1. Real Alpaca option prices for 18 newer tech names (cybersecurity, quantum, AI power, space, crypto), in the
   same layout as the earlier wide ladder: each month, calls and puts within 15% of the stock price (up to 25
   strikes a side) for the next two monthly expiries, daily bars from Jan 2024. Saved to data/tech_options/,
   which the workflow ENCRYPTS before anything is committed (we don't own this data).
2. Free public signals (no market prices): Wikipedia page reads, geomagnetic storms, New York sunshine and air,
   big earthquakes, Hacker News story counts, flu levels, US air travel, the Hedonometer happiness score.
   Saved plain to research/results/tech_signals/. Each source is optional: a failure is logged, never fatal.
"""
from __future__ import annotations

import gzip
import io
import json
import os
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
OPT = ROOT / "data" / "tech_options"
SIG = ROOT / "research" / "results" / "tech_signals"
START = "2024-01-01"
END = (date.today() - timedelta(days=36)).isoformat()   # free plan: the last few weeks of option bars are blocked
NAMES = ["CRWD", "PANW", "ZS", "FTNT", "OKTA", "NET",          # cybersecurity
         "IONQ", "RGTI", "QBTS",                                # quantum computing
         "OKLO", "SMR", "CEG", "VST",                           # power for AI data centres
         "RKLB", "ASTS",                                        # space
         "COIN", "MSTR", "PLTR"]                                # crypto-linked, AI software
WIDTH, PER_SIDE = 0.15, 25
UA = {"User-Agent": "tradingagent-research/1.0 (personal research project)"}
LOG: dict = {"options": {}, "signals": {}}


# ------------------------------------------------------------------ Alpaca option prices
def alpaca():
    s = requests.Session()
    s.headers.update({"APCA-API-KEY-ID": os.environ.get("ALPACA_API_KEY", ""),
                      "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET_KEY", "")})
    return s


def get(s, url, params, pause=0.32):
    for attempt in range(10):
        time.sleep(pause)
        r = s.get(url, params=params, timeout=60)
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(min(15 * (attempt + 1), 90))
            continue
        if r.status_code >= 400:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        return r.json()
    raise RuntimeError("gave up after 10 tries")


def paged(s, url, params, key):
    out, token = [], None
    while True:
        p = dict(params, **({"page_token": token} if token else {}))
        body = get(s, url, p)
        part = body.get(key) or ([] if key != "bars" else {})
        out.append(part)
        token = body.get("next_page_token")
        if not token:
            return out


def spot(s, sym):
    rows = []
    for part in paged(s, "https://data.alpaca.markets/v2/stocks/bars",
                      {"symbols": sym, "timeframe": "1Day", "start": START, "end": (date.today() - timedelta(days=1)).isoformat(),
                       "adjustment": "raw", "feed": "sip", "limit": 10000}, "bars"):
        rows += part.get(sym, [])
    return pd.DataFrame({"date": [r["t"][:10] for r in rows], "close": [r["c"] for r in rows]})


def monthly(d: pd.Timestamp) -> bool:   # third Friday (or the Thursday before a Friday holiday)
    return 15 <= d.day <= 21 and d.weekday() == 4 or 14 <= d.day <= 20 and d.weekday() == 3


def options_for(s, sym):
    sp = spot(s, sym)
    if sp.empty:
        raise RuntimeError("no stock prices")
    sp["date"] = pd.to_datetime(sp["date"])
    sp = sp.set_index("date")["close"]
    contracts, bars, errors = {}, [], []
    for m in pd.date_range(max(pd.Timestamp(START), sp.index[0]), END, freq="MS"):
        firsts = sp[sp.index >= m]
        if firsts.empty:
            break
        d0, px = firsts.index[0], float(firsts.iloc[0])
        lo, hi = (m + pd.DateOffset(months=1)).strftime("%Y-%m-%d"), (m + pd.DateOffset(months=3) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        month = []
        for kind in ("call", "put"):
            listed = []
            for status in ("inactive", "active"):
                for part in paged(s, "https://paper-api.alpaca.markets/v2/options/contracts",
                                  {"underlying_symbols": sym, "type": kind, "status": status, "expiration_date_gte": lo,
                                   "expiration_date_lte": hi, "strike_price_gte": f"{px * (1 - WIDTH):.2f}",
                                   "strike_price_lte": f"{px * (1 + WIDTH):.2f}", "limit": 10000}, "option_contracts"):
                    listed += [c for c in part if c.get("root_symbol", sym) == sym]
            exps = sorted({c["expiration_date"] for c in listed if monthly(pd.Timestamp(c["expiration_date"]))})[:2]
            for e in exps:
                cs = sorted((c for c in listed if c["expiration_date"] == e), key=lambda c: abs(float(c["strike_price"]) - px))
                below = [c for c in cs if float(c["strike_price"]) <= px][:PER_SIDE]
                above = [c for c in cs if float(c["strike_price"]) > px][:PER_SIDE]
                for c in below + above:
                    if c["symbol"] not in contracts:
                        contracts[c["symbol"]] = {"symbol": c["symbol"], "expiry": e, "strike": float(c["strike_price"]),
                                                  "kind": kind, "first_month": m.strftime("%Y-%m-%d")}
                        month.append(c["symbol"])
        for i in range(0, len(month), 100):
            chunk = month[i:i + 100]
            last = max(contracts[o]["expiry"] for o in chunk)
            try:
                for part in paged(s, "https://data.alpaca.markets/v1beta1/options/bars",
                                  {"symbols": ",".join(chunk), "timeframe": "1Day", "start": d0.strftime("%Y-%m-%d"),
                                   "end": min(last, END), "limit": 10000}, "bars"):
                    for occ, rows in part.items():
                        bars += [{"occ": occ, "date": r["t"][:10], "o": r["o"], "h": r["h"], "l": r["l"], "c": r["c"],
                                  "v": r["v"], "vw": r.get("vw", r["c"]), "n": r.get("n", 0)} for r in rows]
            except Exception as exc:
                errors.append(f"{m.date()}: {exc!r}"[:300])
    OPT.mkdir(parents=True, exist_ok=True)
    sp.rename_axis("date").reset_index().assign(date=lambda x: x["date"].dt.strftime("%Y-%m-%d")).to_csv(OPT / f"spot_{sym}.csv.gz", index=False)
    pd.DataFrame(bars).drop_duplicates(["occ", "date"]).to_csv(OPT / f"bars_{sym}.csv.gz", index=False)
    with gzip.open(OPT / f"contracts_{sym}.json.gz", "wt") as f:
        json.dump({"contracts": list(contracts.values())}, f)
    return {"contracts": len(contracts), "bars": len(bars), "first_day": str(sp.index[0].date()), "errors": errors[:10]}


# ------------------------------------------------------------------ public signals (no market data)
def save(name, df):
    SIG.mkdir(parents=True, exist_ok=True)
    df.to_csv(SIG / f"{name}.csv", index=False)
    LOG["signals"][name] = {"rows": len(df)}


def wiki():
    pages = ["RSA_(cryptosystem)", "Post-quantum_cryptography", "Quantum_computing", "Shor's_algorithm",
             "Call_option", "Data_breach", "Ransomware", "Artificial_general_intelligence", "Stock_market_crash",
             "Bitcoin", "Nuclear_power", "Small_modular_reactor",
             "CrowdStrike", "Palo_Alto_Networks", "Zscaler", "Fortinet", "Okta,_Inc.", "Cloudflare", "IonQ",
             "Rigetti_Computing", "D-Wave_Quantum", "Oklo_Inc.", "NuScale_Power", "Constellation_Energy", "Vistra_Corp",
             "Rocket_Lab", "AST_SpaceMobile", "Coinbase", "MicroStrategy", "Palantir_Technologies",
             "Apple_Inc.", "Microsoft", "Nvidia", "Meta_Platforms", "Tesla,_Inc.", "Amazon_(company)", "Alphabet_Inc.",
             "AMD", "Broadcom", "Oracle_Corporation", "Netflix"]
    rows = []
    for p in pages:
        url = (f"https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
               f"{requests.utils.quote(p, safe='')}/daily/20231001/{date.today():%Y%m%d}")
        for attempt in range(6):
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code != 429:
                break
            time.sleep(5 * (attempt + 1))
        if r.ok:
            rows += [{"page": p, "date": f"{i['timestamp'][:4]}-{i['timestamp'][4:6]}-{i['timestamp'][6:8]}", "views": i["views"]}
                     for i in r.json().get("items", [])]
        else:
            LOG["signals"].setdefault("wiki_errors", []).append(f"{p}: {r.status_code}")
        time.sleep(1.0)
    save("wikipedia_daily", pd.DataFrame(rows))


def kp():
    r = requests.get("https://kp.gfz-potsdam.de/app/files/Kp_ap_Ap_SN_F107_since_1932.txt", headers=UA, timeout=120)
    r.raise_for_status()
    rows = []
    for line in r.text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        f = line.split()
        if int(f[0]) >= 2023:
            rows.append({"date": f"{f[0]}-{int(f[1]):02d}-{int(f[2]):02d}", "kp_max": max(float(x) for x in f[7:15]),
                         "ap": float(f[23]), "sunspots": float(f[24])})
    save("geomagnetic_daily", pd.DataFrame(rows))


def nyc_weather():
    end = (date.today() - timedelta(days=3)).isoformat()
    r = requests.get("https://archive-api.open-meteo.com/v1/archive", timeout=120, headers=UA, params={
        "latitude": 40.71, "longitude": -74.01, "start_date": "2023-10-01", "end_date": end, "timezone": "America/New_York",
        "hourly": "cloud_cover,sunshine_duration"})
    r.raise_for_status()
    h = pd.DataFrame(r.json()["hourly"])
    h["time"] = pd.to_datetime(h["time"])
    morning = h[(h["time"].dt.hour >= 6) & (h["time"].dt.hour < 10)]   # known before the 9:30 open
    d = morning.groupby(morning["time"].dt.date).agg(cloud_6to10=("cloud_cover", "mean"), sun_6to10_s=("sunshine_duration", "sum"))
    a = requests.get("https://air-quality-api.open-meteo.com/v1/air-quality", timeout=120, headers=UA, params={
        "latitude": 40.71, "longitude": -74.01, "start_date": "2023-10-01", "end_date": end, "timezone": "America/New_York",
        "hourly": "pm2_5,us_aqi"})
    if a.ok:
        q = pd.DataFrame(a.json()["hourly"])
        q["time"] = pd.to_datetime(q["time"])
        q = q[(q["time"].dt.hour >= 0) & (q["time"].dt.hour < 9)]
        d = d.join(q.groupby(q["time"].dt.date).agg(pm25_0to9=("pm2_5", "mean"), aqi_0to9=("us_aqi", "max")))
    save("nyc_weather_daily", d.rename_axis("date").reset_index())


def quakes():
    r = requests.get("https://earthquake.usgs.gov/fdsnws/event/1/query", timeout=120, headers=UA, params={
        "format": "csv", "starttime": "2023-10-01", "minmagnitude": 6.5})
    r.raise_for_status()
    q = pd.read_csv(io.StringIO(r.text))
    save("earthquakes_m65", q[["time", "latitude", "longitude", "mag", "place"]])


def hackernews():
    terms = {"quantum": "quantum", "encryption": "encryption", "breach": "breach", "hack": "hacked", "outage": "outage",
             "layoffs": "layoffs", "ai_model": "model release", "openai": "OpenAI", "anthropic": "Anthropic",
             "nuclear": "nuclear", "bitcoin": "bitcoin", "spacex": "SpaceX"}
    rows = []
    weeks = pd.date_range("2023-10-02", date.today(), freq="W-MON")
    for a, b in zip(weeks[:-1], weeks[1:]):
        row = {"week_start": a.strftime("%Y-%m-%d")}
        for k, t in terms.items():
            r = requests.get("https://hn.algolia.com/api/v1/search", timeout=60, headers=UA, params={
                "query": t, "tags": "story", "hitsPerPage": 0,
                "numericFilters": f"created_at_i>={int(a.timestamp())},created_at_i<{int(b.timestamp())},points>=50"})
            row[k] = r.json().get("nbHits") if r.ok else None
            time.sleep(0.1)
        rows.append(row)
    save("hackernews_weekly", pd.DataFrame(rows))


def flu():
    r = requests.get("https://api.delphi.cmu.edu/epidata/fluview/", timeout=120, headers=UA,
                     params={"regions": "nat", "epiweeks": "202340-202652"})
    r.raise_for_status()
    e = r.json().get("epidata") or []
    save("flu_weekly", pd.DataFrame([{"epiweek": x["epiweek"], "release_date": x.get("release_date"), "wili": x.get("wili")} for x in e]))


def tsa():
    frames = []
    for y in (2024, 2025, 2026):
        for url in (f"https://www.tsa.gov/travel/passenger-volumes/{y}", "https://www.tsa.gov/travel/passenger-volumes"):
            r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            if r.ok and "<table" in r.text:
                t = pd.read_html(io.StringIO(r.text))[0]
                t.columns = ["date", "travellers"] + list(t.columns[2:])
                frames.append(t[["date", "travellers"]])
    if not frames:
        raise RuntimeError("no TSA tables")
    d = pd.concat(frames)
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    d = d.dropna().drop_duplicates("date").sort_values("date")
    save("tsa_daily", d.assign(date=d["date"].dt.strftime("%Y-%m-%d")))


def hedonometer():
    r = requests.get("https://hedonometer.org/api/v1/happiness/", timeout=120, headers=UA,
                     params={"format": "json", "timeseries__title": "en_all", "date__gte": "2023-10-01", "limit": 2000})
    r.raise_for_status()
    save("hedonometer_daily", pd.DataFrame([{"date": o["date"], "happiness": float(o["happiness"])} for o in r.json()["objects"]]))


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else "all"
    if only in ("all", "signals"):
        for f in (wiki, kp, nyc_weather, quakes, hackernews, flu, tsa, hedonometer):
            try:
                f()
            except Exception as exc:
                LOG["signals"][f.__name__] = {"error": repr(exc)[:300]}
            print(f.__name__, LOG["signals"].get(f.__name__) or LOG["signals"].get(f"{f.__name__}_daily"), flush=True)
    if only in ("all", "options"):
        s = alpaca()
        for sym in NAMES:
            try:
                LOG["options"][sym] = options_for(s, sym)
            except Exception as exc:
                LOG["options"][sym] = {"error": repr(exc)[:300]}
            print(sym, LOG["options"][sym], flush=True)
    SIG.mkdir(parents=True, exist_ok=True)
    (SIG / f"fetch_log_{only}.json").write_text(json.dumps({"end": END, **LOG}, indent=1))


if __name__ == "__main__":
    main()
