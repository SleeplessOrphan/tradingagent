"""Task 40: insider purchases (SEC Form 4) loaded by filing date.

Expected module: research/insider_buys.py with
  load(path, tickers=None) -> pandas DataFrame   (path = folder of the three .tsv files, or a quarter .zip)
  known_by(table, day)     -> rows whose filing_date <= day
Columns: ticker, trade_date, filing_date, role, shares, value (all lower-case).
Also: python -m research.insider_buys writes research/results/insider_buys.csv and .md (function main()).
The sample is built here in SEC file format (tab separated, dates like 05-JAN-2024).
"""
from __future__ import annotations

import datetime
import inspect
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from agent.config import TRAIN_UNIVERSE
from research import insider_buys as ib

SUB = ["ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME",
       "ISSUERTRADINGSYMBOL"]
OWN = ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]
TRN = ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE",
       "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"]


def _tsv(cols, rows):
    return "\n".join(["\t".join(cols)] + ["\t".join(r) for r in rows]) + "\n"


def _files():
    sub = _tsv(SUB, [
        ["A1", "05-JAN-2024", "03-JAN-2024", "4", "1", "Apple", "AAPL"],    # buy, filed in 2 days, officer
        ["A2", "10-JAN-2024", "09-JAN-2024", "4", "2", "Micro", "MSFT"],    # sale -> ignore
        ["A3", "15-FEB-2024", "16-JAN-2024", "4", "3", "Nvidia", "NVDA"],   # buy filed 30 days late, director
        ["A4", "20-JAN-2024", "18-JAN-2024", "4", "4", "Unknown", "ZZZZ"],  # buy, not in universe
        ["A5", "22-JAN-2024", "20-JAN-2024", "4", "5", "Tesla", "TSLA"],    # option exercise M -> ignore
        ["A6", "25-JAN-2024", "24-JAN-2024", "4", "6", "Amazon", "AMZN"],   # buy, 10% owner
    ])
    own = _tsv(OWN, [
        ["A1", "11", "Ann", "Officer", "CFO"],
        ["A2", "12", "Bob", "Director", ""],
        ["A3", "13", "Cy", "Director", ""],
        ["A4", "14", "Di", "Director", ""],
        ["A5", "15", "Ed", "Officer", "CEO"],
        ["A6", "16", "Fay", "TenPercentOwner", ""],
    ])
    trn = _tsv(TRN, [
        ["A1", "1", "Common", "03-JAN-2024", "P", "100", "10.50", "A"],
        ["A2", "1", "Common", "09-JAN-2024", "S", "500", "20", "D"],
        ["A3", "1", "Common", "16-JAN-2024", "P", "200", "5", "A"],
        ["A4", "1", "Common", "18-JAN-2024", "P", "50", "2", "A"],
        ["A5", "1", "Common", "20-JAN-2024", "M", "300", "1", "A"],
        ["A6", "1", "Common", "24-JAN-2024", "P", "1000", "3.25", "A"],
    ])
    return {"SUBMISSION.tsv": sub, "REPORTINGOWNER.tsv": own, "NONDERIV_TRANS.tsv": trn}


def _write(folder, files):
    for n, t in files.items():
        (folder / n).write_text(t)
    return folder


@pytest.fixture
def folder(tmp_path):
    return _write(tmp_path, _files())


@pytest.fixture
def table(folder):
    return ib.load(folder)


def test_one_row_per_purchase_no_sales_or_exercises(table):
    assert set(table["ticker"]) == {"AAPL", "NVDA", "ZZZZ", "AMZN"}
    assert len(table) == 4


def test_columns_present(table):
    for c in ("ticker", "trade_date", "filing_date", "role", "shares", "value"):
        assert c in table.columns


def test_dates_and_values(folder):
    t = ib.load(folder, tickers=["AAPL", "NVDA", "AMZN"]).set_index("ticker")
    assert len(t) == 3
    assert pd.Timestamp(t.loc["AAPL", "trade_date"]) == pd.Timestamp("2024-01-03")
    assert pd.Timestamp(t.loc["AAPL", "filing_date"]) == pd.Timestamp("2024-01-05")
    assert pd.Timestamp(t.loc["NVDA", "trade_date"]) == pd.Timestamp("2024-01-16")
    assert pd.Timestamp(t.loc["NVDA", "filing_date"]) == pd.Timestamp("2024-02-15")
    assert t.loc["AAPL", "shares"] == 100
    assert t.loc["AAPL", "value"] == pytest.approx(1050.0)
    assert t.loc["NVDA", "value"] == pytest.approx(1000.0)
    assert t.loc["AMZN", "value"] == pytest.approx(3250.0)


def test_roles(folder):
    t = ib.load(folder, tickers=["AAPL", "NVDA", "AMZN"]).set_index("ticker")
    assert "officer" in str(t.loc["AAPL", "role"]).lower()
    assert "director" in str(t.loc["NVDA", "role"]).lower()
    r = str(t.loc["AMZN", "role"]).lower()
    assert "10" in r or "ten" in r


def test_ticker_filter(folder):
    assert list(ib.load(folder, tickers=["AAPL"])["ticker"]) == ["AAPL"]
    assert len(ib.load(folder, tickers=[])) == 0
    assert list(ib.load(folder, tickers=["aapl"])["ticker"]) == ["AAPL"]


def test_zip_equals_folder(folder, tmp_path_factory):
    z = tmp_path_factory.mktemp("z") / "2024q1_form345.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for n, txt in _files().items():
            zf.writestr(n, txt)
    a = ib.load(folder).sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    b = ib.load(z).sort_values(["ticker", "trade_date"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_known_by_hides_late_filed_row(table):
    got = ib.known_by(table, "2024-02-14")
    assert "NVDA" not in set(got["ticker"])  # traded 16 Jan, public only 15 Feb
    assert "AAPL" in set(got["ticker"])
    assert "NVDA" in set(ib.known_by(table, "2024-02-15")["ticker"])  # filing day itself counts


def test_known_by_never_before_filing_date(table):
    for d in pd.date_range("2023-12-01", "2024-03-01"):
        got = ib.known_by(table, d)
        assert (pd.to_datetime(got["filing_date"]) <= d).all()


def test_known_by_boundaries_and_types(table):
    assert len(ib.known_by(table, "2024-01-04")) == 0
    assert list(ib.known_by(table, pd.Timestamp("2024-01-05"))["ticker"]) == ["AAPL"]
    assert list(ib.known_by(table, datetime.date(2024, 1, 5))["ticker"]) == ["AAPL"]
    assert len(ib.known_by(table, "2030-01-01")) == len(table)


def test_known_by_empty_table_and_no_mutation(table):
    before = table.copy()
    ib.known_by(table, "2024-01-05")
    pd.testing.assert_frame_equal(table, before)
    assert len(ib.known_by(table.iloc[0:0], "2024-01-05")) == 0


def test_empty_quarter(tmp_path):
    for n, cols in (("SUBMISSION.tsv", SUB), ("REPORTINGOWNER.tsv", OWN), ("NONDERIV_TRANS.tsv", TRN)):
        (tmp_path / n).write_text(_tsv(cols, []))
    t = ib.load(tmp_path)
    assert len(t) == 0 and "filing_date" in t.columns


def test_duplicate_rows_not_double_counted(tmp_path):
    f = _files()
    lines = f["NONDERIV_TRANS.tsv"].splitlines()
    f["NONDERIV_TRANS.tsv"] = "\n".join(lines + [lines[1]]) + "\n"  # exact duplicate of the AAPL line
    assert len(ib.load(_write(tmp_path, f), tickers=["AAPL"])) == 1


def test_two_owners_one_trade_is_one_row(tmp_path):
    f = _files()
    f["REPORTINGOWNER.tsv"] += "\t".join(["A1", "99", "Gus", "Director", ""]) + "\n"
    assert len(ib.load(_write(tmp_path, f), tickers=["AAPL"])) == 1


def test_non_form4_and_missing_symbol_ignored(tmp_path):
    f = _files()
    f["SUBMISSION.tsv"] += "\t".join(["A7", "26-JAN-2024", "25-JAN-2024", "3", "7", "X", "AAPL"]) + "\n"
    f["SUBMISSION.tsv"] += "\t".join(["A8", "26-JAN-2024", "25-JAN-2024", "4", "8", "Y", ""]) + "\n"
    f["NONDERIV_TRANS.tsv"] += "\t".join(["A7", "1", "Common", "25-JAN-2024", "P", "1", "1", "A"]) + "\n"
    f["NONDERIV_TRANS.tsv"] += "\t".join(["A8", "1", "Common", "25-JAN-2024", "P", "1", "1", "A"]) + "\n"
    f["REPORTINGOWNER.tsv"] += "A7\t1\tH\tDirector\t\nA8\t1\tI\tDirector\t\n"
    t = ib.load(_write(tmp_path, f))
    assert len(t) == 4 and "" not in set(t["ticker"])
    assert len(ib.load(tmp_path, tickers=["AAPL"])) == 1


def test_missing_price_does_not_crash(tmp_path):
    f = _files()
    f["NONDERIV_TRANS.tsv"] = f["NONDERIV_TRANS.tsv"].replace("100\t10.50", "100\t")
    t = ib.load(_write(tmp_path, f), tickers=["AAPL"])
    assert len(t) == 1 and t["shares"].iloc[0] == 100


def test_committed_sample_matches_task():
    d = Path(__file__).parent / "fixtures" / "issue_40" / "insider_sample"
    for n in _files():
        assert (d / n).exists(), n
    t = ib.load(d)
    assert len(t) >= 2
    td = pd.to_datetime(t["trade_date"])
    fd = pd.to_datetime(t["filing_date"])
    assert ((fd - td).dt.days >= 30).any()  # the late-filed purchase
    assert (fd >= td).all()
    trn = pd.read_csv(d / "NONDERIV_TRANS.tsv", sep="\t", dtype=str)
    assert "P" in set(trn["TRANS_CODE"]) and "S" in set(trn["TRANS_CODE"])  # a sale is present, ignored
    assert len(t) <= int((trn["TRANS_CODE"] == "P").sum())
    assert len(ib.known_by(t, fd.min() - pd.Timedelta(days=1))) == 0


def test_saved_table_only_universe_tickers():
    p = Path(ib.__file__).parent / "results" / "insider_buys.csv"
    if p.exists():  # written by the later research run
        assert set(pd.read_csv(p)["ticker"]) <= set(TRAIN_UNIVERSE)


def test_main_exists_and_polite_user_agent():
    assert callable(getattr(ib, "main", None))
    src = inspect.getsource(ib)
    assert "User-Agent" in src
    assert "@" not in src.split("User-Agent")[1].split("\n")[0]  # no email in the header line
    assert "sleep" in src
    assert "TRAIN_UNIVERSE" in src
    assert "insider_buys.csv" in src and "insider_buys.md" in src
