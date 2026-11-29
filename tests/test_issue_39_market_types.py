"""Task 39: labelled smooth / flat / jumpy quarters. Expected module: research/market_types.py

Assumed interface (see .pipeline/questions.md):
    build(score_dir, out_md, out_json) -> dict   (writes both files, returns the JSON content)
    JSON: {"rule": {"jumpy_vol","jumpy_dip","flat_move"},
           "quarters": [{"quarter": "2024Q1", "kind", "spy_pct", "spy_vol", "spy_dip"}],
           "left_out": <int, estimated lines left out>,
           "tables": {"smooth"|"flat"|"jumpy": [{"id","name","quarters_played","quarters_won","change","spy"}]}}
    The S&P reference row has id "spy" and spy == True.
"""
import json
import re

import numpy as np
import pandas as pd

from agent import quarter_blocks as qb
from research import market_types as mt  # noqa: F401  (module under test)

DAYS = pd.bdate_range("2023-12-01", "2024-09-30")


def _spy():
    n = len(DAYS)
    spy = np.zeros(n)
    q1 = (DAYS >= "2024-01-01") & (DAYS < "2024-04-01")
    q2 = (DAYS >= "2024-04-01") & (DAYS < "2024-07-01")
    q3 = DAYS >= "2024-07-01"
    pre = DAYS < "2024-01-01"
    spy[pre] = 100000.0
    spy[q1] = 100000 * (1.0008) ** np.arange(1, q1.sum() + 1)           # calm climb: smooth
    spy[q2] = spy[q1][-1] * (1 + 0.025 * np.sin(np.arange(q2.sum())))    # wild: jumpy
    spy[q3] = spy[q2][-1] * (1 + 0.0001 * np.sin(np.arange(q3.sum()) / 5))  # barely moves: flat
    return spy


def _curve(vals):
    out = []
    for d in DAYS:
        v = vals[0] if d < pd.Timestamp("2024-01-01") else vals[1] if d < pd.Timestamp("2024-04-01") \
            else vals[2] if d < pd.Timestamp("2024-07-01") else vals[3]
        out.append([d.strftime("%Y-%m-%d"), v])
    return out


def _scores(d, with_estimated=True):
    (d / "champion_backtest").mkdir(parents=True)
    pd.DataFrame({"date": DAYS, "spy_buy_and_hold": _spy(), "cash": 100000.0}).to_csv(
        d / "champion_backtest" / "benchmark.csv", index=False)
    (d / "versions_packv9_3y.json").write_text(json.dumps({"versions": [
        {"id": "vreal", "name": "Real line", "curve": _curve([100000, 110000, 105000, 115000])}]}))
    (d / "regimes_packv9_3y.json").write_text(json.dumps(
        {"pricing": {"option_prices": "real", "trades_real_priced": 40}, "results": []}))
    if with_estimated:
        (d / "versions_switch.json").write_text(json.dumps({"versions": [
            {"id": "vest", "name": "Guess line", "curve": _curve([100000, 120000, 130000, 150000])}]}))


def _build(tmp_path, **kw):
    d = tmp_path / "scores"
    _scores(d, **kw)
    md, js = tmp_path / "out" / "market_types.md", tmp_path / "out" / "market_types.json"
    data = mt.build(d, md, js)
    return data, md.read_text(), json.loads(js.read_text())


def test_every_quarter_labelled_with_measurements(tmp_path):
    data, md, js = _build(tmp_path)
    assert js == data
    kinds = {q["quarter"]: q["kind"] for q in data["quarters"]}
    assert kinds == {"2024Q1": "smooth", "2024Q2": "jumpy", "2024Q3": "flat"}
    ref = {q["quarter"]: q for q in qb.build(tmp_path / "scores")["quarters"]}
    for q in data["quarters"]:
        for k in ("spy_pct", "spy_vol", "spy_dip"):
            assert q[k] == ref[q["quarter"]][k]
    assert data["quarters"][1]["spy_vol"] >= qb.JUMPY_VOL
    for q in ("2024Q1", "2024Q2", "2024Q3"):
        assert q in md
    for w in ("smooth", "flat", "jumpy"):
        assert w in md.lower()


def test_thresholds_reported_from_quarter_blocks(tmp_path):
    data, md, _ = _build(tmp_path)
    assert data["rule"] == {"jumpy_vol": qb.JUMPY_VOL, "jumpy_dip": qb.JUMPY_DIP, "flat_move": qb.FLAT_MOVE}
    for needle in ("15%", "8%", "3%"):
        assert needle in md


def test_tables_per_type_with_won_played_and_change(tmp_path):
    data, md, _ = _build(tmp_path)
    t = data["tables"]
    assert set(t) == {"smooth", "flat", "jumpy"}
    want = {"smooth": (1, 1, 10000.0), "jumpy": (0, 1, -5000.0), "flat": (1, 1, 10000.0)}
    for kind, (won, played, change) in want.items():
        rows = {r["id"]: r for r in t[kind]}
        assert set(rows) == {"vreal", "spy"}          # estimated line absent, S&P reference present
        r = rows["vreal"]
        assert (r["quarters_won"], r["quarters_played"]) == (won, played)
        assert abs(r["change"] - change) < 0.01
        assert r["name"] == "Real line" and not r.get("spy")
        assert rows["spy"]["spy"] is True
        assert rows["spy"]["quarters_played"] == 1
    ref = next(l for l in qb.build(tmp_path / "scores")["lines"] if l["spy"])
    for kind in want:
        spy_row = next(r for r in t[kind] if r["id"] == "spy")
        assert abs(spy_row["change"] - ref["by_kind"][kind]["change"]) < 0.01
        assert spy_row["quarters_won"] == ref["by_kind"][kind]["won"]


def test_estimated_lines_left_out_and_counted(tmp_path):
    data, md, _ = _build(tmp_path)
    assert data["left_out"] == 1
    assert "Guess line" not in md and "vest" not in md
    assert "Real line" in md and "vreal" in md          # every line labelled with its version name
    assert re.search(r"\b1\b[^\n]*(left out|estimated)|(left out|estimated)[^\n]*\b1\b", md, re.I)


def test_no_estimated_lines_means_zero_left_out(tmp_path):
    data, md, _ = _build(tmp_path, with_estimated=False)
    assert data["left_out"] == 0
    assert re.search(r"\b(0|no|none)\b[^\n]*(left out|estimated)|(left out|estimated)[^\n]*\b(0|no|none)\b", md, re.I)


def test_report_opens_with_two_sentence_summary(tmp_path):
    _, md, _ = _build(tmp_path)
    lines = md.splitlines()
    i = next(i for i, l in enumerate(lines) if l.strip() and not l.startswith("#"))
    summary = lines[i]
    assert not summary.startswith("|")
    assert len(re.findall(r"[.!?](?:\s|$)", summary)) == 2
    assert all(l.startswith("#") or not l.strip() for l in lines[:i])   # only the title precedes it


def test_nothing_before_2024_and_warmup_quarter_skipped(tmp_path):
    data, _, _ = _build(tmp_path)
    assert all(q["quarter"] >= "2024Q1" for q in data["quarters"])


def test_duplicate_version_id_in_two_files_counted_once(tmp_path):
    d = tmp_path / "scores"
    _scores(d)
    (d / "versions.json").write_text(json.dumps({"versions": [
        {"id": "vreal", "name": "Real line again", "curve": _curve([100000, 1, 1, 1])}]}))
    data = mt.build(d, tmp_path / "a.md", tmp_path / "a.json")
    rows = [r for r in data["tables"]["smooth"] if r["id"] == "vreal"]
    assert len(rows) == 1 and abs(rows[0]["change"] - 10000) < 0.01


def test_only_estimated_lines_leaves_just_the_sp500(tmp_path):
    d = tmp_path / "scores"
    _scores(d)
    (d / "regimes_packv9_3y.json").write_text(json.dumps({"results": []}))   # real line loses its real label
    data = mt.build(d, tmp_path / "a.md", tmp_path / "a.json")
    assert data["left_out"] == 2
    for rows in data["tables"].values():
        assert [r["id"] for r in rows] == ["spy"]


def test_missing_scores_folder_does_not_crash(tmp_path):
    (tmp_path / "empty").mkdir()
    data = mt.build(tmp_path / "empty", tmp_path / "a.md", tmp_path / "a.json")
    assert data["quarters"] == []
    assert (tmp_path / "a.md").exists() and (tmp_path / "a.json").exists()


def test_main_writes_files_with_flags(tmp_path):
    d = tmp_path / "scores"
    _scores(d)
    md, js = tmp_path / "m.md", tmp_path / "m.json"
    rc = mt.main(["--scores", str(d), "--out-md", str(md), "--out-json", str(js)])
    assert rc == 0 and md.exists() and json.loads(js.read_text())["left_out"] == 1


def test_default_output_paths():
    assert str(mt.OUT_MD).endswith("research/results/market_types.md")
    assert str(mt.OUT_JSON).endswith("research/results/market_types.json")
