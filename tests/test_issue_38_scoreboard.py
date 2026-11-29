"""Task 38: plain-English scoreboard. Expected module: research/scoreboard.py

Assumed interface (see .pipeline/questions.md):
    build(results_path, champion_path, out_md, out_json) -> dict   (writes both files, returns the JSON content)
    main(argv=None) -> int, flags --input --champion --out-md --out-json; missing input -> message, no crash
    scoreboard.json: {"rows": [{"id","avg_return","spy_return","ratio","gap_to_target","worst_dip","real_share",
                                "label","starts","beat_champion"}]}
"""
import json
import re

import pytest

from research import scoreboard  # noqa: F401  (module under test)

STARTS = ["2024-01-02", "2024-01-04", "2024-01-09", "2024-01-17", "2024-01-24"]


def _start(d, ret, spy=0.10, dip=-0.05, trades=10, share=1.0, error=None):
    return {"start": d, "planned_start": d, "end": "2024-12-31", "return": ret, "spy_return": spy,
            "worst_dip": dip, "trades": trades, "real_share": share, "error": error}


def _version(vid, rets, spy=0.10, dips=None, shares=None, name=None):
    dips = dips or [-0.05] * 5
    shares = shares or [1.0] * 5
    return {"id": vid, "name": name or f"Version {vid}",
            "starts": [_start(d, r, spy, dp, 10, sh) for d, r, dp, sh in zip(STARTS, rets, dips, shares)]}


def _files(tmp_path, results, champion="v9"):
    inp = tmp_path / "multi_start.json"
    inp.write_text(json.dumps({"generated_at": "2026-11-29T00:00:00+00:00", "source": "auto", "years": 2.9,
                               "start_dates": STARTS, "results": results}))
    ch = tmp_path / "champion.json"
    ch.write_text(json.dumps({"champion": champion, "model": "x"}))
    return inp, ch, tmp_path / "scoreboard.md", tmp_path / "scoreboard.json"


def _build(tmp_path, results, champion="v9"):
    inp, ch, md, js = _files(tmp_path, results, champion)
    scoreboard.build(inp, ch, md, js)
    data = json.loads(js.read_text())
    return {r["id"]: r for r in data["rows"]}, md.read_text(), data


SAMPLE = [
    _version("v9", [0.30, 0.20, 0.25, 0.20, 0.20]),                                  # champion, avg 0.23
    _version("v10", [0.35, 0.10, 0.30, 0.05, 0.10], shares=[1, 1, 1, 1, 0.89],      # avg 0.18, one start <90%
             dips=[-0.05, -0.20, -0.07, -0.03, -0.04]),
    _version("v5", [0.10, 0.05, 0.05, 0.10, 0.05], shares=[0.90, 0.95, 1, 1, 0.9]),  # boundary 0.90 is real
]


def test_row_numbers(tmp_path):
    rows, _, _ = _build(tmp_path, SAMPLE)
    assert set(rows) == {"v9", "v10", "v5"}
    r = rows["v9"]
    assert r["avg_return"] == pytest.approx(0.23)
    assert r["spy_return"] == pytest.approx(0.10)
    assert r["ratio"] == pytest.approx(2.3)
    assert abs(r["gap_to_target"]) == pytest.approx(0.3)
    assert rows["v10"]["worst_dip"] == pytest.approx(-0.20)
    assert rows["v10"]["ratio"] == pytest.approx(1.8)
    assert rows["v10"]["gap_to_target"] == pytest.approx(0.2)  # 0.2 short of 2x
    assert rows["v5"]["gap_to_target"] == pytest.approx(1.25)


def test_spy_is_average_over_same_days(tmp_path):
    res = [{"id": "v9", "name": "n", "starts": [_start(d, 0.2, spy=s) for d, s in zip(STARTS, [0.1, 0.2, 0.3, 0.1, 0.3])]}]
    rows, _, _ = _build(tmp_path, res)
    assert rows["v9"]["spy_return"] == pytest.approx(0.2)
    assert rows["v9"]["ratio"] == pytest.approx(1.0)


def test_real_label_90_rule(tmp_path):
    rows, _, _ = _build(tmp_path, SAMPLE)
    assert rows["v9"]["label"] == "real"
    assert rows["v5"]["label"] == "real"          # exactly 90% counts
    assert rows["v10"]["label"] == "estimated"    # 89% on one start date, even though the average is above 90%
    assert rows["v10"]["real_share"] > 0.9


def test_share_of_real_trades_reported(tmp_path):
    rows, _, _ = _build(tmp_path, SAMPLE)
    assert rows["v9"]["real_share"] == pytest.approx(1.0)
    assert rows["v10"]["real_share"] == pytest.approx((4 + 0.89) / 5)


def test_missing_real_share_is_estimated(tmp_path):
    res = [_version("v9", [0.2] * 5, shares=[1, 1, None, 1, 1])]
    rows, _, _ = _build(tmp_path, res)
    assert rows["v9"]["label"] == "estimated"


def test_start_results_listed(tmp_path):
    rows, md, _ = _build(tmp_path, SAMPLE)
    assert len(rows["v10"]["starts"]) == 5
    vals = [s["return"] if isinstance(s, dict) else s for s in rows["v10"]["starts"]]
    assert vals == pytest.approx([0.35, 0.10, 0.30, 0.05, 0.10])
    assert "35.0%" in md or "35%" in md


def test_beat_champion_count(tmp_path):
    rows, md, _ = _build(tmp_path, SAMPLE)
    assert rows["v10"]["beat_champion"] == 2   # starts 1 and 3 only (0.35>0.30, 0.30>0.25)
    assert rows["v5"]["beat_champion"] == 0
    assert rows["v9"]["beat_champion"] == 0    # cannot beat itself; a tie is not a win
    assert "2 of 5" in md


def test_champion_read_from_file(tmp_path):
    rows, _, _ = _build(tmp_path, SAMPLE, champion="v10")
    # v9 vs v10: .30>.35 no, .20>.10 yes, .25>.30 no, .20>.05 yes, .20>.10 yes
    assert rows["v9"]["beat_champion"] == 3
    assert rows["v10"]["beat_champion"] == 0


def test_failed_start_does_not_crash_or_win(tmp_path):
    res = [_version("v9", [0.2] * 5), _version("v10", [0.9] * 5)]
    res[1]["starts"][0] = _start(STARTS[0], None, spy=None, dip=None, trades=None, share=None,
                                 error="The replay from 2024-01-02 failed: boom")
    rows, md, _ = _build(tmp_path, res)
    assert rows["v10"]["beat_champion"] == 4
    assert rows["v10"]["label"] == "estimated"
    assert "Traceback" not in md


def test_single_version_and_champion_absent(tmp_path):
    rows, md, _ = _build(tmp_path, [_version("v5", [0.1] * 5)], champion="v9")
    assert set(rows) == {"v5"}
    assert md.strip()


def test_empty_results_no_crash(tmp_path):
    inp, ch, md, js = _files(tmp_path, [])
    scoreboard.build(inp, ch, md, js)
    assert json.loads(js.read_text())["rows"] == []
    assert md.read_text().strip()


def test_markdown_structure(tmp_path):
    _, md, _ = _build(tmp_path, SAMPLE)
    assert not md.strip().splitlines()[0].startswith("|")
    # opening summary: before the table, exactly two sentences, names the closest version
    head = md[: md.index("|")]
    body = re.sub(r"^#.*$", "", head, flags=re.M).strip()
    summary = body.split("\n\n")[0].strip()
    assert len(re.findall(r"[.!?](?:\s|$)", summary)) == 2
    assert "v9" in summary                          # v9 is closest to 2x
    assert "S&P" in summary
    assert "---" in md                              # a table
    for vid in ("v9", "v10", "v5"):
        assert vid in md
    assert "real" in md and "estimated" in md
    # explanation list after the table
    tail = md[md.rindex("|"):].lower()
    assert "what the columns mean" in tail
    for word in ("return", "ratio", "worst dip", "real"):
        assert word in tail


def test_closest_version_is_by_distance_to_2x(tmp_path):
    # v7 overshoots 2x by a little; v8 is far below. Closest is v7.
    res = [_version("v7", [0.21] * 5), _version("v8", [0.05] * 5), _version("v9", [0.1] * 5)]
    _, md, _ = _build(tmp_path, res)
    summary = md[: md.index("|")]
    assert "v7" in summary


def test_main_missing_input_is_polite(tmp_path, capsys):
    ch = tmp_path / "champion.json"
    ch.write_text(json.dumps({"champion": "v9"}))
    rc = scoreboard.main(["--input", str(tmp_path / "nope.json"), "--champion", str(ch),
                          "--out-md", str(tmp_path / "s.md"), "--out-json", str(tmp_path / "s.json")])
    out = capsys.readouterr()
    text = out.out + out.err
    assert text.strip() and "Traceback" not in text
    assert "multi_start" in text
    assert rc in (0, 1)


def test_main_builds_both_files(tmp_path):
    inp, ch, md, js = _files(tmp_path, SAMPLE)
    assert scoreboard.main(["--input", str(inp), "--champion", str(ch), "--out-md", str(md), "--out-json", str(js)]) == 0
    assert md.exists() and js.exists()
    assert len(json.loads(js.read_text())["rows"]) == 3


def test_default_paths():
    from agent.config import ROOT
    assert scoreboard.INPUT == ROOT / "research" / "results" / "multi_start.json"
    assert scoreboard.OUT_MD == ROOT / "research" / "results" / "scoreboard.md"
    assert scoreboard.OUT_JSON == ROOT / "research" / "results" / "scoreboard.json"
