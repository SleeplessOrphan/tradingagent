import json

from agent.dashboard import magic8, magic8_periods
from research.magic8 import add, read_curve

ST = [{"id": "A", "name": "Stretch A", "from": "2024-01-03", "to": "2024-01-05"}]
DAYS = ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05", "2024-01-08"]


def _c(vals):
    return [[d, v] for d, v in zip(DAYS, vals)]


def test_periods_split_at_stretches():
    p = magic8_periods(DAYS, ST)
    assert [(x["name"], x["kind"], x["from"], x["to"]) for x in p] == [
        ("Before A", "normal", "2024-01-02", "2024-01-03"),
        ("Stretch A", "stretch", "2024-01-04", "2024-01-05"),
        ("After A", "normal", "2024-01-08", "2024-01-08")]


def test_magic8_lines_returns_and_best_no_brakes(tmp_path):
    f = tmp_path / "m.json"
    f.write_text(json.dumps({"stretches": ST, "candidates": [{"id": "x", "name": "v11 + x", "curve": _c([100, 110, 121, 121, 133.1])}]}))
    five = [{"id": "v10", "name": "v10 at 5% per trade, no brakes", "real": True, "curve": _c([100, 100, 100, 100, 150])},
            {"id": "v9", "name": "v9 at 5%", "real": True, "curve": _c([100, 100, 100, 100, 120])},
            {"id": "v6", "name": "v6 at 5%", "real": False, "curve": _c([100, 100, 100, 100, 900])}]
    m = magic8(_c([100, 110, 99, 88, 96.8]), "v11", _c([100, 101, 102, 103, 104]), five, "2024-01-02", path=f)
    ids = [x["id"] for x in m["lines"]]
    assert ids == ["champ", "nobrakes", "spy", "m8_x"]
    assert m["lines"][1]["short"] == "v10 at 5%"          # best real one; the estimated v6 is never picked
    champ, cand = m["lines"][0]["returns"], m["lines"][3]["returns"]
    assert round(champ["p1"], 4) == -0.2 and round(cand["p1"], 4) == 0.1
    assert round(cand["whole"], 3) == 0.331 and round(champ["rest"], 3) == 0.21


def test_no_candidates_hides_section(tmp_path):
    assert magic8(_c([1, 2, 3, 4, 5]), "v11", [], [], "2024-01-02", path=tmp_path / "none.json") == {}


def test_add_replaces_by_id(tmp_path):
    csv = tmp_path / "c.csv"
    csv.write_text("date,0\n2024-01-02,100000\n2024-01-03,101000.5\n")
    d = add({"stretches": [], "candidates": [{"id": "a"}, {"id": "b"}]}, {"id": "a", "curve": read_curve(csv)})
    assert [c["id"] for c in d["candidates"]] == ["b", "a"] and d["candidates"][1]["curve"][1] == ["2024-01-03", 101000.5]
