import json

from agent.switcher import build, build_data
from research.switcher import add, ideas_end, read_curve

DAYS = ["2023-12-29", "2024-01-02", "2024-01-03", "2024-01-04"]


def _c(vals):
    return [[d, v] for d, v in zip(DAYS, vals)]


def _setup(tmp_path, champ="v14"):
    scores = tmp_path / "scores"
    (scores / "champion_backtest").mkdir(parents=True)
    (scores / "champion.json").write_text(json.dumps({"champion": champ}))
    (scores / "champion_backtest" / "equity.csv").write_text("date,equity\n2024-01-02,50\n2024-01-03,55\n2024-01-04,60\n")
    (scores / "champion_backtest" / "benchmark.csv").write_text(
        "date,spy_buy_and_hold,cash\n2024-01-02,100,100\n2024-01-03,101,100\n2024-01-04,102,100\n")
    data = tmp_path / "switcher.json"
    data.write_text(json.dumps({"from": "2024-01-02", "ideas_end": "2024-01-04", "books": [
        {"id": "v14", "kind": "version", "name": "v14", "short": "v14", "curve": _c([1, 100, 90, 95])},
        {"id": "c62", "kind": "idea", "name": "#62", "short": "#62", "curve": _c([1, 100, 110, 121])}]}))
    return scores, data


def test_books_restart_at_100k_and_champion_is_fresh(tmp_path):
    scores, data = _setup(tmp_path)
    d = build_data(score_dir=scores, data_path=data)
    books = {b["id"]: b for b in d["books"]}
    assert books["v14"]["champion"] is True
    assert books["v14"]["curve"] == [["2024-01-02", 100000.0], ["2024-01-03", 110000.0], ["2024-01-04", 120000.0]]
    assert books["c62"]["curve"][0] == ["2024-01-02", 100000.0] and books["c62"]["champion"] is False
    assert d["spy"][-1] == ["2024-01-04", 102000.0]


def test_champion_without_saved_book_is_added(tmp_path):
    scores, data = _setup(tmp_path, champ="v15")
    d = build_data(score_dir=scores, data_path=data)
    assert d["books"][0]["id"] == "v15" and d["books"][0]["champion"]


def test_page_embeds_data(tmp_path):
    scores, data = _setup(tmp_path)
    out = build(tmp_path / "docs", score_dir=scores, data_path=data)
    html = out.read_text()
    assert "/*__DATA__*/null" not in html and '"id":"c62"' in html


def test_add_replaces_and_ideas_end(tmp_path):
    f = tmp_path / "c.csv"
    f.write_text("date,value\n2024-01-02,100000\n2024-01-03,101000\n")
    d = add({"books": [{"id": "x", "kind": "idea", "curve": [["2024-01-05", 1]]}]},
            {"id": "x", "kind": "idea", "curve": read_curve(f)})
    assert len(d["books"]) == 1 and d["books"][0]["curve"][-1] == ["2024-01-03", 101000.0]
    assert ideas_end(d) == "2024-01-03"


def test_saved_file_has_no_option_prices():
    from research.switcher import FILE
    d = json.loads(FILE.read_text())
    for b in d["books"]:
        assert set(b) <= {"id", "kind", "name", "short", "description", "source", "trades", "real_share", "curve"}
        assert all(len(p) == 2 for p in b["curve"])
