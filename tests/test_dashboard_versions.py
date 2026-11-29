import json

from agent.dashboard import _version_lines


def _w(p, d):
    p.write_text(json.dumps(d))


def test_new_champion_line_comes_from_its_pack(tmp_path):
    real = {"option_prices": "real", "trades": 10, "trades_in_real_period": 10, "trades_real_priced": 10}
    _w(tmp_path / "versions.json", {"versions": [{"id": "v9", "name": "v9: x", "curve": [["2024-01-02", 1e5]]}]})
    _w(tmp_path / "regimes.json", {"base": "v7", "results": [{"id": "v9", "pricing": real}]})
    for n in (9, 10):
        _w(tmp_path / f"champion_v{n}.json", {"champion": f"v{n}", "change": "longer options"})
    _w(tmp_path / "versions_packv10_3y.json", {"versions": [{"id": "v10", "curve": [["2024-01-02", 1e5], ["2024-01-03", 1.01e5]]}]})
    _w(tmp_path / "regimes_packv10_3y.json", {"results": [{"id": "v10", "pricing": real}]})
    lines = {v["id"]: v for v in _version_lines(tmp_path)}
    assert set(lines) == {"v9", "v10"}
    assert lines["v10"]["real"] and lines["v10"]["name"] == "v10: longer options"


def test_pack_line_not_doubled_and_missing_pack_skipped(tmp_path):
    _w(tmp_path / "versions.json", {"versions": [{"id": "v9", "name": "v9: x", "curve": [["2024-01-02", 1e5]]}]})
    _w(tmp_path / "champion_v9.json", {"champion": "v9"})
    _w(tmp_path / "champion_v10.json", {"champion": "v10"})
    _w(tmp_path / "versions_packv9_3y.json", {"versions": [{"id": "v9", "curve": [["2024-01-02", 1e5]]}]})
    lines = _version_lines(tmp_path)
    assert [v["id"] for v in lines] == ["v9"] and lines[0]["real"] is False
