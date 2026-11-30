import json

from research import scoreboard

D = ["2023-12-28", "2023-12-29", "2024-01-02"]


def _v(vid, r):
    return {"id": vid, "name": vid, "starts": [
        {"start": d, "planned_start": d, "return": x, "spy_return": 0.10, "real_share": 1.0, "error": None}
        for d, x in zip(D, r)]}


def test_summary_names_highest_ratio_not_closest_to_target(tmp_path):
    # v9 = 1.9x, v10 = 2.6x. v10 did best; it must be named.
    res = [_v("v9", [0.19] * 3), _v("v10", [0.26] * 3)]
    (tmp_path / "i.json").write_text(json.dumps({"results": res}))
    (tmp_path / "c.json").write_text(json.dumps({"champion": "v9"}))
    (tmp_path / "w.json").write_text(json.dumps({"results": res}))
    scoreboard.main(["--input", str(tmp_path / "i.json"), "--champion", str(tmp_path / "c.json"),
                     "--wide", str(tmp_path / "w.json"), "--out-md", str(tmp_path / "s.md"),
                     "--out-json", str(tmp_path / "s.json")])
    summary = (tmp_path / "s.md").read_text().split("\n\n")[1]
    assert "v10 did best" in summary
