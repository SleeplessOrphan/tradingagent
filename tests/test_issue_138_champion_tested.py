"""Task 138: show which champion version each signal test was run against.

Expected modules: research/signal_test.py (compare) and research/signal_verdicts.py (main, page).

Assumed results-file fields (see .pipeline/questions.md), all top level in the JSON that compare writes:
    "champion_version"    e.g. "v14"  (the first item of signal_test.champion_file())
    "champion_model_key"  e.g. "c714_re_enable_spy_via_deflow_c" (the second item)
    "generated_at"        a non-empty ISO date-time string
The verdicts page gets a "Tested against" column in the verdict table.
"""
import json
import os
import re
from datetime import datetime

import pytest

from agent.overlays import Overlay
from research import signal_test as st
from research import signal_verdicts as sv
from research.multi_start import START_DATES

MARK = "older champion, worth re-running"


class SkipHalf(Overlay):
    def setup(self, strategy, data):
        super().setup(strategy, data)
        self.n = 0

    def adjust(self, i, day, fc):
        self.n += 1
        return None if self.n % 2 == 0 else fc


def test_compare_saves_champion_and_time(tmp_path):
    os.environ["AGENT_OPTION_PRICES"] = "model"
    out = tmp_path / "tiny.json"
    st.compare(SkipHalf, "tiny", source="synthetic", years=0.5, out=out)
    js = json.loads(out.read_text())
    vid, stem = st.champion_file()
    assert js["champion_version"] == vid
    assert js["champion_model_key"] == stem
    assert isinstance(js["generated_at"], str) and js["generated_at"].strip()
    datetime.fromisoformat(js["generated_at"].replace("Z", "+00:00"))
    # nothing else about the test changed
    assert len(js["rows"]) == 5 and js["name"] == "tiny"
    assert js["verdict"] in ("keep", "drop", "needs more data")


def _row(start, plain=0.10, sig=0.12):
    return {"start": start, "plain_return": plain, "signal_return": sig, "plain_real_share": 0.95,
            "signal_real_share": 0.95, "trades_changed": 10}


def _write(d, name, **extra):
    data = {"name": name, "verdict": "keep", "reason": "ok", "rows": [_row(s) for s in START_DATES]}
    data.update(extra)
    (d / f"{name}.json").write_text(json.dumps(data))
    (d / f"{name}.md").write_text("report\n")


def _page(d, tmp_path):
    out = tmp_path / "page" / "signal_verdicts.md"
    sv.main(["--results-dir", str(d), "--out", str(out)])
    return out.read_text(encoding="utf-8")


def _row_of(page, label_part):
    rows = [ln for ln in page.splitlines() if ln.startswith("|") and label_part in ln.lower() and "[report]" in ln]
    assert len(rows) == 1, rows
    return rows[0]


def _first_para(text):
    return next(p for p in re.split(r"\n\s*\n", text.strip()) if p.strip() and not p.startswith("#"))


def _current(d, name="alpha_now"):
    vid, stem = st.champion_file()
    _write(d, name, champion_version=vid, champion_model_key=stem, generated_at="2026-11-01T10:00:00+00:00")
    return vid


@pytest.fixture
def page(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    vid = _current(d)
    _write(d, "bravo_old", champion_version="v1", champion_model_key="old_model", generated_at="2026-01-01T10:00:00+00:00")
    _write(d, "charlie_none")
    return _page(d, tmp_path), vid


def test_column_header(page):
    text, _ = page
    header = next(ln for ln in text.splitlines() if ln.startswith("|") and "Verdict" in ln)
    assert "Tested against" in header


def test_current_champion_has_no_mark(page):
    text, vid = page
    row = _row_of(text, "alpha now")
    assert vid in row
    assert "older champion" not in row.lower()
    assert "not recorded" not in row.lower()


def test_older_champion_is_marked(page):
    text, _ = page
    row = _row_of(text, "bravo old")
    assert "v1" in row
    assert MARK in row


def test_missing_field_shows_not_recorded_and_mark(page):
    text, _ = page
    row = _row_of(text, "charlie none")
    assert "not recorded" in row
    assert MARK in row   # an unrecorded version cannot be known to be today's


def test_summary_counts_older_or_unrecorded(page):
    text, _ = page
    assert re.search(r"\b(2|two)\b[^.]*(older|not recorded|unrecorded)", _first_para(text), re.I)


def test_summary_zero_when_all_current(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    _current(d)
    text = _page(d, tmp_path)
    assert re.search(r"\b(0|none|no|zero)\b[^.]*(older|not recorded|unrecorded)", _first_para(text), re.I)
    assert MARK not in text


def test_summary_singular_count(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    _current(d)
    _write(d, "bravo_old", champion_version="v1", champion_model_key="old", generated_at="2026-01-01T10:00:00+00:00")
    text = _page(d, tmp_path)
    assert re.search(r"\b(1|one)\b[^.]*(older|not recorded|unrecorded)", _first_para(text), re.I)


def test_json_copy_carries_tested_against(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    _write(d, "charlie_none")
    _write(d, "bravo_old", champion_version="v1", champion_model_key="old", generated_at="x")
    _page(d, tmp_path)
    js = json.loads((tmp_path / "page" / "signal_verdicts.json").read_text())
    blob = {s["name"]: json.dumps(s) for s in js["signals"]}
    assert "v1" in blob["bravo_old"]
    assert "champion" in blob["bravo_old"].lower()


def test_null_version_is_not_recorded(tmp_path):
    d = tmp_path / "res"
    d.mkdir()
    _write(d, "delta_blank", champion_version=None)
    row = _row_of(_page(d, tmp_path), "delta blank")
    assert "not recorded" in row
