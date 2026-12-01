"""Task 139: plain-English page of AI spend per month. Expects module `research.spending`
with `main(argv)` taking `--file` and `--out` (same style as research.idle_money)."""
import json
import re
from pathlib import Path

import pytest

from agent.config import IMPROVE
from research import spending


def _v(usd, calls):
    return {"usd": usd, "calls": calls, "input_tokens": calls * 1000, "output_tokens": calls * 500}


# Latest month is listed FIRST on purpose, and its tables are in the wrong order (smallest first).
DATA = {
    "2026-11": {
        "total_usd": 30.0,
        "by_vendor": {"openai": _v(2.0, 90), "google": _v(8.0, 20), "anthropic": _v(20.0, 10)},
        "by_role": {"adversary": _v(3.0, 70), "planner": _v(9.0, 40), "coder": _v(18.0, 10)},
        "by_day": {"2026-11-30": 30.0},
    },
    "2026-10": {
        "total_usd": 10.0,
        "by_vendor": {"mistral": _v(10.0, 12)},
        "by_role": {"oldjob": _v(10.0, 12)},
        "by_day": {"2026-10-31": 10.0},
    },
}


def _run(tmp_path, data=DATA):
    f = tmp_path / "ai_spend.json"
    f.write_text(json.dumps(data))
    out = tmp_path / "out"
    spending.main(["--file", str(f), "--out", str(out)])
    return f, out, (out / "spending.md").read_text()


def _rows(md):
    return [ln for ln in md.splitlines() if ln.strip().startswith("|")]


def _row_for(md, *labels):
    hits = [r for r in _rows(md) if any(lab.lower() in r.lower() for lab in labels)]
    assert hits, f"no table row for {labels}"
    return hits[0]


def _pct(n):
    return re.compile(rf"(?<![\d.]){n}(\.0+)?\s*%")


def _num(n):
    return re.compile(rf"(?<![\d.$]){n}(?![\d.])")


def test_files_written_and_json_valid(tmp_path):
    _, out, md = _run(tmp_path)
    js = json.dumps(json.loads((out / "spending.json").read_text()))
    assert "2026-11" in js and "2026-10" in js
    assert md.strip()


def test_one_row_per_month_with_all_columns(tmp_path):
    _, _, md = _run(tmp_path)
    oct_row = _row_for(md, "2026-10", "October 2026")
    assert "$10.00" in oct_row
    assert "$25" in oct_row
    assert _pct(40).search(oct_row)
    assert _num(12).search(oct_row)
    nov_row = _row_for(md, "2026-11", "November 2026")
    assert "$30.00" in nov_row
    assert _num(120).search(nov_row)  # 90 + 20 + 10 calls


def test_override_month_uses_its_own_limit(tmp_path):
    _, _, md = _run(tmp_path)
    nov_row = _row_for(md, "2026-11", "November 2026")
    assert "$50" in nov_row
    assert _pct(60).search(nov_row)           # 30 / 50
    assert not _pct(120).search(nov_row)      # would be 30 / 25
    assert not re.search(r"\$25(?!\d)", nov_row)


def test_limits_come_from_config_not_copied():
    src = Path(spending.__file__).read_text()
    assert "monthly_ai_budget_overrides" in src and "monthly_ai_budget_usd" in src
    assert IMPROVE.monthly_ai_budget_usd == 25.0
    assert dict(IMPROVE.monthly_ai_budget_overrides)["2026-11"] == 50.0


def test_latest_month_tables_sorted_largest_first(tmp_path):
    _, _, md = _run(tmp_path)
    lines = _rows(md)

    def order(names):
        idx = []
        for n in names:
            i = [k for k, ln in enumerate(lines) if n in ln.lower()]
            assert i, f"{n} missing from tables"
            idx.append(i[0])
        return idx

    v = order(["anthropic", "google", "openai"])
    assert v == sorted(v)
    r = order(["coder", "planner", "adversary"])
    assert r == sorted(r)
    assert "$20.00" in _row_for(md, "anthropic") and _num(10).search(_row_for(md, "anthropic"))
    assert "$2.00" in _row_for(md, "openai") and _num(90).search(_row_for(md, "openai"))
    assert "$18.00" in _row_for(md, "coder")


def test_only_latest_month_in_breakdown_tables(tmp_path):
    _, _, md = _run(tmp_path)
    low = "\n".join(_rows(md)).lower()
    assert "mistral" not in low and "oldjob" not in low
    assert "anthropic" in low  # November, though listed first in the file


def test_summary_is_two_plain_sentences_first(tmp_path):
    _, _, md = _run(tmp_path)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", md) if b.strip()]
    para = next(b for b in blocks if not b.startswith("#") and not b.startswith("|"))
    assert md.index(para) < md.index(_rows(md)[0])
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", " ".join(para.split())) if s]
    assert len(sentences) == 2, sentences
    assert "$30.00" in para and "$50" in para
    assert "anthropic" in para.lower() or "coder" in para.lower()


def test_note_explains_tokens_and_scope(tmp_path):
    _, _, md = _run(tmp_path)
    low = md.lower()
    assert "token" in low
    assert "coding pipeline" in low
    assert "$10" in md


def test_missing_file_gives_plain_message(tmp_path, capsys):
    out = tmp_path / "out"
    spending.main(["--file", str(tmp_path / "nope.json"), "--out", str(out)])
    text = capsys.readouterr().out
    if (out / "spending.md").exists():
        text += (out / "spending.md").read_text()
    assert re.search(r"not found|missing|no spending|cannot|couldn't|could not", text, re.I)
    assert "Traceback" not in text


@pytest.mark.parametrize("content", ["{not json", "[]", ""])
def test_unreadable_file_gives_plain_message(tmp_path, capsys, content):
    f = tmp_path / "bad.json"
    f.write_text(content)
    out = tmp_path / "out"
    spending.main(["--file", str(f), "--out", str(out)])
    text = capsys.readouterr().out
    if (out / "spending.md").exists():
        text += (out / "spending.md").read_text()
    assert text.strip()
    assert "Traceback" not in text


def test_empty_record_does_not_crash(tmp_path):
    f = tmp_path / "e.json"
    f.write_text("{}")
    spending.main(["--file", str(f), "--out", str(tmp_path / "o")])


def test_single_month_and_zero_spend(tmp_path):
    data = {"2026-12": {"total_usd": 0.0, "by_vendor": {}, "by_role": {}, "by_day": {}}}
    _, _, md = _run(tmp_path, data)
    row = _row_for(md, "2026-12", "December 2026")
    assert "$25" in row and _pct(0).search(row)


def test_input_file_not_modified(tmp_path):
    f, _, _ = _run(tmp_path)
    assert json.loads(f.read_text()) == DATA
