"""Task 111: a "Waiting for data" section on the signal verdicts page.

Expected module: research/signal_verdicts.py (main(argv) with --results-dir and --out, as in task 83).
Everything is built in a temporary folder, so nothing here reads real results or the network.

Assumed page layout (tests read it as text):
  - A heading line (starts with "#") containing "Waiting for data" starts the section; it ends at the next heading.
  - Each waiting test is one table row (line starting with "|") inside that section, holding a readable name,
    the reason, and a Markdown link to its report that resolves from the page's folder.
  - If nothing is waiting, the section holds one plain sentence and no table rows.
  - The opening summary is still exactly two sentences and now also says how many tests are waiting.
  - signal_verdicts.json gains a "waiting" list (one object per waiting test, empty when none).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from research import signal_verdicts as sv     # expected module: research/signal_verdicts.py

LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)\)")

INSIDER = ("# Does company insider buying help the champion?\n\n"
           "The insider purchase table (research/results/insider_buys.csv) is not there yet. "
           "The loader must run first: `python -m research.insider_buys`. Then run this study again.\n")
CONGRESS_STUDY = ("# Do Congress members' published trades help the champion?\n\n"
                  "The Congress trades table is not there yet. The loader must run first: "
                  "`python -m research.politician_trades`. Then run this study again.\n")
LOADER = ("# Congress members' trades\n\nA disclosed trade is reported publicly.\n\n"
          "Could not reach: House, Senate. Those trades are missing.\n\nNo trades were saved.\n")
PLAIN = "# Market types\n\nSmooth quarters did well and jumpy quarters did badly. Nothing is missing here.\n"


def _signal(folder: Path, name: str, verdict: str = "keep") -> None:
    rows = [dict(start=f"s{i}", plain_return=0.10, signal_return=0.12,
                 plain_real_share=0.95, signal_real_share=0.96) for i in range(5)]
    (folder / (name + ".json")).write_text(json.dumps(dict(name=name, verdict=verdict, rows=rows)))
    (folder / (name + ".md")).write_text("# " + name + "\n\nA finished test.\n")


def _run(results: Path, out: Path) -> str:
    sv.main(["--results-dir", str(results), "--out", str(out)])
    return out.read_text(encoding="utf-8")


def _split(text: str):
    """(text before the waiting heading, text inside the waiting section)."""
    lines = text.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith("#") and "waiting for data" in l.lower()]
    assert len(idx) == 1, "expected exactly one 'Waiting for data' heading"
    end = next((j for j in range(idx[0] + 1, len(lines)) if lines[j].startswith("#")), len(lines))
    return "\n".join(lines[:idx[0]]), "\n".join(lines[idx[0] + 1:end])


def _rows(text: str) -> list[str]:
    out = [l for l in text.splitlines()
           if l.startswith("|") and not re.fullmatch(r"\|[\s|:-]+\|?", l)]
    return [r for r in out if LINK.search(r)]     # drops the header row, which has no link


def _summary(text: str) -> str:
    para = []
    for l in text.splitlines():
        if l.startswith("#"):
            continue
        if not l.strip():
            if para:
                break
            continue
        para.append(l)
    return " ".join(para)


def _sentences(text: str) -> int:
    return len(re.findall(r"[.!?](?:\s|$)", text))


def _setup(tmp_path: Path, files: dict, signals=("fed_days_fed_only",)) -> Path:
    res = tmp_path / "results"
    res.mkdir()
    for s in signals:
        _signal(res, s)
    for n, t in files.items():
        (res / n).write_text(t, encoding="utf-8")
    return res


def test_finished_test_in_table_and_missing_input_waiting(tmp_path):
    res = _setup(tmp_path, {"insider_signal.md": INSIDER, "market_types.md": PLAIN})
    text = _run(res, tmp_path / "page" / "signal_verdicts.md")
    before, waiting = _split(text)
    assert len(_rows(before)) == 1 and "Fed days" in _rows(before)[0]
    rows = _rows(waiting)
    assert len(rows) == 1
    row = rows[0]
    assert "must run first" in row or "not there yet" in row
    assert "Insider" in row and "_" not in row.split("|")[1]       # readable name
    target = LINK.search(row).group(1)
    assert (tmp_path / "page" / target).resolve() == (res / "insider_signal.md").resolve()


def test_loader_summary_could_not_reach_is_waiting_once(tmp_path):
    res = _setup(tmp_path, {"politician_trades.md": LOADER})
    _, waiting = _split(_run(res, tmp_path / "signal_verdicts.md"))
    rows = _rows(waiting)
    assert len(rows) == 1                      # one row, not one per matching phrase
    assert "Could not reach" in rows[0] or "No trades were saved" in rows[0]
    assert "_" not in rows[0].split("|")[1]
    assert LINK.search(rows[0]).group(1).endswith("politician_trades.md")


def test_unrelated_reports_in_neither_section(tmp_path):
    res = _setup(tmp_path, {"market_types.md": PLAIN, "insider_signal.md": INSIDER})
    text = _run(res, tmp_path / "signal_verdicts.md")
    assert "market_types" not in text and "Market types" not in text


def test_report_of_a_finished_test_is_not_waiting(tmp_path):
    # Its own JSON exists, so it is a finished test even if its text mentions a phrase.
    res = _setup(tmp_path, {})
    (res / "fed_days_fed_only.md").write_text("Note: the loader must run first for other studies.\n")
    before, waiting = _split(_run(res, tmp_path / "signal_verdicts.md"))
    assert len(_rows(before)) == 1
    assert _rows(waiting) == []


def test_summary_counts_waiting_and_stays_two_sentences(tmp_path):
    res = _setup(tmp_path, {"insider_signal.md": INSIDER, "politician_signal.md": CONGRESS_STUDY,
                            "politician_trades.md": LOADER})
    text = _run(res, tmp_path / "signal_verdicts.md")
    summ = _summary(text)
    assert _sentences(summ) == 2
    assert re.search(r"\b(3|three)\b[^.]*waiting|waiting[^.]*\b(3|three)\b", summ, re.I)
    assert len(_rows(_split(text)[1])) == 3


def test_summary_with_one_waiting(tmp_path):
    res = _setup(tmp_path, {"insider_signal.md": INSIDER})
    summ = _summary(_run(res, tmp_path / "signal_verdicts.md"))
    assert _sentences(summ) == 2
    assert re.search(r"\b(1|one)\b[^.]*waiting|waiting[^.]*\b(1|one)\b", summ, re.I)


def test_nothing_waiting_says_so_in_one_sentence(tmp_path):
    res = _setup(tmp_path, {"market_types.md": PLAIN})
    text = _run(res, tmp_path / "signal_verdicts.md")
    _, waiting = _split(text)
    assert _rows(waiting) == [] and "|" not in waiting
    assert waiting.strip() and _sentences(waiting.strip()) == 1
    assert _sentences(_summary(text)) == 2


def test_no_signals_but_waiting_still_shows_section(tmp_path):
    res = _setup(tmp_path, {"insider_signal.md": INSIDER}, signals=())
    text = _run(res, tmp_path / "signal_verdicts.md")
    assert "no signals have been tested" in text.lower()
    assert len(_rows(_split(text)[1])) == 1


def test_json_has_waiting_list(tmp_path):
    res = _setup(tmp_path, {"insider_signal.md": INSIDER, "politician_trades.md": LOADER,
                            "market_types.md": PLAIN})
    out = tmp_path / "signal_verdicts.md"
    _run(res, out)
    data = json.loads(out.with_suffix(".json").read_text())
    assert len(data["waiting"]) == 2
    blob = json.dumps(data["waiting"])
    assert "insider_signal" in blob and "politician_trades" in blob and "market_types" not in blob
    assert len(data["signals"]) == 1


def test_json_waiting_empty_list_when_none(tmp_path):
    res = _setup(tmp_path, {})
    out = tmp_path / "signal_verdicts.md"
    _run(res, out)
    assert json.loads(out.with_suffix(".json").read_text())["waiting"] == []


def test_rerun_is_stable_and_own_page_never_waiting(tmp_path):
    # The page quotes reasons like "must run first"; written into the results folder it must not list itself.
    res = _setup(tmp_path, {"insider_signal.md": INSIDER})
    out = res / "signal_verdicts.md"
    first = _run(res, out)
    second = _run(res, out)
    assert first == second
    assert len(_rows(_split(second)[1])) == 1
    assert len(json.loads(out.with_suffix(".json").read_text())["waiting"]) == 1


def test_reason_is_one_sentence_from_the_report(tmp_path):
    res = _setup(tmp_path, {"politician_signal.md": CONGRESS_STUDY})
    row = _rows(_split(_run(res, tmp_path / "signal_verdicts.md"))[1])[0]
    reason = row.split("|")[2]
    assert "must run first" in reason
    assert "Then run this study again" not in reason    # one sentence, not the whole paragraph


def test_report_without_trigger_phrases_not_waiting(tmp_path):
    res = _setup(tmp_path, {"best_by_type.md": "# Best\n\nAll good. The data is there.\n"})
    assert _rows(_split(_run(res, tmp_path / "signal_verdicts.md"))[1]) == []
