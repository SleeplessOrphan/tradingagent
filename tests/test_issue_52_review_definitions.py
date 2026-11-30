"""Review of task 52: glossary entries must match how our reports and code define the words.

The glossary says "Whenever a report uses a trading word, it means what is written here", so its
definitions must agree with the code that labels things (agent/quarter_blocks.py) and the dates we use
(agent/event_dates.json).
"""
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GLOSSARY = ROOT / "handbook" / "glossary.md"


def _entry(fragment: str) -> str:
    text = GLOSSARY.read_text(encoding="utf-8")
    parts = re.split(r"^##\s+", text, flags=re.M)
    for part in parts[1:]:
        title, _, body = part.partition("\n")
        if fragment in title.lower():
            return body.lower()
    raise AssertionError(f"no glossary entry for {fragment!r}")


def test_smooth_includes_a_steady_slide_and_jumpy_includes_a_big_fall():
    # agent/quarter_blocks.py: smooth = "a steady climb (or slide)"; jumpy = big daily swings
    # OR a fall of JUMPY_DIP (8%) or more from a high. research/results/market_types.md says the same.
    body = _entry("smooth")
    assert re.search(r"slide|fall|drop|declin|sink", body), (
        "glossary says smooth means prices 'climb steadily', but our reports also call a steady slide smooth"
    )
    assert re.search(r"8%|big (fall|drop)|sharp (fall|drop)|falls? (a lot|sharply|far)|drops? (a lot|sharply|far)",
                     body), "glossary's 'jumpy' leaves out the big-fall-from-a-high rule our reports use"


def test_jobs_report_day_is_not_stated_as_always_the_first_friday():
    body = _entry("jobs report")
    jobs = json.loads((ROOT / "agent" / "event_dates.json").read_text(encoding="utf-8"))["jobs"]
    not_first_friday = [d for d in jobs if d >= "2024-01-01"
                        and not (date.fromisoformat(d).weekday() == 4 and date.fromisoformat(d).day <= 7)]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", body)) if "first friday" in s]
    for sentence in sentences if not_first_friday else []:
        assert re.search(r"usually|often|most|normally|typically", sentence), (
            f"glossary says the jobs report is published on the first Friday, but these dates are not: "
            f"{not_first_friday}"
        )
