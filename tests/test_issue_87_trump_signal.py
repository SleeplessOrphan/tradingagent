"""Task 87: do Trump's posts about tariffs and chips give the champion an edge?

Expected module: research/trump_signal.py (run as `python -m research.trump_signal`) with
  OUT_DIR   Path of the results folder; main() writes OUT_DIR / "trump_signal.md".
  INPUT     Path of the posts table it reads (research/results/trump_posts.csv, written by research/trump_posts.py).
  CHIP_TICKERS  short list at the top of the file: contains at least NVDA and AMD, none of AAPL, MSFT, SPY, QQQ.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Constructor (table, variant) where
            table is the Trump posts table (columns research.trump_posts.COLUMNS; usable_day is a string when read
            from the CSV, a Timestamp when it comes from trump_posts.parse) and variant is one of
              "tariff": skip every symbol on the usable day of a post whose topic contains "tariff" and on the next
                        trading day (Mon-Fri; tests avoid holidays);
              "chips":  same for posts whose topic contains "chips", only for symbols in CHIP_TICKERS;
              "busy":   skip every symbol on a day (by usable day, not by the day posted) that has 3 or more rows
                        of any topic; that day only.
            NAME ASSUMPTION: the third variant is called "busy" (the task does not name it).
            adjust(i, day, fc): `day` is the morning the trade would open. A post only counts through
            trump_posts.known_by(table, day). Nothing is skipped before the usable day. only_extra False.
  main(argv=None)  --source (default "auto"), --years. If INPUT is missing it runs the loader first (trump_posts.main
            with trump_posts.RESULTS the results folder; the download is trump_posts._download). Calls
            signal_test.compare once per variant (3 calls, different names) with a zero-argument callable building
            a fresh overlay. Writes OUT_DIR/trump_signal.md: a two-sentence summary first (only a title before it)
            naming the best variant and its verdict; per variant a heading, its rule in plain words, a line with
            "verdict" followed by keep / drop / needs more data, and 5 start-date rows ("| <start date>").
            With no posts the report says so plainly, verdict "needs more data", nothing crashes.
Saved sample: tests/fixtures/issue_87/trump_archive.json (made-up posts in the archive format). Its usable days:
  tariff 2024-04-10 (posted Tue 3:45 pm), chips 2024-05-13, tariff+chips 2024-07-10, busy Mon 2024-09-09 (3 posts),
  2024-09-10 (2), 2024-10-10 (2; a third post at 4 pm goes to 10-11), Mon 2024-11-04 (Fri 4:30 pm + 2 Saturday),
  Mon 2024-12-02 (2 market + 1 tariff).
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.config import WATCHLIST
from agent.model import Forecast
from agent.overlays import Overlay
from research import signal_test as st
from research import trump_posts as tp
from research import trump_signal as ts     # expected module: research/trump_signal.py
from research.multi_start import START_DATES

ARCHIVE = Path(__file__).parent / "fixtures" / "issue_87" / "trump_archive.json"
OUTCOMES = ("keep", "drop", "needs more data")
PUT, CALL = 0.2, 0.8
EVERYONE = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD")


def _cls():
    found = [c for c in vars(ts).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ts.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/trump_signal.py, found {found}"
    return found[0]


def _post(i, when_utc, text):
    return {"id": str(i), "created_at": when_utc, "content": text, "url": f"https://example.test/{i}"}


def _table(posts) -> pd.DataFrame:
    return tp.parse(posts)


def _csv_table(posts, tmp_path) -> pd.DataFrame:
    t = tp.parse(posts)
    f = tmp_path / "t.csv"
    t.assign(usable_day=t["usable_day"].dt.strftime("%Y-%m-%d")).to_csv(f, index=False)
    return pd.read_csv(f)


def _sample() -> pd.DataFrame:
    return tp.load(ARCHIVE)


def _make(table, variant):
    return _cls()(table, variant)


def _ask(o, symbol, day, p_up):
    d = pd.Timestamp(day)
    i = len(pd.bdate_range("2023-01-02", d)) - 1
    fc = Forecast(symbol, d - pd.offsets.BDay(1), p_up)
    return fc, o.adjust(i, d, fc)


def _skipped(o, symbol, day):
    return all(_ask(o, symbol, day, p)[1] is None for p in (PUT, CALL))


def _passed(o, symbol, day):
    for p in (PUT, CALL):
        fc, out = _ask(o, symbol, day, p)
        if out is None or out.symbol != fc.symbol or out.p_up != fc.p_up or pd.Timestamp(out.date) != fc.date:
            return False
    return True


TARIFF_TXT = "Made-up: big tariffs coming"
CHIP_TXT = "Made-up: the chip makers are great"
MKT_TXT = "Made-up: the stock market is doing great"


# ---- the overlay --------------------------------------------------------------------------------------------

def test_one_overlay_that_only_filters_new_trades():
    o = _make(_sample(), "tariff")
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    day = pd.Timestamp("2024-04-10")
    assert list(o.extra(0, day, [Forecast("NVDA", day, PUT)])) == []
    if hasattr(o, "should_exit"):
        assert not o.should_exit(object(), 0, day)


def test_chip_list_has_nvda_amd_and_no_broad_names():
    chips = {str(s).upper() for s in ts.CHIP_TICKERS}
    assert {"NVDA", "AMD"} <= chips
    assert not chips & {"AAPL", "MSFT", "SPY", "QQQ"}


def test_post_after_3_30_pm_counts_only_from_the_next_trading_day():
    # Tuesday 2024-04-09 at 15:45 New York time (19:45 UTC)
    t = _table([_post(1, "2024-04-09T19:45:00.000Z", TARIFF_TXT)])
    o = _make(t, "tariff")
    for sym in EVERYONE:
        assert _passed(o, sym, "2024-04-08"), sym
        assert _passed(o, sym, "2024-04-09"), sym      # same day: never
        assert _skipped(o, sym, "2024-04-10"), sym     # the usable day
        assert _skipped(o, sym, "2024-04-11"), sym     # and the day after
        assert _passed(o, sym, "2024-04-12"), sym


def test_post_just_before_and_exactly_at_the_cutoff():
    before = _make(_table([_post(1, "2024-04-09T19:29:00.000Z", TARIFF_TXT)]), "tariff")     # 15:29
    at = _make(_table([_post(2, "2024-04-09T19:30:00.000Z", TARIFF_TXT)]), "tariff")         # 15:30
    assert _skipped(before, "SPY", "2024-04-09") and _skipped(before, "SPY", "2024-04-10")
    assert _passed(before, "SPY", "2024-04-11")
    assert _passed(at, "SPY", "2024-04-09")
    assert _skipped(at, "SPY", "2024-04-10") and _skipped(at, "SPY", "2024-04-11")
    assert _passed(at, "SPY", "2024-04-12")


def test_friday_evening_and_weekend_posts_start_on_monday():
    for when in ("2024-04-12T20:00:00.000Z", "2024-04-13T15:00:00.000Z", "2024-04-14T15:00:00.000Z"):
        o = _make(_table([_post(1, when, TARIFF_TXT)]), "tariff")
        assert _passed(o, "SPY", "2024-04-11"), when
        assert _passed(o, "SPY", "2024-04-12"), when
        assert _skipped(o, "SPY", "2024-04-15"), when      # Monday
        assert _skipped(o, "SPY", "2024-04-16"), when      # Tuesday
        assert _passed(o, "SPY", "2024-04-17"), when


def test_a_friday_usable_day_pause_runs_over_the_weekend():
    o = _make(_table([_post(1, "2024-04-12T14:00:00.000Z", TARIFF_TXT)]), "tariff")     # Fri 10:00, usable Fri
    assert _passed(o, "SPY", "2024-04-11")
    assert _skipped(o, "SPY", "2024-04-12")
    assert _skipped(o, "SPY", "2024-04-15")
    assert _passed(o, "SPY", "2024-04-16")


def test_chips_variant_skips_only_chip_makers():
    o = _make(_table([_post(1, "2024-05-13T14:00:00.000Z", CHIP_TXT)]), "chips")
    for sym in ("NVDA", "AMD"):
        assert _passed(o, sym, "2024-05-10"), sym
        assert _skipped(o, sym, "2024-05-13"), sym
        assert _skipped(o, sym, "2024-05-14"), sym
        assert _passed(o, sym, "2024-05-15"), sym
    for sym in ("AAPL", "MSFT", "SPY", "QQQ"):
        for day in ("2024-05-13", "2024-05-14"):
            assert _passed(o, sym, day), (sym, day)


def test_late_chips_post_waits_for_the_next_trading_day():
    o = _make(_table([_post(1, "2024-05-13T20:30:00.000Z", CHIP_TXT)]), "chips")   # 16:30 Monday
    assert _passed(o, "NVDA", "2024-05-13")
    assert _skipped(o, "NVDA", "2024-05-14") and _skipped(o, "NVDA", "2024-05-15")
    assert _passed(o, "NVDA", "2024-05-16")


def test_topics_are_kept_apart():
    tariff = _table([_post(1, "2024-04-09T14:00:00.000Z", TARIFF_TXT)])
    chips = _table([_post(2, "2024-05-13T14:00:00.000Z", CHIP_TXT)])
    market = _table([_post(3, "2024-06-10T14:00:00.000Z", MKT_TXT)])
    both = _table([_post(4, "2024-07-10T15:00:00.000Z", "Made-up: tariffs on Nvidia parts")])
    assert _passed(_make(chips, "tariff"), "NVDA", "2024-05-13")
    assert _passed(_make(tariff, "chips"), "NVDA", "2024-04-09")
    for v in ("tariff", "chips"):
        for sym in ("NVDA", "SPY"):
            assert _passed(_make(market, v), sym, "2024-06-10"), (v, sym)
    assert _skipped(_make(both, "tariff"), "SPY", "2024-07-10")
    assert _skipped(_make(both, "chips"), "NVDA", "2024-07-10")
    assert _passed(_make(both, "chips"), "SPY", "2024-07-10")


def test_a_new_post_extends_the_pause():
    t = _table([_post(1, "2024-04-09T14:00:00.000Z", TARIFF_TXT), _post(2, "2024-04-10T14:00:00.000Z", TARIFF_TXT),
                _post(3, "2024-04-10T15:00:00.000Z", TARIFF_TXT)])
    o = _make(t, "tariff")
    for day in ("2024-04-09", "2024-04-10", "2024-04-11"):
        assert _skipped(o, "QQQ", day), day
    assert _passed(o, "QQQ", "2024-04-12")


def test_busy_variant_needs_three_posts_on_one_day():
    two = [_post(1, "2024-09-10T14:00:00.000Z", MKT_TXT), _post(2, "2024-09-10T15:00:00.000Z", MKT_TXT)]
    o = _make(_table(two), "busy")
    for sym in EVERYONE:
        assert _passed(o, sym, "2024-09-10"), sym
    three = two + [_post(3, "2024-09-10T16:00:00.000Z", MKT_TXT)]
    o = _make(_table(three), "busy")
    for sym in EVERYONE:
        assert _passed(o, sym, "2024-09-09"), sym
        assert _skipped(o, sym, "2024-09-10"), sym     # that day only
        assert _passed(o, sym, "2024-09-11"), sym
        assert _passed(o, sym, "2024-09-12"), sym


def test_busy_counts_by_usable_day_not_posting_day():
    # Thu 10-10: two posts before 3:30 pm and one at 4 pm. Only two are usable on Thursday.
    t = _table([_post(1, "2024-10-10T14:00:00.000Z", MKT_TXT), _post(2, "2024-10-10T15:00:00.000Z", MKT_TXT),
                _post(3, "2024-10-10T20:00:00.000Z", MKT_TXT)])
    o = _make(t, "busy")
    for day in ("2024-10-09", "2024-10-10", "2024-10-11", "2024-10-14"):
        assert _passed(o, "SPY", day), day
    # Fri 4:30 pm + two on Saturday are all usable on Monday: that is a busy Monday.
    t = _table([_post(1, "2024-11-01T20:30:00.000Z", MKT_TXT), _post(2, "2024-11-02T14:00:00.000Z", MKT_TXT),
                _post(3, "2024-11-02T16:00:00.000Z", MKT_TXT)])
    o = _make(t, "busy")
    for day in ("2024-10-31", "2024-11-01", "2024-11-05"):
        assert _passed(o, "SPY", day), day
    assert _skipped(o, "SPY", "2024-11-04")


def test_busy_counts_every_topic_together():
    t = _table([_post(1, "2024-12-02T15:00:00.000Z", MKT_TXT), _post(2, "2024-12-02T16:00:00.000Z", MKT_TXT),
                _post(3, "2024-12-02T17:00:00.000Z", TARIFF_TXT)])
    o = _make(t, "busy")
    assert _skipped(o, "SPY", "2024-12-02") and _skipped(o, "NVDA", "2024-12-02")


def test_busy_ignores_off_topic_posts():
    t = _table([_post(1, "2024-12-02T15:00:00.000Z", MKT_TXT), _post(2, "2024-12-02T16:00:00.000Z", MKT_TXT),
                _post(3, "2024-12-02T17:00:00.000Z", "Made-up: happy birthday to my friend"),
                _post(4, "2024-12-02T17:30:00.000Z", "Made-up: great weather today")])
    assert _passed(_make(t, "busy"), "SPY", "2024-12-02")


def test_empty_table_changes_nothing():
    empty = tp.parse([])
    for v in ("tariff", "chips", "busy"):
        o = _make(empty, v)
        for sym in WATCHLIST:
            assert _passed(o, sym, "2024-04-10"), (v, sym)


def test_answer_does_not_depend_on_question_order_and_table_is_untouched():
    t = _table([_post(1, "2024-04-09T19:45:00.000Z", TARIFF_TXT)])
    before = t.copy()
    o = _make(t, "tariff")
    assert _skipped(o, "NVDA", "2024-04-11")
    assert _passed(o, "NVDA", "2024-04-09")
    assert _skipped(o, "NVDA", "2024-04-10")
    assert _passed(o, "NVDA", "2024-04-12")
    assert _passed(o, "NVDA", "2024-04-08")
    pd.testing.assert_frame_equal(t, before)


def test_works_on_the_table_read_back_from_the_csv(tmp_path):
    posts = json.loads(ARCHIVE.read_text())
    t = _csv_table(posts, tmp_path)
    assert isinstance(t["usable_day"].iloc[0], str)
    tar, chp, busy = _make(t, "tariff"), _make(t, "chips"), _make(t, "busy")
    assert _passed(tar, "NVDA", "2024-04-09") and _skipped(tar, "NVDA", "2024-04-10")
    assert _passed(chp, "NVDA", "2024-04-10")


def test_saved_sample_through_the_overlay():
    t = _sample()
    tar, chp, busy = _make(t, "tariff"), _make(t, "chips"), _make(t, "busy")
    # tariff posts: usable 04-10, 07-10, 12-02
    assert _passed(tar, "AAPL", "2024-04-09") and _skipped(tar, "AAPL", "2024-04-10")
    assert _skipped(tar, "AAPL", "2024-04-11") and _passed(tar, "AAPL", "2024-04-12")
    assert _passed(tar, "AAPL", "2024-05-13")
    assert _skipped(tar, "AAPL", "2024-07-11") and _passed(tar, "AAPL", "2024-07-12")
    assert _skipped(tar, "AAPL", "2024-12-03") and _passed(tar, "AAPL", "2024-12-04")
    assert _passed(tar, "AAPL", "2024-09-09")        # market-only posts do not trigger the tariff rule
    # chips posts: usable 05-13, 07-10
    assert _skipped(chp, "NVDA", "2024-05-13") and _skipped(chp, "NVDA", "2024-05-14")
    assert _passed(chp, "NVDA", "2024-05-15") and _passed(chp, "AAPL", "2024-05-13")
    assert _skipped(chp, "AMD", "2024-07-11") and _passed(chp, "SPY", "2024-07-11")
    assert _passed(chp, "NVDA", "2024-04-10") and _passed(chp, "NVDA", "2024-12-02")
    # busy days: 09-09, 11-04, 12-02 (each that day only)
    for day in ("2024-09-09", "2024-11-04", "2024-12-02"):
        assert _skipped(busy, "AAPL", day) and _skipped(busy, "NVDA", day), day
    for day in ("2024-04-10", "2024-05-13", "2024-07-10", "2024-09-10", "2024-09-11", "2024-10-10", "2024-10-11",
                "2024-11-01", "2024-11-05", "2024-12-03"):
        assert _passed(busy, "AAPL", day), day


# ---- main() with a stand-in for the with-and-without test ---------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = {"keep": [0.123, 0.134, 0.145, 0.156, 0.167],
       "drop": [0.071, 0.072, 0.073, 0.074, 0.076],
       "needs more data": [0.108, 0.109, 0.111, 0.112, 0.113]}


def _rows(verdict):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[verdict][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
            for i, s in enumerate(START_DATES)]


def _variant_of(o):
    try:
        if _skipped(o, "AAPL", "2024-04-10"):
            return "tariff"
        if _skipped(o, "AAPL", "2024-09-09"):
            return "busy"
        if _skipped(o, "NVDA", "2024-05-13") and _passed(o, "AAPL", "2024-05-13"):
            return "chips"
    except Exception:
        pass
    return None


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ts, "OUT_DIR", out)
    monkeypatch.setattr(ts, "INPUT", out / "trump_posts.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(tp, "RESULTS", out)
    loader = {"calls": 0, "table": None, "error": None}

    def fake_download(*a, **kw):
        loader["calls"] += 1
        if loader["error"]:
            raise loader["error"]
        return loader["table"] if loader["table"] is not None else tp._empty()

    monkeypatch.setattr(tp, "_download", fake_download)
    calls, plan = [], {}

    def fake(make_overlay, name, *a, **kw):
        o1, o2 = make_overlay(), make_overlay()
        v = _variant_of(o1)
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "variant": v,
                      "source": kw.get("source", a[0] if a else "auto"),
                      "years": kw.get("years", a[1] if len(a) > 1 else None)})
        verdict = plan.get(v, "keep")
        res = {"name": name, "verdict": verdict, "reason": f"Made-up reason ({verdict}).", "rows": _rows(verdict)}
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(ts, "compare"):
        monkeypatch.setattr(ts, "compare", fake)

    def run(saved=False, verdicts=None, argv=("--source", "synthetic", "--years", "0.5"), csv_text=None):
        plan.clear()
        plan.update(verdicts or {"tariff": "drop", "chips": "keep", "busy": "needs more data"})
        if saved:
            t = tp.load(ARCHIVE)
            t.assign(usable_day=t["usable_day"].dt.strftime("%Y-%m-%d")).to_csv(out / "trump_posts.csv", index=False)
        elif csv_text is not None:
            (out / "trump_posts.csv").write_text(csv_text)
        code = ts.main(list(argv))
        assert code in (0, None)
        report = out / "trump_signal.md"
        md = report.read_text() if report.exists() else ""
        return md, capsys.readouterr().out

    return run, calls, out, loader


def _paragraphs(md):
    found = []
    for block in re.split(r"\n\s*\n", md.strip()):
        text = "\n".join(ln for ln in block.splitlines() if not re.match(r"^#{1,6}\s", ln)).strip()
        if text:
            found.append(text)
    return found


def _sentences(text):
    return len(re.findall(r"[.!?](?:\s|$)", text.strip()))


def _outcome_after_verdict(line):
    low = line.lower()
    if "verdict" not in low:
        return None
    after = low[low.index("verdict"):]
    hits = [(m.start(), o) for o in OUTCOMES for m in [re.search(rf"\b{o}\b", after)] if m]
    return min(hits)[1] if hits else None


def _row_line(lines, start, value):
    v = re.escape(f"{value * 100:.1f}")
    for k, ln in enumerate(lines):
        if re.match(rf"\|\s*{re.escape(str(start))}\b", ln) and re.search(rf"(?<![\d.]){v}(?![\d])", ln):
            return k
    return None


NAMES = {"tariff": re.compile(r"tariff", re.I), "chips": re.compile(r"chip", re.I),
         "busy": re.compile(r"busy|three|3 or more|many posts", re.I)}
PERMS = [{"tariff": "drop", "chips": "keep", "busy": "needs more data"},
         {"tariff": "keep", "chips": "needs more data", "busy": "drop"},
         {"tariff": "needs more data", "chips": "drop", "busy": "keep"}]


def test_runs_each_variant_with_fresh_overlays_from_the_input(stage):
    run, calls, _, _ = stage
    run(saved=True)
    assert sorted(c["variant"] or "?" for c in calls) == ["busy", "chips", "tariff"]
    assert len({c["name"] for c in calls}) == 3
    for c in calls:
        assert c["source"] == "synthetic" and float(c["years"]) == 0.5
        assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]


def test_defaults_are_source_auto_and_no_year_limit(stage):
    run, calls, _, _ = stage
    run(saved=True, argv=())
    assert len(calls) == 3
    for c in calls:
        assert c["source"] == "auto" and c["years"] is None


@pytest.mark.parametrize("verdicts", PERMS)
def test_report_opens_with_two_sentence_summary_naming_best_variant(stage, verdicts):
    run, _, _, _ = stage
    md, _ = run(saved=True, verdicts=verdicts)
    best = next(v for v, x in verdicts.items() if x == "keep")
    paras = _paragraphs(md)
    first = paras[0]
    assert _sentences(first) == 2, first
    assert not first.lstrip().startswith("|")
    assert NAMES[best].search(first), first
    assert re.search(r"\bkeep\b", first, re.I), first
    assert md.strip().splitlines()[0].startswith("#")
    before = md[:md.index(first.splitlines()[0])]
    assert all(re.match(r"^#{1,6}\s", ln) for ln in before.splitlines() if ln.strip())


@pytest.mark.parametrize("verdicts", PERMS)
def test_each_variant_has_rule_verdict_and_five_start_date_rows(stage, verdicts):
    run, _, _, _ = stage
    md, _ = run(saved=True, verdicts=verdicts)
    lines = md.splitlines()
    verdict_lines = [(k, _outcome_after_verdict(ln)) for k, ln in enumerate(lines) if _outcome_after_verdict(ln)]
    assert len(verdict_lines) >= 3
    for variant, v in verdicts.items():
        rows = [_row_line(lines, s, x) for s, x in zip(START_DATES, SIG[v])]
        assert None not in rows, f"the 5 start-date rows of the {variant} variant ({v})"
        before = [(k, o) for k, o in verdict_lines if k < min(rows)]
        assert before
        k, outcome = before[-1]
        assert outcome == v
        heads = [h for h in range(k + 1) if re.match(r"^#{1,6}\s", lines[h])]
        context = "\n".join(lines[(heads[-1] if heads else k):k + 1])
        assert NAMES[variant].search(context), f"the {variant} verdict or its heading must name the variant"


def test_rules_are_written_in_plain_english(stage):
    run, _, _, _ = stage
    md, _ = run(saved=True)
    low = md.lower()
    assert "next trading day" in low
    assert re.search(r"\b(3|three) or more\b", low)
    assert "chip" in low and "tariff" in low
    for t in ts.CHIP_TICKERS:
        assert t in md


def test_loader_runs_first_when_the_table_is_missing(stage):
    run, calls, out, loader = stage
    loader["table"] = tp.load(ARCHIVE)
    md, _ = run()
    assert loader["calls"] >= 1
    assert (out / "trump_posts.csv").exists()
    assert sorted(c["variant"] or "?" for c in calls) == ["busy", "chips", "tariff"]
    assert re.search(r"\|\s*" + re.escape(START_DATES[0]), md)


def test_existing_table_means_the_loader_does_not_run(stage):
    run, _, _, loader = stage
    run(saved=True)
    assert loader["calls"] == 0


@pytest.mark.parametrize("how", ["empty_loader", "loader_value_error", "loader_os_error", "header_only", "empty_file"])
def test_no_posts_is_said_plainly_and_does_not_crash(stage, how):
    run, calls, out, loader = stage
    if how == "loader_value_error":
        loader["error"] = ValueError("offline")
        md, printed = run()
    elif how == "loader_os_error":
        loader["error"] = OSError("offline")
        md, printed = run()
    elif how == "header_only":
        md, printed = run(csv_text=",".join(tp.COLUMNS) + "\n")
    elif how == "empty_file":
        md, printed = run(csv_text="")
    else:
        md, printed = run()
    text = (md + "\n" + printed).lower()
    assert re.search(r"\bno\b[^.\n]{0,40}\bposts\b|could not load any posts|not found any posts|no rows", text), text
    assert "needs more data" in md.lower()
    assert "traceback" not in text and "errno" not in text
    first = _paragraphs(md)[0]
    assert _sentences(first) == 2, first


# ---- the real with-and-without test on synthetic prices ----------------------------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("trump_signal")
    t = tp.load(ARCHIVE)
    t.assign(usable_day=t["usable_day"].dt.strftime("%Y-%m-%d")).to_csv(out / "trump_posts.csv", index=False)
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(ts, "OUT_DIR", out)
    mp.setattr(ts, "INPUT", out / "trump_posts.csv")
    mp.setattr(st, "OUT_DIR", out)
    mp.setattr(tp, "RESULTS", out)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(ts, "compare"):
        mp.setattr(ts, "compare", spy)
    try:
        code = ts.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_verdicts_backed_by_five_rows_each(real_run):
    out, results = real_run
    assert len(results) == 3
    md = (out / "trump_signal.md").read_text()
    lines = md.splitlines()
    outcomes = [_outcome_after_verdict(ln) for ln in lines if _outcome_after_verdict(ln)]
    assert len(outcomes) >= 3
    for r in results:
        assert len(r["rows"]) == 5 and r["verdict"] in OUTCOMES and r["verdict"] in outcomes
        for row in r["rows"]:
            assert any(re.match(rf"\|\s*{re.escape(str(row['start']))}\b", ln) for ln in lines), row["start"]
    for s in START_DATES:
        assert sum(1 for ln in lines if re.match(rf"\|\s*{re.escape(s)}\b", ln)) >= 3
    assert _sentences(_paragraphs(md)[0]) == 2
