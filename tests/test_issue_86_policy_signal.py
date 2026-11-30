"""Task 86: do tariff and chip export announcements give the champion an edge?

Expected module: research/policy_signal.py (run as `python -m research.policy_signal`) with
  OUT_DIR   Path of the results folder; main() writes OUT_DIR / "policy_signal.md".
  INPUT     Path of the announcements table it reads (research/results/policy_news.csv, written by
            research/policy_news.py). Tests point both at a temporary folder.
  CHIP_TICKERS  the short list (at the top of the file) of chip makers whose trades the chips variant skips.
            It contains at least NVDA and AMD, and none of AAPL, MSFT, SPY, QQQ.
  exactly one agent.overlays.Overlay subclass defined in the module (any name). Its constructor takes
            (table, topic): the announcements table (columns as research.policy_news.COLUMNS; dates may be strings,
            as read from the CSV, or real dates, as policy_news.parse returns them) and the topic, "tariff" or
            "chips".
            A row belongs to topic "tariff" if its `topic` text contains "tariff" (so "tariff" and "tariff+chips"),
            to "chips" if it contains "chips". Blank topics belong to neither.
            adjust(i, day, fc): `day` is the morning the new trade would open. A row only counts once it is public,
            i.e. through policy_news.known_by(table, day) (publication_date <= day); the signing date is never used.
            READING ASSUMED: "2 trading days after an announcement is published" means the publication day itself
            and the next trading day are skipped (Mon-Fri); the 2nd trading day after publication passes again.
            Variant "tariff" skips every symbol; variant "chips" skips only symbols in CHIP_TICKERS (calls and
            puts alike). Nothing before the publication day is ever skipped. adjust must not depend on which days
            were asked about before. It never adds trades or closes open ones (only_extra False, extra() empty).
  main(argv=None)  argv: --source (default "auto"), --years. If INPUT is missing it first runs the loader
            (policy_news.download via policy_news.main, with policy_news.RESULTS being the results folder).
            It calls research.signal_test.compare (looked up as signal_test.compare at call time) once per variant
            (tariff, chips) with a zero-argument callable building a fresh overlay from the table, with a different
            name per variant. Then writes OUT_DIR/policy_signal.md: a two-sentence plain-English summary first
            (only a title may come before it) naming the best variant and its verdict; then per variant a heading
            naming it (tariff / chip), its rule in plain words (mentioning 2 trading days), a line containing
            "verdict" followed by keep / drop / needs more data, and its 5 start-date rows ("| <start date>").
            With no announcements (loader gives nothing, fails, or the table has no rows) the report says in plain
            words there were no announcements, with the verdict "needs more data", and nothing crashes.
Saved sample: tests/fixtures/issue_86/policy_news.csv (made-up). Tariff: Tue 2024-04-09 (signed 04-02),
tariff+chips: Wed 2024-07-10, tariff twice-listed: Wed 2024-09-04. Chips only: Mon 2024-05-13.
"""
from __future__ import annotations

import io
import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest

from agent.config import WATCHLIST
from agent.model import Forecast
from agent.overlays import Overlay
from research import policy_news as pn
from research import policy_signal as ps     # expected module: research/policy_signal.py
from research import signal_test as st
from research.multi_start import START_DATES

SAMPLE = Path(__file__).parent / "fixtures" / "issue_86" / "policy_news.csv"
HEADER = ",".join(pn.COLUMNS) + "\n"
OUTCOMES = ("keep", "drop", "needs more data")
PUT, CALL = 0.2, 0.8
EVERYONE = ("SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD")


def _cls():
    found = [c for c in vars(ps).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ps.__name__]
    assert len(found) == 1, f"expected exactly one Overlay subclass in research/policy_signal.py, found {found}"
    return found[0]


def _csv(rows) -> str:
    """rows: (topic, publication_date[, signing_date])."""
    out = []
    for k, r in enumerate(rows):
        topic, pub = r[:2]
        sign = r[2] if len(r) > 2 else pub
        out.append(f"Made-up {k},Notice,Agency,{pub},{sign},https://example.test/{k},{topic},2024-9{k:04d}\n")
    return HEADER + "".join(out)


def _table(rows) -> pd.DataFrame:
    return pd.read_csv(io.StringIO(_csv(rows)))


def _make(rows, topic):
    t = rows if isinstance(rows, pd.DataFrame) else _table(rows)
    return _cls()(t, topic)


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


# ---- the overlay --------------------------------------------------------------------------------------------

def test_one_overlay_that_only_filters_new_trades():
    o = _make([("tariff", "2024-04-09")], "tariff")
    assert isinstance(o, Overlay)
    assert o.only_extra is False
    day = pd.Timestamp("2024-04-10")
    assert list(o.extra(0, day, [Forecast("NVDA", day, PUT)])) == []
    if hasattr(o, "should_exit"):
        assert not o.should_exit(object(), 0, day)


def test_chip_list_has_nvda_amd_and_no_broad_names():
    assert hasattr(ps, "CHIP_TICKERS")
    chips = {str(s).upper() for s in ps.CHIP_TICKERS}
    assert {"NVDA", "AMD"} <= chips
    assert not chips & {"AAPL", "MSFT", "SPY", "QQQ"}


def test_tariff_skips_from_publication_day_never_before():
    o = _make([("tariff", "2024-04-09", "2024-04-02")], "tariff")   # published Tuesday, signed a week earlier
    for day in ("2024-04-02", "2024-04-05", "2024-04-08"):          # incl. the signing day
        for sym in EVERYONE:
            assert _passed(o, sym, day), (sym, day)
    for sym in EVERYONE:
        assert _skipped(o, sym, "2024-04-09"), sym     # the publication day
        assert _skipped(o, sym, "2024-04-10"), sym     # the next trading day
        assert _passed(o, sym, "2024-04-11"), sym      # the 2nd trading day after: free again
    assert _passed(o, "NVDA", "2024-05-01")


def test_two_trading_days_run_over_the_weekend():
    o = _make([("tariff", "2024-04-12")], "tariff")        # Friday
    assert _passed(o, "SPY", "2024-04-11")
    assert _skipped(o, "SPY", "2024-04-12")
    assert _skipped(o, "SPY", "2024-04-15")                # Monday
    assert _passed(o, "SPY", "2024-04-16")


def test_chips_variant_skips_only_chip_makers():
    o = _make([("chips", "2024-05-13")], "chips")
    for sym in ("NVDA", "AMD"):
        assert _passed(o, sym, "2024-05-10"), sym
        assert _skipped(o, sym, "2024-05-13"), sym
        assert _skipped(o, sym, "2024-05-14"), sym
        assert _passed(o, sym, "2024-05-15"), sym
    for sym in ("AAPL", "MSFT", "SPY", "QQQ"):
        for day in ("2024-05-13", "2024-05-14"):
            assert _passed(o, sym, day), (sym, day)


def test_topics_are_kept_apart():
    chips_only = [("chips", "2024-05-13")]
    tariff_only = [("tariff", "2024-04-09")]
    both = [("tariff+chips", "2024-07-10")]
    assert _passed(_make(chips_only, "tariff"), "NVDA", "2024-05-13")
    assert _passed(_make(tariff_only, "chips"), "NVDA", "2024-04-09")
    assert _skipped(_make(both, "tariff"), "SPY", "2024-07-10")
    assert _skipped(_make(both, "chips"), "NVDA", "2024-07-10")
    assert _passed(_make(both, "chips"), "SPY", "2024-07-10")


def test_a_new_announcement_extends_the_pause_and_duplicates_change_nothing():
    o = _make([("tariff", "2024-04-09"), ("tariff", "2024-04-10"), ("tariff", "2024-04-10")], "tariff")
    for day in ("2024-04-09", "2024-04-10", "2024-04-11"):
        assert _skipped(o, "QQQ", day), day
    assert _passed(o, "QQQ", "2024-04-12")


def test_blank_topic_and_empty_table_change_nothing():
    t = _table([("tariff", "2024-04-09")])
    t.loc[0, "topic"] = None
    for topic in ("tariff", "chips"):
        o = _cls()(t, topic)
        for sym in WATCHLIST:
            assert _passed(o, sym, "2024-04-09")
        o = _cls()(pd.read_csv(io.StringIO(HEADER)), topic)
        for sym in WATCHLIST:
            assert _passed(o, sym, "2024-04-10")


def test_answer_does_not_depend_on_the_order_of_questions_and_table_is_untouched():
    t = _table([("tariff", "2024-04-09", "2024-04-01")])
    before = t.copy()
    o = _cls()(t, "tariff")
    assert _skipped(o, "NVDA", "2024-04-10")
    assert _passed(o, "NVDA", "2024-04-08")
    assert _skipped(o, "NVDA", "2024-04-09")
    assert _passed(o, "NVDA", "2024-04-11")
    assert _passed(o, "NVDA", "2024-04-05")
    pd.testing.assert_frame_equal(t, before)


def test_works_on_the_loader_s_own_table():
    answer = {"results": [{"title": "A tariff on widgets", "type": "Rule", "abstract": "", "document_number": "X1",
                           "html_url": "https://example.test/x1", "publication_date": "2024-04-09",
                           "signing_date": "2024-04-01", "agencies": []}]}
    table = pn.parse(answer)
    assert not table.empty
    o = _cls()(table, "tariff")
    assert _passed(o, "AAPL", "2024-04-08")
    assert _skipped(o, "AAPL", "2024-04-09")
    assert _passed(o, "AAPL", "2024-04-11")


def test_saved_sample_through_the_overlay():
    table = pd.read_csv(SAMPLE)
    tar, chp = _cls()(table, "tariff"), _cls()(table, "chips")
    assert _passed(tar, "NVDA", "2024-04-08") and _skipped(tar, "NVDA", "2024-04-09")
    assert _passed(chp, "NVDA", "2024-04-09")
    assert _skipped(chp, "NVDA", "2024-05-13") and _passed(chp, "AAPL", "2024-05-13")
    assert _passed(tar, "NVDA", "2024-05-13")
    assert _skipped(tar, "AAPL", "2024-07-10") and _skipped(chp, "NVDA", "2024-07-11")
    assert _passed(tar, "AAPL", "2024-07-12")
    assert _skipped(tar, "SPY", "2024-09-05") and _passed(tar, "SPY", "2024-09-06")


# ---- main() with a stand-in for the with-and-without test ---------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = {"keep": [0.123, 0.134, 0.145, 0.156, 0.167], "drop": [0.071, 0.072, 0.073, 0.074, 0.076]}


def _rows(verdict):
    return [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[verdict][i], "spy_return": 0.05,
             "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
             "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
            for i, s in enumerate(START_DATES)]


def _variant_of(o):
    try:
        if _skipped(o, "AAPL", "2024-04-09"):
            return "tariff"
        if _skipped(o, "NVDA", "2024-05-13") and _passed(o, "AAPL", "2024-05-13"):
            return "chips"
    except Exception:
        pass
    return None


@pytest.fixture()
def stage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ps, "OUT_DIR", out)
    monkeypatch.setattr(ps, "INPUT", out / "policy_news.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(pn, "RESULTS", out)
    loader = {"calls": 0, "table": None, "error": None}

    def fake_download(*a, **kw):
        loader["calls"] += 1
        if loader["error"]:
            raise loader["error"]
        return loader["table"] if loader["table"] is not None else pn._empty()

    monkeypatch.setattr(pn, "download", fake_download)

    def no_network(*a, **kw):
        raise OSError("no network in tests")

    monkeypatch.setattr(pn, "_fetch", no_network)
    calls, plan = [], {}

    def fake(make_overlay, name, *a, **kw):
        o1, o2 = make_overlay(), make_overlay()
        v = _variant_of(o1)
        calls.append({"overlay": o1, "overlay2": o2, "name": name, "variant": v,
                      "source": kw.get("source", a[0] if a else "auto")})
        verdict = plan.get(v, "keep")
        res = {"name": name, "verdict": verdict, "reason": f"Made-up reason ({verdict}).", "rows": _rows(verdict)}
        dest = kw.get("out", a[2] if len(a) > 2 else None)
        dest = Path(dest) if dest else out / f"{name}.json"
        dest.write_text(json.dumps(res))
        dest.with_suffix(".md").write_text(f"# Signal test: {name}\n")
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(ps, "compare"):
        monkeypatch.setattr(ps, "compare", fake)

    def run(csv_text=None, sample=False, verdicts=None):
        plan.clear()
        plan.update(verdicts or {"tariff": "drop", "chips": "keep"})
        if sample:
            shutil.copy(SAMPLE, out / "policy_news.csv")
        elif csv_text is not None:
            (out / "policy_news.csv").write_text(csv_text)
        code = ps.main(["--source", "synthetic", "--years", "0.5"])
        assert code in (0, None)
        report = out / "policy_signal.md"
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


NAMES = {"tariff": re.compile(r"tariff", re.I), "chips": re.compile(r"chip", re.I)}


def test_runs_each_variant_with_fresh_overlays_from_the_input(stage):
    run, calls, _, _ = stage
    run(sample=True)
    assert sorted(c["variant"] or "?" for c in calls) == ["chips", "tariff"]
    assert len({c["name"] for c in calls}) == 2
    for c in calls:
        assert c["source"] == "synthetic"
        assert isinstance(c["overlay"], _cls()) and c["overlay"] is not c["overlay2"]


@pytest.mark.parametrize("verdicts,best", [({"tariff": "keep", "chips": "drop"}, "tariff"),
                                           ({"tariff": "drop", "chips": "keep"}, "chips")])
def test_report_opens_with_two_sentence_summary_naming_best_variant(stage, verdicts, best):
    run, _, _, _ = stage
    md, _ = run(sample=True, verdicts=verdicts)
    paras = _paragraphs(md)
    first = paras[0]
    assert _sentences(first) == 2, first
    assert not first.lstrip().startswith("|")
    assert NAMES[best].search(first), first
    assert re.search(r"\bkeep\b", first, re.I), first
    assert md.strip().splitlines()[0].startswith("#")
    # only a title may come before the summary
    before = md[:md.index(first.splitlines()[0])]
    assert all(re.match(r"^#{1,6}\s", ln) for ln in before.splitlines() if ln.strip())


@pytest.mark.parametrize("verdicts", [{"tariff": "drop", "chips": "keep"}, {"tariff": "keep", "chips": "drop"}])
def test_each_variant_has_rule_verdict_and_five_start_date_rows(stage, verdicts):
    run, _, _, _ = stage
    md, _ = run(sample=True, verdicts=verdicts)
    lines = md.splitlines()
    verdict_lines = [(k, _outcome_after_verdict(ln)) for k, ln in enumerate(lines) if _outcome_after_verdict(ln)]
    assert len(verdict_lines) >= 2
    assert re.search(r"\b(2|two) trading days\b", md, re.I), "the rule must say 2 trading days"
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


def test_loader_runs_first_when_the_table_is_missing(stage):
    run, calls, out, loader = stage
    loader["table"] = pd.read_csv(SAMPLE, parse_dates=["publication_date", "signing_date"])
    md, _ = run()
    assert loader["calls"] >= 1
    assert sorted(c["variant"] or "?" for c in calls) == ["chips", "tariff"]
    assert re.search(r"\|\s*" + re.escape(START_DATES[0]), md)


def test_existing_table_means_the_loader_does_not_run(stage):
    run, _, _, loader = stage
    run(sample=True)
    assert loader["calls"] == 0


@pytest.mark.parametrize("how", ["empty_loader", "loader_fails", "header_only"])
def test_no_announcements_is_said_plainly_and_does_not_crash(stage, how):
    run, _, out, loader = stage
    if how == "loader_fails":
        loader["error"] = OSError("offline")
        md, printed = run()
    elif how == "header_only":
        md, printed = run(HEADER)
    else:
        md, printed = run()
    text = (md + "\n" + printed).lower()
    assert re.search(r"no (tariff or chip )?announcements|not found any announcements|"
                     r"could not load any announcements|no rows", text), text
    assert "needs more data" in md.lower()
    assert "traceback" not in text and "errno" not in text
    first = _paragraphs(md)[0]
    assert _sentences(first) == 2, first


# ---- the real with-and-without test on synthetic prices ----------------------------------------------------

@pytest.fixture(scope="module")
def real_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("policy_signal")
    shutil.copy(SAMPLE, out / "policy_news.csv")
    mp = pytest.MonkeyPatch()
    mp.setenv("AGENT_OPTION_PRICES", "model")
    mp.setattr(ps, "OUT_DIR", out)
    mp.setattr(ps, "INPUT", out / "policy_news.csv")
    mp.setattr(st, "OUT_DIR", out)
    mp.setattr(pn, "RESULTS", out)
    results = []
    real = st.compare

    def spy(*a, **kw):
        r = real(*a, **kw)
        results.append(r)
        return r

    mp.setattr(st, "compare", spy)
    if hasattr(ps, "compare"):
        mp.setattr(ps, "compare", spy)
    try:
        code = ps.main(["--source", "synthetic", "--years", "0.25"])
    finally:
        mp.undo()
    assert code in (0, None)
    return out, results


def test_synthetic_run_writes_verdicts_backed_by_five_rows_each(real_run):
    out, results = real_run
    assert len(results) == 2
    md = (out / "policy_signal.md").read_text()
    lines = md.splitlines()
    outcomes = [_outcome_after_verdict(ln) for ln in lines if _outcome_after_verdict(ln)]
    assert len(outcomes) >= 2
    for r in results:
        assert len(r["rows"]) == 5 and r["verdict"] in OUTCOMES and r["verdict"] in outcomes
        for row in r["rows"]:
            assert any(re.match(rf"\|\s*{re.escape(str(row['start']))}\b", ln) for ln in lines), row["start"]
    for s in START_DATES:
        assert sum(1 for ln in lines if re.match(rf"\|\s*{re.escape(s)}\b", ln)) >= 2
    assert _sentences(_paragraphs(md)[0]) == 2
