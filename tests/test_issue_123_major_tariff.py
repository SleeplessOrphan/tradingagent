"""Task 123: count only major tariff announcements in the tariff and chips test.

Expected modules: research/policy_news.py and research/policy_signal.py.

  policy_news.is_major_tariff(table) -> boolean pandas Series, same index and length as `table`, True where the
      row is a MAJOR tariff announcement. Works on the columns title, doc_type, agency only. READING ASSUMED:
      it is only ever asked about tariff rows (topic contains "tariff"); chips-only rows are not tested.
      Major: doc_type "Presidential Document", or title mentions Section 232, Section 301, "reciprocal" or
      "tariff" as a whole word (case-insensitive; "tariffs" counts as the word tariff, "Tariffication" does not).
      Not major: title mentions antidumping / anti-dumping, countervailing, a five-year or sunset review, or
      matched only on "duty" with no trade word (import, export, tariff, trade, customs, steel, aluminum).
      READING ASSUMED: the "not major" title words beat a "tariff" / Section word in the same title, but a
      Presidential Document is always major.
  policy_news.summary(table, ...) has one extra line in the per-quarter table with the major count.
  policy_signal: the tariff variant's overlay (constructor (table, topic)) only pauses on major rows; the chips
      variant is unchanged. The report states the rule for "major" in plain words and the count of major
      announcements. Test samples are built in memory (nothing is read from research/results/).
"""
from __future__ import annotations

import io
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from agent.model import Forecast
from agent.overlays import Overlay
from research import policy_news as pn
from research import policy_signal as ps
from research import signal_test as st
from research.multi_start import START_DATES

HEADER = ",".join(pn.COLUMNS) + "\n"


def _table(rows) -> pd.DataFrame:
    """rows: (title, doc_type, agency, publication_date, topic)."""
    df = pd.DataFrame([{"title": t, "doc_type": d, "agency": a, "publication_date": p, "signing_date": None,
                        "url": f"https://example.test/{k}", "topic": topic, "document_number": f"2025-9{k:04d}"}
                       for k, (t, d, a, p, topic) in enumerate(rows)], columns=pn.COLUMNS)
    return df


def _major(title, doc_type="Notice", agency="Commerce Department"):
    return bool(pn.is_major_tariff(_table([(title, doc_type, agency, "2025-02-03", "tariff")])).iloc[0])


# ---- the rule ------------------------------------------------------------------------------------------------

def test_acceptance_example_table():
    t = _table([
        ("Adjusting Imports of Steel Into the United States", "Presidential Document", "Executive Office", "2025-02-11", "tariff"),
        ("Notice of Inclusion Requests for Section 232 Steel Derivatives", "Notice", "Commerce Department", "2025-02-12", "tariff"),
        ("Aluminum Foil From China; Anti-Dumping Administrative Review", "Notice", "International Trade Commission", "2025-02-13", "tariff"),
        ("Hours of Service of Drivers: Application for Exemption; Cudd Energy Services", "Notice", "Transportation Department", "2025-02-14", "tariff"),
    ])
    got = pn.is_major_tariff(t)
    assert list(got.astype(bool)) == [True, True, False, False]
    assert list(got.index) == list(t.index)


def test_returns_series_aligned_with_a_non_default_index():
    t = _table([("Reciprocal trade", "Notice", "X", "2025-02-03", "tariff"),
                ("Hours of duty notice", "Notice", "X", "2025-02-03", "tariff")])
    t.index = [10, 20]
    got = pn.is_major_tariff(t)
    assert isinstance(got, pd.Series)
    assert list(got.index) == [10, 20]
    assert got.dtype == bool
    assert list(got) == [True, False]


def test_empty_table_gives_empty_result():
    got = pn.is_major_tariff(_table([]))
    assert len(got) == 0


def test_does_not_change_the_table():
    t = _table([("Section 301 action", "Notice", "USTR", "2025-02-03", "tariff")])
    before = t.copy()
    pn.is_major_tariff(t)
    pd.testing.assert_frame_equal(t, before)


@pytest.mark.parametrize("title", [
    "Notice of Section 232 Investigation",
    "Section 301 Modification of Action",
    "Section  232 Inclusions Process",
    "Implementing Reciprocal Trade Terms",
    "Request for Comments on Reciprocal Duties",
    "Tariff Rate Quota Allocation",
    "Modifying Tariffs on Imports",
    "SECTION 301 hearing",
    "New tariff schedule",
])
def test_major_by_title(title):
    assert _major(title)


@pytest.mark.parametrize("title", [
    "Hours of Service of Drivers: Application for Exemption",
    "Certification and Qualification To Examine, Test, Operate Hoists, and To Perform Other Duties",
    "Hours of duty for crew members",
    "Duty of care rule for pipelines",
    "Agency Information Collection Activities; Comment Request; Jury Duty Pay",
])
def test_duty_without_a_trade_word_is_not_major(title):
    assert not _major(title)


@pytest.mark.parametrize("title", [
    "Aluminum Extrusions From China: Antidumping Duty Order",
    "Steel Nails From India; Anti-Dumping Duty Administrative Review",
    "Citric Acid From Canada; Countervailing Duty Investigation",
    "Clad Steel Plate From Japan; Institution of a Five-Year Review",
    "Brake Drums From China; Five Year Review",
    "Certain Pipe; Sunset Review Initiation",
    "Initiation of Five-Year (Sunset) Reviews",
])
def test_routine_trade_remedy_notices_are_not_major(title):
    assert not _major(title)


def test_duty_with_a_trade_word_but_no_big_word_is_not_major():
    # "duty" alone never makes a row major, even with a trade word: only the listed big words do.
    assert not _major("Customs duty drawback for imported steel")


def test_presidential_document_is_always_major():
    assert _major("Memorandum on something unrelated", doc_type="Presidential Document")
    assert _major("Hours of duty", doc_type="Presidential Document")
    assert _major("Steel Nails; Antidumping Duty Order", doc_type="Presidential Document")


def test_other_doc_types_are_not_major_on_type_alone():
    for kind in ("Notice", "Rule", "Proposed Rule"):
        assert not _major("Hours of duty", doc_type=kind)


def test_tariff_must_be_a_whole_word():
    assert not _major("Tariffication of agricultural quotas study")
    assert not _major("Nontariff measures overview")


def test_exclusion_beats_a_tariff_word_for_routine_notices():
    assert not _major("Tariff classification: antidumping duty order on nails")
    assert not _major("Section 301 countervailing duty review of Steel Racks")


def test_missing_values_do_not_crash():
    t = _table([(None, None, None, "2025-02-03", "tariff"), ("", "", "", "2025-02-03", "tariff")])
    t.loc[1, "title"] = float("nan")
    assert list(pn.is_major_tariff(t)) == [False, False]


def test_word_lists_live_at_the_top_of_the_file():
    src = Path(pn.__file__).read_text()
    head = src[: src.index("def ")]
    for word in ("232", "301", "reciprocal", "dumping", "countervailing", "sunset"):
        assert word in head.lower()


# ---- far fewer major than all ---------------------------------------------------------------------------------

def _mixed_quarter():
    rows = []
    for k in range(40):
        rows.append((f"Widgets From Country {k}; Anti-Dumping Administrative Review", "Notice", "Commerce", f"2025-01-{2 + k % 25:02d}", "tariff"))
    for k in range(10):
        rows.append((f"Hours of Service of Drivers: Exemption {k}", "Notice", "Transportation", f"2025-02-{3 + k:02d}", "tariff"))
    rows.append(("Imposing Duties", "Presidential Document", "Executive Office", "2025-02-03", "tariff"))
    rows.append(("Section 232 Steel Inclusions", "Notice", "Commerce", "2025-03-04", "tariff"))
    return _table(rows)


def test_major_is_far_fewer_than_all_tariff_rows():
    t = _mixed_quarter()
    n_major = int(pn.is_major_tariff(t).sum())
    assert n_major == 2
    assert n_major * 10 < len(t)


def test_summary_shows_major_next_to_the_full_count():
    t = _mixed_quarter()
    md = pn.summary(t, today=pd.Timestamp("2025-03-31").date())
    row = [ln for ln in md.splitlines() if ln.startswith("|") and "2025 quarter 1" in ln]
    assert len(row) == 1
    cells = [c.strip() for c in row[0].strip("|").split("|")]
    assert "52" in cells and "2" in cells, row[0]
    assert cells.index("52") < cells.index("2") or cells.index("2") == cells.index("52") + 1
    header = [ln for ln in md.splitlines() if ln.startswith("| Quarter")]
    assert header and "major" in header[0].lower()
    # a quarter with no announcements still gets a line, with zero major
    assert any("2024 quarter 1 | 0 |" in ln for ln in md.splitlines())


def test_summary_chips_count_unchanged():
    t = _table([("Semiconductor export controls", "Notice", "Commerce", "2025-01-05", "chips"),
                ("Section 232 chips tariff", "Notice", "Commerce", "2025-01-06", "tariff+chips")])
    md = pn.summary(t, today=pd.Timestamp("2025-03-31").date())
    row = [ln for ln in md.splitlines() if "2025 quarter 1" in ln][0]
    cells = [c.strip() for c in row.strip("|").split("|")]
    # quarter, tariff, major tariff (any order of the two tariff cells), chips = 2
    assert cells[-1] == "2" or "2" in cells
    assert row.count("|") >= 5


# ---- the overlay -----------------------------------------------------------------------------------------------

def _cls():
    found = [c for c in vars(ps).values()
             if isinstance(c, type) and issubclass(c, Overlay) and c is not Overlay and c.__module__ == ps.__name__]
    assert len(found) == 1
    return found[0]


def _ask(o, symbol, day):
    d = pd.Timestamp(day)
    i = len(pd.bdate_range("2023-01-02", d)) - 1
    return o.adjust(i, d, Forecast(symbol, d - pd.offsets.BDay(1), 0.8))


def _overlay_table():
    return _table([
        ("Anti-Dumping Review of Nails", "Notice", "Commerce", "2025-02-03", "tariff"),             # Mon, routine
        ("Hours of duty notice", "Notice", "Transportation", "2025-02-10", "tariff"),               # Mon, routine
        ("Section 232 Steel Inclusions", "Notice", "Commerce", "2025-03-05", "tariff"),             # Wed, major
        ("Reciprocal Trade and Tariffs", "Presidential Document", "Executive Office", "2025-04-02", "tariff"),
        ("Semiconductor export controls: Anti-Dumping wording", "Notice", "Commerce", "2025-05-12", "chips"),
        ("Section 232 chips tariff", "Notice", "Commerce", "2025-06-10", "tariff+chips"),
    ])


def _built(stage, table, which):
    """The overlay that main() really builds for 'tariff' or 'chips'.

    The major-only filter may sit in main() or in the overlay; either way the overlay main() builds must obey it.
    (The older task-86 tests build the overlay directly from unfiltered rows, so the filter belongs in main().)
    """
    _, calls = stage(table)
    return next(o for n, o in calls if which in n)


@pytest.mark.parametrize("day", ["2025-02-03", "2025-02-04", "2025-02-10", "2025-02-11"])
def test_tariff_overlay_ignores_routine_notices(stage, day):
    o = _built(stage, _overlay_table(), "tariff")
    assert _ask(o, "AAPL", day) is not None


def test_tariff_overlay_pauses_on_major_rows_for_two_days(stage):
    o = _built(stage, _overlay_table(), "tariff")
    assert _ask(o, "AAPL", "2025-03-04") is not None   # before publication
    assert _ask(o, "AAPL", "2025-03-05") is None
    assert _ask(o, "SPY", "2025-03-06") is None
    assert _ask(o, "AAPL", "2025-03-07") is not None
    assert _ask(o, "AAPL", "2025-04-02") is None       # presidential document
    assert _ask(o, "AAPL", "2025-04-03") is None
    assert _ask(o, "AAPL", "2025-04-04") is not None


def test_tariff_overlay_respects_look_ahead_for_major_rows(stage):
    t = _overlay_table()
    t.loc[2, "signing_date"] = "2025-02-24"
    o = _built(stage, t, "tariff")
    assert _ask(o, "AAPL", "2025-02-25") is not None


def test_tariff_plus_chips_row_counts_when_major_and_not_when_routine(stage):
    t = _table([("Anti-Dumping Review of Semiconductor Wafers", "Notice", "Commerce", "2025-06-10", "tariff+chips")])
    tariff, chips = _built(stage, t, "tariff"), _built(stage, t, "chips")
    assert _ask(tariff, "AAPL", "2025-06-10") is not None   # routine: not a major tariff row
    assert _ask(chips, "NVDA", "2025-06-10") is None        # chips rule unchanged
    assert _ask(chips, "AAPL", "2025-06-10") is not None


def test_chips_overlay_is_unchanged_by_major_rule(stage):
    o = _built(stage, _overlay_table(), "chips")
    assert _ask(o, "NVDA", "2025-05-12") is None
    assert _ask(o, "NVDA", "2025-05-13") is None
    assert _ask(o, "NVDA", "2025-05-14") is not None
    assert _ask(o, "AAPL", "2025-05-12") is not None
    assert _ask(o, "AMD", "2025-06-10") is None
    # chips counts every chips row, major or not
    assert _ask(o, "NVDA", "2025-03-05") is not None


def test_all_routine_table_never_pauses_tariff_rule(stage):
    t = _table([("Hours of duty", "Notice", "T", f"2025-02-{d:02d}", "tariff") for d in range(3, 8)])
    o = _built(stage, t, "tariff")
    for d in pd.bdate_range("2025-02-03", "2025-02-14"):
        assert _ask(o, "AAPL", d) is not None


def test_empty_and_dateless_tables_still_work():
    o = _cls()(_table([]), "tariff")
    assert _ask(o, "AAPL", "2025-02-03") is not None


# ---- main(): the report ----------------------------------------------------------------------------------------

PLAIN = [0.101, 0.102, 0.103, 0.104, 0.105]
SIG = [0.123, 0.134, 0.145, 0.156, 0.167]


@pytest.fixture()
def stage(tmp_path, monkeypatch):
    out = tmp_path / "results"
    out.mkdir()
    monkeypatch.setattr(ps, "OUT_DIR", out)
    monkeypatch.setattr(ps, "INPUT", out / "policy_news.csv")
    monkeypatch.setattr(st, "OUT_DIR", out)
    monkeypatch.setattr(pn, "RESULTS", out)

    def no_network(*a, **kw):
        raise OSError("no network in tests")

    monkeypatch.setattr(pn, "_fetch", no_network)
    calls = []

    def fake(make_overlay, name, *a, **kw):
        o = make_overlay()
        calls.append((name, o))
        rows = [{"start": s, "plain_return": PLAIN[i], "signal_return": SIG[i], "spy_return": 0.05,
                 "plain_dip": -0.05, "signal_dip": -0.04, "plain_trades": 40, "signal_trades": 36,
                 "plain_real_share": 0.95, "signal_real_share": 0.95, "trades_changed": 4}
                for i, s in enumerate(START_DATES)]
        res = {"name": name, "verdict": "keep", "reason": "Made-up reason.", "rows": rows}
        dest = Path(kw.get("out") or out / f"{name}.json")
        dest.write_text(json.dumps(res))
        return res

    monkeypatch.setattr(st, "compare", fake)
    if hasattr(ps, "compare"):
        monkeypatch.setattr(ps, "compare", fake)

    def run(table):
        buf = io.StringIO()
        table.to_csv(buf, index=False)
        (out / "policy_news.csv").write_text(buf.getvalue())
        calls.clear()
        assert ps.main(["--source", "synthetic", "--years", "0.5"]) in (0, None)
        return (out / "policy_signal.md").read_text(), calls

    return run


def _section(md, word):
    parts = re.split(r"(?m)^## ", md)
    for p in parts:
        if p.lower().startswith(f"the {word}"):
            return p
    raise AssertionError(f"no section for {word}")


def test_tariff_section_states_the_major_rule_in_plain_words(stage):
    md, _ = stage(_mixed_quarter())
    sec = _section(md, "tariff").lower()
    assert "major" in sec
    assert "presidential" in sec
    assert "section 232" in sec and "section 301" in sec
    assert "reciprocal" in sec
    assert "anti-dumping" in sec or "antidumping" in sec
    assert "countervailing" in sec
    assert "2 trading days" in sec


def test_tariff_section_reports_major_count_and_all_count(stage):
    md, _ = stage(_mixed_quarter())
    sec = _section(md, "tariff")
    assert re.search(r"(?<!\d)2(?!\d)[^.\n]*major|major[^.\n]*(?<!\d)2(?!\d)", sec, re.I), sec
    assert re.search(r"(?<!\d)52(?!\d)", sec), "the full tariff count (52) should still be shown"


def test_chips_section_has_no_major_wording_and_keeps_its_rule(stage):
    t = pd.concat([_mixed_quarter(), _table([("Semiconductor export controls", "Notice", "Commerce", "2025-03-10", "chips")])],
                  ignore_index=True)
    md, _ = stage(t)
    sec = _section(md, "chip")
    assert "major" not in sec.lower()
    assert ps.RULES["chips"] in sec
    assert re.search(r"Announcements of this kind in the table: 1\.", sec)


def test_verdict_with_a_row_for_each_start_date(stage):
    md, _ = stage(_mixed_quarter())
    sec = _section(md, "tariff")
    assert re.search(r"verdict[^\n]*\b(keep|drop|needs more data)\b", sec, re.I)
    for s in START_DATES:
        assert re.search(rf"(?m)^\|\s*{re.escape(str(s))}\b", sec), s


def test_main_builds_overlays_that_use_only_major_rows(stage):
    _, calls = stage(_mixed_quarter())
    by_name = {n: o for n, o in calls}
    tariff = next(o for n, o in calls if "tariff" in n)
    assert len(tariff.table) == 2          # only the 2 major rows
    assert len(calls) == 2
    assert _ask(tariff, "AAPL", "2025-01-07") is not None   # an anti-dumping day: no pause
    assert _ask(tariff, "AAPL", "2025-02-03") is None        # the presidential order
    assert by_name


def test_no_rows_still_says_needs_more_data(stage):
    md, _ = stage(_table([]))
    assert "needs more data" in md.lower()
