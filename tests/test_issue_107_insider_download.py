"""Task 107: the insider purchase loader explains failed SEC downloads and keeps the quarters it got.

Expected module: research/insider_buys.py, main() (python -m research.insider_buys).
Downloads are faked by replacing urllib.request.urlopen; the quarter list, PAUSE and RESULTS are
redirected to a temporary folder. Nothing touches the network.
"""
from __future__ import annotations

import io
import socket
import urllib.error
import urllib.request
import zipfile

import pandas as pd
import pytest

from research import insider_buys as ib

SUB = ["ACCESSION_NUMBER", "FILING_DATE", "PERIOD_OF_REPORT", "DOCUMENT_TYPE", "ISSUERCIK", "ISSUERNAME",
       "ISSUERTRADINGSYMBOL"]
OWN = ["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNERNAME", "RPTOWNER_RELATIONSHIP", "RPTOWNER_TITLE"]
TRN = ["ACCESSION_NUMBER", "NONDERIV_TRANS_SK", "SECURITY_TITLE", "TRANS_DATE", "TRANS_CODE",
       "TRANS_SHARES", "TRANS_PRICEPERSHARE", "TRANS_ACQUIRED_DISP_CD"]

SECRET = "zz-secret-agent-9431 someone@example.invalid"


def _tsv(cols, rows):
    return "\n".join(["\t".join(cols)] + ["\t".join(r) for r in rows]) + "\n"


def _zip(ticker, shares, filed="05-JAN-2024", acc="A1"):
    files = {
        "SUBMISSION.tsv": _tsv(SUB, [[acc, filed, "03-JAN-2024", "4", "1", "Co", ticker]]),
        "REPORTINGOWNER.tsv": _tsv(OWN, [[acc, "11", "Ann", "Officer", "CFO"]]),
        "NONDERIV_TRANS.tsv": _tsv(TRN, [[acc, "1", "Common", "03-JAN-2024", "P", shares, "10", "A"]]),
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for n, t in files.items():
            zf.writestr(n, t)
    return buf.getvalue()


class _Resp:
    def __init__(self, data):
        self._d = data

    def read(self, *a):
        return self._d

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class Fake:
    """Fake urlopen. `plan` maps quarter label -> bytes (success) or an exception instance to raise."""

    def __init__(self, plan):
        self.plan = plan
        self.calls = []  # (quarter, user_agent)

    def __call__(self, req, *args, **kwargs):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        q = next(k for k in self.plan if ib.URL % k == url)
        ua = req.get_header("User-agent") if hasattr(req, "get_header") else None
        self.calls.append((q, ua))
        what = self.plan[q]
        if isinstance(what, BaseException):
            raise what
        return _Resp(what)


def http(code, msg="x"):
    return urllib.error.HTTPError("http://x", code, msg, {}, None)


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    res = tmp_path / "results"
    monkeypatch.setattr(ib, "RESULTS", res)
    monkeypatch.setattr(ib, "PAUSE", 0)

    def go(plan):
        f = Fake(plan)
        monkeypatch.setattr(ib, "_quarters", lambda *a, **k: list(plan))
        monkeypatch.setattr(urllib.request, "urlopen", f)
        return f, res

    return go


def _md(res):
    return (res / "insider_buys.md").read_text()


def _line(md, q):
    lines = [ln for ln in md.splitlines() if q in ln]
    assert lines, "quarter %s not listed in the summary:\n%s" % (q, md)
    return " ".join(lines).lower()


def test_refused_quarter_does_not_stop_the_good_one(setup):
    f, res = setup({"2024q1": http(403, "Forbidden"), "2024q2": _zip("AAPL", "100")})
    ib.main()
    assert [q for q, _ in f.calls] == ["2024q1", "2024q2"]
    csv = pd.read_csv(res / "insider_buys.csv")
    assert list(csv["ticker"]) == ["AAPL"] and list(csv["shares"]) == [100]
    md = _md(res)
    assert "Downloads" in md
    bad = _line(md, "2024q1")
    assert "fail" in bad and "saved" not in bad
    assert "saved" in _line(md, "2024q2")
    assert "AAPL" in md  # per-ticker counts still there
    assert "insider purchase" in md.lower()


def test_failure_in_the_middle_keeps_earlier_and_later_quarters(setup):
    f, res = setup({"2024q1": _zip("AAPL", "100"), "2024q2": http(500, "Server Error"),
                    "2024q3": _zip("NVDA", "7", acc="B1")})
    ib.main()
    assert len(f.calls) == 3
    csv = pd.read_csv(res / "insider_buys.csv")
    assert sorted(csv["ticker"]) == ["AAPL", "NVDA"]
    md = _md(res)
    assert "fail" in _line(md, "2024q2")
    assert "saved" in _line(md, "2024q1") and "saved" in _line(md, "2024q3")


@pytest.mark.parametrize("bad", [
    http(429, "Too Many Requests"),
    http(500, "Server Error"),
    urllib.error.URLError("connection reset"),
    socket.timeout("timed out"),
    TimeoutError("timed out"),
    b"this is not a zip file at all",
])
def test_every_kind_of_failure_is_recorded_and_skipped(setup, bad):
    f, res = setup({"2024q1": bad, "2024q2": _zip("MSFT", "5")})
    ib.main()
    assert len(f.calls) == 2
    assert list(pd.read_csv(res / "insider_buys.csv")["ticker"]) == ["MSFT"]
    line = _line(_md(res), "2024q1")
    assert "fail" in line and "saved" not in line
    assert len(line.replace("2024q1", "").strip(" |-:*")) > 10  # a reason, not just a label


def test_all_refused_writes_plain_english_summary_without_crashing(setup, capsys):
    f, res = setup({"2024q1": http(403, "Forbidden"), "2024q2": http(403, "Forbidden")})
    ib.main()  # must not raise, not even SystemExit
    assert len(f.calls) == 2
    md = _md(res)
    assert "insider purchase" in md.lower()
    assert "Downloads" in md
    for q in ("2024q1", "2024q2"):
        assert "fail" in _line(md, q)
    assert "SEC_USER_AGENT" in md
    assert "contact" in md.lower()
    assert "Traceback" not in md and "HTTPError" not in md


def test_all_not_published_is_not_a_failure_and_no_crash(setup):
    f, res = setup({"2024q1": http(404, "Not Found"), "2024q2": http(404, "Not Found")})
    ib.main()
    md = _md(res)
    for q in ("2024q1", "2024q2"):
        assert "not published yet" in _line(md, q)
        assert "fail" not in _line(md, q)
    assert "SEC_USER_AGENT" not in md  # no refusal happened, so no fix advice


def test_404_quarter_listed_as_not_published_and_others_kept(setup):
    f, res = setup({"2024q1": _zip("AAPL", "100"), "2024q2": http(404, "Not Found")})
    ib.main()
    md = _md(res)
    line = _line(md, "2024q2")
    assert "not published yet" in line and "fail" not in line
    assert "saved" in _line(md, "2024q1")
    assert len(pd.read_csv(res / "insider_buys.csv")) == 1
    assert "SEC_USER_AGENT" not in md


def test_advice_only_when_refused_with_403(setup):
    f, res = setup({"2024q1": http(500, "Server Error"), "2024q2": _zip("AAPL", "1")})
    ib.main()
    assert "SEC_USER_AGENT" not in _md(res)


def test_refusal_advice_present_when_some_quarters_succeed(setup):
    f, res = setup({"2024q1": http(403), "2024q2": _zip("AAPL", "1")})
    ib.main()
    md = _md(res)
    assert "SEC_USER_AGENT" in md and "contact" in md.lower()


def test_user_agent_env_is_used_and_never_leaked(setup, monkeypatch, capsys):
    f, res = setup({"2024q1": http(403), "2024q2": _zip("AAPL", "100")})
    monkeypatch.setenv("SEC_USER_AGENT", SECRET)
    ib.main()
    assert [ua for _, ua in f.calls] == [SECRET, SECRET]
    out = capsys.readouterr()
    for text in (out.out, out.err, _md(res), (res / "insider_buys.csv").read_text()):
        assert SECRET not in text
        assert "secret-agent-9431" not in text and "example.invalid" not in text


def test_user_agent_never_leaked_when_everything_fails(setup, monkeypatch, capsys):
    f, res = setup({"2024q1": http(403), "2024q2": urllib.error.URLError("boom")})
    monkeypatch.setenv("SEC_USER_AGENT", SECRET)
    ib.main()
    out = capsys.readouterr()
    for text in (out.out, out.err, _md(res)):
        assert "secret-agent-9431" not in text and "example.invalid" not in text


def test_default_user_agent_when_env_not_set(setup):
    f, res = setup({"2024q1": _zip("AAPL", "100")})
    ib.main()
    assert [ua for _, ua in f.calls] == [ib.USER_AGENT]
    assert ib.USER_AGENT.strip()


def test_main_prints_something(setup, capsys):
    f, res = setup({"2024q1": http(403), "2024q2": _zip("AAPL", "100")})
    ib.main()
    assert capsys.readouterr().out.strip()
