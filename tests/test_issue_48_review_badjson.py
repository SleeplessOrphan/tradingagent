"""Review #48: a source that answers with something that is not valid trade data must not crash the run."""
import io

from research import politician_trades as pt


def test_main_survives_non_json_response(tmp_path, monkeypatch):
    monkeypatch.setattr(pt, "RESULTS", tmp_path)
    monkeypatch.setattr(pt.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"<html>Access denied</html>"))
    monkeypatch.setattr(pt.time, "sleep", lambda *_: None, raising=False)
    pt.main()
    assert (tmp_path / "politician_trades.md").exists()
