"""A failed start-date replay must not be silently averaged in as 'zero trades'."""
import subprocess

from research import jumpy_losses as jl


def test_failed_replays_are_not_hidden(monkeypatch, tmp_path):
    def boom(*a, **k):
        raise OSError("child could not start")
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(jl, "OUT_MD", tmp_path / "o.md")
    monkeypatch.setattr(jl, "OUT_JSON", tmp_path / "o.json")
    try:
        rc = jl.main(["--source", "synthetic", "--years", "1"])
    except Exception:
        return   # failing loudly is acceptable
    text = (tmp_path / "o.json").read_text() if (tmp_path / "o.json").exists() else ""
    assert rc != 0 or "error" in text.lower() or "failed" in text.lower(), \
        "all 5 replays failed but the study wrote a normal-looking result"
