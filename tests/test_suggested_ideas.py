"""Kirsten, 2026-11-29: ideas from the hackathon research go to the planner as suggestions (scores/suggested_ideas.md)."""
from types import SimpleNamespace

from agent.improve import loop


def test_planner_sees_suggested_ideas(tmp_path):
    paths = SimpleNamespace(scores=tmp_path)
    assert loop._suggested(paths) is None
    (tmp_path / "suggested_ideas.md").write_text("1. Volatility-premium filter")
    assert "Volatility-premium" in loop._suggested(paths)
