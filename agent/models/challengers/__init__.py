"""Challenger models promoted by the Phase 2 self-improvement loop.

Each promoted challenger is one file, <key>.py, defining class `Challenger` with the same
fit / predict_proba / forecast interface as the built-in models. index.json records every
promoted challenger, and the loop writes both. Rejected attempts are kept as evidence in
scores/attempts/code/ and are never importable from here.
"""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

DIR = Path(__file__).resolve().parent
KEY_RE = re.compile(r"^c\d{3,}_[a-z0-9_]{1,40}$")


def read_index() -> dict:
    index = DIR / "index.json"
    return json.loads(index.read_text()) if index.exists() else {}


def is_promoted(key: str) -> bool:
    return bool(KEY_RE.match(key or "")) and key in read_index() and (DIR / f"{key}.py").exists()


def load_file(path: Path, key: str):
    """Import a challenger file and return its Challenger class, tagged with registry metadata."""
    spec = importlib.util.spec_from_file_location(f"agent.models.challengers.{key}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cls = mod.Challenger
    cls.key = key
    cls.name = getattr(cls, "name", None) or key
    cls.version = getattr(cls, "version", None) or "v1"
    if not getattr(cls, "retrain_every", None):
        cls.retrain_every = 21
    return cls


def load_challenger(key: str):
    if not is_promoted(key):
        return None
    return load_file(DIR / f"{key}.py", key)
