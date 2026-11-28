"""The runner-up: the best-scoring version that is NOT the champion, traded in a second paper account.

Why: a version can score well in the backtest and still trade worse with real option prices and fills.
Running the runner-up live next to the champion shows whether backtest wins hold up, before one is promoted.
It is the top of the dashboard's "Every version tested" list (mean walk-forward window score), skipping the
champion and anything caught peeking at future data. Picked once a day at the entry run and kept for that day
(state/account2/model.json).
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from .config import ROOT, SCORE_DIR, STATE_DIR

ACCOUNT2_STATE = STATE_DIR / "account2"
CODE_DIR = SCORE_DIR / "attempts" / "code"
EXCLUDE = {"Look-ahead caught", "Failed runtime check", "Protected file changed", "Build failed", "former champion"}


def _rel(f: Path) -> str:
    try:
        return str(f.relative_to(ROOT))
    except ValueError:
        return str(f)


def candidates(score_dir: Path = SCORE_DIR) -> list[dict]:
    from .dashboard import _read_json, leaderboard
    from .improve.history import Paths, read_attempts, read_champions
    from .models import MODEL_KEYS

    paths = Paths(scores=score_dir)
    champ = _read_json(score_dir / "champion.json", {}).get("model_key")
    attempts = read_attempts(paths)
    rows = leaderboard(_read_json(score_dir / "comparison.json", {}), attempts, champ, read_champions(paths))
    variant = {a["challenger_key"]: a.get("best_variant") or a["challenger_key"]
               for a in attempts if a.get("challenger_key")}
    out = []
    for r in rows:
        k = r.get("key") or r.get("model_key")
        if not k or k == champ or r.get("status") in EXCLUDE or r.get("wf_score") is None:
            continue
        f = None if k in MODEL_KEYS else score_dir / "attempts" / "code" / f"{variant.get(k, k)}.py"
        if f is not None and not f.exists():
            continue
        out.append({"model_key": k, "file": _rel(f) if f else None, "wf_score": r.get("wf_score"),
                    "title": r.get("title"), "status": r.get("status")})
    return out


def pick(today: date | None = None, state_dir: Path = ACCOUNT2_STATE, score_dir: Path = SCORE_DIR,
         refresh: bool = True) -> dict | None:
    """Today's runner-up. With refresh=False (exit-only runs) the last pick is kept."""
    today_s = (today or date.today()).isoformat()
    f = state_dir / "model.json"
    cur = json.loads(f.read_text()) if f.exists() else None
    if cur and (not refresh or cur.get("picked_on") == today_s):
        return cur
    c = candidates(score_dir)
    if not c:
        return cur
    new = {**c[0], "picked_on": today_s, "previous": (cur or {}).get("model_key")}
    if refresh:
        state_dir.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(new, indent=2))
    return new


def load(choice: dict):
    """The runner-up's model class."""
    from .models import get_model
    from .models.challengers import load_file

    if choice.get("file"):
        return load_file(ROOT / choice["file"], choice["model_key"])
    return get_model(choice["model_key"])
