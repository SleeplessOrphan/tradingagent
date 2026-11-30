"""Tests for task 52: handbook/glossary.md (a beginner's glossary).

Expected module: none (a Markdown page). Each entry is a heading (any level, '#'-style) followed by its text.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GLOSSARY = ROOT / "handbook" / "glossary.md"

# Each required word: fragments that must ALL appear in entry headings (a single heading may hold several).
REQUIRED = {
    "option": ["option"],
    "call": ["call"],
    "put": ["put"],
    "strike": ["strike"],
    "expiry": ["expiry"],
    "credit spread": ["credit spread"],
    "calendar spread": ["calendar spread"],
    "real-priced vs estimated": ["real", "estimated"],
    "start date": ["start date"],
    "return": ["return"],
    "s&p 500 and spy": ["s&p 500", "spy"],
    "double the s&p": ["double the s&p"],
    "worst dip / drawdown": ["worst dip", "drawdown"],
    "volatility and vix": ["volatility", "vix"],
    "smooth / flat / jumpy": ["smooth", "flat", "jumpy"],
    "champion and challenger": ["champion", "challenger"],
    "backtest": ["backtest"],
    "walk-forward": ["walk-forward"],
    "overlay": ["overlay"],
    "signal": ["signal"],
    "fed day": ["fed day"],
    "cpi": ["cpi"],
    "jobs report": ["jobs report"],
    "insider purchase (form 4)": ["insider purchase", "form 4"],
    "disclosed politician trade": ["politician trade"],
    "publication date": ["publication date"],
    "look-ahead (peeking)": ["look-ahead", "peeking"],
}

HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
BANNED_JARGON = [
    "delta", "theta", "gamma", "vega", "implied volatility", "sharpe", "otm", "itm", "bps",
    "notional", "greeks", "basis points", "cagr", "slippage", "iv rank",
]


def _text():
    assert GLOSSARY.is_file(), "handbook/glossary.md must exist"
    return GLOSSARY.read_text(encoding="utf-8")


def _entries():
    """Return list of (heading, body) for every heading at the entry level."""
    lines = _text().splitlines()
    in_code = False
    heads = []
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        m = None if in_code else HEADING.match(line)
        if m:
            heads.append((i, len(m.group(1)), m.group(2).strip()))
    assert heads, "glossary has no headings"
    levels = [h[1] for h in heads]
    entry_level = max(set(levels), key=levels.count)
    entries = []
    for idx, (i, lvl, title) in enumerate(heads):
        if lvl != entry_level:
            continue
        end = heads[idx + 1][0] if idx + 1 < len(heads) else len(lines)
        entries.append((title, "\n".join(lines[i + 1:end]).strip()))
    return entries


def _key(title):
    t = re.sub(r"[*_`\"'“”‘’]", "", title).casefold()
    return re.sub(r"^[^a-z0-9]+", "", t)


def test_file_exists_with_intro_for_beginners():
    text = _text()
    pos = text.find("\n##")
    intro = text[: pos if pos > 0 else len(text)].lower()
    assert len(intro) > 80
    assert "kirsten" in intro or "beginner" in intro or "new to" in intro


def test_every_required_word_has_an_entry_heading():
    titles = [_key(t) for t, _ in _entries()]
    missing = []
    for name, frags in REQUIRED.items():
        if not all(any(f in t for t in titles) for f in frags):
            missing.append(name)
    assert not missing, f"missing glossary entries: {missing}"


def test_entry_headings_are_alphabetical():
    keys = [_key(t) for t, _ in _entries()]
    assert len(keys) >= len(REQUIRED)
    assert keys == sorted(keys), "entries are not in alphabetical order"


def test_no_duplicate_entries():
    keys = [_key(t) for t, _ in _entries()]
    assert len(keys) == len(set(keys))


def test_each_entry_is_short_plain_text():
    bad = []
    for title, body in _entries():
        prose = re.sub(r"\s+", " ", body)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", prose) if s.strip()]
        if not (2 <= len(sentences) <= 8) or len(prose) < 40 or len(prose) > 1200:
            bad.append((title, len(sentences)))
    assert not bad, f"entries must be short (2-4 sentences plus a tiny example): {bad}"


def test_no_unexplained_jargon():
    low = _text().lower()
    found = [w for w in BANNED_JARGON if re.search(r"\b" + re.escape(w) + r"\b", low)]
    assert not found, f"undefined jargon used: {found}"


def test_key_entries_explain_the_idea():
    by = {_key(t): b.lower() for t, b in _entries()}

    def body(frag):
        for k, b in by.items():
            if frag in k:
                return b
        raise AssertionError(f"no entry for {frag}")

    assert "right" in body("option") or "contract" in body("option")
    assert "buy" in body("call") or "rise" in body("call") or "up" in body("call")
    assert "sell" in body("put") or "fall" in body("put") or "down" in body("put")
    assert "90" in body("real") and "%" in body("real")
    assert "3" in body("start date") and "5" in body("start date")
    assert "future" in body("look-ahead") or "before" in body("look-ahead")
    assert "public" in body("publication date") or "published" in body("publication date")
    assert "4" in body("insider")


def test_readme_links_glossary():
    t = (ROOT / "README.md").read_text(encoding="utf-8")
    assert re.search(r"\]\((\./)?handbook/glossary\.md[^)]*\)", t)


def test_pipeline_doc_links_glossary():
    t = (ROOT / "handbook" / "pipeline.md").read_text(encoding="utf-8")
    assert re.search(r"\]\((\./)?(handbook/)?glossary\.md[^)]*\)", t)
