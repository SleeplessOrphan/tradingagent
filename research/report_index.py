"""Builds research/results/README.md: one plain-English page listing every saved report.

Run with: python -m research.report_index
"""
import re
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
INDEX_NAME = "README.md"
MISSING = "Reports missing a plain-English summary"

_VERDICT = re.compile(r"verdict[^.\n]{0,60}?\b(keep|drop|needs more data)\b", re.I)
_GENERATED = re.compile(r"generated(?: at| on)?:?\s*(\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?: UTC)?)?)", re.I)
# A first block starting with one of these is a table, list, quote or code, not a summary.
_NOT_PROSE = ("#", "|", "-", "*", ">", "`", "+", "<")


def _read_report(path: Path) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()
    title, start = path.stem, 0
    for i, line in enumerate(lines):
        if line.startswith("#"):
            title, start = line.lstrip("#").strip() or path.stem, i + 1
            break
    # The summary is the first block of text right after the title.
    block: list[str] = []
    for line in lines[start:]:
        if line.strip():
            block.append(line.strip())
        elif block:
            break
    summary = " ".join(block)
    if (not summary or summary.startswith(_NOT_PROSE) or _GENERATED.match(summary)
            or summary.lower().startswith("verdict")):
        summary = ""
    verdict = _VERDICT.search(text)
    generated = _GENERATED.search(text)
    return {
        "file": path.name,
        "title": title,
        "summary": summary,
        "verdict": verdict.group(1).lower() if verdict else "",
        "generated": generated.group(1) if generated else "",
    }


def _cell(s: str) -> str:
    return s.replace("|", "\\|") or "-"


def build_index(results_dir: Path = RESULTS_DIR) -> str:
    results_dir = Path(results_dir)
    files = sorted(p for p in results_dir.glob("*.md") if p.name != INDEX_NAME) if results_dir.is_dir() else []
    out = ["# Research results", ""]
    if not files:
        out.append("No results have been saved yet. When a study is run, its report will be listed here.")
        return "\n".join(out) + "\n"
    out += [
        "This folder holds the written reports from our research studies. Each row below gives the "
        "report's title, a short summary of what it found, its verdict (keep, drop or needs more data) "
        "when it has one, and when it was generated when it says so.",
        "",
    ]
    reports = [_read_report(p) for p in files]
    out += ["| Report | Title | Summary | Verdict | Generated |", "| --- | --- | --- | --- | --- |"]
    for r in reports:
        if r["summary"]:
            cells = [r["file"], r["title"], r["summary"], r["verdict"], r["generated"]]
            out.append("| " + " | ".join(_cell(c) for c in cells) + " |")
    missing = [r for r in reports if not r["summary"]]
    if missing:
        out += ["", "## " + MISSING, "",
                "These reports should start with a short beginner summary under the title:", ""]
        out += ["- " + r["title"] + " (" + r["file"] + ")" for r in missing]
    return "\n".join(out) + "\n"


def write_index(results_dir: Path = RESULTS_DIR) -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / INDEX_NAME
    path.write_text(build_index(results_dir), encoding="utf-8")
    return path


if __name__ == "__main__":
    print("Wrote", write_index())
