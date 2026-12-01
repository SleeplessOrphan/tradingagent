"""Builds research/results/README.md: one plain-English page listing every saved report.

Run with: python -m research.report_index
"""
import ast
import re
from pathlib import Path

# Helper modules that are not studies, so they never need a saved report.
SKIP_MODULES = ["__init__", "signal_test", "report_index", "signal_verdicts", "scoreboard", "chain_snapshot"]
RESEARCH_DIR = Path(__file__).parent
RESULTS_DIR = RESEARCH_DIR / "results"
INDEX_NAME = "README.md"
UNRUN = "Studies with no saved results yet"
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


def _unrun_studies(results_dir: Path, research_dir: Path) -> list[tuple[str, str]]:
    """(name, one-line description) for each study module with no file in results_dir."""
    names = [p.name for p in results_dir.iterdir()] if results_dir.is_dir() else []
    found = []
    for path in sorted(research_dir.glob("*.py")):
        if path.stem in SKIP_MODULES:
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        if not any(isinstance(n, ast.FunctionDef) and n.name == "main" for n in tree.body):
            continue
        if any(n.startswith(path.stem) for n in names):
            continue
        doc = (ast.get_docstring(tree) or "").strip()
        found.append((path.stem, doc.splitlines()[0].strip() if doc else ""))
    return found


def build_index(results_dir: Path = RESULTS_DIR, research_dir: Path = RESEARCH_DIR) -> str:
    results_dir = Path(results_dir)
    files = sorted(p for p in results_dir.glob("*.md") if p.name != INDEX_NAME) if results_dir.is_dir() else []
    unrun = _unrun_studies(results_dir, Path(research_dir))
    n = len(unrun)
    count = f"{n} stud{'y has' if n == 1 else 'ies have'} no saved results yet."
    out = ["# Research results", ""]
    if not files:
        out += ["No results have been saved yet. When a study is run, its report will be listed here. " + count, ""]
    else:
        out += [
            "This folder holds the written reports from our research studies. Each row below gives the "
            "report's title, a short summary of what it found, its verdict (keep, drop or needs more data) "
            "when it has one, and when it was generated when it says so. " + count,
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
        out.append("")
    out += ["## " + UNRUN, ""]
    if unrun:
        out += ["These studies have no saved report, so we cannot tell whether they failed, are waiting "
                "or were never run.", "",
                "| Study | What it does | How to run it |", "| --- | --- | --- |"]
        out += [f"| {_cell(name)} | {_cell(desc)} | `python -m research.{name}` |" for name, desc in unrun]
    else:
        out.append("Every study has at least one saved result.")
    return "\n".join(out) + "\n"


def write_index(results_dir: Path = RESULTS_DIR, research_dir: Path = RESEARCH_DIR) -> Path:
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / INDEX_NAME
    path.write_text(build_index(results_dir, research_dir), encoding="utf-8")
    return path


if __name__ == "__main__":
    print("Wrote", write_index())
