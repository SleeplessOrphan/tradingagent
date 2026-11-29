"""Print every file under agent/ that the live trading entry points load, one path per line.

Usage: python3 live_files.py <repo-root> <module> [<module> ...]
Follows `import agent...` and `from agent... import ...` (and relative imports) through the source, without
running any of it. A pull request that changes one of these files is "live lane" work and waits for Kirsten.
The promoted challengers are loaded by file at run time, so the whole folder counts as live.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path


def module_file(root: Path, mod: str) -> Path | None:
    p = root / (mod.replace(".", "/") + ".py")
    if p.is_file():
        return p
    p = root / mod.replace(".", "/") / "__init__.py"
    return p if p.is_file() else None


def closure(root: Path, entry: list[str]) -> set[Path]:
    seen: set[Path] = set()
    todo = list(entry)
    while todo:
        mod = todo.pop()
        parts = mod.split(".")
        todo += [".".join(parts[:i]) for i in range(1, len(parts))]   # packages run their __init__ too
        f = module_file(root, mod)
        if f is None or f in seen:
            continue
        seen.add(f)
        pkg = mod if f.name == "__init__.py" else mod.rpartition(".")[0]
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                todo += [a.name for a in node.names if a.name.split(".")[0] == "agent"]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    up = pkg.split(".")[: max(0, len(pkg.split(".")) - node.level + 1)]
                    base = ".".join(up + ([base] if base else []))
                if base.split(".")[0] == "agent":
                    todo.append(base)
                    todo += [f"{base}.{a.name}" for a in node.names]
    return seen


def main() -> None:
    root = Path(sys.argv[1]).resolve()
    files = {p.relative_to(root).as_posix() for p in closure(root, sys.argv[2:])}
    challengers = root / "agent/models/challengers"
    if challengers.is_dir():
        files |= {p.relative_to(root).as_posix() for p in challengers.rglob("*") if p.is_file()}
    print("\n".join(sorted(files)))


if __name__ == "__main__":
    main()
