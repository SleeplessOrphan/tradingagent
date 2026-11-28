"""Deterministic checks that do not depend on any AI's judgement.

1. Static check of challenger code: allowed imports only, no file/network/process access,
   no dynamic code execution, and the required class and methods.
2. Protected-file fingerprint: hashes of every path listed in .github/CODEOWNERS, taken before
   and after an attempt. Any difference aborts the attempt.
3. Runtime checks (run inside the sandboxed evaluation subprocess): the model is deterministic,
   and its predictions up to a date do not change when everything after that date is altered
   (labels flipped, features scrambled). That catches look-ahead through labels *or* features.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import ROOT

ALLOWED_IMPORTS = {
    "numpy", "pandas", "sklearn", "lightgbm", "torch", "scipy", "math", "statistics",
    "dataclasses", "typing", "functools", "itertools", "collections", "__future__",
    "agent.model", "agent.strategy", "agent.events", "agent.models.tft", "agent.models.lgbm",
    "agent.market", "agent.models.trend", "agent.news",
}
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars",
    "getattr", "setattr", "delattr", "breakpoint", "memoryview",
}
BANNED_ATTRS = {
    "to_csv", "to_pickle", "to_parquet", "to_json", "to_excel", "to_hdf", "to_sql", "to_feather",
    "read_csv", "read_pickle", "read_parquet", "read_json", "read_excel", "read_html", "read_sql",
    "save", "load", "savetxt", "loadtxt", "tofile", "fromfile", "system", "popen",
    "__subclasses__", "__globals__", "__builtins__", "__code__", "__dict__", "__class__",
}
REQUIRED_METHODS = ("fit", "predict_proba", "forecast")


def static_check(code: str) -> list[str]:
    """Return a list of problems; empty means the code passed."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    problems: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                if not _allowed(n.name):
                    problems.append(f"import not allowed: {n.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = ("." * node.level) + (node.module or "")
            if node.level or not _allowed(mod):
                problems.append(f"import not allowed: {mod}")
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            problems.append(f"name not allowed: {node.id}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            problems.append(f"attribute not allowed: .{node.attr}")
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            problems.append("global/nonlocal not allowed")
    problems += _shared_state_problems(tree)
    cls = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Challenger"]
    if not cls:
        problems.append("no top-level class named Challenger")
    else:
        methods = {n.name for n in cls[0].body if isinstance(n, ast.FunctionDef)}
        for m in REQUIRED_METHODS:
            if m not in methods:
                problems.append(f"Challenger is missing {m}()")
        problems += _strategy_problems(cls[0])
    for n in tree.body:
        if isinstance(n, (ast.Expr, ast.Assign, ast.AugAssign, ast.AnnAssign, ast.If, ast.For,
                          ast.While, ast.With, ast.Try)):
            if isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Constant):
                continue  # docstring
            if isinstance(n, (ast.Assign, ast.AnnAssign)) and _is_constant(n.value):
                continue  # module-level constants are fine
            problems.append(f"top-level statement not allowed (line {n.lineno}); put logic inside the class")
    return sorted(set(problems))


MUTATING_METHODS = {"append", "extend", "insert", "remove", "pop", "clear", "update", "setdefault", "popitem",
                    "sort", "reverse", "add", "discard", "__setitem__", "__setattr__", "__delitem__"}


def _root(node) -> str | None:
    while isinstance(node, (ast.Attribute, ast.Subscript)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def _shared_state_problems(tree: ast.AST) -> list[str]:
    """Challenger code runs in the same process as the shared agent.* modules (and numpy, pandas...).
    Writing to anything it imported (`am.FEATURES = ...`, `strategy.STRATEGY.hold_days = 3`,
    `FEATURES.append(...)`) could change the settings its own evaluation is scored with, so it is refused."""
    imported, from_agent = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for n in node.names:
                name = n.asname or n.name.split(".")[0]
                imported.add(name)
                if n.name.startswith("agent"):
                    from_agent.add(name)
        elif isinstance(node, ast.ImportFrom):
            for n in node.names:
                name = n.asname or n.name
                imported.add(name)
                if (node.module or "").startswith("agent"):
                    from_agent.add(name)
    problems = []
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, (ast.Assign, ast.Delete)):
            targets = node.targets
        elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
            targets = [node.target]
        for t in targets:
            for el in (t.elts if isinstance(t, (ast.Tuple, ast.List)) else [t]):
                if isinstance(el, (ast.Attribute, ast.Subscript)) and _root(el) in imported:
                    problems.append(f"changing a shared module's settings is not allowed ({_root(el)}..., line {node.lineno})")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in MUTATING_METHODS \
                and _root(node.func.value) in from_agent:
            problems.append(f"changing a shared agent setting is not allowed (.{node.func.attr} on "
                            f"{_root(node.func.value)}, line {node.lineno})")
    return problems


def _strategy_problems(cls: ast.ClassDef) -> list[str]:
    """`strategy = {...}` must be a plain literal dict with valid settings."""
    from ..strategy import resolve

    for n in cls.body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "strategy" for t in n.targets):
            try:
                value = ast.literal_eval(n.value)
            except Exception:
                return ["Challenger.strategy must be a literal dict of settings"]
            if not isinstance(value, dict):
                return ["Challenger.strategy must be a dict"]
            _, problems = resolve(value)
            return [f"strategy: {p}" for p in problems]
    return []


def _allowed(mod: str) -> bool:
    return any(mod == a or mod.startswith(a + ".") for a in ALLOWED_IMPORTS)


def _is_constant(v) -> bool:
    try:
        ast.literal_eval(v)
        return True
    except Exception:
        return False


def protected_paths(root: Path = ROOT) -> list[Path]:
    """Every file under the paths listed in .github/CODEOWNERS."""
    owners = root / ".github" / "CODEOWNERS"
    out: list[Path] = []
    for line in owners.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        p = root / line.split()[0].lstrip("/")
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file() and "__pycache__" not in f.parts)
        elif p.exists():
            out.append(p)
    return out


def fingerprint(root: Path = ROOT) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in protected_paths(root)}


def changed(before: dict[str, str], after: dict[str, str]) -> list[str]:
    keys = set(before) | set(after)
    return sorted(k for k in keys if before.get(k) != after.get(k))


# ----------------------------------------------------------------------------- runtime checks
def _rows_at(data: pd.DataFrame, date) -> pd.DataFrame:
    return data[data["date"] == date]


def determinism_check(cls, data: pd.DataFrame, as_of) -> str | None:
    rows = _rows_at(data, as_of)
    p1 = cls().fit(data, as_of=as_of).predict_proba(rows)
    p2 = cls().fit(data, as_of=as_of).predict_proba(rows)
    if not np.allclose(p1, p2, atol=1e-6):
        return "model is not deterministic (two fits on the same data disagree); fix the random seeds"
    if not ((np.asarray(p1) >= 0) & (np.asarray(p1) <= 1)).all():
        return "predict_proba returned values outside [0, 1]"
    return None


def lookahead_check(cls, data: pd.DataFrame, as_of, seed: int = 0) -> str | None:
    """Predictions for dates <= as_of must not change when the future is rewritten."""
    from ..model import FEATURES, PRICE_COLUMNS

    rng = np.random.default_rng(seed)
    tampered = data.copy()
    fut_label = tampered["label_date"] > as_of
    tampered.loc[fut_label & tampered["y"].notna(), "y"] = 1 - tampered.loc[fut_label & tampered["y"].notna(), "y"]
    fut_rows = tampered["date"] > as_of
    for f in FEATURES + [c for c in PRICE_COLUMNS if c in tampered]:
        vals = tampered.loc[fut_rows, f].to_numpy()
        tampered.loc[fut_rows, f] = rng.permutation(vals) * rng.uniform(0.5, 1.5, len(vals))
    dates = sorted(data.loc[data["date"] <= as_of, "date"].unique())[-3:]
    rows = data[data["date"].isin(dates)]
    p_real = cls().fit(data, as_of=as_of).predict_proba(rows)
    p_tamp = cls().fit(tampered, as_of=as_of).predict_proba(tampered[tampered["date"].isin(dates)])
    if not np.allclose(p_real, p_tamp, atol=1e-6):
        worst = float(np.max(np.abs(np.asarray(p_real) - np.asarray(p_tamp))))
        return f"look-ahead: predictions on or before {pd.Timestamp(as_of).date()} changed by up to {worst:.4f} when later data was altered"
    return None
