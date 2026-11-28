"""Style switching (research): trade each signal in one of several styles, chosen by a selector.

A "style" is a set of strategy overrides on top of the model's own strategy, e.g.
  short = v6-like exits (hold 5 days, no stop, 21-day options)
  long  = v7-like exits (hold 15 days, -50% stop, 35-day options)

Every style also trades every signal "on paper" (one contract, outside the account and its limits), so
the selectors can see how each style has been doing. Selectors, all using only what is known on the day:
  fixed     always the same style (the comparison)
  rule      one input (e.g. VIX, breadth, trend) above its own trailing one-year median -> style A, else B
  trailing  whichever style's paper trades made the most on average over the last N trading days
  learned   a small logistic regression, refitted monthly on finished paper trades, that predicts which
            style will do better from today's inputs
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .strategy import max_loss_per_share, resolve

SHORT = {"hold_days": 5, "stop_loss_pct": None, "target_dte": 21, "min_dte": 10, "max_dte": 40}
LONG = {"hold_days": 15, "stop_loss_pct": 0.5, "target_dte": 35, "min_dte": 25, "max_dte": 50}
LEARN_INPUTS = ["mk_vix", "mk_vix_term", "mk_breadth", "mk_rv_iv", "vol_20", "gap_sma50", "ret_20"]


class StyleSwitch:
    def __init__(self, styles: dict[str, dict], selector: dict, default: str):
        self.overrides, self.selector, self.default = styles, selector, default
        self.styles: dict = {}
        self.done: list[dict] = []          # finished paper trades
        self.chosen: dict[str, int] = {}
        self._clf, self._fit_at = None, -10**9

    def setup(self, strategy) -> None:
        for name, ov in self.overrides.items():
            p, problems = resolve(ov, base=strategy)
            if problems:
                raise ValueError(f"style {name}: {problems}")
            self.styles[name] = p

    def note_entry(self, t, feat_row) -> None:
        t.feat = {c: float(feat_row[c]) if feat_row is not None and c in feat_row and pd.notna(feat_row[c]) else np.nan
                  for c in LEARN_INPUTS}

    def record(self, t, i: int) -> None:
        risk = max_loss_per_share(t.structure, t.entry_price, t.width) * 100 * t.qty
        self.done.append({"style": t.style, "exit_idx": i, "entry_idx": t.entry_idx, "symbol": t.symbol,
                          "ret": t.pnl / risk if risk > 0 else 0.0, "feat": getattr(t, "feat", {})})

    # ---- selectors
    def choose(self, i: int, fc, hist: pd.DataFrame) -> str:
        kind = self.selector.get("type", "fixed")
        pick = {"rule": self._rule, "trailing": self._trailing, "learned": self._learned}.get(kind, lambda *a: None)(i, fc, hist)
        pick = pick if pick in self.styles else self.default
        self.chosen[pick] = self.chosen.get(pick, 0) + 1
        return pick

    @staticmethod
    def _above(hist, col: str, cut=None, smooth: int = 1) -> bool | None:
        """Is `col` (optionally its `smooth`-day average) above `cut`, or above its own trailing 1-year median?"""
        if col not in hist or not len(hist):
            return None
        s = hist[col].astype(float).dropna()
        if not len(s) or hist.index[-1] != s.index[-1]:
            return None
        if smooth > 1:
            s = s.rolling(smooth, min_periods=1).mean()
        if cut is None:
            if len(s) <= 20:
                return None
            cut = float(s.iloc[-253:-1].median())
        return bool(s.iloc[-1] > cut)

    def _rule(self, i, fc, hist):
        sel = self.selector
        up = self._above(hist, sel["input"], sel.get("cut"), sel.get("smooth", 1))
        if up is None:
            return None
        if up and sel.get("and_below"):   # e.g. short holds only in a broad AND calm market
            calm = self._above(hist, sel["and_below"], None, sel.get("smooth", 1))
            up = calm is False
        return sel["above"] if up else sel["below"]

    def _trailing(self, i, fc, hist):
        n, need = self.selector.get("days", 30), self.selector.get("min_trades", 5)
        recent = [d for d in self.done if d["exit_idx"] > i - n]
        avg = {}
        for name in self.styles:
            r = [d["ret"] for d in recent if d["style"] == name]
            if len(r) >= need:
                avg[name] = sum(r) / len(r)
        return max(avg, key=avg.get) if len(avg) == len(self.styles) else None

    def _learned(self, i, fc, hist):
        if i - self._fit_at >= 21:
            self._fit_at = i
            self._clf = self._fit()
        if self._clf is None or not len(hist):
            return None
        row = hist.iloc[-1]
        x = np.array([[float(row[c]) if c in row and pd.notna(row[c]) else np.nan for c in LEARN_INPUTS]])
        clf, names = self._clf
        return names[int(clf.predict(x)[0])]

    def _fit(self):
        """Signals that every style traded and that have finished in all of them: label = the best style."""
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        names = list(self.styles)
        by: dict = {}
        for d in self.done:
            by.setdefault((d["entry_idx"], d["symbol"]), {})[d["style"]] = d
        X, y = [], []
        for v in by.values():
            if len(v) == len(names):
                f = next(iter(v.values()))["feat"]
                X.append([f.get(c, np.nan) for c in LEARN_INPUTS])
                y.append(int(np.argmax([v[n]["ret"] for n in names])))
        if len(y) < self.selector.get("min_samples", 60) or len(set(y)) < 2:
            return None
        clf = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                            LogisticRegression(C=0.2, max_iter=2000)).fit(np.array(X, float), np.array(y))
        return clf, names


# The switching versions tested by agent/regimes.py: name -> (title, styles, selector, default style)
EXIT_STYLES = {"short": SHORT, "long": LONG}
STRUCT_STYLES = {"single": {}, "debit": {"structure": "debit"}, "credit": {"structure": "credit"}}
SWITCHES: dict[str, tuple] = {
    "fixed_short": ("Always short holds (5 days, no stop)", EXIT_STYLES, {"type": "fixed"}, "short"),
    "rule_vix": ("Rule: longer holds with a stop when fear (VIX) is above its 1-year median", EXIT_STYLES,
                 {"type": "rule", "input": "mk_vix", "above": "long", "below": "short"}, "long"),
    "rule_trend": ("Rule: short holds when most stocks are above their 50-day average", EXIT_STYLES,
                   {"type": "rule", "input": "mk_breadth", "above": "short", "below": "long"}, "long"),
    "trailing_20": ("Whichever exit style did best over the last 4 weeks", EXIT_STYLES,
                    {"type": "trailing", "days": 20}, "long"),
    "trailing_40": ("Whichever exit style did best over the last 8 weeks", EXIT_STYLES,
                    {"type": "trailing", "days": 40}, "long"),
    "learned": ("A small model learns which exit style suits today's market", EXIT_STYLES,
                {"type": "learned"}, "long"),
    # refinements of rule_trend (Kirsten liked its chart, 2026-11-28)
    "trend_smooth10": ("Breadth rule, smoothed over 10 days so it switches less", EXIT_STYLES,
                       {"type": "rule", "input": "mk_breadth", "smooth": 10, "above": "short", "below": "long"}, "long"),
    "trend_cut60": ("Breadth rule: short holds only when over 60% of stocks are above their 50-day average", EXIT_STYLES,
                    {"type": "rule", "input": "mk_breadth", "cut": 0.6, "above": "short", "below": "long"}, "long"),
    "trend_cut50": ("Breadth rule: short holds when over half of stocks are above their 50-day average", EXIT_STYLES,
                    {"type": "rule", "input": "mk_breadth", "cut": 0.5, "above": "short", "below": "long"}, "long"),
    "trend_calm": ("Breadth rule, but short holds only when the market is also calm (VIX below its median)", EXIT_STYLES,
                   {"type": "rule", "input": "mk_breadth", "and_below": "mk_vix", "above": "short", "below": "long"}, "long"),
    "trend_smooth_calm": ("Smoothed breadth rule + calm market", EXIT_STYLES,
                          {"type": "rule", "input": "mk_breadth", "smooth": 10, "and_below": "mk_vix",
                           "above": "short", "below": "long"}, "long"),
    "struct_rule": ("Rule: single options when options look cheap, credit spreads when dear", STRUCT_STYLES,
                    {"type": "rule", "input": "mk_rv_iv", "above": "single", "below": "credit"}, "single"),
    "struct_trailing": ("Whichever trade type did best over the last 6 weeks", STRUCT_STYLES,
                        {"type": "trailing", "days": 30}, "single"),
}


def make(name: str) -> StyleSwitch:
    _, styles, selector, default = SWITCHES[name]
    return StyleSwitch(styles, selector, default)
