"""Open spreads, kept in state/positions.json (committed by the workflow).

Alpaca reports option positions leg by leg; this file remembers which legs
belong together so each spread is opened, counted and closed as one unit.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from .config import STATE_DIR

PATH = STATE_DIR / "positions.json"


@dataclass
class Spread:
    symbol: str
    kind: str                 # call | put
    long_symbol: str
    short_symbol: str
    long_strike: float
    short_strike: float
    expiry: str               # YYYY-MM-DD
    qty: int
    entry_debit: float        # entry price per share: debit paid, or credit received for a credit spread
    opened_on: str            # YYYY-MM-DD
    order_id: str = ""
    status: str = "pending"   # pending | open | closing | closed | cancelled
    close_order_id: str = ""
    closed_on: str = ""
    close_reason: str = ""
    structure: str = "debit"  # debit | credit (long_* = the leg bought, short_* = the leg sold)
    hold_days: int = 0        # exit rules of the strategy that opened it (0 / None = current strategy's)
    profit_take_pct: float | None = None
    stop_loss_pct: float | None = None
    credit_stop_multiple: float | None = None
    model_key: str = ""
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def days_to_expiry(self, today: date) -> int:
        return (date.fromisoformat(self.expiry) - today).days

    @property
    def width(self) -> float:
        return abs(self.short_strike - self.long_strike)

    @property
    def max_loss(self) -> float:
        """Worst case in dollars for the whole position."""
        from .strategy import max_loss_per_share
        return max_loss_per_share(self.structure, self.entry_debit, self.width) * 100 * self.qty

    def trading_days_held(self, today: date) -> int:
        """Trading days since opening (weekends and NYSE holidays skipped), as the backtest counts them."""
        try:
            from .events import holidays
            hol = holidays()
        except Exception:
            hol = []
        return int(np.busday_count(date.fromisoformat(self.opened_on), today, holidays=hol))


def load(path: Path | None = None) -> list[Spread]:
    path = path or PATH
    if not path.exists():
        return []
    known = set(Spread.__dataclass_fields__)
    return [Spread(**{k: v for k, v in d.items() if k in known}) for d in json.loads(path.read_text())]


def save(spreads: list[Spread], path: Path | None = None) -> None:
    path = path or PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    keep = [s for s in spreads if s.status in ("pending", "open", "closing")]
    path.write_text(json.dumps([asdict(s) for s in keep], indent=2))
    if len(keep) != len(spreads):  # archive finished spreads
        hist = path.with_name("closed_positions.json")
        old = json.loads(hist.read_text()) if hist.exists() else []
        old += [asdict(s) for s in spreads if s.status not in ("pending", "open", "closing")]
        hist.write_text(json.dumps(old, indent=2))


def active(spreads: list[Spread]) -> list[Spread]:
    return [s for s in spreads if s.status in ("pending", "open", "closing")]
