"""Alpaca paper-trading wrapper. PAPER ONLY: live trading is refused."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

from .config import STRATEGY, StrategyParams
from .strategy import TradeIdea


class LiveTradingRefused(RuntimeError):
    pass


@dataclass
class SpreadQuote:
    long_symbol: str     # the leg bought
    short_symbol: str    # the leg sold
    long_strike: float
    short_strike: float
    expiry: date
    mid: float       # per share at mid: net debit (debit spread) or net credit (credit spread)
    natural: float   # the same, paying the ask and hitting the bid (worse for us)
    structure: str = "debit"

    def limit_price(self, aggressiveness: float = 0.3) -> float:
        """Between mid and natural; always a positive per-share price."""
        if self.structure in ("debit", "single"):
            return min(round(self.mid + aggressiveness * (self.natural - self.mid), 2), round(self.natural, 2))
        return max(round(self.mid - aggressiveness * (self.mid - self.natural), 2), round(self.natural, 2))


@dataclass
class Account:
    equity: float
    cash: float
    last_equity: float   # equity at the previous close (start of today)
    buying_power: float


MAX_QUOTE_SPREAD = 0.30   # ignore a quote whose bid-ask gap is wider than 30% of its mid


def quote_ok(q) -> bool:
    """A quote good enough to judge a stop or profit-take on: a real bid and a not-too-wide market.
    The free feed can show a 0 bid or a stale, wide quote, and its mid would trigger a false stop."""
    if not q or not q.ask_price or not q.bid_price or q.bid_price <= 0:
        return False
    mid = (q.bid_price + q.ask_price) / 2
    return mid > 0 and (q.ask_price - q.bid_price) / mid <= MAX_QUOTE_SPREAD


class AlpacaBroker:
    def __init__(self, key: str | None = None, secret: str | None = None):
        from alpaca.data.historical.option import OptionHistoricalDataClient
        from alpaca.trading.client import TradingClient

        key = key or os.environ["ALPACA_API_KEY"]
        secret = secret or os.environ["ALPACA_SECRET_KEY"]
        if os.getenv("ALPACA_PAPER", "true").lower() != "true":
            raise LiveTradingRefused("ALPACA_PAPER must be 'true'. This agent only trades paper accounts.")
        self.trading = TradingClient(key, secret, paper=True)
        base = str(getattr(self.trading._base_url, "value", self.trading._base_url))
        if "paper-api" not in base:
            raise LiveTradingRefused(f"not a paper endpoint: {base}")
        self.options = OptionHistoricalDataClient(key, secret)
        self._key, self._secret = key, secret

    # ---------- account and calendar
    def market_open(self) -> bool:
        return bool(self.trading.get_clock().is_open)

    def account(self) -> Account:
        a = self.trading.get_account()
        return Account(float(a.equity), float(a.cash), float(a.last_equity), float(a.buying_power))

    def option_position_symbols(self) -> set[str]:
        return {p.symbol for p in self.trading.get_all_positions()
                if str(getattr(p.asset_class, "value", p.asset_class)) == "us_option"}

    def option_positions(self) -> dict[str, tuple[int, float]]:
        """{option symbol: (signed qty, average entry price per share)} for every option held."""
        out = {}
        for p in self.trading.get_all_positions():
            if str(getattr(p.asset_class, "value", p.asset_class)) == "us_option":
                q = int(float(p.qty))
                side = str(getattr(p.side, "value", p.side or "")).lower()
                if side == "short" and q > 0:
                    q = -q
                out[p.symbol] = (q, abs(float(p.avg_entry_price or 0)))
        return out

    def order_filled_qty(self, order_id: str) -> int:
        o = self.trading.get_order_by_id(order_id)
        try:
            return int(float(o.filled_qty or 0))
        except (TypeError, ValueError):
            return 0

    def order_status(self, order_id: str) -> str:
        o = self.trading.get_order_by_id(order_id)
        return str(getattr(o.status, "value", o.status))

    def order_fill_price(self, order_id: str) -> float | None:
        o = self.trading.get_order_by_id(order_id)
        return abs(float(o.filled_avg_price)) if o.filled_avg_price else None

    def cancel(self, order_id: str) -> None:
        self.trading.cancel_order_by_id(order_id)

    def latest_price(self, symbol: str) -> float:
        from alpaca.data.enums import DataFeed
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestTradeRequest

        client = StockHistoricalDataClient(self._key, self._secret)   # this account's own keys
        t = client.get_stock_latest_trade(StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX))
        return float(t[symbol].price)

    # ---------- option chain
    def _contracts(self, symbol: str, kind: str, params: StrategyParams, lo: float, hi: float):
        from alpaca.trading.enums import ContractType
        from alpaca.trading.requests import GetOptionContractsRequest

        today = date.today()
        out, token = [], None
        while True:
            req = GetOptionContractsRequest(
                underlying_symbols=[symbol],
                type=ContractType.CALL if kind == "call" else ContractType.PUT,
                expiration_date_gte=today + timedelta(days=params.min_dte),
                expiration_date_lte=today + timedelta(days=params.max_dte),
                strike_price_gte=f"{lo:.2f}",
                strike_price_lte=f"{hi:.2f}",
                limit=1000,
                page_token=token,
            )
            resp = self.trading.get_option_contracts(req)
            out += [c for c in resp.option_contracts or [] if c.tradable]
            token = resp.next_page_token
            if not token:
                return out

    def find_spread(self, idea: TradeIdea, spot: float, params: StrategyParams = STRATEGY) -> SpreadQuote | None:
        from alpaca.data.requests import OptionLatestQuoteRequest

        lo = min(idea.long_strike_target, idea.short_strike_target) * 0.97
        hi = max(idea.long_strike_target, idea.short_strike_target) * 1.03
        contracts = self._contracts(idea.symbol, idea.kind, params, lo, hi)
        if not contracts:
            return None
        target = date.today() + timedelta(days=params.target_dte)
        expiry = min({c.expiration_date for c in contracts}, key=lambda d: abs((d - target).days))
        chain = sorted((c for c in contracts if c.expiration_date == expiry), key=lambda c: float(c.strike_price))
        long_c = min(chain, key=lambda c: abs(float(c.strike_price) - idea.long_strike_target))
        lk = float(long_c.strike_price)
        if idea.structure == "single":
            q = self.options.get_option_latest_quote(
                OptionLatestQuoteRequest(symbol_or_symbols=[long_c.symbol])).get(long_c.symbol)
            if not q or not q.ask_price:
                return None
            return SpreadQuote(long_c.symbol, "", lk, lk, expiry, float((q.bid_price + q.ask_price) / 2),
                               float(q.ask_price), "single")
        above = idea.short_strike_target > idea.long_strike_target
        side = [c for c in chain if (float(c.strike_price) > lk if above else float(c.strike_price) < lk)]
        if not side:
            return None
        short_c = min(side, key=lambda c: abs(float(c.strike_price) - idea.short_strike_target))
        quotes = self.options.get_option_latest_quote(
            OptionLatestQuoteRequest(symbol_or_symbols=[long_c.symbol, short_c.symbol])
        )
        ql, qs = quotes.get(long_c.symbol), quotes.get(short_c.symbol)
        if not ql or not qs or not ql.ask_price or not qs.bid_price:
            return None
        lmid, smid = (ql.bid_price + ql.ask_price) / 2, (qs.bid_price + qs.ask_price) / 2
        if idea.structure == "debit":
            mid, natural = lmid - smid, ql.ask_price - qs.bid_price
        else:
            mid, natural = smid - lmid, qs.bid_price - ql.ask_price
        return SpreadQuote(long_c.symbol, short_c.symbol, lk, float(short_c.strike_price),
                           expiry, float(mid), float(natural), idea.structure)

    def implied_vol(self, option_symbol: str) -> float | None:
        """Implied volatility of one option from Alpaca's snapshot (annual, e.g. 0.25), if available."""
        from alpaca.data.requests import OptionSnapshotRequest

        snap = self.options.get_option_snapshot(OptionSnapshotRequest(symbol_or_symbols=[option_symbol]))
        s = snap.get(option_symbol) if snap else None
        iv = getattr(s, "implied_volatility", None)
        return round(float(iv), 4) if iv else None

    def news(self, symbol: str, limit: int = 6) -> list[dict]:
        """Recent headlines for a symbol from Alpaca's free news feed (last 3 days)."""
        from alpaca.data.historical.news import NewsClient
        from alpaca.data.requests import NewsRequest

        client = NewsClient(self._key, self._secret)
        start = datetime.now(timezone.utc) - timedelta(days=3)
        res = client.get_news(NewsRequest(symbols=symbol, start=start, limit=limit))
        items = res.data.get("news", []) if hasattr(res, "data") else getattr(res, "news", [])
        return [{"time": str(getattr(n, "created_at", ""))[:16], "headline": getattr(n, "headline", ""),
                 **({"summary": str(n.summary)[:300]} if getattr(n, "summary", None) else {})}
                for n in items][:limit]

    def spread_value(self, long_symbol: str, short_symbol: str, structure: str = "debit") -> float | None:
        """Current mid value per share: what a debit spread is worth / what closing a credit spread costs."""
        from alpaca.data.requests import OptionLatestQuoteRequest

        syms = [long_symbol] + ([short_symbol] if short_symbol else [])
        quotes = self.options.get_option_latest_quote(OptionLatestQuoteRequest(symbol_or_symbols=syms))
        ql = quotes.get(long_symbol)
        if not short_symbol:  # single option
            return float((ql.bid_price + ql.ask_price) / 2) if quote_ok(ql) else None
        qs = quotes.get(short_symbol)
        if not quote_ok(ql) or not quote_ok(qs):
            return None
        v = (ql.bid_price + ql.ask_price) / 2 - (qs.bid_price + qs.ask_price) / 2
        return float(v if structure == "debit" else -v)

    # ---------- orders
    def open_spread(self, q: SpreadQuote, qty: int, limit_price: float, client_id: str) -> str:
        """limit_price is a positive per-share price; Alpaca wants credits as negative mleg limits."""
        from alpaca.trading.enums import OrderClass, OrderSide, PositionIntent, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, OptionLegRequest

        if q.structure == "single":  # one bought option: a plain limit order
            order = self.trading.submit_order(LimitOrderRequest(
                symbol=q.long_symbol, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                limit_price=round(limit_price, 2), client_order_id=client_id,
                position_intent=PositionIntent.BUY_TO_OPEN))
            return str(order.id)

        order = self.trading.submit_order(LimitOrderRequest(
            qty=qty,
            order_class=OrderClass.MLEG,
            time_in_force=TimeInForce.DAY,
            limit_price=round(limit_price if q.structure == "debit" else -limit_price, 2),
            client_order_id=client_id,
            legs=[
                OptionLegRequest(symbol=q.long_symbol, ratio_qty=1, side=OrderSide.BUY,
                                 position_intent=PositionIntent.BUY_TO_OPEN),
                OptionLegRequest(symbol=q.short_symbol, ratio_qty=1, side=OrderSide.SELL,
                                 position_intent=PositionIntent.SELL_TO_OPEN),
            ],
        ))
        return str(order.id)

    def close_spread(self, long_symbol: str, short_symbol: str, qty: int, client_id: str) -> str:
        from alpaca.trading.enums import OrderClass, OrderSide, PositionIntent, TimeInForce
        from alpaca.trading.requests import MarketOrderRequest, OptionLegRequest

        if not short_symbol:  # single option
            order = self.trading.submit_order(MarketOrderRequest(
                symbol=long_symbol, qty=qty, side=OrderSide.SELL, time_in_force=TimeInForce.DAY,
                client_order_id=client_id, position_intent=PositionIntent.SELL_TO_CLOSE))
            return str(order.id)
        order = self.trading.submit_order(MarketOrderRequest(
            qty=qty,
            order_class=OrderClass.MLEG,
            time_in_force=TimeInForce.DAY,
            client_order_id=client_id,
            legs=[
                OptionLegRequest(symbol=long_symbol, ratio_qty=1, side=OrderSide.SELL,
                                 position_intent=PositionIntent.SELL_TO_CLOSE),
                OptionLegRequest(symbol=short_symbol, ratio_qty=1, side=OrderSide.BUY,
                                 position_intent=PositionIntent.BUY_TO_CLOSE),
            ],
        ))
        return str(order.id)
