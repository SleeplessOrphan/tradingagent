"""Black-Scholes prices, used by the backtester to estimate option prices."""
from __future__ import annotations

import math

from scipy.stats import norm


def bs_price(spot: float, strike: float, t_years: float, rate: float, vol: float, kind: str) -> float:
    if t_years <= 0 or vol <= 0:
        intrinsic = spot - strike if kind == "call" else strike - spot
        return max(intrinsic, 0.0)
    sq = vol * math.sqrt(t_years)
    d1 = (math.log(spot / strike) + (rate + 0.5 * vol * vol) * t_years) / sq
    d2 = d1 - sq
    if kind == "call":
        return spot * norm.cdf(d1) - strike * math.exp(-rate * t_years) * norm.cdf(d2)
    return strike * math.exp(-rate * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def vertical_price(spot: float, long_k: float, short_k: float, t_years: float,
                   rate: float, vol: float, kind: str) -> float:
    """Value of a debit vertical (long one strike, short another), per share."""
    v = bs_price(spot, long_k, t_years, rate, vol, kind) - bs_price(spot, short_k, t_years, rate, vol, kind)
    return max(v, 0.0)
