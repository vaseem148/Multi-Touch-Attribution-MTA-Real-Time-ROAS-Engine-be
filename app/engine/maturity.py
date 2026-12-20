"""What will this week's ROAS be once its late orders have arrived?

Somebody who clicks today may buy in two weeks. Yesterday's spend therefore always looks bad, and
teams switch off campaigns that were about to pay back. Insurers know this problem well: claims
for an accident year keep arriving for years, and they have estimated the final number since the
1970s. The same three tools work here, with visits as accidents and orders as claims:

* *chain ladder*: how complete is the revenue of a day after 0, 1, 2 ... days, measured from days
  that are old enough (the development triangle),
* *Cape Cod*: the mature ROAS of a period is revenue so far divided by the spend that had time to
  work, `sum(revenue) / sum(spend * completeness)`,
* *Bornhuetter-Ferguson*: the forecast of one day is what it already earned plus the part that is
  still to come at the mature ROAS. A day with one lucky early order is not blown up.

The interval comes from doing the same forecast on past dates, where the answer is known by now.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]


def development_factors(cumulative: F64) -> F64:
    """Volume-weighted growth from one age to the next. Unknown cells of the triangle are NaN."""
    ages = cumulative.shape[1]
    out = np.ones(max(ages - 1, 0))
    for age in range(ages - 1):
        known = ~np.isnan(cumulative[:, age + 1])
        before = float(cumulative[known, age].sum())
        after = float(cumulative[known, age + 1].sum())
        if before > 0 and after > 0:
            out[age] = after / before
    return out


def completeness(cumulative: F64) -> F64:
    """Share of the final revenue that is known at each age (the last age counts as final)."""
    factors = development_factors(cumulative)
    to_final = np.concatenate([np.cumprod(factors[::-1])[::-1], [1.0]])
    return np.minimum(1.0, np.maximum.accumulate(1 / to_final))


def chain_ladder_reserve(cumulative: F64) -> float:
    """What is still to come in a whole triangle. Used to check the code against the literature."""
    share = completeness(cumulative)
    total = 0.0
    for row in cumulative:
        age = int(np.flatnonzero(~np.isnan(row))[-1])
        total += float(row[age]) * (1 / share[age] - 1)
    return total


def triangle(revenue: F64, today: int) -> F64:
    """Cumulative revenue by visit day and age, with NaN for what has not happened yet.

    `revenue[d, lag]` is what visits of day `d` earned `lag` days later. `today` is the last
    *complete* day.
    """
    days, lags = revenue.shape
    out = np.cumsum(revenue, axis=1).astype(np.float64)
    ages = today - np.arange(days)
    out[np.arange(lags)[None, :] > ages[:, None]] = np.nan
    return out


def at_age(share: F64, age_days: float) -> float:
    """Completeness at a fractional age. `share[k]` holds at the end of day `k`, age `k + 1`."""
    if age_days <= 0:
        return 0.0
    points = np.concatenate([[0.0], share])
    return float(np.interp(age_days, np.arange(len(points)), points))


@dataclass(frozen=True)
class Forecast:
    roas_now: float | None  # revenue so far / spend
    roas_mature: float | None
    low: float | None
    high: float | None
    complete: float  # share of the final revenue that is already here
    revenue_expected: float


def forecast(
    spend: F64, revenue: F64, ages: F64, share: F64, *, error: float | None = None
) -> Forecast:
    """Spend and revenue so far per day, with the age of each day, to the mature ROAS."""
    known = np.array([at_age(share, float(a)) for a in ages])
    money, earned = float(spend.sum()), float(revenue.sum())
    worked = float((spend * known).sum())
    if money <= 0:
        return Forecast(None, None, None, None, 1.0, earned)
    now = earned / money
    if worked <= 0:
        return Forecast(now, None, None, None, 0.0, earned)
    cape_cod = earned / worked
    ultimate = earned + cape_cod * float((spend * (1 - known)).sum())
    mature = ultimate / money
    open_part = 1 - earned / ultimate if ultimate > 0 else 0.0
    low = high = None
    if error is not None:
        # Only the part that is still open is uncertain.
        low = max(now, mature * math.exp(-error))
        high = mature * math.exp(error)
        if open_part < 1e-6:
            low = high = mature
    return Forecast(now, mature, low, high, 1 - open_part, ultimate)


@dataclass(frozen=True)
class Backtest:
    cutoff: int  # last complete day that the forecast was allowed to see
    predicted: float
    naive: float  # the ROAS a normal dashboard would have shown
    actual: float


@dataclass(frozen=True)
class Backtests:
    runs: list[Backtest] = field(default_factory=list)
    coverage: float = 0.8

    @property
    def error(self) -> float | None:
        """Conformal half-width on the log scale, for the chosen coverage."""
        gaps = sorted(
            abs(math.log(b.actual / b.predicted))
            for b in self.runs
            if b.actual > 0 and b.predicted > 0
        )
        if len(gaps) < 4:
            return None
        rank = min(len(gaps), math.ceil((len(gaps) + 1) * self.coverage))
        return gaps[rank - 1]

    def mean_error(self, which: str) -> float | None:
        rows = [(getattr(b, which), b.actual) for b in self.runs if b.actual > 0]
        if not rows:
            return None
        return float(np.mean([abs(guess - actual) / actual for guess, actual in rows]))


def backtest(
    revenue: F64,
    spend: F64,
    today: int,
    *,
    window: int = 7,
    min_history: int = 42,
    every: int = 7,
) -> Backtests:
    """Repeat the forecast for the last `window` days as of past dates that are complete by now."""
    lags = revenue.shape[1]
    runs: list[Backtest] = []
    for cutoff in range(today - lags + 1, min_history - 1, -every):
        share = completeness(triangle(revenue[: cutoff + 1], cutoff))
        days = np.arange(cutoff - window + 1, cutoff + 1)
        ages = (cutoff + 1 - days).astype(np.float64)
        so_far = np.array([revenue[d, : cutoff - d + 1].sum() for d in days])
        result = forecast(spend[days], so_far, ages, share)
        money = float(spend[days].sum())
        if result.roas_mature is None or result.roas_now is None or money <= 0:
            continue
        runs.append(
            Backtest(
                cutoff=cutoff,
                predicted=result.roas_mature,
                naive=result.roas_now,
                actual=float(revenue[days].sum()) / money,
            )
        )
    return Backtests(runs[::-1])


def blend(own: F64, pooled: F64, orders: float, *, credible_at: float = 150.0) -> F64:
    """A channel's own curve, mixed with everyone's as long as it has few orders."""
    weight = orders / (orders + credible_at)
    return np.maximum.accumulate(weight * own + (1 - weight) * pooled)
