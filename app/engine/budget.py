"""Where does the next dirham earn the most?

Every channel saturates: the first ads reach the best buyers, later ones repeat themselves. Revenue
is modelled as `a * spend^b` with `b` between 0 and 1, fitted on daily spend and credited revenue.
The best plan gives every channel the same *marginal* return, which is not the same as giving the
most money to the channel with the best average return.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
PRIOR_B, PRIOR_SPREAD = 0.6, 0.15  # typical elasticity of advertising response
B_MIN, B_MAX = 0.05, 0.98


@dataclass(frozen=True)
class Curve:
    """Revenue per day as a function of spend per day."""

    a: float
    b: float
    b_error: float  # standard error of b
    a_error: float  # standard error of log(a) at typical spend
    typical: float  # geometric mean of daily spend
    days: int
    fit: float  # share of the day-to-day variation that the curve explains

    def revenue(self, spend: float) -> float:
        return self.a * spend**self.b if spend > 0 else 0.0

    def marginal(self, spend: float) -> float:
        """Revenue of one more dirham."""
        return self.a * self.b * spend ** (self.b - 1) if spend > 0 else math.inf


def fit_curve(spend: F64, revenue: F64) -> Curve | None:
    """Poisson regression of revenue on log(spend), with a prior on the exponent.

    The over-dispersion (baskets differ, orders come in bursts) is estimated and widens the errors.
    """
    keep = spend > 0
    spend, revenue = spend[keep], np.maximum(revenue[keep], 0)
    n = len(spend)
    if n < 14 or revenue.sum() <= 0:
        return None
    typical = float(np.exp(np.log(spend).mean()))
    z = np.log(spend / typical)
    scale = float(revenue.mean())
    y = revenue / scale

    mean = np.zeros(2)
    mean[1] = PRIOR_B
    precision = np.diag([1e-6, 1 / PRIOR_SPREAD**2])
    design = np.column_stack([np.ones(n), z])
    beta = np.array([0.0, PRIOR_B])
    dispersion = 1.0
    hessian = np.eye(2)
    for _ in range(50):
        mu = np.exp(np.clip(design @ beta, -20, 20))
        dispersion = max(1e-6, float(((y - mu) ** 2 / mu).sum() / max(1, n - 2)))
        gradient = design.T @ (y - mu) / dispersion - precision @ (beta - mean)
        hessian = (design * mu[:, None]).T @ design / dispersion + precision
        step = np.linalg.solve(hessian, gradient)
        beta = beta + np.clip(step, -1, 1)
        beta[1] = float(np.clip(beta[1], B_MIN, B_MAX))
        if float(np.abs(step).max()) < 1e-9:
            break
    cov = np.linalg.inv(hessian)
    b = float(beta[1])
    level = scale * math.exp(float(beta[0]))
    fitted = level * (spend / typical) ** b
    total = float(((revenue - revenue.mean()) ** 2).sum())
    explained = 1 - float(((revenue - fitted) ** 2).sum()) / total if total > 0 else 0.0
    return Curve(
        a=level / typical**b,
        b=b,
        b_error=math.sqrt(float(cov[1, 1])),
        a_error=math.sqrt(float(cov[0, 0])),
        typical=typical,
        days=n,
        fit=max(0.0, explained),
    )


def optimize(
    curves: Mapping[str, Curve],
    total: float,
    low: Mapping[str, float],
    high: Mapping[str, float],
) -> dict[str, float]:
    """Spend per day that maximises revenue for a fixed total, within limits.

    The best plan has one marginal return L for all channels that are not at a limit, so the
    problem is a one-dimensional search for L. Because every curve bends, the optimum is unique.
    """
    names = [c for c in curves if high[c] > 0]
    floor, ceiling = sum(low[c] for c in names), sum(high[c] for c in names)
    total = min(max(total, floor), ceiling)

    def plan(log_return: float) -> dict[str, float]:
        out = {}
        for c in names:
            curve = curves[c]
            want = math.exp(
                (math.log(curve.a * curve.b) - log_return) / (1 - curve.b) if curve.a > 0 else -50
            )
            out[c] = min(max(want, low[c]), high[c])
        return out

    lower, upper = -20.0, 20.0  # log of the marginal return
    for _ in range(200):
        middle = (lower + upper) / 2
        if sum(plan(middle).values()) > total:
            lower = middle
        else:
            upper = middle
    out = plan((lower + upper) / 2)
    gap = total - sum(out.values())
    free = [c for c in names if low[c] < out[c] < high[c]]
    if free and abs(gap) > 1e-9:  # rounding of the search
        out[free[0]] += gap
    return out


@dataclass(frozen=True)
class Range:
    expected: float
    low: float
    high: float


def compare_plans(
    curves: Mapping[str, Curve],
    now: Mapping[str, float],
    plan: Mapping[str, float],
    doubt: Mapping[str, float],
    ceiling: float = math.inf,
    *,
    draws: int = 4000,
    seed: int = 11,
) -> tuple[Range, Range, float]:
    """Revenue of the plan, its gain over today, and the chance that it is better at all.

    Two things can be wrong: the shape of a curve, which past days tell, and its height, which they
    do not tell, because it is as good as the attribution model. `doubt` is the standard deviation
    of the log of that height: small after an experiment, large without one. Worlds in which
    the channels brought more than `ceiling`, the revenue of the whole shop, are left out.
    """
    names = sorted(c for c in curves if c in now or c in plan)
    used = [curves[c] for c in names]
    rng = np.random.default_rng(seed)
    errors = np.array([math.hypot(c.a_error, doubt[n]) for c, n in zip(used, names, strict=True)])
    b = np.clip(
        rng.normal([c.b for c in used], [c.b_error for c in used], (draws, len(names))),
        B_MIN,
        B_MAX,
    )
    typical = np.array([c.typical for c in used])
    level = np.array([c.revenue(c.typical) for c in used])
    level = level * np.exp(rng.normal(0, 1, (draws, len(names))) * errors)

    def total(budgets: Mapping[str, float]) -> F64:
        spend = np.array([budgets.get(c, 0.0) for c in names])
        out: F64 = (level * np.where(spend > 0, (spend / typical) ** b, 0.0)).sum(axis=1)
        return out

    before, after = total(now), total(plan)
    possible = np.flatnonzero(before <= ceiling)
    if len(possible) < draws // 40:  # the curves already claim almost everything
        possible = np.argsort(before)[: draws // 40]
    after, gains = after[possible], (after - before)[possible]
    expected = sum(curves[c].revenue(plan.get(c, 0.0)) for c in names)
    today = sum(curves[c].revenue(now.get(c, 0.0)) for c in names)
    return (
        Range(expected, float(np.quantile(after, 0.1)), float(np.quantile(after, 0.9))),
        Range(expected - today, float(np.quantile(gains, 0.1)), float(np.quantile(gains, 0.9))),
        float((gains > 0).mean()),
    )
