"""Geo experiments: switch a channel off in a few regions and see what is missing.

No cookie, no click and no model is involved, so this is the closest thing to proof that a shop can
get. The regions without the ads are compared with a *synthetic control*: the mix of the other
regions that followed them most closely before the test (Abadie et al. 2010).

Whether the gap is real is decided by *placebo regions*: every region that kept its ads is analysed
as if it had lost them, on the same days. Their gaps show how far a region drifts on its own, and
the gap of the test has to be larger. Comparing the test days with earlier days instead (as in
conformal permutation) promised too much: regions drift slowly, and in simulated markets its "90%"
intervals held the truth 50 to 70% of the time. `tests/test_engine.py` measures this promise.
"""

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
RIDGES = (0.0, 0.1, 1.0, 10.0, 100.0)
Z_ALPHA = 1.6449  # half a 90% interval, in standard errors
MIN_CONTROL = 4  # regions that keep their ads


def student(t: float, dof: int) -> float:
    """P(|T| <= t) for Student's t with whole degrees of freedom (Abramowitz and Stegun 26.7.3)."""
    angle = math.atan(abs(t) / math.sqrt(dof))
    cos2, term, total = math.cos(angle) ** 2, 1.0, 1.0
    if dof % 2 == 0:
        for k in range(1, dof // 2):
            term *= cos2 * (2 * k - 1) / (2 * k)
            total += term
        return math.sin(angle) * total
    for k in range(1, (dof - 1) // 2):
        term *= cos2 * 2 * k / (2 * k + 1)
        total += term
    extra = math.sin(angle) * math.cos(angle) * total if dof > 1 else 0.0
    return 2 / math.pi * (angle + extra)


def student_quantile(level: float, dof: int) -> float:
    """The t with P(|T| <= t) = level."""
    low, high = 0.0, 1e4
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if student(middle, dof) < level else (low, middle)
    return high


def to_simplex(v: F64) -> F64:
    """The closest weights that are not negative and add up to 1 (Duchi et al. 2008)."""
    u = np.sort(v)[::-1]
    excess = np.cumsum(u) - 1
    k = int(np.flatnonzero(u - excess / np.arange(1, len(v) + 1) > 0)[-1])
    return np.asarray(np.maximum(v - excess[k] / (k + 1), 0), dtype=np.float64)


def fit_weights(y: F64, x: F64, prior: F64, ridge: float, *, steps: int = 400) -> F64:
    """Simplex weights that make `x @ w` follow `y`, pulled towards `prior` by `ridge`.

    Regions that sell little are noisy. The prior (each region's share of sales) is the mix with
    the least noise, and the data has to earn every step away from it.
    """
    n = len(y)
    gram = x.T @ x / n + ridge * np.eye(x.shape[1])
    target = x.T @ y / n + ridge * prior
    rate = 1 / float(np.linalg.eigvalsh(gram)[-1])
    w = z = prior.copy()
    momentum = 1.0
    for _ in range(steps):  # accelerated projected gradient
        new = to_simplex(z - rate * (gram @ z - target))
        following = (1 + math.sqrt(1 + 4 * momentum**2)) / 2
        z = new + (momentum - 1) / following * (new - w)
        if float(np.abs(new - w).max()) < 1e-7:
            return new
        w, momentum = new, following
    return w


@dataclass(frozen=True)
class Panel:
    """Sales of the treated regions (added up) and of each control region, around their averages."""

    y: F64
    x: F64
    level: float  # average daily sales of the treated regions before the test
    prior: F64


def make_panel(sales: F64, treated: Sequence[int], days: Sequence[int], pre: int) -> Panel:
    """`sales[day, region]`; the first `pre` of `days` come before the test."""
    rows = sales[np.asarray(days)]
    control = [r for r in range(sales.shape[1]) if r not in set(treated)]
    y, x = rows[:, list(treated)].sum(axis=1), rows[:, control]
    means = x[:pre].mean(axis=0)
    alive = means > 0
    x, means = x[:, alive], means[alive]
    level = float(y[:pre].mean())
    if level <= 0 or not len(means):
        raise ValueError("not enough sales before the test")
    return Panel(y=y / level, x=x / means, level=level, prior=means / means.sum())


def choose_ridge(panel: Panel, pre: int) -> float:
    """The ridge that predicts the last third of the days before the test best."""
    cut = pre - pre // 3
    errors = []
    for ridge in RIDGES:
        w = fit_weights(panel.y[:cut], panel.x[:cut], panel.prior, ridge)
        errors.append(float(((panel.y[cut:pre] - panel.x[cut:pre] @ w) ** 2).mean()))
    return RIDGES[int(np.argmin(errors))]


@dataclass(frozen=True)
class Effect:
    """What happened during the test, in sales of the treated regions."""

    lift: float  # relative change while the channel was off; negative = sales were lost
    low: float
    high: float
    error: float  # standard error of the lift
    p_value: float
    missing: float  # sales that would have come with the ads
    base: float  # all sales that were expected with the ads
    actual: list[float]
    expected: list[float]
    weights: dict[int, float]  # control region index -> weight
    placebos: dict[int, float]  # control region index -> change on the same days
    fit_error: float  # typical daily miss before the test, relative
    ridge: float


def _gap(panel: Panel, pre: int, ridge: float) -> tuple[F64, F64, float, float]:
    """Weights, expected sales, relative change in the test days, usual daily miss before them."""
    w = fit_weights(panel.y[:pre], panel.x[:pre], panel.prior, ridge)
    expected = np.asarray(panel.x @ w, dtype=np.float64)
    lift = float((panel.y[pre:] - expected[pre:]).sum() / expected[pre:].sum())
    miss = float(np.sqrt(((panel.y[:pre] - expected[:pre]) ** 2).mean()))
    return w, expected, lift, max(miss, 1e-9)


def analyze(
    sales: F64, treated: Sequence[int], days: Sequence[int], pre: int, *, level: float = 0.90
) -> Effect:
    """`days` are row numbers of `sales`: `pre` days without a test, then the test days."""
    rows = sales[np.asarray(days)]
    control = [r for r in range(sales.shape[1]) if r not in set(treated) and rows[:pre, r].any()]
    if len(control) < MIN_CONTROL:
        raise ValueError("not enough regions that kept their ads")
    panel = make_panel(rows[:, [*treated, *control]], range(len(treated)), range(len(rows)), pre)
    ridge = choose_ridge(panel, pre)
    w, expected, lift, miss = _gap(panel, pre, ridge)

    # The same analysis for each region in which nothing happened. Small regions are noisier, so
    # every gap is measured in units of the region's own daily miss.
    placebos: dict[int, float] = {}
    sizes = []
    for i, region in enumerate(control):
        _, _, moved, usual = _gap(
            make_panel(rows[:, control], [i], range(len(rows)), pre), pre, ridge
        )
        placebos[region] = moved
        sizes.append(moved / usual)
    error = miss * float(np.sqrt(np.mean(np.square(sizes))))
    dof = len(control) - 1
    half = student_quantile(level, dof) * error
    base = float(expected[pre:].sum()) * panel.level
    return Effect(
        lift=lift,
        low=lift - half,
        high=lift + half,
        error=error,
        p_value=1 - student(lift / max(error, 1e-12), dof),
        missing=-lift * base,
        base=base,
        actual=(panel.y * panel.level).tolist(),
        expected=(expected * panel.level).tolist(),
        weights={r: float(v) for r, v in zip(control, w, strict=True) if v > 0.005},
        placebos=placebos,
        fit_error=miss,
        ridge=ridge,
    )


# -- before the test ---------------------------------------------------------------------------


def placebo_lifts(
    sales: F64, treated: Sequence[int], pre: int, test: int, *, every: int = 7
) -> list[float]:
    """Run the analysis on past windows in which nothing was switched off."""
    out = []
    for end in range(len(sales), pre + test - 1, -every):
        days = range(end - pre - test, end)
        panel = make_panel(sales, treated, days, pre)
        w = fit_weights(panel.y[:pre], panel.x[:pre], panel.prior, 1.0, steps=120)
        expected = panel.x[pre:] @ w
        out.append(float((panel.y[pre:] - expected).sum() / expected.sum()))
    return out


@dataclass(frozen=True)
class Design:
    regions: list[int]
    share: float  # of sales
    noise: float  # standard deviation of the lift when nothing happens
    mde: float  # smallest effect that is found 4 times out of 5
    placebos: list[float] = field(default_factory=list)


def design(
    sales: F64,
    *,
    test: int,
    pre: int,
    daily_orders: float,
    min_share: float = 0.2,
    max_share: float = 0.4,
    exclude: Sequence[int] = (),
    keep: int = 5,
) -> list[Design]:
    """Which regions to switch off? The candidates whose past the others predict best."""
    regions = [r for r in range(sales.shape[1]) if r not in set(exclude)]
    share = sales.sum(axis=0) / sales.sum()
    weeks = len(sales) // 7
    if weeks < 4 or len(sales) < pre + test:
        return []
    weekly = sales[len(sales) - weeks * 7 :].reshape(weeks, 7, -1).sum(axis=1)
    total = weekly.sum(axis=1)
    ranked: list[tuple[float, tuple[int, ...]]] = []
    for size in range(2, 7):
        for group in itertools.combinations(regions, size):
            part = float(share[list(group)].sum())
            if not min_share <= part <= max_share:
                continue
            inside = weekly[:, group].sum(axis=1)
            ratio = np.log(np.maximum(inside, 1e-9) / np.maximum(total - inside, 1e-9))
            ranked.append((float(ratio.std()), group))
    ranked.sort()
    out = []
    for _, group in ranked[: keep * 3]:
        lifts = placebo_lifts(sales, group, pre, test)
        # The best of many candidates was also lucky in the past. Chance alone sets a floor.
        part = float(share[list(group)].sum())
        spread = max(
            float(np.sqrt(np.mean(np.square(lifts)))) if lifts else 0.0,
            counting_noise(daily_orders, part, test),
        )
        dof = sales.shape[1] - len(group) - 1
        # Found with 80% power: the 90% threshold plus the 80% quantile (both ends: 60%).
        reach = student_quantile(0.90, dof) + student_quantile(0.60, dof)
        out.append(
            Design(
                regions=list(group), share=part, noise=spread, mde=reach * spread, placebos=lifts
            )
        )
    return sorted(out, key=lambda d: d.mde)[:keep]


def counting_noise(daily_orders: float, share: float, days: int, spread: float = 0.45) -> float:
    """Noise of the lift that chance alone causes: orders arrive at random, with random baskets."""
    inside = daily_orders * share * days
    outside = daily_orders * (1 - share) * days
    if inside <= 0 or outside <= 0:
        return 1.0
    return math.sqrt((1 + spread**2) * (1 / inside + 1 / outside))


# -- after the test ----------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationFactor:
    factor: float
    low: float
    high: float


# How far off a click-based model is before any experiment: the scale of log(real / modelled), and
# the degrees of freedom of its distribution. Most channels are within a factor of 3, but ads that
# nobody clicks and ads on the shop's own name are off by 10 and more, so the tails are heavy.
PRIOR_SPREAD, PRIOR_DOF = 1.0, 3
FACTORS: F64 = np.exp(np.linspace(math.log(0.02), math.log(25), 1400))


def _log_prior() -> F64:
    """What is known about the factor before any test: a log-t distribution whose *average* is 1.

    Credit is money, so averages count. If the average were not 1, a test that found out nothing
    would still move money.
    """
    centre, logs = 0.0, np.log(FACTORS)
    for _ in range(60):
        surprise = ((logs - centre) / PRIOR_SPREAD) ** 2 / PRIOR_DOF
        density = np.asarray(-(PRIOR_DOF + 1) / 2 * np.log1p(surprise), dtype=np.float64)
        mass = np.exp(density)
        centre -= math.log(float((mass * FACTORS).sum() / mass.sum()))
    return density


LOG_PRIOR = _log_prior()


def calibrate(measured: float, error: float, attributed: float) -> CalibrationFactor:
    """How much of a channel's attributed ROAS is real, given the ROAS measured by experiment.

    Bayes' rule on a grid. A precise experiment decides the result, a vague one hardly moves it.
    The factor is the average of everything that the experiment leaves possible.
    """
    grid = FACTORS
    if attributed <= 0 or error <= 0:
        return CalibrationFactor(1.0, 1.0, 1.0)
    log_density = LOG_PRIOR - 0.5 * ((measured - grid * attributed) / error) ** 2
    mass = np.exp(log_density - log_density.max())  # the grid is even in log(factor)
    mass /= mass.sum()
    cdf = np.cumsum(mass)
    return CalibrationFactor(
        factor=float((mass * grid).sum()),
        low=float(grid[int(np.searchsorted(cdf, 0.05))]),
        high=float(grid[int(np.searchsorted(cdf, 0.95))]),
    )
