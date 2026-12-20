"""Counterfactual Shapley attribution.

1. A conversion model learns from journeys with and without an order how much each channel's visits
   raise the chance of buying. A visit fades with a half-life, and repeated visits add less and
   less.
2. For one order, the model is asked: how likely was it with only some of the channels? The Shapley
   value averages what a channel adds over every order in which the channels could have joined. It
   is the only split that is efficient, symmetric and gives nothing to a channel that changes
   nothing.

The common shortcut, "v(S) = orders from journeys that used only S", is *not* data-driven: it always
equals an even split between the channels of a journey. That is why a model is needed.

Direct visits are in the model because they signal interest, but they are treated as given and
receive no credit when a marketing channel is present.
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import numpy.typing as npt

from app.content.channels import DIRECT

F64 = npt.NDArray[np.float64]
MAX_PLAYERS = 10  # 2^10 coalitions; more distinct channels in one journey share the last place


@dataclass(frozen=True)
class ConversionModel:
    channels: tuple[str, ...]
    intercept: float
    coefficients: dict[str, float]  # effect on the log-odds of one fresh visit's worth of log1p
    half_life_days: float
    metrics: dict[str, float] = field(default_factory=dict)

    def strength(self, exposure: float) -> float:
        return math.log1p(exposure)


def fit_logistic(x: F64, y: F64, *, l2: float = 2.0, iterations: int = 60) -> tuple[float, F64]:
    """Logistic regression with non-negative coefficients (an ad visit is not counted as harmful).

    Newton steps on the coefficients that are free, with the others held at zero, and step halving.
    """
    n, k = x.shape
    design = np.column_stack([np.ones(n), x])
    rate = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    beta = np.zeros(k + 1)
    beta[0] = math.log(rate / (1 - rate))
    penalty = np.full(k + 1, l2)
    penalty[0] = 0.0

    def loss(b: F64) -> float:
        z = design @ b
        return float(np.logaddexp(0, z).sum() - y @ z + 0.5 * (penalty * b * b).sum())

    current = loss(beta)
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-np.clip(design @ beta, -35, 35)))
        gradient = design.T @ (p - y) + penalty * beta
        free = np.ones(k + 1, dtype=bool)
        free[1:] = ~((beta[1:] <= 0) & (gradient[1:] >= 0))
        sub = design[:, free]
        hessian = (sub * (p * (1 - p))[:, None]).T @ sub + np.diag(penalty[free] + 1e-9)
        step = np.zeros(k + 1)
        step[free] = np.linalg.solve(hessian, gradient[free])
        size, improved = 1.0, False
        for _halving in range(30):
            trial = beta - size * step
            trial[1:] = np.maximum(trial[1:], 0)
            value = loss(trial)
            if value < current - 1e-10 * abs(current):
                improved = True
                break
            size /= 2
        if not improved:
            break
        beta, current = trial, value
    return float(beta[0]), beta[1:]


def auc(scores: F64, y: F64) -> float:
    """Chance that a random buyer scores above a random non-buyer (ties count half)."""
    positives = y > 0.5
    n1, n0 = int(positives.sum()), int((~positives).sum())
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores))
    ordered = scores[order]
    edges = np.flatnonzero(np.concatenate([[True], ordered[1:] != ordered[:-1], [True]]))
    for a, b in itertools.pairwise(edges):
        ranks[order[a:b]] = (a + b + 1) / 2
    return float((ranks[positives].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def fit(
    exposure: F64, converted: F64, channels: Sequence[str], half_life_days: float, *, seed: int = 7
) -> ConversionModel:
    """`exposure[j, c]` is the sum of the faded visits of channel c in journey j."""
    x = np.log1p(exposure)
    intercept, beta = fit_logistic(x, converted)
    metrics: dict[str, float] = {"journeys": float(len(x)), "orders": float(converted.sum())}
    if len(x) >= 200 and converted.sum() >= 20:
        # Held-out quality: fit on 70%, score the rest.
        train = np.random.default_rng(seed).random(len(x)) < 0.7
        if converted[train].sum() >= 10 and converted[~train].sum() >= 5:
            b0, b = fit_logistic(x[train], converted[train])
            score = b0 + x[~train] @ b
            metrics["auc"] = auc(score, converted[~train])
            p = 1 / (1 + np.exp(-score))
            metrics["predictedRate"] = float(p.mean())
            metrics["actualRate"] = float(converted[~train].mean())
    return ConversionModel(
        channels=tuple(channels),
        intercept=intercept,
        coefficients={c: float(b) for c, b in zip(channels, beta, strict=True)},
        half_life_days=half_life_days,
        metrics=metrics,
    )


@lru_cache(maxsize=MAX_PLAYERS + 1)
def _coalitions(m: int) -> tuple[F64, npt.NDArray[np.int64]]:
    """Shapley weight of every coalition (as a bit mask) that a given player can join."""
    size = np.array([int(i).bit_count() for i in range(1 << m)])
    weight = np.array(
        [
            math.factorial(s) * math.factorial(m - s - 1) / math.factorial(m) if s < m else 0.0
            for s in size
        ]
    )
    return weight, np.arange(1 << m)


def shapley_values(base: float, effects: Sequence[float]) -> list[float]:
    """Exact Shapley values of v(S) = sigmoid(base + sum of effects in S)."""
    m = len(effects)
    if m == 0:
        return []
    sums = np.full(1, base)
    for effect in effects:  # bit i of the index says whether player i is in the coalition
        sums = np.concatenate([sums, sums + effect])
    value = 1 / (1 + np.exp(-sums))
    weight, masks = _coalitions(m)
    out: list[float] = []
    for i in range(m):
        without = masks[(masks >> i) & 1 == 0]
        out.append(float((weight[without] * (value[without | (1 << i)] - value[without])).sum()))
    return out


def channel_credit(model: ConversionModel, exposures: Mapping[str, float]) -> dict[str, float]:
    """Share of one order per marketing channel (sums to 1), or {} when the model sees no effect."""
    base = model.intercept
    effects: dict[str, float] = {}
    for channel, exposure in exposures.items():
        effect = model.coefficients.get(channel, 0.0) * model.strength(exposure)
        if channel == DIRECT:
            base += effect
        else:
            effects[channel] = effect
    ranked = sorted(effects, key=lambda c: (-effects[c], c))
    players = ranked[:MAX_PLAYERS]
    values = shapley_values(base, [effects[c] for c in players])
    total = math.fsum(values)
    if total <= 0:
        return {}
    return {c: v / total for c, v in zip(players, values, strict=True) if v > 0}
