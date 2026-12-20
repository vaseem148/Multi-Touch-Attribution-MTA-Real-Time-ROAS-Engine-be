"""Markov-chain attribution (Anderl et al. 2016).

Journeys become a random walk: start -> channel -> channel -> order, or -> nothing. The removal
effect of a channel is the share of orders that would be lost if every walk that reaches it ended
there. A channel that leads to orders through other channels gets credit for it, which no rule can
do.

A chain of order 2 remembers the last two channels. The Bayesian information criterion decides
whether the extra memory is worth its parameters.
"""

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

Path = tuple[str, ...]
State = tuple[str, ...]
F64 = npt.NDArray[np.float64]


@dataclass(frozen=True)
class MarkovModel:
    order: int
    base_rate: float  # P(order) of a journey under the chain
    removal: dict[str, float]  # share of orders lost without the channel
    weights: dict[str, float]  # removal effects scaled to sum to 1
    bic: dict[int, float] = field(default_factory=dict)
    # order-1 transition probabilities, for the journey graph
    transitions: dict[str, dict[str, float]] = field(default_factory=dict)


def _walk(path: Path, order: int) -> list[State]:
    """The states a path visits; a state is the last `order` channels."""
    return [tuple(path[max(0, i + 1 - order) : i + 1]) for i in range(len(path))]


def _count(paths: Mapping[Path, tuple[int, int]], order: int) -> tuple[list[State], F64, F64, F64]:
    index: dict[State, int] = {(): 0}
    moves: dict[tuple[int, int], float] = defaultdict(float)
    wins: dict[int, float] = defaultdict(float)
    ends: dict[int, float] = defaultdict(float)
    for path, (converted, lost) in paths.items():
        here = 0
        for state in _walk(path, order):
            there = index.setdefault(state, len(index))
            moves[here, there] += converted + lost
            here = there
        wins[here] += converted
        ends[here] += lost
    n = len(index)
    q, r, lost_ = np.zeros((n, n)), np.zeros(n), np.zeros(n)
    for (a, b), k in moves.items():
        q[a, b] += k
    for a, k in wins.items():
        r[a] += k
    for a, k in ends.items():
        lost_[a] += k
    return list(index), q, r, lost_


def _order_probability(q: F64, r: F64) -> float:
    """P(absorbed in "order" | start) = start row of (I - Q)^-1 r."""
    return float(np.linalg.solve(np.eye(len(q)) - q, r)[0])


def _bic(q: F64, r: F64, lost: F64) -> float:
    table = np.column_stack([q, r, lost])
    rows = table.sum(axis=1, keepdims=True)
    seen = table > 0
    p = np.divide(table, rows, out=np.zeros_like(table), where=rows > 0)
    log_likelihood = float((table[seen] * np.log(p[seen])).sum())
    parameters = int((seen.sum(axis=1) - 1).clip(min=0).sum())
    return parameters * math.log(max(table.sum(), 2)) - 2 * log_likelihood


def _fit_order(
    paths: Mapping[Path, tuple[int, int]], order: int
) -> tuple[float, dict[str, float], float]:
    states, q, r, lost = _count(paths, order)
    score = _bic(q, r, lost)
    rows = q.sum(axis=1) + r + lost
    scale = np.divide(1.0, rows, out=np.zeros_like(rows), where=rows > 0)
    q, r = q * scale[:, None], r * scale
    base = _order_probability(q, r)
    removal: dict[str, float] = {}
    for channel in sorted({s[-1] for s in states if s}):
        into = np.array([bool(s) and s[-1] == channel for s in states])
        without = q.copy()
        without[:, into] = 0.0  # the walk ends instead of entering the channel
        removal[channel] = max(0.0, 1 - _order_probability(without, r) / base) if base > 0 else 0.0
    return base, removal, score


def fit(
    paths: Mapping[Path, tuple[int, int]], orders: Sequence[int] = (1, 2), max_states: int = 400
) -> MarkovModel:
    """`paths` maps a channel sequence to (journeys with an order, journeys without)."""
    paths = {p: k for p, k in paths.items() if p and sum(k) > 0}
    if not paths or not any(k[0] for k in paths.values()):
        return MarkovModel(order=1, base_rate=0.0, removal={}, weights={})
    fits: dict[int, tuple[float, dict[str, float], float]] = {}
    for order in orders:
        if order > 1 and len({s for p in paths for s in _walk(p, order)}) > max_states:
            continue
        fits[order] = _fit_order(paths, order)
    best = min(fits, key=lambda k: fits[k][2])
    base, removal, _ = fits[best]
    total = math.fsum(removal.values())
    weights = {c: v / total for c, v in removal.items()} if total > 0 else {}
    states, q, r, lost = _count(paths, 1)
    names = ["start" if not s else s[0] for s in states]
    table: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        out = float(q[i].sum() + r[i] + lost[i])
        if out <= 0:
            continue
        row = {names[j]: float(q[i, j] / out) for j in np.flatnonzero(q[i])}
        row["order"], row["none"] = float(r[i] / out), float(lost[i] / out)
        table[name] = row
    return MarkovModel(
        order=best,
        base_rate=base,
        removal=removal,
        weights=weights,
        bic={k: v[2] for k, v in fits.items()},
        transitions=table,
    )
