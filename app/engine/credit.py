"""Attribution rules: how much of an order each visit before it gets.

Every model answers with weights; `split_exact` turns weights into money. Money is always whole
minor units (fils), and for every order and every model the parts add up to exactly the order's
value.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from app.content.channels import DIRECT

RULE_MODELS = ("first_touch", "last_touch", "last_non_direct", "linear", "position", "time_decay")
DATA_MODELS = ("markov", "shapley")
MODELS = (*RULE_MODELS, *DATA_MODELS)
MICRO = 1_000_000  # orders are counted in millionths, so a fraction of an order is an integer too
MAX_PATH = 60  # visits considered per order; a longer history keeps its first and latest visits


@dataclass(frozen=True, slots=True)
class Touch:
    """A visit that came from somewhere."""

    id: int
    channel: str
    campaign_id: UUID | None
    at: datetime


def split_exact(total: int, weights: Sequence[float]) -> list[int]:
    """Largest-remainder split of an integer: the parts follow the weights and sum to `total`."""
    if not weights:
        return []
    scale = math.fsum(weights)
    shares = (
        [w / scale for w in weights] if scale > 0 else [1 / len(weights)] * len(weights)
    )  # no information: split evenly
    raw = [total * s for s in shares]
    parts = [math.floor(x) for x in raw]
    missing = total - sum(parts)
    by_remainder = sorted(range(len(raw)), key=lambda i: (parts[i] - raw[i], i))
    for i in by_remainder[:missing]:
        parts[i] += 1
    return parts


def _position(n: int) -> list[float]:
    if n == 1:
        return [1.0]
    if n == 2:
        return [0.5, 0.5]
    return [0.4, *([0.2 / (n - 2)] * (n - 2)), 0.4]


def decay(at: datetime, until: datetime, half_life_days: float) -> float:
    return float(0.5 ** (max(0.0, (until - at).total_seconds()) / 86_400 / half_life_days))


def creditable(touches: Sequence[Touch]) -> list[int]:
    """Positions that may receive credit. A direct visit says nothing about marketing, so it counts
    only when the path has nothing else (the convention of Google Analytics 4)."""
    marketing = [i for i, t in enumerate(touches) if t.channel != DIRECT]
    return marketing or list(range(len(touches)))


def rule_weights(
    model: str, touches: Sequence[Touch], ordered_at: datetime, half_life_days: float = 7.0
) -> list[float]:
    """Weights (sum 1) of a rule-based model for visits sorted by time."""
    n = len(touches)
    out = [0.0] * n
    if n == 0:
        return out
    # First and last touch are deliberately naive: they also credit direct visits.
    if model == "first_touch":
        out[0] = 1.0
        return out
    if model == "last_touch":
        out[-1] = 1.0
        return out
    keep = creditable(touches)
    if model == "last_non_direct":
        weights = [0.0] * (len(keep) - 1) + [1.0]
    elif model == "linear":
        weights = [1 / len(keep)] * len(keep)
    elif model == "position":
        weights = _position(len(keep))
    elif model == "time_decay":
        weights = [decay(touches[i].at, ordered_at, half_life_days) for i in keep]
        total = math.fsum(weights)
        weights = [w / total for w in weights] if total > 0 else [1 / len(keep)] * len(keep)
    else:
        raise ValueError(f"unknown rule {model!r}")
    for i, w in zip(keep, weights, strict=True):
        out[i] = w
    return out


def trim_path[T](touches: Sequence[T]) -> list[T]:
    if len(touches) <= MAX_PATH:
        return list(touches)
    return [touches[0], *touches[-(MAX_PATH - 1) :]]
