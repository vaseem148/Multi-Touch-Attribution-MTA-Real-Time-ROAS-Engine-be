"""From a journey to money: every model's credit for one order."""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.content.channels import DIRECT, UNATTRIBUTED
from app.engine.credit import (
    MICRO,
    MODELS,
    RULE_MODELS,
    Touch,
    creditable,
    decay,
    rule_weights,
    split_exact,
)
from app.engine.shapley import ConversionModel, channel_credit


@dataclass(frozen=True)
class CreditRow:
    """One visit of one order, with the credit of all models in the order of `MODELS`."""

    touch_id: int | None
    channel: str
    campaign_id: Any
    touched_at: datetime
    revenue: tuple[int, ...]
    orders: tuple[int, ...]


@dataclass(frozen=True)
class Scorer:
    """The attribution settings of a workspace and its trained models."""

    lookback_days: int = 30
    half_life_days: float = 7.0
    markov: dict[str, float] = field(default_factory=dict)
    shapley: ConversionModel | None = None

    def weights(self, touches: Sequence[Touch], at: datetime) -> list[list[float]]:
        """A row of weights for every model. Untrained models answer like the linear rule."""
        out = [rule_weights(m, touches, at, self.half_life_days) for m in RULE_MODELS]
        linear = out[RULE_MODELS.index("linear")]
        keep = creditable(touches)
        fresh = [decay(t.at, at, self.half_life_days) for t in touches]
        exposure: dict[str, float] = {}
        for touch, value in zip(touches, fresh, strict=True):
            exposure[touch.channel] = exposure.get(touch.channel, 0.0) + value
        channels = {touches[i].channel for i in keep}

        by_markov = {c: self.markov.get(c, 0.0) for c in channels}
        out.append(_spread(touches, keep, fresh, exposure, by_markov) or linear)
        by_shapley: dict[str, float] = {}
        if self.shapley is not None and channels != {DIRECT}:
            by_shapley = channel_credit(self.shapley, exposure)
        out.append(_spread(touches, keep, fresh, exposure, by_shapley) or linear)
        return out

    def score(
        self, touches: Sequence[tuple[int, Touch]], at: datetime, net_minor: int
    ) -> list[CreditRow]:
        """Split an order. `touches` is sorted by time; ids are the touchpoint rows."""
        one = MICRO if net_minor > 0 else 0
        n = len(MODELS)
        if not touches:
            return [CreditRow(None, UNATTRIBUTED, None, at, (net_minor,) * n, (one,) * n)]
        weights = self.weights([t for _, t in touches], at)
        revenue = [split_exact(net_minor, w) for w in weights]
        orders = [split_exact(one, w) for w in weights]
        return [
            CreditRow(
                touch_id=touch_id,
                channel=touch.channel,
                campaign_id=touch.campaign_id,
                touched_at=touch.at,
                revenue=tuple(revenue[m][i] for m in range(n)),
                orders=tuple(orders[m][i] for m in range(n)),
            )
            for i, (touch_id, touch) in enumerate(touches)
        ]


def _spread(
    touches: Sequence[Touch],
    keep: Sequence[int],
    fresh: Sequence[float],
    exposure: dict[str, float],
    by_channel: dict[str, float],
) -> list[float] | None:
    """Channel credit to visit credit: within a channel, fresher visits get more."""
    total = math.fsum(by_channel.values())
    if total <= 0:
        return None
    out = [0.0] * len(touches)
    for i in keep:
        channel = touches[i].channel
        share = by_channel.get(channel, 0.0)
        if share > 0 and exposure[channel] > 0:
            out[i] = share / total * fresh[i] / exposure[channel]
    return out


def scorer_from_params(
    params: dict[str, Any] | None, lookback_days: int, half_life_days: float
) -> Scorer:
    """The stored form of a training run (`ModelRun.params`)."""
    if not params:
        return Scorer(lookback_days, half_life_days)
    model = params.get("shapley")
    return Scorer(
        lookback_days=lookback_days,
        half_life_days=half_life_days,
        markov=dict(params.get("markov", {}).get("weights", {})),
        shapley=ConversionModel(
            channels=tuple(model["coefficients"]),
            intercept=model["intercept"],
            coefficients=dict(model["coefficients"]),
            half_life_days=model["halfLifeDays"],
        )
        if model
        else None,
    )
