"""What went wrong in the last hours? Detectors on hourly series, as pure functions.

Each hour is compared with the same hour of the previous weeks, because shops have a strong rhythm:
silence at 5 in the morning is normal, silence at 9 in the evening is an outage. Counts are judged
with the Poisson distribution, so a quiet shop does not raise alarms about two missing visits.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

F64 = npt.NDArray[np.float64]
WEEK = 168


@dataclass(frozen=True)
class Finding:
    kind: str
    severity: str  # info | warning | critical
    subject: str  # channel or campaign, "" for the whole shop
    start: int  # first and last hour (included)
    end: int
    data: dict[str, Any]


def same_hour_average(series: F64, hour: int, *, weeks: int = 4) -> float | None:
    """Mean of the same weekday and hour, with the hours next to it, in the weeks before."""
    values = []
    for back in range(1, weeks + 1):
        centre = hour - back * WEEK
        if centre - 1 < 0:
            break
        values.append(float(series[centre - 1 : centre + 2].mean()))
    return float(np.mean(values)) if values else None


def poisson_at_most(count: float, mean: float) -> float:
    """P(N <= count) for a Poisson variable."""
    if mean <= 0:
        return 1.0
    term = total = math.exp(-mean)
    for k in range(1, int(count) + 1):
        term *= mean / k
        total += term
    return min(1.0, total)


def poisson_at_least(count: float, mean: float) -> float:
    return 1.0 if count <= 0 else max(0.0, 1 - poisson_at_most(count - 1, mean))


def runs(hours: Sequence[int], *, gap: int = 1) -> list[tuple[int, int]]:
    """Consecutive hours as (first, last)."""
    out: list[tuple[int, int]] = []
    for hour in sorted(hours):
        if out and hour - out[-1][1] <= gap:
            out[-1] = (out[-1][0], hour)
        else:
            out.append((hour, hour))
    return out


def tracking_gap(visits: F64, orders: F64, start: int, stop: int) -> list[Finding]:
    """Orders keep coming from the shop's server, but the browser reports (almost) no visits."""
    silent = []
    for hour in range(max(start, WEEK + 1), stop):
        usual = same_hour_average(visits, hour)
        if usual is None or usual < 12:
            continue
        if visits[hour] < 0.25 * usual and poisson_at_most(visits[hour], usual) < 1e-6:
            silent.append(hour)
    out = []
    for first, last in runs(silent, gap=2):
        hours = slice(first, last + 1)
        usual = sum(same_hour_average(visits, h) or 0.0 for h in range(first, last + 1))
        out.append(
            Finding(
                "tracking_gap",
                "critical",
                "",
                first,
                last,
                {
                    "hours": last - first + 1,
                    "visits": int(visits[hours].sum()),
                    "usualVisits": round(usual),
                    "orders": int(orders[hours].sum()),
                },
            )
        )
    return out


def spend_spike(
    spend: F64, start: int, stop: int, subject: str, *, factor: float = 3.0, floor: float = 0.0
) -> list[Finding]:
    """A campaign spends several times its usual amount for this hour: usually a typing mistake.

    `floor` is the extra spend per hour that is worth a message."""
    hot = []
    for hour in range(max(start, WEEK), stop):
        usual = [spend[hour - 24 * d] for d in range(1, 8) if hour - 24 * d >= 0]
        typical = float(np.median(usual)) if usual else 0.0
        if typical > 0 and spend[hour] > factor * typical and spend[hour] - typical > floor:
            hot.append(hour)
    out = []
    for first, last in runs(hot):
        hours = range(first, last + 1)
        usual_total = sum(
            float(np.median([spend[h - 24 * d] for d in range(1, 8) if h - 24 * d >= 0]))
            for h in hours
        )
        spent = float(spend[first : last + 1].sum())
        out.append(
            Finding(
                "spend_spike",
                "critical" if spent > 5 * usual_total else "warning",
                subject,
                first,
                last,
                {
                    "hours": len(hours),
                    "spend": spent,
                    "usualSpend": usual_total,
                    "factor": round(spent / usual_total, 1) if usual_total else None,
                },
            )
        )
    return out


def bot_traffic(
    sessions: F64, engaged: F64, day_start: int, subject: str, *, floor: int = 100
) -> Finding | None:
    """A day with far more visits than usual of which hardly any does anything."""
    if day_start < 7 * 24:
        return None
    day = slice(day_start, day_start + 24)
    count, active = float(sessions[day].sum()), float(engaged[day].sum())
    past = [
        float(sessions[day_start - 24 * d : day_start - 24 * (d - 1)].sum())
        for d in (*range(1, 15),)
        if day_start - 24 * d >= 0
    ]
    usual = float(np.median(past)) if past else 0.0
    before = slice(max(0, day_start - 28 * 24), day_start)
    usual_rate = float(engaged[before].sum()) / max(1.0, float(sessions[before].sum()))
    if count < floor or count < 2 * usual or usual_rate <= 0:
        return None
    extra = count - usual
    extra_rate = max(0.0, active - usual * usual_rate) / extra
    if extra_rate > 0.2 * usual_rate:
        return None
    return Finding(
        "bot_traffic",
        "warning",
        subject,
        day_start,
        day_start + 23,
        {
            "visits": int(count),
            "usualVisits": round(usual),
            "engagedRate": round(active / count, 3),
            "usualEngagedRate": round(usual_rate, 3),
        },
    )


def utm_missing(
    tagged: F64, untagged: F64, day_start: int, subject: str, *, floor: int = 15
) -> Finding | None:
    """Visits from ads (they carry a click id) that do not say which campaign sent them."""
    day = slice(day_start, day_start + 24)
    without, with_tag = float(untagged[day].sum()), float(tagged[day].sum())
    if without < floor or without / (without + with_tag) < 0.10:
        return None
    return Finding(
        "utm_missing",
        "warning",
        subject,
        day_start,
        day_start + 23,
        {"visits": int(without), "share": round(without / (without + with_tag), 3)},
    )


def roas_drop(
    spend: F64, revenue: F64, day: int, subject: str, *, drop: float = 0.35
) -> Finding | None:
    """The last 3 days earned far less per dirham than the 4 weeks before, beyond chance.

    Both are daily and counted on the day of the *order*, where no late orders are missing.
    """
    if day < 30:
        return None
    recent, past = slice(day - 2, day + 1), slice(day - 30, day - 2)
    money, before = float(spend[recent].sum()), float(spend[past].sum())
    if money <= 0 or before <= 0:
        return None
    now, usual = float(revenue[recent].sum()) / money, float(revenue[past].sum()) / before
    if usual <= 0 or now > (1 - drop) * usual:
        return None
    # 3-day blocks of the past show how much the number moves on its own.
    blocks = [
        float(revenue[d : d + 3].sum()) / float(spend[d : d + 3].sum())
        for d in range(day - 30, day - 4, 3)
        if spend[d : d + 3].sum() > 0
    ]
    noise = float(np.std(np.log(np.maximum(blocks, 1e-6)))) if len(blocks) >= 5 else 0.3
    if math.log(usual / max(now, 1e-6)) < 2.0 * noise:
        return None
    return Finding(
        "roas_drop",
        "warning",
        subject,
        (day - 2) * 24,
        day * 24 + 23,
        {"roas": round(now, 2), "usualRoas": round(usual, 2), "change": round(now / usual - 1, 3)},
    )
