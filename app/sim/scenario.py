"""The story of the demo shop's first months: experiments, sales and accidents."""

from dataclasses import dataclass, replace
from typing import Any

from app.sim.world import BudgetChange, Pause, Schedule, Spike

HALF = ("dubai", "abu_dhabi", "al_ain", "jeddah", "madinah", "doha")
OTHER_HALF = (
    *("sharjah", "ajman", "ras_al_khaimah", "riyadh", "dammam", "kuwait_city"),
    *("manama", "muscat"),
)
FIVE = ("dubai", "abu_dhabi", "jeddah", "dammam", "madinah")
# The shop's experiments: channel, regions switched off, first day, day after the last. The last one
# is still running when the demo starts. Half of the market is off each time: with about 95 orders a
# day, smaller tests could not tell a useful channel from a useless one.
TESTS = (
    Pause("google_brand", HALF, 28, 49),
    Pause("tiktok", OTHER_HALF, 63, 91),
    Pause("meta_prospecting", FIVE, 105, 133),
    Pause("meta_retargeting", FIVE, 154, 182),
)
TYPO = Spike("sc_story", 150, 4.0, (13, 18))  # somebody typed one zero too many


@dataclass(frozen=True)
class Outage:
    """The tracking script was missing after a release: the browser sent nothing."""

    day: int
    from_hour: int
    to_hour: int


OUTAGE = Outage(143, 14, 20)
UNTAGGED = ("gg_pmax", range(136, 139))  # a campaign went live without its utm tags
BOTS = ("tt_spark", range(159, 162), 400)  # campaign, days, fake clicks a day


def history(days: int) -> Schedule:
    return Schedule(
        pauses=tuple(p for p in TESTS if p.start < days),
        spikes=(TYPO,) if days > TYPO.day else (),
    )


def to_json(schedule: Schedule) -> dict[str, Any]:
    return {
        "pauses": [[p.channel, list(p.regions), p.start, p.end] for p in schedule.pauses],
        "budgets": [[b.start, dict(b.factors)] for b in schedule.budgets],
        "spikes": [[s.campaign, s.day, s.factor, list(s.hours)] for s in schedule.spikes],
    }


def from_json(data: dict[str, Any]) -> Schedule:
    return Schedule(
        pauses=tuple(Pause(c, tuple(r), a, b) for c, r, a, b in data.get("pauses", [])),
        budgets=tuple(BudgetChange(start, factors) for start, factors in data.get("budgets", [])),
        spikes=tuple(Spike(c, d, f, (h[0], h[1])) for c, d, f, h in data.get("spikes", [])),
    )


def change_schedule(
    state: Any,
    *,
    add: Pause | BudgetChange | None = None,
    cut: tuple[str, int, int] | None = None,
) -> None:
    """Store a decision that was made today. The past of the schedule never changes.

    `cut` ends the pause of a channel (channel, its first day, new end).
    """
    now = from_json(state.schedule)
    pauses, budgets = list(now.pauses), list(now.budgets)
    if isinstance(add, Pause):
        pauses.append(add)
    elif isinstance(add, BudgetChange):
        budgets = [*(b for b in budgets if b.start != add.start), add]
    if cut is not None:
        channel, start, end = cut
        ended = [
            replace(p, end=max(p.start, min(p.end, end)))
            if (p.channel, p.start) == (channel, start)
            else p
            for p in pauses
        ]
        pauses = [p for p in ended if p.end > p.start]
    state.schedule = to_json(replace(now, pauses=tuple(pauses), budgets=tuple(budgets)))
