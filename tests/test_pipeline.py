"""The promise of the pipeline: the credit depends on which events arrived, and on nothing else.

Browsers retry, servers send webhooks twice and hours late, and a person can be recognised after the
order. Hypothesis invents such streams; every one is applied once in order and once shuffled, cut
into random batches and with repetitions. Both runs must end in the same journeys, the same credit
and the same rollups, to the last fils.
"""

import random
import uuid
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.db import Database
from app.engine.credit import MICRO, MODELS
from app.engine.shapley import ConversionModel
from app.pipeline.apply import (
    Batch,
    LoginSeen,
    OrderSeen,
    RefundSeen,
    Scope,
    Visit,
    apply_batch,
    rescore,
)
from app.pipeline.credits import Scorer

from .factories import make_team

START = datetime(2026, 3, 1, 19, 30, tzinfo=UTC)  # half an hour before midnight in the Gulf
DEVICES = ("phone", "laptop", "tablet")
PEOPLE = (("email", "a"), ("email", "b"), ("phone", "p"), ("customer", "c"))
CHANNELS = ("google_brand", "google_generic", "meta_prospecting", "tiktok", "direct", "email")
TRAINED = Scorer(
    markov={"google_brand": 0.5, "meta_prospecting": 0.2, "tiktok": 0.3},
    shapley=ConversionModel(
        channels=CHANNELS,
        intercept=-2.0,
        coefficients={
            "google_brand": 1.2,
            "google_generic": 0.7,
            "meta_prospecting": 0.3,
            "tiktok": 0.0,
            "direct": 0.9,
            "email": 0.4,
        },
        half_life_days=7.0,
    ),
)
Event = Visit | LoginSeen | OrderSeen | RefundSeen

# Few distinct minutes, so that events often fall on the same moment or into the same visit; 45 days,
# so that some visits are too old to count.
moments = st.one_of(
    st.integers(0, 45 * 24 * 4).map(lambda q: START + timedelta(minutes=15 * q)),
    st.integers(0, 30).map(lambda q: START + timedelta(minutes=5 * q)),
)
known = st.lists(st.sampled_from(PEOPLE), min_size=1, max_size=2, unique=True).map(tuple)
idents = st.one_of(st.just(()), known)


@st.composite
def streams(draw: st.DrawFn) -> list[Event]:
    events: list[Event] = []
    for n in range(draw(st.integers(1, 9))):
        visit = Visit(
            session=f"s{n}",
            device=draw(st.sampled_from(DEVICES)),
            at=draw(moments),
            channel=draw(st.sampled_from(CHANNELS)),
            region=draw(st.sampled_from((None, "dubai", "riyadh"))),
            form=draw(st.sampled_from(("mobile", "desktop"))),
            engaged=draw(st.booleans()),
            ids=draw(idents),
        )
        events.append(visit)
        if draw(st.booleans()):  # the tracker reports a visit again once it is engaged
            later = visit.at + timedelta(minutes=draw(st.sampled_from((0, 3, 12, 40))))
            events.append(replace(visit, engaged=True, at=later, ids=draw(idents)))
    logins = st.builds(LoginSeen, st.sampled_from(DEVICES), moments, known)
    events += draw(st.lists(logins, max_size=3))
    for n in range(draw(st.integers(1, 4))):
        order = OrderSeen(
            external_id=f"o{n}",
            at=draw(moments),
            gross_minor=draw(st.integers(0, 99_999)),
            source="browser",
            device=draw(st.sampled_from((None, *DEVICES))),
            ids=draw(idents),
            region=draw(st.sampled_from((None, "dubai", "doha"))),
            consent=draw(st.integers(0, 5)) > 0,
            shop_says_new=draw(st.sampled_from((None, None, True, False))),
        )
        copies = draw(st.sampled_from(("browser", "server", "both")))
        if copies != "server":
            events.append(order)
        if copies != "browser":
            server = replace(
                order, source="server", ids=draw(idents), consent=draw(st.integers(0, 5)) > 0
            )
            for hours in range(draw(st.integers(1, 2))):  # the shop may change an order
                version = order.at + timedelta(hours=hours) if hours else None
                amount = draw(st.integers(0, 99_999))
                events.append(replace(server, gross_minor=amount, changed_at=version))
        events += [
            RefundSeen(f"r{n}-{k}", f"o{n}", amount, draw(moments))
            for k, amount in enumerate(draw(st.lists(st.integers(1, 60_000), max_size=2)))
        ]
    return events


def batch_of(events: list[Event]) -> Batch:
    batch = Batch()
    for event in events:
        match event:
            case Visit():
                batch.visits.append(event)
            case LoginSeen():
                batch.logins.append(event)
            case OrderSeen():
                batch.orders.append(event)
            case RefundSeen():
                batch.refunds.append(event)
    return batch


@dataclass(frozen=True)
class Picture:
    """Everything the reports can see, without database ids."""

    journeys: list[tuple[Any, ...]]
    rollups: dict[tuple[Any, ...], tuple[int, ...]]
    traffic: dict[tuple[Any, ...], tuple[int, ...]]
    people: set[frozenset[str]]


async def picture(session: AsyncSession, workspace_id: uuid.UUID) -> Picture:
    w = {"w": workspace_id}
    journeys = await session.execute(
        text(
            """SELECT o.external_id, o.at, o.gross_minor, o.refunded_minor, o.region, o.is_new,
                      o.source, o.consent, t.seq, v.session_hash, t.channel, t.touched_at,
                      t.revenue, t.orders
                 FROM orders o LEFT JOIN order_touches t ON t.order_id = o.id
                 LEFT JOIN touchpoints v ON v.id = t.touch_id
                WHERE o.workspace_id = :w ORDER BY o.external_id, t.seq"""
        ),
        w,
    )
    rollups = await session.execute(
        text(
            """SELECT basis, model, day, channel, revenue_minor, orders_micro, new_revenue_minor,
                      new_orders_micro
                 FROM rollup_daily WHERE workspace_id = :w"""
        ),
        w,
    )
    traffic = await session.execute(
        text("SELECT hour, channel, sessions, engaged FROM traffic_hourly WHERE workspace_id = :w"),
        w,
    )
    seen = await session.execute(
        text(
            """SELECT v.person_id, v.session_hash FROM touchpoints v WHERE v.workspace_id = :w
               UNION ALL SELECT i.person_id, i.kind || i.hash FROM identities i
                WHERE i.workspace_id = :w"""
        ),
        w,
    )
    people: dict[int, set[str]] = defaultdict(set)
    for person, name in seen:
        people[person].add(name)
    return Picture(
        journeys=[tuple(tuple(v) if isinstance(v, list) else v for v in row) for row in journeys],
        # Cells that went back to zero may stay behind; the reports add them up.
        rollups={tuple(r[:4]): tuple(r[4:]) for r in rollups if any(r[4:])},
        traffic={tuple(r[:2]): tuple(r[2:]) for r in traffic if any(r[2:])},
        people={frozenset(names) for names in people.values()},
    )


def check_totals(found: Picture) -> None:
    """Every model gives away exactly what the order was worth, and the rollups add up."""
    credit: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    parts: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    net: dict[str, int] = {}
    for row in found.journeys:
        name, gross, refunded, revenue, orders = row[0], row[2], row[3], row[12], row[13]
        net[name] = max(gross - refunded, 0)
        credit[name].append(revenue)
        parts[name].append(orders)
    for name, rows in credit.items():
        assert [sum(v) for v in zip(*rows, strict=True)] == [net[name]] * len(MODELS)
        counted = MICRO if net[name] else 0
        assert [sum(v) for v in zip(*parts[name], strict=True)] == [counted] * len(MODELS)
        assert all(v >= 0 for row in rows for v in row)
    for basis in ("order", "touch"):
        for model in MODELS:
            booked = sum(v[0] for k, v in found.rollups.items() if k[:2] == (basis, model))
            assert booked == sum(net.values()), (basis, model)


@given(events=streams(), seed=st.integers(0, 2**32 - 1))
@settings(
    max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
async def test_order_batching_and_repetition_do_not_matter(
    db: Database, settings: Settings, events: list[Event], seed: int
) -> None:
    async with db.session() as session, session.begin():
        ids = [(await make_team(db, settings)).id for _ in range(2)]
        calm, wild = (Scope(i, 240, TRAINED) for i in ids)
        await apply_batch(session, calm, batch_of(sorted(events, key=lambda e: e.at)))

        chance = random.Random(seed)
        mixed = events + chance.sample(events, chance.randint(0, len(events)))
        chance.shuffle(mixed)
        while mixed:
            size = chance.randint(1, len(mixed))
            await apply_batch(session, wild, batch_of(mixed[:size]))
            mixed = mixed[size:]
        expected, found = (
            await picture(session, calm.workspace_id),
            await picture(session, wild.workspace_id),
        )
        assert found.people == expected.people
        assert found.journeys == expected.journeys
        assert found.traffic == expected.traffic
        assert found.rollups == expected.rollups
        check_totals(found)

        # Scoring everything again with the same model changes nothing.
        await rescore(session, wild)
        assert (await picture(session, wild.workspace_id)) == found


async def _apply(db: Database, scope: Scope, *events: Event) -> None:
    async with db.session() as session, session.begin():
        await apply_batch(session, scope, batch_of(list(events)))


async def _credits(db: Database, scope: Scope, model: str) -> dict[str, dict[str, int]]:
    """Order -> session (or "-") -> credited minor units."""
    async with db.session() as session:
        found = await picture(session, scope.workspace_id)
    check_totals(found)
    out: dict[str, dict[str, int]] = defaultdict(dict)
    for row in found.journeys:
        out[row[0]][row[9] or "-"] = row[12][MODELS.index(model)]
    return out


def _visit(session: str, device: str, hours: float, channel: str, **more: Any) -> Visit:
    return Visit(session, device, START + timedelta(hours=hours), channel, **more)


async def test_a_login_after_the_order_connects_the_phone(db: Database, settings: Settings) -> None:
    """Ad on the phone, order on the laptop. The phone is recognised days later."""
    scope = Scope((await make_team(db, settings)).id, 240)
    ann = (("email", "ann"),)
    await _apply(
        db,
        scope,
        _visit("ad", "phone", 0, "tiktok"),
        _visit("home", "laptop", 20, "direct"),
        OrderSeen("o1", START + timedelta(hours=21), 30_000, device="laptop", ids=ann),
    )
    assert (await _credits(db, scope, "last_non_direct"))["o1"] == {"home": 30_000}
    await _apply(db, scope, LoginSeen("phone", START + timedelta(days=3), ann))
    assert (await _credits(db, scope, "last_non_direct"))["o1"] == {"ad": 30_000, "home": 0}


async def test_a_family_tablet_does_not_merge_two_people(db: Database, settings: Settings) -> None:
    scope = Scope((await make_team(db, settings)).id, 240)
    ann, bob = (("email", "ann"),), (("email", "bob"),)
    await _apply(
        db,
        scope,
        _visit("ann-1", "tablet", 0, "tiktok"),
        LoginSeen("tablet", START + timedelta(minutes=12), ann),
        _visit("bob-1", "tablet", 30, "email"),
        LoginSeen("tablet", START + timedelta(hours=30, minutes=12), bob),
        OrderSeen("ann", START + timedelta(hours=40), 10_000, ids=ann),
        OrderSeen("bob", START + timedelta(hours=41), 20_000, ids=bob),
    )
    credit = await _credits(db, scope, "linear")
    assert credit["ann"] == {"ann-1": 10_000} and credit["bob"] == {"bob-1": 20_000}


async def test_whoever_signs_in_during_the_visit_owns_it(db: Database, settings: Settings) -> None:
    """Also when an anonymous order follows, and when the visitor was known from its start."""
    scope = Scope((await make_team(db, settings)).id, 240)
    ann, bob = (("email", "ann"),), (("email", "bob"),)
    await _apply(
        db,
        scope,
        _visit("ann-1", "tablet", 0, "tiktok", ids=ann),
        LoginSeen("tablet", START + timedelta(minutes=20), bob),
        _visit("bob-2", "tablet", 24, "email"),
        LoginSeen("tablet", START + timedelta(hours=24, minutes=55), bob),
        OrderSeen("bob", START + timedelta(hours=25), 20_000, device="tablet"),
        OrderSeen("ann", START + timedelta(hours=26), 10_000, ids=ann),
    )
    credit = await _credits(db, scope, "linear")
    assert credit["ann"] == {"ann-1": 10_000} and credit["bob"] == {"bob-2": 20_000}


async def test_visits_count_for_30_days_and_refunds_wait_for_their_order(
    db: Database, settings: Settings
) -> None:
    scope = Scope((await make_team(db, settings)).id, 240)
    await _apply(db, scope, RefundSeen("r1", "late", 4_000, START + timedelta(days=41)))
    await _apply(
        db,
        scope,
        _visit("old", "phone", 0, "tiktok"),
        _visit("new", "phone", 24 * 31, "email"),
        OrderSeen("late", START + timedelta(days=40), 10_000, device="phone"),
    )
    assert (await _credits(db, scope, "first_touch"))["late"] == {"new": 6_000}
    await _apply(db, scope, RefundSeen("r2", "late", 90_000, START + timedelta(days=42)))
    assert (await _credits(db, scope, "first_touch"))["late"] == {"new": 0}


async def test_orders_without_consent_are_counted_but_not_followed(
    db: Database, settings: Settings
) -> None:
    scope = Scope((await make_team(db, settings)).id, 240)
    order = OrderSeen("quiet", START + timedelta(hours=2), 5_000, device=None, consent=False)
    await _apply(db, scope, _visit("ad", "phone", 0, "tiktok"), order)
    assert (await _credits(db, scope, "linear"))["quiet"] == {"-": 5_000}


async def test_the_server_copy_of_an_order_wins(db: Database, settings: Settings) -> None:
    scope = Scope((await make_team(db, settings)).id, 240)
    at = START + timedelta(hours=1)
    real = OrderSeen("o", at, 12_345, source="server", device="phone")
    await _apply(db, scope, _visit("ad", "phone", 0, "tiktok"), real)
    await _apply(db, scope, replace(real, source="browser", gross_minor=1))
    assert (await _credits(db, scope, "linear"))["o"] == {"ad": 12_345}


async def test_a_changed_order_replaces_the_old_one_also_when_it_comes_first(
    db: Database, settings: Settings
) -> None:
    scope = Scope((await make_team(db, settings)).id, 240)
    old = OrderSeen("o", START + timedelta(hours=1), 10_000, device="phone")
    new = replace(old, gross_minor=15_000, changed_at=START + timedelta(hours=5))
    await _apply(db, scope, _visit("ad", "phone", 0, "tiktok"), new)
    await _apply(db, scope, old)
    assert (await _credits(db, scope, "linear"))["o"] == {"ad": 15_000}
