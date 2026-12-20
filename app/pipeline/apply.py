"""Turn a batch of events into visits, orders and credited revenue.

Everything happens in one transaction, under one lock per workspace, with a handful of set-based
statements whatever the size of the batch. The result depends only on *which* events arrived, not on
their order, how they were batched or how often they were delivered:

* identifiers connect people no matter which event came first,
* a repeated visit keeps its earliest time and stays "engaged" once it was,
* an order's server copy wins over its browser copy, and refunds wait for their order,
* the credit of every order that may have changed is computed again from its full journey, and only
  the difference goes into the rollups.

`tests/test_pipeline.py` checks this with random, shuffled and duplicated event streams.
"""

import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, timedelta
from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import metrics
from app.engine.credit import MODELS, Touch, trim_path
from app.pipeline.credits import CreditRow, Scorer
from app.pipeline.identity import Groups, Login, owner_at
from app.pipeline.ids import Ident, strongest
from app.pipeline.models import NO_CAMPAIGN

SOURCE_RANK = {"import": 0, "browser": 1, "server": 2}
EARLIEST = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class Visit:
    session: str  # hashes
    device: str
    at: datetime
    channel: str
    campaign_id: uuid.UUID | None = None
    region: str | None = None
    form: str = "mobile"
    engaged: bool = False
    ids: tuple[Ident, ...] = ()


@dataclass(frozen=True, slots=True)
class LoginSeen:
    device: str
    at: datetime
    ids: tuple[Ident, ...]


@dataclass(frozen=True, slots=True)
class OrderSeen:
    external_id: str
    at: datetime
    gross_minor: int
    source: str = "server"
    device: str | None = None
    ids: tuple[Ident, ...] = ()
    region: str | None = None
    consent: bool = True
    shop_says_new: bool | None = None
    changed_at: datetime | None = None  # the shop's version of the order; None: never changed

    @property
    def version(self) -> datetime:
        return self.changed_at or self.at


@dataclass(frozen=True, slots=True)
class RefundSeen:
    refund_id: str
    external_order_id: str
    amount_minor: int
    at: datetime


@dataclass
class Batch:
    visits: list[Visit] = field(default_factory=list)
    logins: list[LoginSeen] = field(default_factory=list)
    orders: list[OrderSeen] = field(default_factory=list)
    refunds: list[RefundSeen] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.visits) + len(self.logins) + len(self.orders) + len(self.refunds)


@dataclass(frozen=True)
class Scope:
    """The workspace settings that the pipeline needs."""

    workspace_id: uuid.UUID
    utc_offset_minutes: int = 240
    scorer: Scorer = field(default_factory=Scorer)

    def local_day(self, at: datetime) -> date:
        return (at.astimezone(UTC) + timedelta(minutes=self.utc_offset_minutes)).date()


@dataclass
class Applied:
    new_visits: int = 0
    new_orders: int = 0
    merged_people: int = 0
    scored_orders: int = 0
    order_ids: dict[str, int] = field(default_factory=dict)  # external id -> row, for this batch


async def lock_workspace(session: AsyncSession, workspace_id: uuid.UUID) -> None:
    """Only one writer per workspace at a time. Released at the end of the transaction."""
    await session.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 7))"),
        {"key": f"nisba:{workspace_id}"},
    )


async def apply_batch(
    session: AsyncSession, scope: Scope, batch: Batch, *, credit: bool = True
) -> Applied:
    """Process a batch inside the caller's transaction.

    Large imports pass `credit=False` and call `rescore` once at the end.
    """
    await lock_workspace(session, scope.workspace_id)
    work = _Work(session, scope)
    with metrics.BATCH_LATENCY.time():
        return await work.run(batch, credit=credit)


async def rescore(
    session: AsyncSession, scope: Scope, *, since: datetime | None = None, chunk: int = 1000
) -> int:
    """Compute the credit of existing orders again, for example with a newly trained model."""
    await lock_workspace(session, scope.workspace_id)
    statement = "SELECT id FROM orders WHERE workspace_id = :w AND at >= :since ORDER BY at, id"
    found = await session.scalars(
        text(statement), {"w": scope.workspace_id, "since": since or EARLIEST}
    )
    ids = list(found.all())
    work = _Work(session, scope)
    for start in range(0, len(ids), chunk):
        await work.credit_orders(ids[start : start + chunk])
    return len(ids)


async def insert_rows(
    session: AsyncSession,
    table: str,
    columns: dict[str, tuple[str, Sequence[Any]]],
    tail: str = "",
) -> Any:
    """INSERT any number of rows in one statement. `columns`: name -> (SQL type, values).

    Table and column names come from the code, never from a request.
    """
    names = list(columns)
    arrays = ", ".join(f"CAST(:{n} AS {columns[n][0]}[])" for n in names)
    statement = f"INSERT INTO {table} ({', '.join(names)}) SELECT * FROM unnest({arrays}) {tail}"  # noqa: S608
    return await session.execute(text(statement), {n: list(columns[n][1]) for n in names})


def _some[V: (str, bool)](a: V | None, b: V | None) -> V | None:
    """One of two optional values, the same one whichever comes first."""
    if a is None or b is None:
        return b if a is None else a
    return min(a, b)


def merge_visits(a: Visit, b: Visit) -> Visit:
    """The same session reported twice: facts of the earlier report, engagement of either.

    The identifiers are left out on purpose: two people can sign in during one visit, and that
    does not make them one person.
    """
    first = min(a, b, key=lambda v: (v.at, v.channel, str(v.campaign_id or ""), v.form, v.device))
    return replace(first, engaged=a.engaged or b.engaged, region=_some(a.region, b.region), ids=())


def merge_orders(a: OrderSeen, b: OrderSeen) -> OrderSeen:
    """The same order reported twice: the shop's server knows better than the browser, and its
    newest version counts."""
    best = min(
        a,
        b,
        key=lambda o: (-SOURCE_RANK[o.source], -o.version.timestamp(), o.at, o.gross_minor),
    )
    consent = a.consent and b.consent
    return replace(
        best,
        consent=consent,
        device=_some(a.device, b.device) if consent else None,
        ids=tuple(sorted({*a.ids, *b.ids})) if consent else (),
        region=_some(a.region, b.region),
        shop_says_new=_some(a.shop_says_new, b.shop_says_new),
    )


@dataclass
class _StoredOrder:
    id: int
    seen: OrderSeen
    columns: dict[str, Any]
    identity_person: int | None
    person_id: int | None


class _Work:
    def __init__(self, session: AsyncSession, scope: Scope) -> None:
        self.session = session
        self.scope = scope
        self.w = scope.workspace_id
        self.identities: dict[Ident, tuple[int, int]] = {}  # -> row id, person
        self.devices: dict[str, int] = {}
        self.logins: dict[int, list[Login]] = {}
        # Orders of these people have to be scored again if they were placed after the given time.
        self.touched: dict[int, datetime] = {}
        self.dirty_orders: set[int] = set()
        self.dirty_people: set[int] = set()  # their first order may be another one now
        self.out = Applied()

    async def rows(self, statement: str, **params: Any) -> Sequence[Any]:
        return (await self.session.execute(text(statement), params)).all()

    def touch(self, person: int, at: datetime) -> None:
        self.touched[person] = min(at, self.touched.get(person, at))

    async def run(self, batch: Batch, *, credit: bool = True) -> Applied:
        visits: dict[str, Visit] = {}
        for visit in batch.visits:
            known = visits.get(visit.session)
            visits[visit.session] = merge_visits(known, visit) if known else visit
        copies = [o if o.consent else replace(o, device=None, ids=()) for o in batch.orders]
        orders: dict[str, OrderSeen] = {}
        for order in copies:
            before = orders.get(order.external_id)
            orders[order.external_id] = merge_orders(before, order) if before else order

        # Who signed in, and when, comes from every single report, not from the merged ones.
        # Otherwise it would matter which reports happened to share a batch.
        stored = await self._stored_orders(list(orders))
        together = [v.ids for v in batch.visits if v.ids]
        together += [entry.ids for entry in batch.logins if entry.ids]
        together += [o.ids for o in copies if o.ids]
        await self._resolve_people(together, orders.values(), stored)
        await self._load_devices(visits.values(), batch.logins, orders.values())
        signed_in = await self._write_logins([*batch.visits, *batch.logins])
        signed_in |= await self._write_orders(orders, stored, batch.refunds)
        await self._load_logins(
            {self.devices[v.device] for v in visits.values()}
            | {self.devices[o.device] for o in orders.values() if o.device}
            | signed_in
        )
        await self._write_visits(visits)
        await self._reassign(signed_in)
        await self._place_orders(orders)
        await self._mark_first_orders()
        if credit:
            late = await self._orders_after_touches()
            await self.credit_orders(sorted(self.dirty_orders | late))
        return self.out

    # -- people and devices --------------------------------------------------------------------

    async def _resolve_people(
        self,
        reported: Iterable[tuple[Ident, ...]],
        orders: Iterable[OrderSeen],
        stored: dict[str, _StoredOrder],
    ) -> None:
        """Identifiers that were reported together belong to one person."""
        orders = list(orders)
        together = [*reported, *(o.ids for o in orders if o.ids)]
        wanted = sorted({i for ids in together for i in ids})
        if not wanted:
            return
        for kind, value, row_id, person in await self.rows(
            """SELECT i.kind, i.hash, i.id, i.person_id FROM identities i
               JOIN unnest(CAST(:kinds AS text[]), CAST(:hashes AS text[])) AS w(kind, hash)
                 ON i.kind = w.kind AND i.hash = w.hash
               WHERE i.workspace_id = :w""",
            w=self.w,
            kinds=[k for k, _ in wanted],
            hashes=[h for _, h in wanted],
        ):
            self.identities[kind, value] = (row_id, person)

        groups: Groups[Ident | int] = Groups()  # identifiers and existing people
        for ident in wanted:
            groups.find(ident)
        for ident, (_, person) in self.identities.items():
            groups.join([ident, person])
        for ids in together:
            groups.join(ids)
        for order in orders:  # new identifiers for an order that already had one
            before = stored.get(order.external_id)
            if order.ids and before and before.identity_person is not None:
                groups.join([order.ids[0], before.identity_person])

        person_of: dict[Ident | int, int] = {}
        unknown: list[Ident | int] = []
        losers: list[int] = []
        winners: list[int] = []
        for root, members in groups.members().items():
            people = sorted(m for m in members if isinstance(m, int))
            if not people:
                unknown.append(root)
                continue
            person_of[root] = people[0]
            for loser in people[1:]:
                losers.append(loser)
                winners.append(people[0])
        if unknown:
            numbers = await self.rows(
                "SELECT nextval('people_seq') FROM generate_series(1, :n)", n=len(unknown)
            )
            person_of.update({r: n for r, (n,) in zip(unknown, numbers, strict=True)})
        if losers:
            await self._merge(losers, winners)

        missing = [i for i in wanted if i not in self.identities]
        if missing:
            for kind, value, row_id, person in await insert_rows(
                self.session,
                "identities",
                {
                    "workspace_id": ("uuid", [self.w] * len(missing)),
                    "kind": ("text", [k for k, _ in missing]),
                    "hash": ("text", [h for _, h in missing]),
                    "person_id": ("bigint", [person_of[groups.find(i)] for i in missing]),
                },
                "RETURNING kind, hash, id, person_id",
            ):
                self.identities[kind, value] = (row_id, person)
        for ident, (row_id, _) in list(self.identities.items()):
            self.identities[ident] = (row_id, person_of[groups.find(ident)])

    async def _merge(self, losers: list[int], winners: list[int]) -> None:
        """Two known people turned out to be one: everything moves to the older number."""
        self.out.merged_people += len(losers)
        for table in ("identities", "touchpoints", "orders"):
            statement = f"""
                UPDATE {table} t SET person_id = m.winner
                  FROM unnest(CAST(:l AS bigint[]), CAST(:w AS bigint[])) AS m(loser, winner)
                 WHERE t.person_id = m.loser"""  # noqa: S608
            await self.session.execute(text(statement), {"l": losers, "w": winners})
        for winner in winners:
            self.touch(winner, EARLIEST)
            self.dirty_people.add(winner)

    async def _load_devices(
        self,
        visits: Iterable[Visit],
        logins: Iterable[LoginSeen],
        orders: Iterable[OrderSeen],
    ) -> None:
        wanted = {v.device for v in visits} | {entry.device for entry in logins}
        wanted |= {o.device for o in orders if o.device}
        hashes = sorted(wanted)
        if not hashes:
            return
        for value, device in await self.rows(
            "SELECT hash, id FROM devices WHERE workspace_id = :w AND hash = ANY(:h)",
            w=self.w,
            h=hashes,
        ):
            self.devices[value] = device
        missing = [h for h in hashes if h not in self.devices]
        if missing:
            for value, device in await insert_rows(
                self.session,
                "devices",
                {"workspace_id": ("uuid", [self.w] * len(missing)), "hash": ("text", missing)},
                "RETURNING hash, id",
            ):
                self.devices[value] = device

    async def _write_logins(self, reports: Iterable[Visit | LoginSeen]) -> set[int]:
        """Returns the devices on which somebody signed in at a moment we did not know about."""
        rows = sorted(
            {
                (self.devices[seen.device], seen.at, self.identities[strongest(seen.ids)][0])
                for seen in reports
                if seen.ids
            }
        )
        if not rows:
            return set()
        added = await insert_rows(
            self.session,
            "device_logins",
            {
                "device_id": ("bigint", [r[0] for r in rows]),
                "at": ("timestamptz", [r[1] for r in rows]),
                "identity_id": ("bigint", [r[2] for r in rows]),
            },
            "ON CONFLICT DO NOTHING RETURNING device_id",
        )
        return {device for (device,) in added}

    async def _load_logins(self, devices: set[int]) -> None:
        """Who used these devices, and when. An order with a customer on a device counts too."""
        if not devices:
            return
        for device, at, kind, value, person in await self.rows(
            """SELECT l.device_id, l.at, i.kind, i.hash, i.person_id
                 FROM device_logins l JOIN identities i ON i.id = l.identity_id
                WHERE l.device_id = ANY(:d)
               UNION ALL
               SELECT o.device_id, o.at, i.kind, i.hash, i.person_id
                 FROM orders o JOIN identities i ON i.id = o.identity_id
                WHERE o.device_id = ANY(:d)""",
            d=sorted(devices),
        ):
            self.logins.setdefault(device, []).append((at, kind, value, person))
        for entries in self.logins.values():
            entries.sort()

    # -- visits ----------------------------------------------------------------------------------

    async def _write_visits(self, visits: dict[str, Visit]) -> None:
        if not visits:
            return
        known: dict[str, tuple[int, int, Visit]] = {}
        for row in await self.rows(
            """SELECT t.id, t.session_hash, t.person_id, t.at, t.channel, t.campaign_id, t.region,
                      t.form, t.engaged, d.hash AS device
                 FROM touchpoints t JOIN devices d ON d.id = t.device_id
                WHERE t.workspace_id = :w AND t.session_hash = ANY(:s)""",
            w=self.w,
            s=list(visits),
        ):
            old = Visit(
                session=row.session_hash,
                device=row.device,
                at=row.at,
                channel=row.channel,
                campaign_id=row.campaign_id,
                region=row.region,
                form=row.form,
                engaged=row.engaged,
            )
            known[row.session_hash] = (row.id, row.person_id, old)

        traffic: dict[tuple[datetime, str, uuid.UUID], list[int]] = {}

        def count(visit: Visit, sign: int) -> None:
            hour = visit.at.replace(minute=0, second=0, microsecond=0)
            key = (hour, visit.channel, visit.campaign_id or NO_CAMPAIGN)
            cell = traffic.setdefault(key, [0, 0])
            cell[0] += sign
            cell[1] += sign * visit.engaged

        new: list[tuple[Visit, int, int]] = []
        for session_hash, visit in visits.items():
            before = known.get(session_hash)
            if before is None:
                device = self.devices[visit.device]
                person = owner_at(self.logins.get(device, ()), visit.at, device)
                new.append((visit, device, person))
                self.touch(person, visit.at)
                count(visit, 1)
                continue
            row_id, person, old = before
            merged = replace(merge_visits(old, visit), device=old.device)
            if merged == old:
                continue
            count(old, -1)
            count(merged, 1)
            device = self.devices[old.device]
            owner = owner_at(self.logins.get(device, ()), merged.at, device)
            for who in {person, owner}:
                self.touch(who, min(old.at, merged.at))
            await self.session.execute(
                text(
                    """UPDATE touchpoints SET at = :at, channel = :channel, region = :region,
                         campaign_id = :campaign, form = :form, engaged = :engaged,
                         person_id = :person WHERE id = :id"""
                ),
                {
                    "id": row_id,
                    "person": owner,
                    "at": merged.at,
                    "channel": merged.channel,
                    "region": merged.region,
                    "campaign": merged.campaign_id,
                    "form": merged.form,
                    "engaged": merged.engaged,
                },
            )
        self.out.new_visits = len(new)
        if new:
            await insert_rows(
                self.session,
                "touchpoints",
                {
                    "workspace_id": ("uuid", [self.w] * len(new)),
                    "session_hash": ("text", [v.session for v, _, _ in new]),
                    "device_id": ("bigint", [d for _, d, _ in new]),
                    "person_id": ("bigint", [p for _, _, p in new]),
                    "at": ("timestamptz", [v.at for v, _, _ in new]),
                    "channel": ("text", [v.channel for v, _, _ in new]),
                    "campaign_id": ("uuid", [v.campaign_id for v, _, _ in new]),
                    "region": ("text", [v.region for v, _, _ in new]),
                    "form": ("text", [v.form for v, _, _ in new]),
                    "engaged": ("boolean", [v.engaged for v, _, _ in new]),
                },
            )
        cells = sorted((k, v) for k, v in traffic.items() if v != [0, 0])
        if cells:
            await insert_rows(
                self.session,
                "traffic_hourly",
                {
                    "workspace_id": ("uuid", [self.w] * len(cells)),
                    "hour": ("timestamptz", [k[0] for k, _ in cells]),
                    "channel": ("text", [k[1] for k, _ in cells]),
                    "campaign_id": ("uuid", [k[2] for k, _ in cells]),
                    "sessions": ("int", [v[0] for _, v in cells]),
                    "engaged": ("int", [v[1] for _, v in cells]),
                },
                """ON CONFLICT (workspace_id, hour, channel, campaign_id) DO UPDATE
                   SET sessions = traffic_hourly.sessions + EXCLUDED.sessions,
                       engaged = traffic_hourly.engaged + EXCLUDED.engaged""",
            )

    async def _reassign(self, devices: set[int]) -> None:
        """Somebody signed in: older visits and orders of the device may belong to them now."""
        if not devices:
            return
        for table in ("touchpoints", "orders"):
            # An order that names its customer does not depend on the device.
            only = "AND identity_id IS NULL" if table == "orders" else ""
            statement = f"""SELECT id, device_id, person_id, at FROM {table}
                             WHERE device_id = ANY(:d) {only}"""  # noqa: S608
            moves: list[tuple[int, int]] = []
            for row_id, device, person, at in await self.rows(statement, d=sorted(devices)):
                owner = owner_at(self.logins.get(device, ()), at, device)
                if owner == person:
                    continue
                moves.append((row_id, owner))
                for who in (owner, person):
                    if who is None:
                        continue
                    self.touch(who, at)
                    if table == "orders":
                        self.dirty_people.add(who)
                if table == "orders":
                    self.dirty_orders.add(row_id)
            await self._move(table, moves)

    async def _move(self, table: str, moves: Sequence[tuple[int, int | None]]) -> None:
        if not moves:
            return
        statement = f"""
            UPDATE {table} t SET person_id = m.person
              FROM unnest(CAST(:i AS bigint[]), CAST(:p AS bigint[])) AS m(id, person)
             WHERE t.id = m.id"""  # noqa: S608
        await self.session.execute(
            text(statement), {"i": [m[0] for m in moves], "p": [m[1] for m in moves]}
        )

    # -- orders ----------------------------------------------------------------------------------

    async def _stored_orders(self, external_ids: list[str]) -> dict[str, _StoredOrder]:
        if not external_ids:
            return {}
        out: dict[str, _StoredOrder] = {}
        for row in await self.rows(
            """SELECT o.id, o.external_id, o.at, o.gross_minor, o.source, o.region, o.consent,
                      o.shop_says_new, o.changed_at, o.device_id, o.identity_id, o.person_id,
                      d.hash AS device, i.kind, i.hash, i.person_id AS identity_person
                 FROM orders o LEFT JOIN devices d ON d.id = o.device_id
                 LEFT JOIN identities i ON i.id = o.identity_id
                WHERE o.workspace_id = :w AND o.external_id = ANY(:e)""",
            w=self.w,
            e=external_ids,
        ):
            ident = (row.kind, row.hash) if row.kind else None
            if ident:
                self.identities[ident] = (row.identity_id, row.identity_person)
            if row.device:
                self.devices[row.device] = row.device_id
            seen = OrderSeen(
                external_id=row.external_id,
                at=row.at,
                gross_minor=row.gross_minor,
                source=row.source,
                device=row.device,
                ids=(ident,) if ident else (),
                region=row.region,
                consent=row.consent,
                shop_says_new=row.shop_says_new,
                changed_at=row.changed_at,
            )
            out[row.external_id] = _StoredOrder(
                id=row.id,
                seen=seen,
                columns=self._order_columns(seen),
                identity_person=row.identity_person,
                person_id=row.person_id,
            )
        return out

    async def _write_orders(
        self,
        orders: dict[str, OrderSeen],
        stored: dict[str, _StoredOrder],
        refunds: list[RefundSeen],
    ) -> set[int]:
        """Insert or update orders. Returns the devices on which an order identified somebody."""
        identified: set[int] = set()
        new: list[OrderSeen] = []
        for external_id, order in orders.items():
            before = stored.get(external_id)
            merged = merge_orders(before.seen, order) if before else order
            orders[external_id] = merged
            if before is None:
                new.append(merged)
                if merged.device and merged.ids:
                    identified.add(self.devices[merged.device])
                continue
            columns = self._order_columns(merged)
            if columns == before.columns:
                continue
            self.dirty_orders.add(before.id)
            for device in (before.columns["device_id"], columns["device_id"]):
                if device is not None:
                    identified.add(device)
            if before.person_id is not None:
                self.dirty_people.add(before.person_id)
            await self.session.execute(
                text(
                    """UPDATE orders SET at = :at, gross_minor = :gross_minor, source = :source,
                         region = :region, consent = :consent, shop_says_new = :shop_says_new,
                         changed_at = :changed_at, device_id = :device_id,
                         identity_id = :identity_id WHERE id = :id"""
                ),
                {"id": before.id, **columns},
            )
        self.out.order_ids = {e: s.id for e, s in stored.items()}
        if new:
            rows = [self._order_columns(o) for o in new]
            types = {
                "at": "timestamptz",
                "gross_minor": "bigint",
                "source": "text",
                "region": "text",
                "consent": "boolean",
                "shop_says_new": "boolean",
                "changed_at": "timestamptz",
                "device_id": "bigint",
                "identity_id": "bigint",
            }
            added = await insert_rows(
                self.session,
                "orders",
                {
                    "workspace_id": ("uuid", [self.w] * len(new)),
                    "external_id": ("text", [o.external_id for o in new]),
                    **{name: (sql, [r[name] for r in rows]) for name, sql in types.items()},
                },
                "RETURNING external_id, id",
            )
            ids: dict[str, int] = {row[0]: row[1] for row in added}
            self.out.order_ids.update(ids)
            self.out.new_orders = len(ids)
            self.dirty_orders.update(ids.values())
        await self._write_refunds(refunds, [o.external_id for o in new])
        return identified

    def _order_columns(self, order: OrderSeen) -> dict[str, Any]:
        return {
            "at": order.at,
            "gross_minor": order.gross_minor,
            "source": order.source,
            "region": order.region,
            "consent": order.consent,
            "shop_says_new": order.shop_says_new,
            "changed_at": order.changed_at,
            "device_id": self.devices[order.device] if order.device else None,
            "identity_id": self.identities[strongest(order.ids)][0] if order.ids else None,
        }

    async def _write_refunds(self, refunds: list[RefundSeen], new_orders: list[str]) -> None:
        changed = set(new_orders)
        if refunds:
            unique = {r.refund_id: r for r in refunds}
            rows = [unique[k] for k in sorted(unique)]
            added = await insert_rows(
                self.session,
                "refunds",
                {
                    "workspace_id": ("uuid", [self.w] * len(rows)),
                    "refund_id": ("text", [r.refund_id for r in rows]),
                    "external_order_id": ("text", [r.external_order_id for r in rows]),
                    "amount_minor": ("bigint", [r.amount_minor for r in rows]),
                    "at": ("timestamptz", [r.at for r in rows]),
                },
                "ON CONFLICT DO NOTHING RETURNING external_order_id",
            )
            changed |= {external_id for (external_id,) in added}
        if not changed:
            return
        for (order_id,) in await self.rows(
            """UPDATE orders o SET refunded_minor = r.total
                 FROM (SELECT external_order_id, SUM(amount_minor) AS total FROM refunds
                        WHERE workspace_id = :w AND external_order_id = ANY(:e) GROUP BY 1) r
                WHERE o.workspace_id = :w AND o.external_id = r.external_order_id
                  AND o.refunded_minor <> r.total RETURNING o.id""",
            w=self.w,
            e=sorted(changed),
        ):
            self.dirty_orders.add(order_id)

    async def _place_orders(self, orders: dict[str, OrderSeen]) -> None:
        """Give every order of the batch its person."""
        if not orders:
            return
        moves: list[tuple[int, int | None]] = []
        for row_id, external_id, person in await self.rows(
            """SELECT id, external_id, person_id FROM orders
                WHERE workspace_id = :w AND external_id = ANY(:e)""",
            w=self.w,
            e=list(orders),
        ):
            order = orders[external_id]
            owner: int | None = None
            if order.ids:
                owner = self.identities[strongest(order.ids)][1]
            elif order.device:
                device = self.devices[order.device]
                owner = owner_at(self.logins.get(device, ()), order.at, device)
            self.dirty_people.update(who for who in (owner, person) if who is not None)
            if owner != person:
                moves.append((row_id, owner))
                self.dirty_orders.add(row_id)
        await self._move("orders", moves)

    async def _mark_first_orders(self) -> None:
        """An order is "new" when the person has no earlier one, unless the shop knows better."""
        if not self.dirty_people and not self.dirty_orders:
            return
        for (order_id,) in await self.rows(
            """WITH ranked AS (
                 SELECT id, COALESCE(shop_says_new, person_id IS NULL OR row_number() OVER (
                          PARTITION BY person_id ORDER BY at, external_id) = 1) AS first
                   FROM orders WHERE workspace_id = :w
                    AND (person_id = ANY(:p) OR (id = ANY(:o) AND person_id IS NULL)))
               UPDATE orders o SET is_new = ranked.first FROM ranked
                WHERE o.id = ranked.id AND o.is_new <> ranked.first RETURNING o.id""",
            w=self.w,
            p=sorted(self.dirty_people),
            o=sorted(self.dirty_orders),
        ):
            self.dirty_orders.add(order_id)

    async def _orders_after_touches(self) -> set[int]:
        if not self.touched:
            return set()
        people = sorted(self.touched)
        found = await self.rows(
            """SELECT o.id FROM orders o
               JOIN unnest(CAST(:p AS bigint[]), CAST(:a AS timestamptz[])) AS c(person, since)
                 ON o.person_id = c.person AND o.at >= c.since""",
            p=people,
            a=[self.touched[p] for p in people],
        )
        return {order_id for (order_id,) in found}

    # -- credit ----------------------------------------------------------------------------------

    async def credit_orders(self, ids: list[int]) -> None:
        """Compute the credit of these orders from their journeys and book the differences."""
        if not ids:
            return
        orders = await self.rows(
            """SELECT id, at, person_id, is_new, credited_at, credited_new,
                      GREATEST(gross_minor - refunded_minor, 0) AS net
                 FROM orders WHERE id = ANY(:ids) ORDER BY id""",
            ids=ids,
        )
        journeys: dict[int, list[tuple[int, Touch]]] = {}
        for row in await self.rows(
            """SELECT o.id AS order_id, t.id, t.channel, t.campaign_id, t.at
                 FROM orders o JOIN touchpoints t ON t.person_id = o.person_id
                  AND t.at <= o.at AND t.at > o.at - make_interval(days => :days)
                WHERE o.id = ANY(:ids) AND t.workspace_id = :w
                ORDER BY o.id, t.at, t.session_hash""",
            ids=ids,
            days=self.scope.scorer.lookback_days,
            w=self.w,
        ):
            touch = Touch(row.id, row.channel, row.campaign_id, row.at)
            journeys.setdefault(row.order_id, []).append((row.id, touch))
        before: dict[int, list[CreditRow]] = {}
        for row in await self.rows(
            """SELECT order_id, touch_id, channel, campaign_id, touched_at, revenue, orders
                 FROM order_touches WHERE order_id = ANY(:ids) ORDER BY order_id, seq""",
            ids=ids,
        ):
            before.setdefault(row.order_id, []).append(
                CreditRow(
                    touch_id=row.touch_id,
                    channel=row.channel,
                    campaign_id=row.campaign_id,
                    touched_at=row.touched_at,
                    revenue=tuple(row.revenue),
                    orders=tuple(row.orders),
                )
            )

        ledger = _Ledger(self.scope)
        rewritten: list[tuple[int, list[CreditRow]]] = []
        stamped: list[int] = []
        for order in orders:
            journey = trim_path(journeys.get(order.id, []))
            rows = self.scope.scorer.score(journey, order.at, order.net)
            old = before.get(order.id, [])
            if rows == old and (order.at, order.is_new) == (order.credited_at, order.credited_new):
                continue
            if old:
                ledger.book(old, order.credited_at, is_new=order.credited_new, sign=-1)
            ledger.book(rows, order.at, is_new=order.is_new, sign=1)
            stamped.append(order.id)
            if rows != old:
                rewritten.append((order.id, rows))
        self.out.scored_orders += len(stamped)
        metrics.ORDERS_SCORED.inc(len(stamped))
        if rewritten:
            await self._replace_credits(rewritten)
        if stamped:
            await self.session.execute(
                text(
                    "UPDATE orders SET credited_at = at, credited_new = is_new WHERE id = ANY(:ids)"
                ),
                {"ids": stamped},
            )
        await ledger.write(self.session)

    async def _replace_credits(self, rewritten: list[tuple[int, list[CreditRow]]]) -> None:
        await self.session.execute(
            text("DELETE FROM order_touches WHERE order_id = ANY(:ids)"),
            {"ids": [order_id for order_id, _ in rewritten]},
        )
        flat = [(i, seq, r) for i, rows in rewritten for seq, r in enumerate(rows)]
        # unnest() would flatten an array of arrays, so the credit arrays travel as text literals.
        await self.session.execute(
            text(
                """INSERT INTO order_touches
                     (order_id, seq, touch_id, channel, campaign_id, touched_at, revenue, orders)
                   SELECT o, s, t, c, k, a, CAST(r AS bigint[]), CAST(n AS bigint[])
                     FROM unnest(CAST(:o AS bigint[]), CAST(:s AS int[]), CAST(:t AS bigint[]),
                                 CAST(:c AS text[]), CAST(:k AS uuid[]), CAST(:a AS timestamptz[]),
                                 CAST(:r AS text[]), CAST(:n AS text[]))
                            AS x(o, s, t, c, k, a, r, n)"""
            ),
            {
                "o": [i for i, _, _ in flat],
                "s": [s for _, s, _ in flat],
                "t": [r.touch_id for _, _, r in flat],
                "c": [r.channel for _, _, r in flat],
                "k": [r.campaign_id for _, _, r in flat],
                "a": [r.touched_at for _, _, r in flat],
                "r": ["{" + ",".join(map(str, r.revenue)) + "}" for _, _, r in flat],
                "n": ["{" + ",".join(map(str, r.orders)) + "}" for _, _, r in flat],
            },
        )


Cell = tuple[str, str, date, str, uuid.UUID]  # basis, model, day, channel, campaign


class _Ledger:
    """Differences to the rollups: old credit booked with -1, new credit with +1."""

    def __init__(self, scope: Scope) -> None:
        self.scope = scope
        self.cells: dict[Cell, list[int]] = {}

    def book(self, rows: list[CreditRow], at: datetime, *, is_new: bool, sign: int) -> None:
        order_day = self.scope.local_day(at)
        for credit in rows:
            campaign = credit.campaign_id or NO_CAMPAIGN
            days = (("order", order_day), ("touch", self.scope.local_day(credit.touched_at)))
            for m, model in enumerate(MODELS):
                revenue, orders = credit.revenue[m] * sign, credit.orders[m] * sign
                if not revenue and not orders:
                    continue
                for basis, day in days:
                    key = (basis, model, day, credit.channel, campaign)
                    cell = self.cells.setdefault(key, [0, 0, 0, 0])
                    cell[0] += revenue
                    cell[1] += orders
                    if is_new:
                        cell[2] += revenue
                        cell[3] += orders

    async def write(self, session: AsyncSession) -> None:
        cells = sorted((k, v) for k, v in self.cells.items() if any(v))
        if not cells:
            return
        await insert_rows(
            session,
            "rollup_daily",
            {
                "workspace_id": ("uuid", [self.scope.workspace_id] * len(cells)),
                "basis": ("text", [k[0] for k, _ in cells]),
                "model": ("text", [k[1] for k, _ in cells]),
                "day": ("date", [k[2] for k, _ in cells]),
                "channel": ("text", [k[3] for k, _ in cells]),
                "campaign_id": ("uuid", [k[4] for k, _ in cells]),
                "revenue_minor": ("bigint", [v[0] for _, v in cells]),
                "orders_micro": ("bigint", [v[1] for _, v in cells]),
                "new_revenue_minor": ("bigint", [v[2] for _, v in cells]),
                "new_orders_micro": ("bigint", [v[3] for _, v in cells]),
            },
            """ON CONFLICT (workspace_id, basis, model, day, channel, campaign_id) DO UPDATE SET
                 revenue_minor = rollup_daily.revenue_minor + EXCLUDED.revenue_minor,
                 orders_micro = rollup_daily.orders_micro + EXCLUDED.orders_micro,
                 new_revenue_minor = rollup_daily.new_revenue_minor + EXCLUDED.new_revenue_minor,
                 new_orders_micro = rollup_daily.new_orders_micro + EXCLUDED.new_orders_micro""",
        )
