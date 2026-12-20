"""The right to be forgotten."""

from typing import Any

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import AppError
from app.modules.workspaces.models import Workspace
from app.pipeline.apply import lock_workspace
from app.pipeline.ids import identifiers


async def erase(
    session: AsyncSession,
    ws: Workspace,
    key: bytes,
    *,
    email: str | None,
    phone: str | None,
    customer: str | None,
) -> dict[str, Any]:
    """Every identifier of the person is replaced by random values, so that nothing can be linked
    again: not their past visits, and not a cookie that is still in their browser."""
    ids = identifiers(key, ws.currency, email=email, phone=phone, customer=customer)
    if not ids:
        raise AppError("NO_IDENTIFIER", "Enter an email, a phone number or a customer number", 422)
    await lock_workspace(session, ws.id)
    params: dict[str, Any] = {"w": ws.id}
    people = list(
        await session.scalars(
            text(
                """SELECT DISTINCT i.person_id FROM identities i
                   JOIN unnest(CAST(:k AS text[]), CAST(:h AS text[])) AS x(kind, hash)
                     ON i.kind = x.kind AND i.hash = x.hash WHERE i.workspace_id = :w"""
            ),
            {**params, "k": [k for k, _ in ids], "h": [h for _, h in ids]},
        )
    )
    if not people:
        return {"found": False, "visits": 0, "orders": 0}
    params["p"] = people
    devices = list(
        await session.scalars(
            text(
                """SELECT device_id FROM touchpoints WHERE workspace_id = :w AND person_id = ANY(:p)
                   UNION SELECT l.device_id FROM device_logins l
                     JOIN identities i ON i.id = l.identity_id
                    WHERE i.workspace_id = :w AND i.person_id = ANY(:p)"""
            ),
            params,
        )
    )
    # The inbox still holds recent events with the same hashes.
    await session.execute(
        text(
            """DELETE FROM events e WHERE e.workspace_id = :w AND (
                 e.payload ->> 'device' IN (SELECT hash FROM devices WHERE id = ANY(:d))
                 OR EXISTS (SELECT 1 FROM jsonb_array_elements(
                        CASE jsonb_typeof(e.payload -> 'ids') WHEN 'array'
                          THEN e.payload -> 'ids' ELSE '[]' END) AS x(pair)
                      JOIN identities i ON i.kind = x.pair ->> 0 AND i.hash = x.pair ->> 1
                     WHERE i.workspace_id = :w AND i.person_id = ANY(:p)))"""
        ),
        {**params, "d": devices},
    )
    visits = await session.execute(
        text(
            """UPDATE touchpoints
                  SET session_hash = replace(CAST(gen_random_uuid() AS text), '-', '')
                WHERE workspace_id = :w AND person_id = ANY(:p) RETURNING id"""
        ),
        params,
    )
    await session.execute(  # their amounts are already part of the orders
        text(
            """DELETE FROM refunds r USING orders o
                WHERE o.workspace_id = :w AND o.person_id = ANY(:p)
                  AND r.workspace_id = :w AND r.external_order_id = o.external_id"""
        ),
        params,
    )
    orders = await session.execute(
        text(
            """UPDATE orders SET identity_id = NULL, device_id = NULL, consent = false,
                      external_id = 'erased-' || CAST(gen_random_uuid() AS text)
                WHERE workspace_id = :w AND person_id = ANY(:p) RETURNING id"""
        ),
        params,
    )
    counted = {"visits": len(visits.all()), "orders": len(orders.all())}
    # Logins go with the identifiers (foreign key).
    await session.execute(
        text("DELETE FROM identities WHERE workspace_id = :w AND person_id = ANY(:p)"), params
    )
    await session.execute(
        text(
            """UPDATE devices SET hash = replace(CAST(gen_random_uuid() AS text), '-', '')
                WHERE id = ANY(:d)"""
        ),
        {"d": devices},
    )
    return {"found": True, **counted}
