"""What the demo market looks like from the outside: the events a real shop would send.

A shopper is a number inside the simulator. Outside there are only cookies, emails and order ids,
and they pass through the same inbox, the same hashing and the same rules as real traffic.
"""

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import numpy as np

from app.content.channels import KEYS
from app.content.regions import REGION_KEYS
from app.pipeline.ids import hash_id
from app.pipeline.inbox import Incoming
from app.sim.scenario import BOTS, OUTAGE, UNTAGGED
from app.sim.world import CAMPAIGNS, HOUR_WEIGHTS, DayDetail, Population, Schedule

# How the links of each channel are tagged: utm_source, utm_medium, click id.
LINKS = {
    "meta_prospecting": ("facebook", "paid_social", "fbclid"),
    "meta_retargeting": ("instagram", "paid_social", "fbclid"),
    "google_brand": ("google", "cpc", "gclid"),
    "google_generic": ("google", "cpc", "gclid"),
    "tiktok": ("tiktok", "paid_social", "ttclid"),
    "snapchat": ("snapchat", "paid_social", "sccid"),
    "influencers": ("creators", "influencer", ""),
    "email": ("klaviyo", "email", ""),
    "whatsapp": ("whatsapp", "message", ""),
}
REFERRERS = {
    "organic_search": "google.com",
    "ai_assistants": "chatgpt.com",
    "organic_social": "instagram.com",
    "referral": "majlis-edit.example",
}
PAGES = ("/", "/collections/oud", "/products/rose-candle", "/products/hammam-set", "/gifts")


@dataclass(frozen=True, slots=True)
class HourStat:
    campaign: str
    at: datetime
    spend_minor: int
    impressions: int
    clicks: int
    platform_orders: float
    platform_revenue_minor: int


def _unit(text: str) -> float:
    """A number between 0 and 1 that always belongs to the same text."""
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=6).digest()) / (1 << 48)


class Emitter:
    def __init__(
        self,
        key: bytes,
        start_day: date,
        utc_offset_minutes: int,
        population: Population,
        schedule: Schedule,
    ) -> None:
        self.key = key
        self.start_day = start_day
        self.offset = timedelta(minutes=utc_offset_minutes)
        self.population = population
        self.schedule = schedule

    def midnight(self, day: int) -> datetime:
        local = datetime.combine(self.start_day + timedelta(days=day), time(0), tzinfo=UTC)
        return local - self.offset

    def _hash(self, kind: str, value: str) -> str:
        return hash_id(self.key, kind, value)

    def _visit(
        self, event: str, at: datetime, device: str, campaign: int, channel: str, **more: object
    ) -> Incoming:
        payload: dict[str, object] = {
            "session": self._hash("session", event),
            "device": self._hash("device", device),
            **more,
        }
        if campaign >= 0:
            source, medium, click = LINKS[channel]
            payload["clickId"] = click
            if not more.get("untagged"):
                name = CAMPAIGNS[campaign].key
                payload.update(source=source, medium=medium, campaign=name)
            payload.pop("untagged", None)
        elif channel in REFERRERS:
            payload["referrer"] = REFERRERS[channel]
        return Incoming(f"v:{event}", "visit", "demo", at, payload)

    def events(self, d: DayDetail) -> list[Incoming]:
        """Visits, browser orders and server orders of one day, by time."""
        start, out = self.midnight(d.day), []
        pop = self.population

        def lost(at: datetime) -> bool:
            hour = (at - start).total_seconds() / 3600
            return d.day == OUTAGE.day and OUTAGE.from_hour <= hour < OUTAGE.to_hour

        persons, channels = d.s_person.tolist(), d.s_channel.tolist()
        campaigns, minutes = d.s_campaign.tolist(), d.s_minute.tolist()
        devices, engaged = d.s_device.tolist(), d.s_engaged.tolist()
        logins = d.s_login.tolist()
        regions, consent = pop.region[d.s_person].tolist(), pop.consent[d.s_person].tolist()
        for i, person in enumerate(persons):
            at = start + timedelta(minutes=round(minutes[i], 2))
            if not consent[i] or lost(at):
                continue
            name = CAMPAIGNS[campaigns[i]].key if campaigns[i] >= 0 else ""
            more: dict[str, object] = {
                "region": REGION_KEYS[regions[i]],
                "form": "desktop" if devices[i] else "mobile",
                "engaged": engaged[i],
                "landing": PAGES[person % len(PAGES)],
            }
            if logins[i]:
                more["ids"] = [["customer", self._hash("customer", f"C{person}")]]
            if name == UNTAGGED[0] and d.day in UNTAGGED[1]:
                more["untagged"] = True
            out.append(
                self._visit(
                    f"{d.day}-{i}",
                    at,
                    f"{person}-{devices[i]}",
                    campaigns[i],
                    KEYS[channels[i]],
                    **more,
                )
            )
        if d.day in BOTS[1]:
            index = next(i for i, c in enumerate(CAMPAIGNS) if c.key == BOTS[0])
            for i in range(BOTS[2]):
                at = start + timedelta(minutes=1440 * _unit(f"bot-{d.day}-{i}"))
                region = REGION_KEYS[i % len(REGION_KEYS)]
                out.append(
                    self._visit(
                        f"{d.day}-bot{i}",
                        at,
                        f"bot-{d.day}-{i}",
                        index,
                        "tiktok",
                        region=region,
                        form="desktop",
                        landing="/",
                    )
                )

        for i, person in enumerate(d.o_person.tolist()):
            at = start + timedelta(minutes=round(float(d.o_minute[i]), 2))
            order = f"SS-{d.day + 100:03d}{i:03d}"
            minor = round(float(d.o_value[i]) * 100)
            allowed = bool(pop.consent[person])
            region = REGION_KEYS[pop.region[person]]
            if allowed and not lost(at):
                device = f"{person}-{devices[int(d.o_session[i])]}"
                payload: dict[str, object] = {
                    "orderId": order,
                    "grossMinor": minor,
                    "device": self._hash("device", device),
                }
                out.append(Incoming(f"b:{order}", "order", "browser", at, payload))
            payload = {
                "orderId": order,
                "grossMinor": minor,
                "region": region,
                "consent": allowed,
                "new": bool(d.o_first[i]),
            }
            if allowed:
                payload["ids"] = [
                    ["customer", self._hash("customer", f"C{person}")],
                    ["email", self._hash("email", f"shopper{person}@mail.example")],
                ]
            out.append(
                Incoming(f"s:{order}", "order", "server", at + timedelta(seconds=2), payload)
            )
        out.sort(key=lambda e: e.at)
        return out

    def refunds(self, orders: Iterable[tuple[str, datetime, int]], day: int) -> list[Incoming]:
        """About 4% of orders come back, 2 to 9 days later; half of them only in part."""
        out = []
        for order, at, gross in orders:
            luck = _unit(f"refund:{order}")
            if luck >= 0.04:
                continue
            delay = 2 + int(luck / 0.04 * 8)
            moment = at + timedelta(days=delay, minutes=-30)
            if not self.midnight(day) <= moment < self.midnight(day + 1):
                continue
            share = 1.0 if _unit(f"share:{order}") < 0.5 else 0.4
            payload = {"refundId": f"R-{order}", "orderId": order}
            amount = round(gross * share)
            out.append(
                Incoming(
                    f"r:{order}", "refund", "server", moment, {**payload, "amountMinor": amount}
                )
            )
        return out

    def stats(self, d: DayDetail) -> list[HourStat]:
        """The day's ad spend and the platforms' own claims, spread over the hours."""
        start, out = self.midnight(d.day), []
        usual = HOUR_WEIGHTS / HOUR_WEIGHTS.sum()
        for i, campaign in enumerate(CAMPAIGNS):
            if d.c_impressions[i] <= 0 and d.c_claimed_orders[i] <= 0:
                continue
            weights, clicks = usual, float(d.c_clicks[i])
            for spike in self.schedule.spikes:
                if spike.campaign == campaign.key and spike.day == d.day:
                    extra = np.zeros(24)
                    extra[spike.hours[0] : spike.hours[1]] = 1 / (spike.hours[1] - spike.hours[0])
                    weights = (usual + (spike.factor - 1) * extra) / spike.factor
            if campaign.key == BOTS[0] and d.day in BOTS[1]:
                clicks += BOTS[2]
            for hour in range(24):
                w = float(weights[hour])
                out.append(
                    HourStat(
                        campaign=campaign.key,
                        at=start + timedelta(hours=hour),
                        spend_minor=round(float(d.c_spend[i]) * w * 100),
                        impressions=round(float(d.c_impressions[i]) * w),
                        clicks=round(clicks * w),
                        platform_orders=round(float(d.c_claimed_orders[i]) * w, 4),
                        platform_revenue_minor=round(float(d.c_claimed_value[i]) * w * 100),
                    )
                )
        return out
