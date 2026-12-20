"""An artificial market in which the true effect of every channel is known.

Real shops can't know what an ad really caused. This one can: 60,000 invented shoppers carry a hidden
purchase *intent* that ads raise and time wears down. The simulator is run once as it happened and once
more for every channel with that channel switched off, using the same random numbers for the same person,
day and decision (common random numbers). The difference in revenue is what the channel truly caused,
including its indirect effects: without TikTok fewer people search for the brand later.

The behaviour is chosen to reproduce what makes attribution hard:

* TikTok, Snapchat and influencers mostly work through being *seen*. Few people click, so click-based
  models miss them, and their buyers arrive later through brand search or directly.
* Brand search and retargeting reach people who already want to buy. They are the last click of many
  orders and cause very few of them.
* Every platform reports an order as its own when the buyer saw its ad a day before or clicked it within
  a week to a month, so the platforms' totals add up to more orders than ads brought.

Nothing outside `app/sim` and the evaluation may read the hidden state.
"""

import io
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
import numpy.typing as npt

from app.content.channels import INDEX, PAID
from app.content.regions import REGION_INDEX, REGIONS

F32 = npt.NDArray[np.float32]
F64 = npt.NDArray[np.float64]
I32 = npt.NDArray[np.int32]
I64 = npt.NDArray[np.int64]
Bool = npt.NDArray[np.bool_]

SEED = 20261201
PERSONS = 60_000
BURN_IN = 28  # days simulated before day 0, so that the recording starts in a running market
INTENT_MAX = 4.0
INTENT_DECAY = 0.88  # a day later, 88% of the extra intent is left
BASE_INTENT = 0.31  # what people want without any ad, times their personal need
CUSTOMER_INTENT = 0.25  # people who bought before want more, once the last order is used up
RETURN_RATE = 0.0255  # chance per day and unit of intent that someone comes back to the shop
BUY_MAX, BUY_SLOPE = 0.175, 0.28  # chance that a visitor buys, rising with intent
RETARGETING_DAYS = 14
# How long each platform claims an order after a click (its default setting); after a view: 1 day.
CLICK_CLAIM_DAYS = {"meta": 7, "google": 30, "tiktok": 7, "snapchat": 28}
VIEW_CLAIM_DAYS = 1
PLATFORMS = ("meta", "google", "tiktok", "snapchat")
NEVER = -10_000


@dataclass(frozen=True, slots=True)
class CampaignSpec:
    key: str
    name: str
    channel: str
    share: float  # of the channel's budget
    click_factor: float = 1.0  # how clickable its ads are, relative to the channel
    lift_factor: float = 1.0  # how much they really move people


CAMPAIGNS: tuple[CampaignSpec, ...] = (
    CampaignSpec("mp_broad", "Meta | Broad | GCC | Video", "meta_prospecting", 0.45, 1.0, 1.15),
    CampaignSpec("mp_lookalike", "Meta | Lookalike 2% | KSA", "meta_prospecting", 0.35, 0.9, 1.05),
    CampaignSpec(
        "mp_interest", "Meta | Home decor interest | UAE", "meta_prospecting", 0.20, 1.4, 0.45
    ),
    CampaignSpec("rt_cart", "Meta | Retarget | Cart 7d", "meta_retargeting", 0.55, 1.2, 1.2),
    CampaignSpec(
        "rt_viewers", "Meta | Retarget | Viewers 14d", "meta_retargeting", 0.45, 0.8, 0.75
    ),
    CampaignSpec("gb_en", "Google | Brand | EN", "google_brand", 0.58),
    CampaignSpec("gb_ar", "Google | Brand | AR", "google_brand", 0.42),
    CampaignSpec("gg_shopping", "Google | Shopping | Candles", "google_generic", 0.50, 1.0, 1.1),
    CampaignSpec("gg_gifts", "Google | Search | Gift sets", "google_generic", 0.30, 1.0, 1.0),
    CampaignSpec("gg_pmax", "Google | PMax | GCC", "google_generic", 0.20, 1.0, 0.75),
    CampaignSpec("tt_spark", "TikTok | Spark | Unboxing", "tiktok", 0.60, 1.1, 1.2),
    CampaignSpec("tt_creator", "TikTok | Creator remix | AR", "tiktok", 0.40, 0.85, 0.7),
    CampaignSpec("sc_story", "Snapchat | Story ads | KSA", "snapchat", 0.65, 1.1, 1.1),
    CampaignSpec("sc_lens", "Snapchat | AR lens | Majlis", "snapchat", 0.35, 0.8, 0.8),
    CampaignSpec("in_home", "Influencers | Home tours", "influencers", 0.60, 1.0, 1.1),
    CampaignSpec("in_gifting", "Influencers | Gifting", "influencers", 0.40, 1.0, 0.85),
    CampaignSpec("em_weekly", "Email | Weekly edit", "email", 0.70),
    CampaignSpec("em_welcome", "Email | Welcome flow", "email", 0.30, 1.5, 1.3),
    CampaignSpec("wa_stock", "WhatsApp | Back in stock", "whatsapp", 0.60),
    CampaignSpec("wa_vip", "WhatsApp | VIP early access", "whatsapp", 0.40, 1.2, 1.2),
)
CAMPAIGN_INDEX: dict[str, int] = {c.key: i for i, c in enumerate(CAMPAIGNS)}


@dataclass(frozen=True, slots=True)
class ChannelSpec:
    """How a paid channel behaves at its usual budget, and how fast more money stops helping."""

    budget: float  # AED a day
    reach: float  # share of its users reached on a normal day
    headroom: float  # most people it can reach in a day, as a multiple of `reach`
    lift: float  # intent added by being reached
    click: float  # chance that a reached person clicks
    users: float  # share of shoppers who use the platform
    cpm: float  # AED per 1,000 impressions, for reporting only

    @property
    def steepness(self) -> float:
        return float(-np.log(1 - 1 / self.headroom))


SPECS: dict[str, ChannelSpec] = {
    "meta_prospecting": ChannelSpec(1900, 0.130, 2.2, 0.135, 0.028, 0.80, 21.0),
    "meta_retargeting": ChannelSpec(700, 0.480, 1.25, 0.010, 0.004, 0.80, 34.0),
    "google_brand": ChannelSpec(500, 0.780, 1.15, 0.0, 1.0, 0.95, 120.0),
    "google_generic": ChannelSpec(1100, 0.430, 1.9, 0.85, 1.0, 0.95, 85.0),
    "tiktok": ChannelSpec(1200, 0.150, 3.0, 0.22, 0.008, 0.55, 14.0),
    "snapchat": ChannelSpec(600, 0.090, 2.0, 0.17, 0.012, 0.45, 12.0),
    "influencers": ChannelSpec(500, 0.050, 1.8, 0.38, 0.022, 0.50, 40.0),
}
# WhatsApp and email cost little; each message has a price.
WHATSAPP_COST, EMAIL_COST = 0.14, 0.004

WEEKDAY_DEMAND = np.array([0.95, 0.94, 0.97, 1.05, 1.02, 1.09, 1.02])
# Local time of day: quiet at dawn, busiest after dinner.
HOUR_WEIGHTS = np.array(
    [
        *(0.9, 0.5, 0.3, 0.2, 0.2, 0.3, 0.5, 0.9, 1.3, 1.5, 1.6, 1.7),
        *(1.7, 1.6, 1.6, 1.7, 1.9, 2.1, 2.4, 2.9, 3.4, 3.6, 3.1, 1.9),
    ]
)
HOUR_CDF = np.concatenate([[0.0], np.cumsum(HOUR_WEIGHTS / HOUR_WEIGHTS.sum())])
PROMO_DAYS = range(70, 75)  # a sale: people buy more readily and pay 15% less


@dataclass(frozen=True, slots=True)
class Pause:
    """A channel that is off in some regions from `start` to `end` (not included): a geo holdout."""

    channel: str
    regions: tuple[str, ...]
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class BudgetChange:
    """From `start` on, channel budgets are multiplied by `factors`."""

    start: int
    factors: Mapping[str, float]


@dataclass(frozen=True, slots=True)
class Spike:
    """A budget typo: one campaign spends `factor` times its budget on one day."""

    campaign: str
    day: int
    factor: float
    hours: tuple[int, int]


@dataclass(frozen=True)
class Schedule:
    """Everything people decided: experiments, budgets, accidents. The world reacts to it."""

    pauses: tuple[Pause, ...] = ()
    budgets: tuple[BudgetChange, ...] = ()
    spikes: tuple[Spike, ...] = ()


@dataclass
class DayDetail:
    """What happened on one day, as arrays. `person` is an index into the population."""

    day: int
    # sessions, in order of time
    s_person: I64
    s_channel: I32
    s_campaign: I32  # -1 when the channel has no campaign
    s_minute: F32  # since local midnight
    s_device: I32
    s_engaged: Bool
    s_login: Bool
    # orders
    o_person: I64
    o_session: I64  # index into the sessions of the day
    o_minute: F32
    o_value: F64  # AED
    o_first: Bool  # the person's first order
    # campaigns
    c_spend: F64
    c_clicks: F64
    c_impressions: F64
    c_claimed_orders: F64
    c_claimed_value: F64


@dataclass
class Totals:
    """Revenue and orders by day and region: all a counterfactual world is needed for."""

    revenue: F64
    orders: F64


@dataclass(frozen=True)
class Population:
    region: I32
    uses: Mapping[str, Bool]
    need: F32
    value: F32
    second_device: Bool
    consent: Bool
    logs_in: F32
    region_mean: Mapping[str, F64] = field(default_factory=dict)


@lru_cache(maxsize=4)
def population(seed: int = SEED, persons: int = PERSONS) -> Population:
    rng = np.random.default_rng([seed, 1])
    shares = np.array([r.share for r in REGIONS])
    region = rng.choice(len(REGIONS), size=persons, p=shares / shares.sum()).astype(np.int32)
    saudi_kuwait = np.isin(region, [i for i, r in enumerate(REGIONS) if r.country in ("SA", "KW")])
    uses: dict[str, Bool] = {}
    for key, spec in SPECS.items():
        p = np.full(persons, spec.users)
        if key == "snapchat":  # much bigger in Saudi Arabia and Kuwait
            p = np.where(saudi_kuwait, 0.65, 0.22)
        uses[key] = rng.random(persons) < p
    uses["meta_retargeting"] = uses["meta_prospecting"]
    uses["google_generic"] = uses["google_brand"]
    return Population(
        region=region,
        uses=uses,
        need=np.exp(rng.normal(-0.18, 0.6, persons)).astype(np.float32),
        value=np.exp(rng.normal(-0.02, 0.2, persons)).astype(np.float32),
        second_device=rng.random(persons) < 0.42,
        consent=rng.random(persons) < 0.89,
        logs_in=(rng.random(persons) * 0.35).astype(np.float32),
    )


# Rows of the day's uniform draws. A row belongs to one decision, so switching a channel off does not
# shift the random numbers of the others.
_PUSH = ("meta_prospecting", "tiktok", "snapchat", "influencers")
_ROWS: dict[str, int] = {}
for _name in (
    *(f"{c}.{what}" for c in _PUSH for what in ("reach", "campaign", "click")),
    *("retarget.reach", "retarget.campaign", "retarget.click"),
    *("generic.need", "generic.reach", "generic.campaign", "generic.organic"),
    *("return.visit", "return.route", "brand.reach", "brand.campaign"),
    *("email.click", "email.campaign", "whatsapp.click", "whatsapp.campaign"),
    *("organic.visit", "ai.visit", "social.visit", "referral.visit"),
    *("buy", "value", "optin"),
):
    _ROWS[_name] = len(_ROWS)


@dataclass(frozen=True)
class Draws:
    u: F32
    detail_key: tuple[int, int]

    def __getitem__(self, name: str) -> F32:
        row: F32 = self.u[_ROWS[name]]
        return row


def day_draws(seed: int, day: int, persons: int) -> Draws:
    rng = np.random.default_rng([seed, 2, day + 7 * 100])
    return Draws(u=rng.random((len(_ROWS), persons), dtype=np.float32), detail_key=(seed, day))


def budget_pulse(seed: int, channel: str, day: int) -> float:
    """Budgets move from week to week and a little from day to day, as they do in practice. Without
    that movement nobody could learn how a channel responds to money."""
    code, shifted = INDEX[channel], day + 7 * 100  # seeds must not be negative
    week = np.random.default_rng([seed, 3, code, shifted // 7])
    level = float(week.choice([0.55, 0.75, 1.0, 1.0, 1.3, 1.6]))
    noise = float(np.random.default_rng([seed, 4, code, shifted]).normal(0, 0.08))
    flight = 1.0
    if channel == "influencers":  # posts come in flights: two weeks on, one week almost off
        flight = 0.15 if (day // 7) % 3 == 2 else 1.4
    return level * flight * float(np.exp(noise))


class World:
    """One run of the market. `off` switches channels off everywhere, from day 0 on."""

    def __init__(
        self,
        schedule: Schedule | None = None,
        *,
        off: Iterable[str] = (),
        seed: int = SEED,
        persons: int = PERSONS,
    ) -> None:
        self.seed = seed
        self.n = persons
        self.off = frozenset(off)
        self.schedule = schedule or Schedule()
        self.pop = population(seed, persons)
        self.day = -BURN_IN
        self.intent = np.zeros(persons, dtype=np.float32)
        self.last_visit = np.full(persons, NEVER, dtype=np.int32)
        self.last_order = np.full(persons, NEVER, dtype=np.int32)
        self.orders = np.zeros(persons, dtype=np.int32)
        # Some people already buy from the brand when the recording starts.
        rng = np.random.default_rng([seed, 5])
        self.customer = rng.random(persons) < 0.05
        self.subscriber = self.customer & (rng.random(persons) < 0.65)
        self.whatsapp = self.customer & (rng.random(persons) < 0.40)
        self.intent += (BASE_INTENT * self.pop.need + CUSTOMER_INTENT * self.customer).astype(
            np.float32
        )
        self.seen = {p: np.full(persons, NEVER, dtype=np.int32) for p in PLATFORMS}
        self.clicked = {p: np.full(persons, NEVER, dtype=np.int32) for p in PLATFORMS}
        self.seen_campaign = {p: np.full(persons, -1, dtype=np.int32) for p in PLATFORMS}
        self.clicked_campaign = {p: np.full(persons, -1, dtype=np.int32) for p in PLATFORMS}

    # -- saving and loading ----------------------------------------------------------------------

    _DAYS = ("last_visit", "last_order", "orders")
    _FLAGS = ("customer", "subscriber", "whatsapp")
    _PLATFORM = ("seen", "clicked", "seen_campaign", "clicked_campaign")

    def dump(self) -> bytes:
        """The hidden state of all shoppers, compressed (about 600 kB for 60,000 people)."""
        arrays: dict[str, npt.NDArray[np.generic]] = {"day": np.array([self.day])}
        arrays["intent"] = self.intent
        for name in self._DAYS:
            arrays[name] = getattr(self, name).astype(np.int16)
        for name in self._FLAGS:
            arrays[name] = np.packbits(getattr(self, name))
        for name in self._PLATFORM:
            small = np.int8 if name.endswith("campaign") else np.int16
            for platform in PLATFORMS:
                arrays[f"{name}.{platform}"] = getattr(self, name)[platform].astype(small)
        out = io.BytesIO()
        np.savez_compressed(out, **arrays)  # type: ignore[arg-type]
        return out.getvalue()

    @classmethod
    def load(cls, data: bytes, schedule: Schedule, *, seed: int, persons: int) -> "World":
        world = cls(schedule, seed=seed, persons=persons)
        with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
            world.day = int(arrays["day"][0])
            world.intent = arrays["intent"]
            for name in cls._DAYS:
                setattr(world, name, arrays[name].astype(np.int32))
            for name in cls._FLAGS:
                setattr(world, name, np.unpackbits(arrays[name], count=persons).astype(bool))
            for name in cls._PLATFORM:
                for platform in PLATFORMS:
                    getattr(world, name)[platform] = arrays[f"{name}.{platform}"].astype(np.int32)
        return world

    # -- what people decided --------------------------------------------------------------------

    def factor(self, channel: str, day: int) -> float:
        """The channel's budget on `day` relative to its usual budget."""
        value = budget_pulse(self.seed, channel, day)
        for change in self.schedule.budgets:
            if day >= change.start:
                value *= change.factors.get(channel, 1.0)
        return value

    def on(self, channel: str, day: int) -> F64:
        """1 for every region where the channel runs on `day`, 0 where it is paused."""
        mask = np.ones(len(REGIONS))
        if channel in self.off and day >= 0:
            return mask * 0
        for pause in self.schedule.pauses:
            if pause.channel == channel and pause.start <= day < pause.end:
                mask[[REGION_INDEX[r] for r in pause.regions]] = 0
        return mask

    def spend(self, day: int) -> tuple[dict[str, F64], F64]:
        """Budget factor per region for each paid channel, and the spend of each campaign."""
        shares = np.array([r.share for r in REGIONS])
        shares = shares / shares.sum()
        spend = np.zeros(len(CAMPAIGNS))
        factors: dict[str, F64] = {}
        for channel in PAID:
            base = self.factor(channel, day)
            on = self.on(channel, day)
            boost = 1.0
            for i, campaign in enumerate(CAMPAIGNS):
                if campaign.channel != channel:
                    continue
                extra = 1.0
                for spike in self.schedule.spikes:
                    if spike.campaign == campaign.key and spike.day == day:
                        extra = spike.factor
                        boost += campaign.share * (spike.factor - 1)
                spend[i] = (
                    SPECS[channel].budget * campaign.share * base * extra * (on * shares).sum()
                )
            factors[channel] = base * boost * on
        return factors, spend

    def reach(self, channel: str, factors: Mapping[str, F64]) -> F32:
        """Chance that a user of the platform is reached today: rises with budget, then flattens."""
        spec = SPECS[channel]
        top = spec.reach * spec.headroom
        by_region = top * (1 - np.exp(-spec.steepness * factors[channel]))
        return np.asarray(by_region[self.pop.region], dtype=np.float32)

    # -- one day ---------------------------------------------------------------------------------

    def step(self, draws: Draws, *, detail: bool = False) -> tuple[F64, F64, DayDetail | None]:
        """Advance one day. Returns revenue and orders by region, and the events if asked."""
        day, pop = self.day, self.pop
        demand = float(WEEKDAY_DEMAND[day % 7]) * (1 + 0.0007 * day)
        promo = day in PROMO_DAYS
        factors, spend = self.spend(day)
        sessions: list[tuple[str, I64, I32]] = []  # channel, people, campaign
        clicks = np.zeros(len(CAMPAIGNS))
        warm = self.intent / (1 + self.intent)

        def visit(channel: str, people: I64, campaign: I32 | None = None) -> None:
            if len(people):
                empty = np.full(len(people), -1, dtype=np.int32)
                sessions.append((channel, people, empty if campaign is None else campaign))

        def touch(platform: str, people: I64, campaign: I32, *, click: bool) -> None:
            days = self.clicked if click else self.seen
            names = self.clicked_campaign if click else self.seen_campaign
            days[platform][people] = day
            names[platform][people] = campaign

        def raise_intent(people: I64, amount: npt.NDArray[np.floating]) -> None:
            now = self.intent[people]
            self.intent[people] = now + amount.astype(np.float32) * (1 - now / INTENT_MAX)

        # 1. Ads that find people.
        for channel in _PUSH:
            spec = SPECS[channel]
            p = self.reach(channel, factors)
            reached = np.flatnonzero((draws[f"{channel}.reach"] < p) & pop.uses[channel])
            campaign, click_factor, lift_factor = _pick(
                channel, draws[f"{channel}.campaign"][reached]
            )
            raise_intent(reached, spec.lift * np.sqrt(pop.need[reached]) * lift_factor)
            p_click = spec.click * click_factor * (0.55 + warm[reached])
            hit = draws[f"{channel}.click"][reached] < p_click
            platform = channel.split("_", maxsplit=1)[0]
            if platform in PLATFORMS:
                touch(platform, reached, campaign, click=False)
                touch(platform, reached[hit], campaign[hit], click=True)
            visit(channel, reached[hit], campaign[hit])

        # 2. Ads for people who search for what the shop sells. They discover it, or never find it.
        searcher = draws["generic.need"] < 0.0105 * pop.need * demand
        ad = (
            draws["generic.reach"]
            < self.reach("google_generic", factors) * pop.uses["google_generic"]
        )
        by_ad = np.flatnonzero(searcher & ad)
        campaign, _, lift_factor = _pick("google_generic", draws["generic.campaign"][by_ad])
        raise_intent(by_ad, SPECS["google_generic"].lift * lift_factor)
        touch("google", by_ad, campaign, click=True)
        visit("google_generic", by_ad, campaign)
        organic = np.flatnonzero(searcher & ~ad & (draws["generic.organic"] < 0.22))
        raise_intent(organic, np.full(len(organic), SPECS["google_generic"].lift))

        # 3. Retargeting follows people who came and did not buy. It nudges them a little.
        spec = SPECS["meta_retargeting"]
        audience = (day - self.last_visit <= RETARGETING_DAYS) & (self.last_order < self.last_visit)
        reached = np.flatnonzero(
            audience
            & (draws["retarget.reach"] < self.reach("meta_retargeting", factors))
            & pop.uses["meta_retargeting"]
        )
        ad_campaign, click_factor, lift_factor = _pick(
            "meta_retargeting", draws["retarget.campaign"][reached]
        )
        raise_intent(reached, spec.lift * lift_factor)
        touch("meta", reached, ad_campaign, click=False)
        extra = draws["retarget.click"][reached] < spec.click * click_factor
        retargeted = np.full(self.n, -1, dtype=np.int32)
        retargeted[reached] = ad_campaign

        # 4. People who come back because they want to. They would come anyway; the ads that are in
        # their way only decide how: a retargeting ad, the brand ad above the free result, or neither.
        p_return = RETURN_RATE * self.intent / (1 + 0.25 * self.intent) * demand
        back = draws["return.visit"] < p_return
        back[reached[extra]] = True
        people = np.flatnonzero(back)
        route = draws["return.route"][people]
        caught = (retargeted[people] >= 0) & (route < 0.62)
        caught[np.isin(people, reached[extra], assume_unique=True)] = True
        visit("meta_retargeting", people[caught], retargeted[people[caught]])
        touch("meta", people[caught], retargeted[people[caught]], click=True)
        limit = np.where(
            retargeted[people] >= 0, 0.62 + 0.58 * 0.38, 0.58
        )  # 58% of the others search
        searching = ~caught & (route < limit)
        sees_ad = draws["brand.reach"][people] < self.reach("google_brand", factors)[people]
        by_ad = people[searching & sees_ad & pop.uses["google_brand"][people]]
        campaign, _, _ = _pick("google_brand", draws["brand.campaign"][by_ad])
        touch("google", by_ad, campaign, click=True)
        visit("google_brand", by_ad, campaign)
        by_brand_ad = np.zeros(self.n, dtype=bool)
        by_brand_ad[by_ad] = True
        free_result = people[searching & ~by_brand_ad[people]]
        visit("direct", people[~caught & ~searching])

        # 5. Messages to people who opted in.
        sent = {"email": 0, "whatsapp": 0}
        for channel, weekdays, audience, rate, lift in (
            ("email", (1, 4), self.subscriber, 0.030, 0.09),
            ("whatsapp", (3,), self.whatsapp, 0.070, 0.20),
        ):
            if day % 7 not in weekdays or (channel in self.off and day >= 0):
                continue
            sent[channel] = int(audience.sum())
            people = np.flatnonzero(audience)
            campaign, click_factor, lift_factor = _pick(
                channel, draws[f"{channel}.campaign"][people]
            )
            raise_intent(people, lift * lift_factor)
            hit = draws[f"{channel}.click"][people] < rate * click_factor * (
                0.5 + 1.5 * warm[people]
            )
            visit(channel, people[hit], campaign[hit])

        # 6. People who find the shop without an ad.
        found = draws["organic.visit"] < 0.0011 * pop.need * demand
        found[organic] = True
        found[free_result] = True
        visit("organic_search", np.flatnonzero(found))
        for channel, row, rate, lift in (
            ("ai_assistants", "ai.visit", 0.0009, 0.85),
            ("organic_social", "social.visit", 0.0013, 0.30),
            ("referral", "referral.visit", 0.0006, 0.40),
        ):
            people = np.flatnonzero(draws[row] < rate * pop.need * demand)
            raise_intent(people, np.full(len(people), lift))
            visit(channel, people)

        # 7. Who buys.
        if sessions:
            person = np.concatenate([s[1] for s in sessions])
            channel_code = np.concatenate(
                [np.full(len(s[1]), INDEX[s[0]], np.int32) for s in sessions]
            )
            campaign_code = np.concatenate([s[2] for s in sessions])
        else:
            person, channel_code = np.empty(0, np.int64), np.empty(0, np.int32)
            campaign_code = np.empty(0, np.int32)
        visitors = np.unique(person)
        raise_intent(visitors, np.full(len(visitors), 0.08))
        p_buy = BUY_MAX * (1 - np.exp(-BUY_SLOPE * self.intent[visitors]))
        p_buy *= demand * (1.45 if promo else 1.0)
        buyers = visitors[draws["buy"][visitors] < p_buy]
        z = _normal_from_uniform(draws["value"][buyers])
        value = np.round(238.0 * np.exp(0.42 * z) * pop.value[buyers] * (0.85 if promo else 1.0), 0)
        first = ~self.customer[buyers]

        region = pop.region
        revenue_by_region = np.bincount(region[buyers], weights=value, minlength=len(REGIONS))
        orders_by_region = np.bincount(region[buyers], minlength=len(REGIONS)).astype(np.float64)

        events: DayDetail | None = None
        if detail:
            events = self._detail(
                draws,
                person,
                channel_code,
                campaign_code,
                buyers,
                value,
                first,
                spend,
                clicks,
                sent,
            )

        # 8. Tomorrow.
        self.last_visit[visitors] = day
        self.last_order[buyers] = day
        self.orders[buyers] += 1
        self.intent[buyers] *= 0.12
        self.customer[buyers] = True
        optin = draws["optin"][buyers]
        self.subscriber[buyers[optin < 0.62]] = True
        self.whatsapp[buyers[(optin > 0.40) & (optin < 0.78)]] = True
        rested = 1 - np.exp(-(day - np.maximum(self.last_order, day - 400)) / 25)
        base = (BASE_INTENT * pop.need + CUSTOMER_INTENT * self.customer) * rested
        self.intent = (base + (self.intent - base) * INTENT_DECAY).astype(np.float32)
        self.day += 1
        return revenue_by_region, orders_by_region, events

    def _detail(
        self,
        draws: Draws,
        person: I64,
        channel: I32,
        campaign: I32,
        buyers: I64,
        value: F64,
        first: Bool,
        spend: F64,
        clicks: F64,
        sent: Mapping[str, int],
    ) -> DayDetail:
        day, pop = self.day, self.pop
        # Hashed, not drawn: a session keeps its details when other sessions appear or disappear.
        u_time, u_device, u_engaged, u_login, u_delay = (
            _hash_uniform(draws.detail_key, person, channel, k) for k in range(5)
        )
        minute = np.interp(u_time, HOUR_CDF, np.arange(25) * 60.0).astype(np.float32)
        order = np.lexsort((channel, minute))
        person, channel, campaign, minute = (
            person[order],
            channel[order],
            campaign[order],
            minute[order],
        )
        u_device, u_engaged, u_login, u_delay = (
            a[order] for a in (u_device, u_engaged, u_login, u_delay)
        )
        device = np.where(pop.second_device[person] & (u_device < 0.34), 1, 0).astype(np.int32)

        # The order belongs to the buyer's last session of the day, some minutes after it began.
        last = np.full(self.n, -1, dtype=np.int64)
        last[person] = np.arange(len(person))  # sorted by time, so the last write wins
        o_session = last[buyers]
        o_minute = np.minimum(minute[o_session] + 2 + 16 * u_delay[o_session], 1439.5).astype(
            np.float32
        )
        bought = np.zeros(len(person), dtype=bool)
        bought[o_session] = True

        c = len(CAMPAIGNS)
        has = campaign >= 0
        clicks = (
            clicks + np.bincount(campaign[has], minlength=c) * 1.12
        )  # some clicks never load the page
        impressions = np.zeros(c)
        spend = spend.copy()
        for i, spec in enumerate(CAMPAIGNS):
            if spec.channel in SPECS:
                impressions[i] = spend[i] / SPECS[spec.channel].cpm * 1000
            else:
                messages = sent[spec.channel] * spec.share
                spend[i] = messages * (WHATSAPP_COST if spec.channel == "whatsapp" else EMAIL_COST)
                impressions[i] = messages
        claimed_orders, claimed_value = np.zeros(c), np.zeros(c)
        for platform in PLATFORMS:
            clicked = day - self.clicked[platform][buyers] < CLICK_CLAIM_DAYS[platform]
            seen = day - self.seen[platform][buyers] <= VIEW_CLAIM_DAYS
            credit = np.where(
                clicked,
                self.clicked_campaign[platform][buyers],
                np.where(seen, self.seen_campaign[platform][buyers], -1),
            )
            mine = credit >= 0
            claimed_orders += np.bincount(credit[mine], minlength=c)
            claimed_value += np.bincount(credit[mine], weights=value[mine], minlength=c)
        return DayDetail(
            day=day,
            s_person=person,
            s_channel=channel,
            s_campaign=campaign,
            s_minute=minute,
            s_device=device,
            s_engaged=bought | (u_engaged < 0.58),
            s_login=self.customer[person] & (u_login < pop.logs_in[person]),
            o_person=buyers,
            o_session=o_session,
            o_minute=o_minute,
            o_value=value,
            o_first=first,
            c_spend=spend,
            c_clicks=clicks,
            c_impressions=impressions,
            c_claimed_orders=claimed_orders,
            c_claimed_value=claimed_value,
        )


def _hash_uniform(key: tuple[int, int], person: I64, channel: I32, salt: int) -> F32:
    """A uniform number per (seed, day, person, channel, salt): the SplitMix64 finaliser."""
    seed, day = key
    with np.errstate(over="ignore"):
        x = person.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x ^= channel.astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F)
        x += np.uint64(((seed * 1_000_003 + day) * 1_000_003 + salt) & 0xFFFFFFFFFFFFFFFF)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return np.asarray(
        (x >> np.uint64(40)).astype(np.float32) / np.float32(1 << 24), dtype=np.float32
    )


@lru_cache(maxsize=32)
def _campaigns_of(channel: str) -> tuple[F64, I32, F32, F32]:
    rows = [(i, c) for i, c in enumerate(CAMPAIGNS) if c.channel == channel]
    shares = np.array([c.share for _, c in rows])
    return (
        np.cumsum(shares / shares.sum()),
        np.array([i for i, _ in rows], dtype=np.int32),
        np.array([c.click_factor for _, c in rows], dtype=np.float32),
        np.array([c.lift_factor for _, c in rows], dtype=np.float32),
    )


def _pick(channel: str, u: F32) -> tuple[I32, F32, F32]:
    """Which of the channel's campaigns reached each person, and how good its ads are."""
    cdf, index, click, lift = _campaigns_of(channel)
    choice = np.minimum(np.searchsorted(cdf, u, side="right"), len(index) - 1)
    return index[choice], click[choice], lift[choice]


def _normal_from_uniform(u: F32) -> F64:
    """Inverse normal CDF (Acklam's rational approximation, error below 1.2e-9)."""
    p = np.clip(u.astype(np.float64), 1e-6, 1 - 1e-6)
    a = (
        -39.6968302866538,
        220.946098424521,
        -275.928510446969,
        138.357751867269,
        -30.6647980661472,
        2.50662827745924,
    )
    b = (
        -54.4760987982241,
        161.585836858041,
        -155.698979859887,
        66.8013118877197,
        -13.2806815528857,
    )
    c = (
        -0.00778489400243029,
        -0.322396458041136,
        -2.40075827716184,
        -2.54973253934373,
        4.37466414146497,
        2.93816398269878,
    )
    d = (0.00778469570904146, 0.32246712907004, 2.445134137143, 3.75440866190742)
    low, high = p < 0.02425, p > 1 - 0.02425
    q = np.where(low, np.sqrt(-2 * np.log(p)), np.sqrt(-2 * np.log(1 - p)))
    tail = np.polyval(c, q) / np.polyval((*d, 1.0), q)
    r = p - 0.5
    s = r * r
    middle = np.polyval(a, s) * r / np.polyval((*b, 1.0), s)
    return np.asarray(np.where(low, tail, np.where(high, -tail, middle)), dtype=np.float64)


def run(
    days: int,
    schedule: Schedule | None = None,
    *,
    worlds: Iterable[frozenset[str]] = (frozenset(),),
    seed: int = SEED,
    persons: int = PERSONS,
) -> dict[frozenset[str], Totals]:
    """Run several versions of the same market side by side on the same random numbers."""
    running = {off: World(schedule, off=off, seed=seed, persons=persons) for off in worlds}
    out = {
        off: Totals(np.zeros((days, len(REGIONS))), np.zeros((days, len(REGIONS))))
        for off in running
    }
    for day in range(-BURN_IN, days):
        draws = day_draws(seed, day, persons)
        for off, world in running.items():
            revenue, orders, _ = world.step(draws)
            if day >= 0:
                out[off].revenue[day], out[off].orders[day] = revenue, orders
    return out
