"""Which channel brought a visit? Decided from the landing URL and the referrer.

Order of evidence: the shop's own rules, then campaign tags (`utm_*`), then click ids that only ads
carry (`gclid`, `ttclid`, `ScCid`), then the referring site, and "direct" when nothing is known.
`fbclid` alone does not prove an ad, because Meta adds it to ordinary posts too.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import parse_qsl, urlsplit

from app.content.channels import BY_KEY, DIRECT

PAID_MEDIUM = re.compile(
    r"^(cpc|ppc|cpm|cpv|cpa|paid.*|.*[_-]paid|display|shopping|pmax|sem|ads?|retargeting|remarketing)$"
)
RETARGETING = re.compile(r"(?:^|[^a-z])(?:retarget\w*|remarket\w*|rtg|rt|dpa|warm)(?:[^a-z]|$)")
BRAND = re.compile(r"(?:^|[^a-z])brand(?:ed)?(?:[^a-z]|$)")
NON_BRAND = re.compile(r"non[\s_-]?brand")
META = {"facebook", "fb", "instagram", "ig", "meta", "audience_network", "messenger", "threads"}
GOOGLE = {"google", "adwords", "googleads", "youtube"}
WHATSAPP = {"whatsapp", "wa", "wa.me", "whatsapp_business"}
CREATOR = {"influencer", "influencers", "creator", "creators", "ambassador", "affiliate", "kol"}
EMAIL = {"email", "e-mail", "newsletter", "klaviyo", "mailchimp", "brevo", "mail"}
AI = (
    "chatgpt",
    "openai",
    "perplexity",
    "gemini.google",
    "copilot",
    "claude.ai",
    "deepseek",
    "grok",
)
SEARCH = ("google.", "bing.", "yahoo.", "duckduckgo.", "ecosia.", "yandex.", "baidu.")
SOCIAL = (
    *("facebook.", "instagram.", "tiktok.", "snapchat.", "twitter.", "x.com", "t.co", "youtube."),
    *("pinterest.", "linkedin.", "threads.", "reddit.", "lnkd.in", "youtu.be"),
)
SOCIAL_SOURCES = {
    *META,
    *("tiktok", "snapchat", "snap", "twitter", "x", "youtube", "pinterest", "linkedin", "reddit"),
}
RULE_FIELDS = ("utm_source", "utm_medium", "utm_campaign", "referrer", "landing")
RULE_OPS = ("equals", "contains", "starts")


class Rule(Protocol):
    @property
    def field(self) -> str: ...
    @property
    def op(self) -> str: ...
    @property
    def value(self) -> str: ...
    @property
    def channel(self) -> str: ...


@dataclass(frozen=True, slots=True)
class Visited:
    """What the browser saw when it arrived."""

    source: str = ""
    medium: str = ""
    campaign: str = ""
    click_id: str = ""  # the name of the click id parameter
    referrer: str = ""  # host
    landing: str = "/"


@dataclass(frozen=True, slots=True)
class Classified:
    channel: str
    campaign: str | None  # as written in the link
    why: str


CLICK_IDS = {
    "gclid": "gclid",
    "gbraid": "gclid",
    "wbraid": "gclid",
    "fbclid": "fbclid",
    "ttclid": "ttclid",
    "sccid": "sccid",
    "msclkid": "msclkid",
}


def clean(value: str) -> str:
    """Without control characters and broken Unicode, which PostgreSQL cannot store."""
    return "".join(c for c in value if c.isprintable()).encode("utf-8", "ignore").decode()


def host_of(url: str) -> str:
    try:
        host = urlsplit(url if "//" in url else f"//{url}").hostname or ""
    except ValueError:
        return ""
    return clean(host.lower().removeprefix("www."))[:120]


def read_visit(url: str, referrer: str = "") -> Visited:
    """Parse a landing URL and referrer. Broken URLs are not an error: they say nothing."""
    try:
        parts = urlsplit(url)
        params = {k.lower(): clean(v).strip()[:200] for k, v in parse_qsl(parts.query)[:60]}
        landing, own = clean(parts.path or "/")[:200], host_of(url)
    except ValueError:
        params, landing, own = {}, "/", ""
    came_from = host_of(referrer) if referrer else ""
    if own and (came_from == own or came_from.endswith(f".{own}")):
        came_from = ""  # moving around inside the shop
    click = next((name for key, name in CLICK_IDS.items() if params.get(key)), "")
    return Visited(
        source=params.get("utm_source", "").lower(),
        medium=params.get("utm_medium", "").lower(),
        campaign=params.get("utm_campaign", "")
        or params.get("utm_id", "")
        or params.get("gad_campaignid", ""),  # added by Google's auto-tagging
        click_id=click,
        referrer=came_from,
        landing=landing,
    )


def _matches(rule: Rule, visit: Visited) -> bool:
    text = {
        "utm_source": visit.source,
        "utm_medium": visit.medium,
        "utm_campaign": visit.campaign.lower(),
        "referrer": visit.referrer,
        "landing": visit.landing.lower(),
    }.get(rule.field, "")
    value = rule.value.lower()
    if not value or not text:
        return False
    if rule.op == "equals":
        return text == value
    return text.startswith(value) if rule.op == "starts" else value in text


def _has(host: str, names: Sequence[str]) -> bool:
    return any(host == n or host.startswith(n) or f".{n}" in f".{host}" for n in names)


def _paid(source: str, campaign: str) -> str:
    if source in META:
        return "meta_retargeting" if RETARGETING.search(campaign) else "meta_prospecting"
    if source in GOOGLE:
        is_brand = BRAND.search(campaign) and not NON_BRAND.search(campaign)
        return "google_brand" if is_brand else "google_generic"
    if source.startswith("tiktok"):
        return "tiktok"
    if source.startswith("snap"):
        return "snapchat"
    return "other_paid"


def classify(visit: Visited, rules: Sequence[Rule] = ()) -> Classified:
    campaign = visit.campaign or None
    for rule in rules:
        if rule.channel in BY_KEY and _matches(rule, visit):
            return Classified(rule.channel, campaign, "rule")
    source, medium, name = visit.source, visit.medium, visit.campaign.lower()
    if source or medium:
        if source in CREATOR or medium in CREATOR:
            return Classified("influencers", campaign, "utm")
        if source in EMAIL or medium in EMAIL:
            return Classified("email", campaign, "utm")
        if source in WHATSAPP or medium in WHATSAPP:
            return Classified("whatsapp", campaign, "utm")
        if any(source.startswith(a) for a in AI):
            return Classified("ai_assistants", campaign, "utm")
        if PAID_MEDIUM.match(medium) or visit.click_id in ("gclid", "ttclid", "sccid"):
            return Classified(_paid(source, name), campaign, "utm")
        if medium == "organic":
            return Classified("organic_search", campaign, "utm")
        if source in SOCIAL_SOURCES or "social" in medium:
            return Classified("organic_social", campaign, "utm")
        return Classified("referral", campaign, "utm")
    by_click = {
        "gclid": _paid("google", name),
        "ttclid": "tiktok",
        "sccid": "snapchat",
        "msclkid": "other_paid",
        "fbclid": "organic_social",
    }.get(visit.click_id)
    if by_click:
        return Classified(by_click, campaign, "click_id")
    host = visit.referrer
    if host:
        if _has(host, AI):
            return Classified("ai_assistants", campaign, "referrer")
        if _has(host, SEARCH):
            return Classified("organic_search", campaign, "referrer")
        if _has(host, SOCIAL):
            return Classified("organic_social", campaign, "referrer")
        return Classified("referral", campaign, "referrer")
    return Classified(DIRECT, campaign, "nothing")
