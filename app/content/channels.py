"""The channel taxonomy: names in both languages, and which channels cost money.

Colours live in the web app. The order is fixed, because the simulator, the models and the charts use
the index of a channel as its identity.
"""

from dataclasses import dataclass
from typing import Literal

Kind = Literal["paid", "owned", "earned", "direct", "none"]


@dataclass(frozen=True, slots=True)
class Channel:
    key: str
    name_en: str
    name_ar: str
    kind: Kind
    platform: str | None = None


CHANNELS: tuple[Channel, ...] = (
    Channel("meta_prospecting", "Meta prospecting", "ميتا – جمهور جديد", "paid", "meta"),
    Channel("meta_retargeting", "Meta retargeting", "ميتا – إعادة استهداف", "paid", "meta"),
    Channel("google_brand", "Google brand search", "جوجل – بحث العلامة", "paid", "google"),
    Channel("google_generic", "Google non-brand", "جوجل – بحث عام", "paid", "google"),
    Channel("tiktok", "TikTok", "تيك توك", "paid", "tiktok"),
    Channel("snapchat", "Snapchat", "سناب شات", "paid", "snapchat"),
    Channel("influencers", "Influencers", "المؤثرون", "paid", "influencers"),
    Channel("email", "Email", "البريد الإلكتروني", "owned", "email"),
    Channel("whatsapp", "WhatsApp", "واتساب", "owned", "whatsapp"),
    Channel("organic_search", "Organic search", "البحث المجاني", "earned"),
    Channel("ai_assistants", "AI assistants", "مساعدات الذكاء الاصطناعي", "earned"),
    Channel("organic_social", "Organic social", "منصات التواصل المجانية", "earned"),
    Channel("referral", "Referral", "مواقع أخرى", "earned"),
    Channel("other_paid", "Other paid", "إعلانات أخرى", "paid", "other"),
    Channel("direct", "Direct", "زيارة مباشرة", "direct"),
    # An order with no visit we may use: no consent, or no browser event and no known customer.
    Channel("unattributed", "No journey", "بدون رحلة معروفة", "none"),
)

BY_KEY: dict[str, Channel] = {c.key: c for c in CHANNELS}
KEYS: tuple[str, ...] = tuple(c.key for c in CHANNELS)
INDEX: dict[str, int] = {key: i for i, key in enumerate(KEYS)}
DIRECT = "direct"
UNATTRIBUTED = "unattributed"
# Channels that can be switched off, so "what if it had not run" is a real question.
PAID: tuple[str, ...] = tuple(c.key for c in CHANNELS if c.kind == "paid" and c.key != "other_paid")
MARKETING: tuple[str, ...] = (*PAID, "email", "whatsapp")


def channel_name(key: str, locale: str = "en") -> str:
    channel = BY_KEY.get(key)
    if channel is None:
        return key
    return channel.name_ar if locale == "ar" else channel.name_en
