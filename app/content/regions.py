"""The geographic units of the Gulf that the demo brand ships to (and that geo experiments use)."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Region:
    key: str
    name_en: str
    name_ar: str
    country: str
    share: float  # of the demo market's shoppers


REGIONS: tuple[Region, ...] = (
    Region("dubai", "Dubai", "دبي", "AE", 0.170),
    Region("abu_dhabi", "Abu Dhabi", "أبوظبي", "AE", 0.095),
    Region("sharjah", "Sharjah", "الشارقة", "AE", 0.065),
    Region("al_ain", "Al Ain", "العين", "AE", 0.030),
    Region("ajman", "Ajman", "عجمان", "AE", 0.025),
    Region("ras_al_khaimah", "Ras Al Khaimah", "رأس الخيمة", "AE", 0.020),
    Region("riyadh", "Riyadh", "الرياض", "SA", 0.185),
    Region("jeddah", "Jeddah", "جدة", "SA", 0.125),
    Region("dammam", "Dammam", "الدمام", "SA", 0.065),
    Region("madinah", "Madinah", "المدينة المنورة", "SA", 0.035),
    Region("kuwait_city", "Kuwait City", "مدينة الكويت", "KW", 0.065),
    Region("doha", "Doha", "الدوحة", "QA", 0.055),
    Region("manama", "Manama", "المنامة", "BH", 0.035),
    Region("muscat", "Muscat", "مسقط", "OM", 0.030),
)
REGION_KEYS: tuple[str, ...] = tuple(r.key for r in REGIONS)
REGION_INDEX: dict[str, int] = {key: i for i, key in enumerate(REGION_KEYS)}


def region_name(key: str, locale: str = "en") -> str:
    index = REGION_INDEX.get(key)
    if index is None:
        return key
    return REGIONS[index].name_ar if locale == "ar" else REGIONS[index].name_en
