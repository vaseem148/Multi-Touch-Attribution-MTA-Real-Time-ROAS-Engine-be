"""What the fictional demo shop "Sidra & Salt" sells. Prices are in AED."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Product:
    key: str
    name_en: str
    name_ar: str
    about_en: str
    about_ar: str
    price_minor: int
    tone: str  # the web shop draws the product in this colour


PRODUCTS: tuple[Product, ...] = (
    Product(
        *("oud-candle", "Oud & Amber candle", "شمعة العود والعنبر"),
        *("Soy wax, burns for 50 hours", "شمع الصويا، تدوم ٥٠ ساعة"),
        *(14900, "#b45309"),
    ),
    Product(
        *("sidr-soap", "Sidr honey soap", "صابون عسل السدر"),
        *("Cold pressed, three bars", "معصور على البارد، ثلاث قطع"),
        *(6500, "#ca8a04"),
    ),
    Product(
        *("sea-salt-scrub", "Gulf sea salt scrub", "مقشر ملح بحر الخليج"),
        *("With lemon and mint", "بالليمون والنعناع"),
        *(8900, "#0e7490"),
    ),
    Product(
        *("rose-mist", "Taif rose mist", "رذاذ ورد الطائف"),
        *("For linen and rooms", "للمفارش والغرف"),
        *(11900, "#be185d"),
    ),
    Product(
        *("bakhoor-set", "Bakhoor gift set", "طقم بخور للهدايا"),
        *("Burner and three blends", "مبخرة وثلاث خلطات"),
        *(24900, "#7c2d12"),
    ),
    Product(
        *("majlis-diffuser", "Majlis diffuser", "فواحة المجلس"),
        *("Cardamom and cedar", "هيل وأرز"),
        *(18900, "#166534"),
    ),
)
PRODUCT_BY_KEY: dict[str, Product] = {p.key: p for p in PRODUCTS}
