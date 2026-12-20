"""Personal data to opaque identifiers.

Emails, phone numbers, customer numbers and cookies are normalised and then hashed with a key that
only this workspace has. Nothing downstream sees the raw value.
"""

import hashlib
import hmac
import re

Ident = tuple[str, str]  # kind, hash
KINDS = ("customer", "email", "phone")  # strongest first
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
DIAL_CODES = {"AED": "971", "SAR": "966", "QAR": "974", "KWD": "965", "BHD": "973", "OMR": "968"}
EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_email(raw: str) -> str | None:
    value = raw.strip().lower()
    return value if len(value) <= 254 and EMAIL.match(value) else None


def normalize_phone(raw: str, currency: str = "AED") -> str | None:
    """International digits. "050 123 4567", "+971501234567" and "٠٥٠١٢٣٤٥٦٧" are the same."""
    digits = re.sub(r"\D", "", raw.translate(_DIGITS))
    code = DIAL_CODES.get(currency)
    if digits.startswith("00"):
        digits = digits[2:]
    elif code and digits.startswith("0"):
        digits = code + digits[1:]
    elif code and not raw.strip().startswith("+") and len(digits) in (8, 9):
        digits = code + digits
    return digits if 8 <= len(digits) <= 15 else None


def hash_id(key: bytes, kind: str, value: str) -> str:
    return hmac.new(key, f"{kind}:{value}".encode(), hashlib.sha256).hexdigest()[:32]


def identifiers(
    key: bytes,
    currency: str,
    *,
    email: str | None = None,
    phone: str | None = None,
    customer: str | None = None,
) -> tuple[Ident, ...]:
    """Hashes of whatever identifies a person; values that make no sense are ignored."""
    out: list[Ident] = []
    if customer and customer.strip():
        out.append(("customer", hash_id(key, "customer", customer.strip()[:120])))
    if email and (clean := normalize_email(email)):
        out.append(("email", hash_id(key, "email", clean)))
    if phone and (number := normalize_phone(phone, currency)):
        out.append(("phone", hash_id(key, "phone", number)))
    return tuple(out)


def strongest(ids: tuple[Ident, ...]) -> Ident:
    return min(ids, key=lambda i: (KINDS.index(i[0]), i[1]))
