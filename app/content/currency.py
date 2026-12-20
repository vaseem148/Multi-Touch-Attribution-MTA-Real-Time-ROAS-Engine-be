"""Money in whole minor units, and the official Gulf dollar pegs.

A Gulf shop often sells in several currencies. Five of the six Gulf currencies have a fixed official
rate to the dollar, so their orders can be converted exactly and for free. The Kuwaiti dinar follows
a basket and has no fixed rate: orders in it are accepted only by a workspace that reports in it.
"""

from decimal import ROUND_HALF_UP, Decimal

# currency -> (decimals, units of the currency for one US dollar or None when it floats)
CURRENCIES: dict[str, tuple[int, Decimal | None]] = {
    "AED": (2, Decimal("3.6725")),
    "SAR": (2, Decimal("3.75")),
    "QAR": (2, Decimal("3.64")),
    "BHD": (3, Decimal("0.376")),
    "OMR": (3, Decimal("0.384497")),
    "KWD": (3, None),
    "USD": (2, Decimal("1")),
}


class CurrencyError(ValueError):
    pass


def decimals(currency: str) -> int:
    if currency not in CURRENCIES:
        raise CurrencyError(f"Unsupported currency {currency}")
    return CURRENCIES[currency][0]


def to_minor(amount: Decimal, currency: str, target: str | None = None) -> int:
    """Whole minor units of `target` (or of the currency itself) for an amount of money."""
    target = target or currency
    places = decimals(target)
    decimals(currency)  # unknown currencies are refused
    value = amount
    if currency != target:
        have, want = CURRENCIES[currency][1], CURRENCIES[target][1]
        if have is None or want is None:
            raise CurrencyError(f"No fixed rate between {currency} and {target}")
        value = amount / have * want
    return int((value * 10**places).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def to_major(minor: int, currency: str) -> float:
    scale: float = 10.0 ** decimals(currency)
    return minor / scale
