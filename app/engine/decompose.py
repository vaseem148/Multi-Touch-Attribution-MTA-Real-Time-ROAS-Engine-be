"""Why did ROAS change? An exact split into price, conversion and basket effects.

ROAS = (orders / clicks) x (revenue / orders) / (spend / clicks). The logarithmic mean Divisia index
(LMDI-I, Ang 2004) divides the change of a product between its factors with no remainder, whatever
the size of the change, and without depending on the order in which the factors are looked at.
"""

import math
from collections.abc import Mapping


def log_mean(a: float, b: float) -> float:
    if a <= 0 or b <= 0:
        return 0.0
    return a if math.isclose(a, b, rel_tol=1e-12) else (a - b) / (math.log(a) - math.log(b))


def lmdi(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, float]:
    """Effects of the factors on their product. They add up to product(after) - product(before)."""
    old, new = math.prod(before.values()), math.prod(after.values())
    if old <= 0 or new <= 0:
        return dict.fromkeys(before, 0.0)
    weight = log_mean(new, old)
    return {k: weight * math.log(after[k] / before[k]) for k in before}
