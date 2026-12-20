"""Who is who, as pure functions.

Two rules, both independent of the order in which events arrive:

1. *People* are connected groups of strong identifiers: an order with an email and a phone number
   says that both belong to one person.
2. *Devices never connect people.* Shoppers sign in at the end of a visit, at the checkout. So a
   visit belongs to whoever signs in on the device within the next hour; otherwise to the last
   person who had signed in before it; otherwise to the first one who ever did (that is how the
   anonymous visits before an order are found). On a shared family tablet everyone keeps their own
   journey.
"""

from bisect import bisect_left
from collections.abc import Hashable, Iterable, Sequence
from datetime import datetime, timedelta

SAME_VISIT = timedelta(hours=1)


class Groups[T: Hashable]:
    """Union-find."""

    def __init__(self) -> None:
        self.parent: dict[T, T] = {}

    def find(self, item: T) -> T:
        self.parent.setdefault(item, item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def join(self, items: Iterable[T]) -> None:
        first: T | None = None
        for item in items:
            root = self.find(item)
            if first is None:
                first = root
            else:
                self.parent[root] = self.find(first)

    def members(self) -> dict[T, list[T]]:
        out: dict[T, list[T]] = {}
        for item in self.parent:
            out.setdefault(self.find(item), []).append(item)
        return out


Login = tuple[datetime, str, str, int]  # time, identifier kind and hash (tie-break), person


def owner_at(logins: Sequence[Login], at: datetime, device: int) -> int:
    """The person behind a device at a moment. `logins` is sorted."""
    if not logins:
        return device
    following = bisect_left(logins, at, key=lambda login: login[0])
    if following < len(logins) and logins[following][0] <= at + SAME_VISIT:
        return logins[following][3]
    return logins[max(following - 1, 0)][3]
