from dataclasses import dataclass
from typing import Any


@dataclass
class SeedStatus:
    """Progress of the demo data, shown on the health endpoint and the login page."""

    state: str = "idle"  # idle | running | done | failed
    step: str = ""
    percent: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"state": self.state, "step": self.step, "percent": self.percent}
