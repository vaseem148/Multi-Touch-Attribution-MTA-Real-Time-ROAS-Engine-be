"""The one place that talks to Claude.

Claude reads a question and fills in a typed report plan; every number is computed here.

* Structured output: `client.beta.messages.parse(output_format=Model)` returns a validated Pydantic
  object (`parsed_output`), or None when the reply could not be parsed.
* `output_config={"effort": "low"}`: choosing between a few reports is a well-specified task.
* Server-side refusal fallback (`fallbacks="default"` with the beta header): if the model declines,
  the API re-runs the request on its default fallback model inside the same call.
* Lazy zero-argument `AsyncAnthropic()`: credentials come from ANTHROPIC_API_KEY or an
  `ant auth login` profile, and nothing is created until the first AI request.
* A hard timeout and no SDK retries; a circuit breaker opens for good on auth/permission errors and
  for 60 s after three timeouts or 5xx in a row. Every failure returns None and the caller runs
  its deterministic fallback, reporting `source` honestly.
"""

import asyncio
import time
from collections.abc import Callable
from typing import Any, Literal

import anthropic
import structlog
from pydantic import BaseModel, ValidationError

from app.core import metrics
from app.core.config import Settings

log = structlog.get_logger("ai")

FALLBACK_BETA = "server-side-fallback-2026-07-01"
Effort = Literal["low", "medium", "high"]


class CircuitBreaker:
    def __init__(self, threshold: int = 3, cooldown_seconds: float = 60.0) -> None:
        self.threshold = threshold
        self.cooldown = cooldown_seconds
        self.failures = 0
        self.opened_until: float = 0.0
        self.reason: str | None = None

    @property
    def is_open(self) -> bool:
        return time.monotonic() < self.opened_until

    @property
    def state(self) -> str:
        return "open" if self.is_open else "closed"

    def record_success(self) -> None:
        self.failures = 0
        self.reason = None

    def record_failure(self, reason: str) -> None:
        self.failures += 1
        self.reason = reason
        if self.failures >= self.threshold:
            self.opened_until = time.monotonic() + self.cooldown

    def trip(self, reason: str) -> None:
        """Open until the process restarts (e.g. invalid or missing credentials)."""
        self.reason = reason
        self.opened_until = float("inf")


ClientFactory = Callable[[], Any]


class Claude:
    def __init__(self, settings: Settings, client_factory: ClientFactory | None = None) -> None:
        self.settings = settings
        self.enabled = settings.ai_enabled
        self.breaker = CircuitBreaker()
        self._client_factory = client_factory or self._default_client
        self._client: Any = None

    @staticmethod
    def _default_client() -> Any:
        # Zero-argument client: ANTHROPIC_API_KEY or an `ant auth login` profile.
        return anthropic.AsyncAnthropic(max_retries=0)

    @property
    def available(self) -> bool:
        return self.enabled and not self.breaker.is_open

    @property
    def status(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "model": self.settings.anthropic_model,
            "breaker": self.breaker.state,
            "reason": self.breaker.reason,
        }

    async def parse[M: BaseModel](
        self,
        *,
        feature: str,
        system: str,
        user: str | list[dict[str, Any]],
        output_format: type[M],
        max_tokens: int,
        timeout_seconds: float,
        effort: Effort = "low",
    ) -> M | None:
        if not self.available:
            return None
        try:
            if self._client is None:
                self._client = self._client_factory()
            response = await asyncio.wait_for(
                self._client.beta.messages.parse(
                    model=self.settings.anthropic_model,
                    max_tokens=max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_format=output_format,
                    output_config={"effort": effort},
                    betas=[FALLBACK_BETA],
                    fallbacks="default",
                    timeout=timeout_seconds,
                ),
                timeout=timeout_seconds,
            )
        except TimeoutError:
            self.breaker.record_failure("timeout")
            log.warning("ai_timeout", feature=feature, timeout=timeout_seconds)
            return None
        except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
            self.breaker.trip("auth_error")
            log.warning("ai_auth_error_breaker_open", status=getattr(exc, "status_code", None))
            return None
        except anthropic.RateLimitError:
            self.breaker.record_failure("rate_limited")
            return None
        except anthropic.APIStatusError as exc:
            self.breaker.record_failure(f"http_{exc.status_code}")
            log.warning("ai_api_error", feature=feature, status=exc.status_code)
            return None
        except anthropic.APIConnectionError:
            self.breaker.record_failure("connection")
            return None
        except ValidationError:
            # Structured outputs make this rare; one bad answer is not a reason to stop calling.
            self.breaker.record_failure("invalid_output")
            log.warning("ai_invalid_output", feature=feature)
            return None
        except Exception as exc:
            self.breaker.trip("unavailable")
            log.info("ai_unavailable", feature=feature, error=type(exc).__name__)
            return None

        if response.stop_reason == "refusal":
            log.info("ai_refused", feature=feature)
            return None
        parsed: M | None = response.parsed_output
        if parsed is None:
            log.info("ai_unparsed", feature=feature, stop_reason=response.stop_reason)
            return None
        self.breaker.record_success()
        metrics.AI_CALLS.labels(feature, "ai").inc()
        return parsed
