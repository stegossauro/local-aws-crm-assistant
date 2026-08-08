"""Generation via Amazon Bedrock.

This is the *second implementation of one interface*, not a second assistant.
Retrieval, routing, grounding, citation validation, ambiguity handling, and
refusal all live above `LLMProvider`, so switching modes changes which model
writes the prose and nothing else about how the system behaves.

Two things needed real design rather than translation:

**Constrained decoding.** Local mode gets dependable routing JSON from a 7B
model through Ollama's `format=<schema>`, which restricts sampling to strings
the schema accepts. The Bedrock Converse API has no equivalent parameter. The
Bedrock-native way to get the same guarantee is *forced tool use*: declare one
tool whose input schema is the router schema, and set `toolChoice` to that tool,
so the model must emit a conforming tool call. Different mechanism, same
property -- the router cannot return something unroutable.

**Cost.** Every call is priced from Bedrock's own reported token counts and
appended to a ledger, and the ledger's ceiling is checked *before* each request.
See generation/ledger.py.

Boto3's `bedrock-runtime` client is used directly rather than a higher-level
wrapper: it is the AWS-native surface the assignment asks for, it needs one IAM
action (`bedrock:InvokeModel`), and it was verified working against this account
and region before anything was built on it.
"""

from __future__ import annotations

import time
from typing import Any

from crm_assistant.config import settings
from crm_assistant.logging import get_logger

from .base import Completion, GenerationError, LLMProvider
from .ledger import CostLedger
from .pricing import ModelPrice, price_for

log = get_logger(__name__)

# The router's schema is handed to the model as a tool signature. One tool, one
# forced call: the model's only legal move is to fill this in.
ROUTE_TOOL_NAME = "route_question"
ROUTE_TOOL_DESCRIPTION = (
    "Record the classification of the user's question. You must call this tool "
    "exactly once and must not answer the question itself."
)

# Bedrock error codes worth retrying; everything else is a configuration or
# permission problem that a retry cannot fix.
_RETRYABLE_CODES = frozenset(
    {
        "ThrottlingException",
        "TooManyRequestsException",
        "ServiceUnavailableException",
        "InternalServerException",
        "ModelTimeoutException",
        "ModelNotReadyException",
    }
)

# Stop reasons that mean "no usable answer came back".
_BLOCKED_STOP_REASONS = frozenset({"content_filtered", "guardrail_intervened"})

# Bounded retry for transient failures. Three attempts spans ~3s of backoff,
# which covers a throttle without making a real outage feel like a hang.
_MAX_ATTEMPTS = 3
_RETRY_BASE_SECONDS = 1.0


class BedrockProvider(LLMProvider):
    """Anthropic models on Amazon Bedrock, via the Converse API."""

    name = "bedrock"

    def __init__(
        self,
        model: str | None = None,
        region: str | None = None,
        profile: str | None = None,
        ledger: CostLedger | None = None,
        max_attempts: int = _MAX_ATTEMPTS,
        retry_base_seconds: float = _RETRY_BASE_SECONDS,
    ) -> None:
        self.model = model or settings.bedrock_model_id
        self.region = region or settings.aws_region
        self.profile = profile if profile is not None else settings.aws_profile
        # Refuses construction for an unpriced model: a spend ceiling cannot be
        # enforced against an unknown rate. See pricing.price_for.
        self.price: ModelPrice = price_for(self.model)
        self.ledger = ledger or CostLedger()
        # Injectable so the retry path can be tested without the test suite
        # spending three seconds asleep per transient-error case.
        self.max_attempts = max_attempts
        self.retry_base_seconds = retry_base_seconds
        self._client: Any = None

    # ------------------------------------------------------------- plumbing --

    @property
    def client(self) -> Any:
        """Lazily built so constructing the provider never touches AWS."""
        if self._client is None:
            try:
                import boto3

                session = (
                    boto3.Session(profile_name=self.profile)
                    if self.profile
                    else boto3.Session()
                )
                self._client = session.client("bedrock-runtime", region_name=self.region)
            except Exception as exc:  # noqa: BLE001 - translated for the user
                raise self._translate(exc) from exc
        return self._client

    def _translate(self, exc: Exception) -> GenerationError:
        """Turn an AWS failure into something the reader can act on.

        Every branch names the fix, because "AccessDeniedException" on its own
        tells a reviewer running the demo nothing about what to do next.
        """
        code = ""
        response = getattr(exc, "response", None)
        if isinstance(response, dict):
            code = str(response.get("Error", {}).get("Code", ""))
        name = type(exc).__name__
        detail = str(exc)

        if name == "ProfileNotFound":
            return GenerationError(
                f"AWS profile '{self.profile}' is not in ~/.aws/config. "
                f"Set AWS_PROFILE in .env to an existing profile, or unset it to "
                f"use the default credential chain.",
                provider=self.name,
            )
        if name in {"NoCredentialsError", "NoRegionError"} or code in {
            "UnrecognizedClientException",
            "InvalidSignatureException",
        }:
            return GenerationError(
                "No usable AWS credentials found. Configure them with "
                "`aws configure --profile <name>` and set AWS_PROFILE, then "
                "re-run `make bedrock-check`. Local mode needs none of this: "
                "--mode local.",
                provider=self.name,
            )
        if code in {"ExpiredTokenException", "ExpiredToken"}:
            return GenerationError(
                "AWS credentials have expired. Refresh them and retry.",
                provider=self.name,
                retryable=True,
            )
        if code == "AccessDeniedException":
            return GenerationError(
                f"Not authorised to invoke '{self.model}' in {self.region}. Two "
                f"things are needed: model access enabled for Anthropic in the "
                f"Bedrock console for this region, and bedrock:InvokeModel in "
                f"the IAM policy (see iam/bedrock-invoke-policy.json). "
                f"Meanwhile: --mode local.",
                provider=self.name,
            )
        if code in {"ResourceNotFoundException", "ValidationException"} and (
            self.model in detail or "model" in detail.lower()
        ):
            return GenerationError(
                f"Bedrock rejected model '{self.model}' in {self.region}: {detail}. "
                f"Check BEDROCK_MODEL_ID and AWS_REGION -- a cross-region "
                f"inference profile must match the region it is used from.",
                provider=self.name,
            )
        if code in _RETRYABLE_CODES:
            return GenerationError(
                f"Bedrock is temporarily unavailable ({code}). Retry shortly, "
                f"or use --mode local.",
                provider=self.name,
                retryable=True,
            )
        if name in {"EndpointConnectionError", "ConnectTimeoutError", "ReadTimeoutError"}:
            return GenerationError(
                f"Cannot reach Bedrock in {self.region}: check network access. "
                f"Local mode works offline: --mode local.",
                provider=self.name,
                retryable=True,
            )
        return GenerationError(
            f"Bedrock call failed ({code or name}): {detail}",
            provider=self.name,
            retryable=code in _RETRYABLE_CODES,
        )

    def _converse(self, **kwargs: Any) -> dict[str, Any]:
        """One Converse call, retrying only the failures that deserve it.

        `_translate` already decides which errors are transient; until now
        nothing acted on that verdict, so a `ThrottlingException` -- the most
        likely error in any burst of traffic -- surfaced as a failed answer.
        Running the evaluation is exactly such a burst, and it lost a case to
        one, which is how this gap was found.

        Deliberately narrow: three attempts, short exponential backoff, and only
        for codes already classified retryable. A refused call costs nothing, so
        a retry cannot overrun the budget -- the ceiling was checked before the
        first attempt and a throttled call is never billed.
        """
        client = self.client
        delay = self.retry_base_seconds
        for attempt in range(1, self.max_attempts + 1):
            try:
                return client.converse(**kwargs)  # type: ignore[no-any-return]
            except Exception as exc:  # noqa: BLE001 - translated for the user
                error = self._translate(exc)
                if not error.retryable or attempt == self.max_attempts:
                    raise error from exc
                log.warning(
                    "bedrock_retrying",
                    attempt=attempt,
                    of=self.max_attempts,
                    delay_s=delay,
                    error=str(error)[:120],
                )
                time.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")  # pragma: no cover

    def _account(
        self, response: dict[str, Any], operation: str, trace_id: str = ""
    ) -> tuple[int, int, float]:
        """Price the call from Bedrock's own usage block and record it."""
        usage = response.get("usage", {}) or {}
        input_tokens = int(usage.get("inputTokens", 0) or 0)
        output_tokens = int(usage.get("outputTokens", 0) or 0)
        cost = self.price.cost_usd(
            input_tokens,
            output_tokens,
            cache_read_tokens=int(usage.get("cacheReadInputTokens", 0) or 0),
            cache_write_tokens=int(usage.get("cacheWriteInputTokens", 0) or 0),
        )
        self.ledger.record(
            self.ledger.new_record(
                provider=self.name,
                model=self.model,
                region=self.region,
                operation=operation,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost,
                trace_id=trace_id,
            )
        )
        return input_tokens, output_tokens, cost

    # --------------------------------------------------------------- public --

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Completion:
        self.ledger.check_budget(self.name)
        started = time.perf_counter()
        response = self._converse(
            modelId=self.model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": max_tokens, "temperature": temperature},
        )
        elapsed = (time.perf_counter() - started) * 1000

        stop_reason = str(response.get("stopReason", ""))
        blocks = response.get("output", {}).get("message", {}).get("content", [])
        text = "".join(b["text"] for b in blocks if isinstance(b, dict) and "text" in b)
        input_tokens, output_tokens, cost = self._account(response, "complete")

        if stop_reason in _BLOCKED_STOP_REASONS:
            raise GenerationError(
                f"Bedrock blocked the response ({stop_reason}).", provider=self.name
            )
        if not text.strip():
            raise GenerationError(
                f"Bedrock returned an empty response (stopReason={stop_reason}).",
                provider=self.name,
                retryable=True,
            )

        return Completion(
            text=text.strip(),
            model=self.model,
            provider=self.name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed,
            estimated_cost_usd=cost,
            extra={"stop_reason": stop_reason, "region": self.region},
        )

    def classify(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Structured routing via forced tool use.

        `toolChoice` naming a single tool removes the model's option to reply
        with prose, and the tool's input schema constrains the shape of what it
        fills in. This is the Bedrock-side equivalent of local mode's
        schema-constrained decoding: both make an unroutable answer impossible
        rather than merely unlikely, which is what lets one router serve both.
        """
        self.ledger.check_budget(self.name)
        response = self._converse(
            modelId=self.model,
            system=[{"text": system}],
            messages=[{"role": "user", "content": [{"text": user}]}],
            inferenceConfig={"maxTokens": 512, "temperature": 0.0},
            toolConfig={
                "tools": [
                    {
                        "toolSpec": {
                            "name": ROUTE_TOOL_NAME,
                            "description": ROUTE_TOOL_DESCRIPTION,
                            "inputSchema": {"json": schema},
                        }
                    }
                ],
                "toolChoice": {"tool": {"name": ROUTE_TOOL_NAME}},
            },
        )
        self._account(response, "classify")

        blocks = response.get("output", {}).get("message", {}).get("content", [])
        for block in blocks:
            if isinstance(block, dict) and "toolUse" in block:
                payload = block["toolUse"].get("input")
                if isinstance(payload, dict):
                    return payload
        # route() treats this as a routing failure and falls back to semantic
        # search, so a malformed route degrades answer quality, never the run.
        raise GenerationError(
            f"Router did not return a {ROUTE_TOOL_NAME} tool call "
            f"(stopReason={response.get('stopReason')}).",
            provider=self.name,
        )

    def health(self, *, probe: bool = False) -> tuple[bool, str]:
        """Readiness check. Free by default; `probe=True` spends ~$0.00002.

        Health is checked on every CLI start and every /health request, so the
        default must not cost money. The free checks catch the failures that
        actually occur -- missing credentials, missing profile, exhausted
        budget. `make bedrock-check` opts into the real call, which is the only
        way to prove model access is enabled.
        """
        try:
            import boto3
        except ImportError:  # pragma: no cover - boto3 is a hard dependency
            return False, "boto3 is not installed"

        try:
            session = (
                boto3.Session(profile_name=self.profile)
                if self.profile
                else boto3.Session()
            )
            if session.get_credentials() is None:
                return False, (
                    "no AWS credentials found (aws configure), or use --mode local"
                )
        except Exception as exc:  # noqa: BLE001 - health must never raise
            return False, str(self._translate(exc))

        if self.ledger.remaining_usd() <= 0:
            return False, f"spend ceiling reached: {self.ledger.summary()}"

        if not probe:
            return True, (
                f"bedrock {self.model} in {self.region} (credentials found; "
                f"{self.ledger.summary()})"
            )

        try:
            response = self._converse(
                modelId=self.model,
                messages=[{"role": "user", "content": [{"text": "ok"}]}],
                inferenceConfig={"maxTokens": 1, "temperature": 0.0},
            )
        except GenerationError as exc:
            return False, str(exc)
        self._account(response, "health")
        return True, f"bedrock {self.model} reachable in {self.region}"
