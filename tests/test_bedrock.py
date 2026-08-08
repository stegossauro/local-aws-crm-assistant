"""BedrockProvider against a fake Converse client.

No AWS, no network, no credentials -- the boto3 client is replaced with a stub
that returns the wire shapes Bedrock actually returns (verified against the live
API before these were written). What is asserted here is the translation layer:
the request the provider builds, the accounting it derives, and the fact that
every AWS failure becomes a message naming the fix rather than an exception code.

The forced-tool-use test is the important one. It is the mechanism that replaces
local mode's schema-constrained decoding, so it is what makes "one router, two
modes" true rather than aspirational.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from crm_assistant.generation.base import GenerationError
from crm_assistant.generation.bedrock import ROUTE_TOOL_NAME, BedrockProvider
from crm_assistant.generation.ledger import BudgetExceededError, CostLedger
from crm_assistant.generation.pricing import UnpricedModelError
from crm_assistant.router import ROUTE_SCHEMA, ROUTER_SYSTEM, Intent, route

HAIKU = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"


class FakeClientError(Exception):
    """Stands in for botocore's ClientError, which carries a `response` dict."""

    def __init__(self, code: str, message: str = "denied") -> None:
        super().__init__(f"{code}: {message}")
        self.response = {"Error": {"Code": code, "Message": message}}


class FakeConverse:
    """Records the request it was given and replays a canned Bedrock response."""

    def __init__(self, response: dict[str, Any] | None = None, raises: Exception | None = None):
        self.response = response or _text_response("hello")
        self.raises = raises
        self.calls: list[dict[str, Any]] = []

    def converse(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        if self.raises is not None:
            raise self.raises
        return self.response


def _usage(inp: int = 100, out: int = 20) -> dict[str, Any]:
    return {
        "inputTokens": inp,
        "outputTokens": out,
        "totalTokens": inp + out,
        "cacheReadInputTokens": 0,
        "cacheWriteInputTokens": 0,
    }


def _text_response(text: str, stop: str = "end_turn") -> dict[str, Any]:
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop,
        "usage": _usage(),
    }


def _tool_response(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "output": {
            "message": {
                "role": "assistant",
                "content": [
                    {"toolUse": {"toolUseId": "tu_1", "name": ROUTE_TOOL_NAME, "input": payload}}
                ],
            }
        },
        "stopReason": "tool_use",
        "usage": _usage(),
    }


def _provider(
    tmp_path: Path,
    fake: FakeConverse,
    ceiling: float = 1.0,
    attempts: int = 1,
) -> BedrockProvider:
    provider = BedrockProvider(
        model=HAIKU,
        ledger=CostLedger(path=tmp_path / "usage.jsonl", ceiling_usd=ceiling),
        # One attempt by default: the retry path is worth testing, but not in
        # every error case, and a suite that sleeps through its own backoff
        # stops being run.
        max_attempts=attempts,
        retry_base_seconds=0.0,
    )
    provider._client = fake  # bypass boto3 entirely
    return provider


# ------------------------------------------------------------------ shape --


def test_complete_builds_a_converse_request(tmp_path: Path) -> None:
    fake = FakeConverse(_text_response("The SLA is 2 hours."))
    completion = _provider(tmp_path, fake).complete("SYS", "USER", max_tokens=256)

    (call,) = fake.calls
    assert call["modelId"] == HAIKU
    # System text goes in Converse's dedicated `system` field, not smuggled into
    # the user turn -- the trust boundary the injection defence relies on.
    assert call["system"] == [{"text": "SYS"}]
    assert call["messages"] == [{"role": "user", "content": [{"text": "USER"}]}]
    assert call["inferenceConfig"]["maxTokens"] == 256
    assert completion.text == "The SLA is 2 hours."
    assert completion.provider == "bedrock"


def test_classify_forces_the_router_tool(tmp_path: Path) -> None:
    """The Bedrock-side equivalent of constrained decoding.

    toolChoice naming one tool removes the option to reply with prose, and the
    tool's input schema is the router's schema -- so an unroutable answer is
    structurally impossible, exactly as it is in local mode.
    """
    payload = {
        "intent": "aggregate_filter",
        "entity_name": None,
        "filters": {"priority": "Critical", "status": None, "issue_type": None},
        "only_open": True,
    }
    fake = FakeConverse(_tool_response(payload))
    assert _provider(tmp_path, fake).classify(ROUTER_SYSTEM, "who has open criticals?",
                                              ROUTE_SCHEMA) == payload

    tool_config = fake.calls[0]["toolConfig"]
    assert tool_config["toolChoice"] == {"tool": {"name": ROUTE_TOOL_NAME}}
    assert [t["toolSpec"]["name"] for t in tool_config["tools"]] == [ROUTE_TOOL_NAME]
    assert tool_config["tools"][0]["toolSpec"]["inputSchema"]["json"] is ROUTE_SCHEMA


def test_router_reads_a_bedrock_tool_call_like_any_other(tmp_path: Path) -> None:
    """One router, both modes: route() is unaware Bedrock exists."""
    fake = FakeConverse(
        _tool_response(
            {
                "intent": "entity_profile",
                "entity_name": "Apex Legal",
                "filters": {"priority": None, "status": None, "issue_type": None},
                "only_open": False,
            }
        )
    )
    decision = route("Tell me about Apex Legal", _provider(tmp_path, fake))
    assert decision.intent is Intent.ENTITY_PROFILE
    assert decision.entity_name == "Apex Legal"
    assert not decision.fallback


def test_missing_tool_call_degrades_to_search_rather_than_failing(tmp_path: Path) -> None:
    fake = FakeConverse(_text_response("I think you mean Apex."))
    decision = route("Tell me about Apex Legal", _provider(tmp_path, fake))
    assert decision.intent is Intent.SEMANTIC_SEARCH
    assert decision.fallback


# -------------------------------------------------------------- accounting --


def test_usage_and_cost_come_from_bedrocks_own_numbers(tmp_path: Path) -> None:
    fake = FakeConverse(_text_response("ok"))
    provider = _provider(tmp_path, fake)
    completion = provider.complete("s", "u")

    # 100 input at $1/Mtok + 20 output at $5/Mtok.
    assert completion.input_tokens == 100
    assert completion.output_tokens == 20
    assert completion.estimated_cost_usd == pytest.approx(0.0002)
    assert provider.ledger.total_usd() == pytest.approx(0.0002)


def test_routing_is_billed_too(tmp_path: Path) -> None:
    """Cost accounting that ignored the router would understate every query."""
    provider = _provider(tmp_path, FakeConverse(_tool_response({"intent": "semantic_search"})))
    provider.classify("s", "u", ROUTE_SCHEMA)
    assert provider.ledger.total_usd() > 0


def test_ceiling_stops_the_call_before_it_reaches_aws(tmp_path: Path) -> None:
    fake = FakeConverse(_text_response("should never be produced"))
    provider = _provider(tmp_path, fake, ceiling=0.0001)
    provider.complete("s", "u")  # 0.0002 -- crosses the ceiling
    with pytest.raises(BudgetExceededError):
        provider.complete("s", "u")
    assert len(fake.calls) == 1, "no AWS call may be made once the ceiling is reached"


def test_unpriced_model_refuses_to_construct() -> None:
    with pytest.raises(UnpricedModelError):
        BedrockProvider(model="eu.anthropic.not-a-real-model-v1:0")


# ------------------------------------------------------------------ errors --


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("AccessDeniedException", "model access"),
        ("ThrottlingException", "temporarily unavailable"),
        ("ExpiredTokenException", "expired"),
    ],
)
def test_aws_errors_become_actionable_messages(
    tmp_path: Path, code: str, expected: str
) -> None:
    """A reviewer running the demo needs the fix, not the error code."""
    provider = _provider(tmp_path, FakeConverse(raises=FakeClientError(code)))
    with pytest.raises(GenerationError) as caught:
        provider.complete("s", "u")
    assert expected in str(caught.value).lower()


def test_access_denied_points_at_local_mode(tmp_path: Path) -> None:
    """Local mode must remain the always-available path, and say so."""
    provider = _provider(tmp_path, FakeConverse(raises=FakeClientError("AccessDeniedException")))
    with pytest.raises(GenerationError, match="--mode local"):
        provider.complete("s", "u")


def test_throttling_is_marked_retryable(tmp_path: Path) -> None:
    provider = _provider(tmp_path, FakeConverse(raises=FakeClientError("ThrottlingException")))
    with pytest.raises(GenerationError) as caught:
        provider.complete("s", "u")
    assert caught.value.retryable


def test_filtered_response_is_an_error_not_an_empty_answer(tmp_path: Path) -> None:
    fake = FakeConverse(_text_response("", stop="content_filtered"))
    with pytest.raises(GenerationError, match="blocked"):
        _provider(tmp_path, fake).complete("s", "u")


def test_default_health_check_costs_nothing(tmp_path: Path) -> None:
    """Health runs on every CLI start and every /health hit; it must be free."""
    fake = FakeConverse(_text_response("ok"))
    provider = _provider(tmp_path, fake)
    provider.health()
    assert fake.calls == []


# ----------------------------------------------------------------- retries --


def test_a_throttle_is_retried_and_then_succeeds(tmp_path: Path) -> None:
    """Found by the evaluation: a burst of questions lost one to a throttle.

    `_translate` had always classified ThrottlingException as retryable and
    nothing ever acted on the verdict, so the most likely error under load
    surfaced to the user as a failed answer.
    """
    fake = FakeConverse(_text_response("recovered"))
    attempts: list[int] = []

    def flaky(**kwargs: Any) -> dict[str, Any]:
        attempts.append(1)
        if len(attempts) == 1:
            raise FakeClientError("ThrottlingException", "slow down")
        return fake.response

    fake.converse = flaky  # type: ignore[method-assign]
    completion = _provider(tmp_path, fake, attempts=3).complete("SYS", "USER")

    assert completion.text == "recovered"
    assert len(attempts) == 2


def test_a_permanent_error_is_not_retried(tmp_path: Path) -> None:
    """Retrying an AccessDenied only makes the user wait longer for the same answer."""
    calls: list[int] = []

    def denied(**kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        raise FakeClientError("AccessDeniedException", "no")

    fake = FakeConverse()
    fake.converse = denied  # type: ignore[method-assign]

    with pytest.raises(GenerationError, match="--mode local"):
        _provider(tmp_path, fake, attempts=3).complete("SYS", "USER")
    assert len(calls) == 1


def test_retries_give_up_and_report_the_transient_error(tmp_path: Path) -> None:
    calls: list[int] = []

    def always_throttled(**kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        raise FakeClientError("ThrottlingException", "slow down")

    fake = FakeConverse()
    fake.converse = always_throttled  # type: ignore[method-assign]

    with pytest.raises(GenerationError) as caught:
        _provider(tmp_path, fake, attempts=3).complete("SYS", "USER")
    assert caught.value.retryable
    assert len(calls) == 3
