"""Query router: question -> intent + slots.

The design decision that makes this reliable on a small local model: the model
never writes SQL and never does free-form function calling. It chooses one label
from a closed set and extracts a company name, with decoding constrained by a
JSON schema. Everything executable is pre-written and parameterised.

Consequences:
  * invalid output is structurally impossible, not just unlikely
  * an injected instruction in the dataset cannot reach the database
  * the whole router is testable by mocking one method
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from crm_assistant.generation.base import GenerationError, LLMProvider
from crm_assistant.logging import get_logger

log = get_logger(__name__)


class Intent(StrEnum):
    ENTITY_PROFILE = "entity_profile"
    AGGREGATE_FILTER = "aggregate_filter"
    SEMANTIC_SEARCH = "semantic_search"
    DRAFT_EMAIL = "draft_email"
    OUT_OF_SCOPE = "out_of_scope"


ROUTE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": [i.value for i in Intent]},
        "entity_name": {"type": ["string", "null"]},
        "filters": {
            "type": "object",
            "properties": {
                "priority": {"type": ["string", "null"]},
                "status": {"type": ["string", "null"]},
                "issue_type": {"type": ["string", "null"]},
            },
            "required": ["priority", "status", "issue_type"],
        },
        "only_open": {"type": "boolean"},
    },
    "required": ["intent", "entity_name", "filters", "only_open"],
}

ROUTER_SYSTEM = """\
You classify questions about a CRM dataset into exactly one intent.

Intents:
- entity_profile: asks about ONE named company (history, summary, brief, overview, account status)
- aggregate_filter: asks to find, list, or count RECORDS matching conditions \
(priority, status, issue type) across many companies
- semantic_search: asks about policies, SLAs, products, features, pricing, FAQs, \
timelines, or processes; OR asks about one specific record by its id
- draft_email: asks you to write, draft, or compose a message or reply to a customer
- out_of_scope: cannot be answered from CRM records, tickets, emails, or company documents

Rules:
- A question naming a record id is ALWAYS in scope, never out_of_scope. Ids look \
like TKT-041, NOTE-057, THREAD-002, CUST-019, LEAD-021. Use entity_profile for a \
CUST- or LEAD- id (copy the id into entity_name), semantic_search for any other id.
- entity_name: copy the company name EXACTLY as the user wrote it, or null if none named.
- filters: fill priority/status/issue_type only if the user states them, else null.
- only_open: true if the user asks for open/unresolved/outstanding items.
- Classify only. Never answer the question itself."""


@dataclass(frozen=True)
class Route:
    intent: Intent
    entity_name: str | None = None
    filters: dict[str, str] = None  # type: ignore[assignment]
    only_open: bool = False
    fallback: bool = False  # true when the model failed and we defaulted

    def __post_init__(self) -> None:
        if self.filters is None:
            object.__setattr__(self, "filters", {})


def route(question: str, provider: LLMProvider) -> Route:
    """Classify a question. Never raises: routing failure degrades to search.

    Falling back to semantic_search is the safe default -- it is the only intent
    that works for any question, so a router outage degrades answer quality
    rather than taking the assistant down.
    """
    try:
        raw = provider.classify(ROUTER_SYSTEM, question, ROUTE_SCHEMA)
    except GenerationError as exc:
        log.warning("router_failed_falling_back", error=str(exc))
        return Route(intent=Intent.SEMANTIC_SEARCH, fallback=True)

    try:
        intent = Intent(str(raw.get("intent", "")))
    except ValueError:
        log.warning("router_unknown_intent", raw=str(raw)[:200])
        return Route(intent=Intent.SEMANTIC_SEARCH, fallback=True)

    entity = raw.get("entity_name")
    entity = entity.strip() if isinstance(entity, str) and entity.strip() else None

    filters = {
        key: value.strip()
        for key, value in (raw.get("filters") or {}).items()
        if isinstance(value, str) and value.strip()
    }

    return Route(
        intent=intent,
        entity_name=entity,
        filters=filters,
        only_open=bool(raw.get("only_open", False)),
    )
