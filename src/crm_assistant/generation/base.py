"""Provider abstraction.

Local and Bedrock modes differ only in the call that turns messages into text.
Retrieval, routing, grounding, citation, and refusal all sit above this
interface, which is what makes "the same assistant behaviour in both modes" a
structural property rather than a promise to keep two code paths in sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


class GenerationError(RuntimeError):
    """A provider failed to produce a completion.

    Carries a message suitable for showing to a user: providers translate
    transport-level failures into plain language here, so no stack trace or
    endpoint detail reaches the interface layer.
    """

    def __init__(self, message: str, *, provider: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


@dataclass
class Completion:
    """A generated answer plus the accounting needed for observability."""

    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    # Populated by cloud providers only; local generation is free.
    estimated_cost_usd: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LLMProvider(Protocol):
    """Minimal surface every mode must implement."""

    name: str
    model: str

    def complete(
        self,
        system: str,
        user: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Completion:
        """Generate a single response. Must raise GenerationError on failure."""
        ...

    def classify(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Return JSON conforming to `schema`.

        Kept separate from `complete` because routing needs *constrained*
        decoding, not free-form text. A 7B local model is unreliable at emitting
        valid JSON on request but completely reliable when the decoder is
        restricted to a schema - measured 15/15 during the Phase 0 spike.
        """
        ...

    def health(self) -> tuple[bool, str]:
        """Cheap reachability check for preflight and the API's /health route."""
        ...
