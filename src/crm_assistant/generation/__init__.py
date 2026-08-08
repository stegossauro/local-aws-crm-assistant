"""LLM providers behind one interface, so modes differ only in generation."""

from __future__ import annotations

from .base import Completion, GenerationError, LLMProvider
from .bedrock import BedrockProvider
from .ledger import BudgetExceededError, CostLedger
from .local import OllamaProvider
from .pricing import UnpricedModelError

MODES = ("local", "bedrock")


def make_provider(mode: str, *, model: str | None = None) -> LLMProvider:
    """Build the provider for a mode.

    The single place either mode is constructed, so the CLI, the API, and the
    eval harness cannot drift into supporting different sets of modes.
    """
    if mode == "local":
        return OllamaProvider(model=model)
    if mode == "bedrock":
        return BedrockProvider(model=model)
    raise ValueError(f"unknown mode '{mode}' (expected one of: {', '.join(MODES)})")


__all__ = [
    "MODES",
    "BedrockProvider",
    "BudgetExceededError",
    "Completion",
    "CostLedger",
    "GenerationError",
    "LLMProvider",
    "OllamaProvider",
    "UnpricedModelError",
    "make_provider",
]
