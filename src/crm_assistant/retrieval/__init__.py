"""Hybrid retrieval: BM25 + dense vectors fused with RRF, plus exact SQL tools."""

from .index import Hit, HybridIndex
from .tools import (
    RetrievalResult,
    aggregate_tickets,
    customers_with_open_critical,
    entity_profile,
    semantic_search,
)

__all__ = [
    "HybridIndex", "Hit", "RetrievalResult", "semantic_search",
    "entity_profile", "aggregate_tickets", "customers_with_open_critical",
]
