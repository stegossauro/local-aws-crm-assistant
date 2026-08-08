"""Entity resolution: a user-supplied company name -> a specific record.

This exists because the dataset plants ambiguity deliberately. Eleven pairs of
company names share a leading token, and *every* pair straddles the
customer/lead boundary:

    Apex Legal Advisors   (CUST-012)  vs  Apex Legal Consultants   (lead)
    CloudNest Solutions   (CUST-018)  vs  CloudNest Technologies   (lead)
    SilverLine Auto Parts (CUST-013)  vs  Silverline Insurance     (lead)
    ... and 8 more

So "summarise Apex Legal" has no single correct answer. Resolution returns
AMBIGUOUS with both candidates and the assistant asks, rather than guessing --
which is exactly the required "a customer name is ambiguous" behaviour.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from crm_assistant.models import (
    Customer,
    EntityMatch,
    EntityType,
    Lead,
    Resolution,
    ResolutionStatus,
)

_PUNCT = re.compile(r"[^a-z0-9\s]")
_WS = re.compile(r"\s+")

# Dropped when comparing names so "Nova Foods LLC" matches "Nova Foods".
# Never dropped from the canonical name we display back to the user.
_LEGAL_SUFFIXES = frozenset({"llc", "ltd", "inc", "co", "corp", "plc", "gmbh", "sa", "group"})

# A record ID typed directly by the user, e.g. "summarise CUST-019".
_RECORD_ID = re.compile(r"\b(CUST|LEAD)-\d+\b", re.IGNORECASE)


def normalize(name: str) -> str:
    """Casefold, strip punctuation, collapse whitespace.

    Handles the SilverLine/Silverline casing trap in the dataset.
    """
    return _WS.sub(" ", _PUNCT.sub(" ", name.strip().lower())).strip()


def _tokens(name: str) -> frozenset[str]:
    return frozenset(normalize(name).split()) - _LEGAL_SUFFIXES


def _describe(*parts: str) -> str:
    """Join the non-empty attributes that distinguish one record from another."""
    return ", ".join(part.strip() for part in parts if part and part.strip())


@dataclass
class EntityRegistry:
    """In-memory index of every addressable company, built once at ingest time."""

    _by_id: dict[str, EntityMatch] = field(default_factory=dict)
    _by_normalized: dict[str, list[EntityMatch]] = field(default_factory=dict)
    _by_tokens: list[tuple[frozenset[str], EntityMatch]] = field(default_factory=list)

    @classmethod
    def build(cls, customers: list[Customer], leads: list[Lead]) -> EntityRegistry:
        registry = cls()
        for customer in customers:
            registry._add(
                EntityMatch(
                    entity_id=customer.customer_id,
                    entity_type=EntityType.CUSTOMER,
                    canonical_name=customer.company_name,
                    detail=_describe(
                        customer.industry,
                        customer.country,
                        customer.current_status,
                        f"added {customer.created_at}" if customer.created_at else "",
                        f"rep {customer.assigned_sales_rep}"
                        if customer.assigned_sales_rep
                        else "",
                    ),
                )
            )
        for lead in leads:
            registry._add(
                EntityMatch(
                    entity_id=lead.lead_id,
                    entity_type=EntityType.LEAD,
                    canonical_name=lead.company_name,
                    detail=_describe(lead.interest_area, lead.status, lead.lead_source),
                )
            )
        return registry

    def _add(self, entity: EntityMatch) -> None:
        self._by_id[entity.entity_id.upper()] = entity
        self._by_normalized.setdefault(normalize(entity.canonical_name), []).append(entity)
        self._by_tokens.append((_tokens(entity.canonical_name), entity))

    def __len__(self) -> int:
        return len(self._by_id)

    @property
    def all_entities(self) -> list[EntityMatch]:
        return list(self._by_id.values())

    def resolve(self, query: str) -> Resolution:
        """Map a free-text company reference to zero, one, or several entities.

        Strategy, most to least precise. The first strategy that yields any
        candidate decides the outcome -- so a query that exactly matches one
        company is never dragged into ambiguity by a longer similarly-named one.
        """
        cleaned = query.strip()
        if not cleaned:
            return Resolution(status=ResolutionStatus.NOT_FOUND, query=query)

        # 1. An explicit record ID is unambiguous by construction.
        if id_match := _RECORD_ID.search(cleaned):
            entity = self._by_id.get(id_match.group(0).upper())
            if entity:
                return Resolution(
                    status=ResolutionStatus.EXACT, query=query, candidates=(entity,)
                )

        # 2. Exact name match (after normalisation).
        if exact := self._by_normalized.get(normalize(cleaned)):
            return self._decide(query, exact)

        # 3. Containment: every token the user typed appears in the company name.
        #    "Apex Legal" is a subset of both Apex Legal companies -> ambiguous.
        query_tokens = _tokens(cleaned)
        if query_tokens:
            contained = [e for toks, e in self._by_tokens if query_tokens <= toks]
            if contained:
                return self._decide(query, contained)

        # 4. Fuzzy fallback, for typos only. Deliberately strict: a loose cutoff
        #    here would turn genuine near-duplicates into false confident matches.
        close = difflib.get_close_matches(
            normalize(cleaned), list(self._by_normalized), n=3, cutoff=0.85
        )
        if close:
            return self._decide(
                query, [e for name in close for e in self._by_normalized[name]]
            )

        return Resolution(status=ResolutionStatus.NOT_FOUND, query=query)

    @staticmethod
    def _decide(query: str, candidates: list[EntityMatch]) -> Resolution:
        unique = {c.entity_id: c for c in candidates}
        ordered = sorted(unique.values(), key=lambda e: e.canonical_name)
        status = (
            ResolutionStatus.EXACT if len(ordered) == 1 else ResolutionStatus.AMBIGUOUS
        )
        return Resolution(status=status, query=query, candidates=tuple(ordered))
