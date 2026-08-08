"""Entity resolution, including the ambiguity the dataset plants deliberately."""

from __future__ import annotations

import pytest

from crm_assistant.ingest.entities import EntityRegistry, normalize
from crm_assistant.models import Customer, EntityType, Lead, ResolutionStatus

CUSTOMERS = [
    Customer(customer_id="CUST-012", company_name="Apex Legal Advisors"),
    Customer(customer_id="CUST-013", company_name="SilverLine Auto Parts"),
    Customer(customer_id="CUST-038", company_name="Vertex Telecom"),
    Customer(customer_id="CUST-019", company_name="Desert Bloom Cosmetics"),
]
LEADS = [
    Lead(lead_id="LEAD-004", company_name="Apex Legal Consultants"),
    Lead(lead_id="LEAD-021", company_name="Silverline Insurance"),
    Lead(lead_id="LEAD-033", company_name="Vertex Media Studio"),
    Lead(lead_id="LEAD-041", company_name="Nova Foods LLC"),
]


@pytest.fixture
def registry() -> EntityRegistry:
    return EntityRegistry.build(CUSTOMERS, LEADS)


def test_ambiguous_prefix_returns_both_candidates(registry: EntityRegistry) -> None:
    """'Apex Legal' matches a customer AND a lead -- the assistant must ask.

    This is the single most important behaviour in this module: guessing here
    would silently attribute one company's history to another.
    """
    result = registry.resolve("Apex Legal")
    assert result.status is ResolutionStatus.AMBIGUOUS
    assert result.match is None
    names = {c.canonical_name for c in result.candidates}
    assert names == {"Apex Legal Advisors", "Apex Legal Consultants"}
    assert {c.entity_type for c in result.candidates} == {
        EntityType.CUSTOMER,
        EntityType.LEAD,
    }


def test_full_name_resolves_exactly_despite_sibling(registry: EntityRegistry) -> None:
    """A complete name must not be dragged into ambiguity by its near-twin."""
    result = registry.resolve("Apex Legal Advisors")
    assert result.status is ResolutionStatus.EXACT
    assert result.match is not None
    assert result.match.entity_id == "CUST-012"


def test_casing_difference_is_not_ambiguity(registry: EntityRegistry) -> None:
    """SilverLine Auto Parts vs Silverline Insurance differ in case AND in name."""
    result = registry.resolve("silverline insurance")
    assert result.status is ResolutionStatus.EXACT
    assert result.match is not None
    assert result.match.entity_id == "LEAD-021"


def test_shared_first_token_is_ambiguous(registry: EntityRegistry) -> None:
    result = registry.resolve("Vertex")
    assert result.status is ResolutionStatus.AMBIGUOUS
    assert len(result.candidates) == 2


def test_record_id_lookup(registry: EntityRegistry) -> None:
    result = registry.resolve("summarise CUST-019 please")
    assert result.status is ResolutionStatus.EXACT
    assert result.match is not None
    assert result.match.canonical_name == "Desert Bloom Cosmetics"


def test_typo_resolves_via_fuzzy_fallback(registry: EntityRegistry) -> None:
    result = registry.resolve("Vertex Telcom")
    assert result.status is ResolutionStatus.EXACT
    assert result.match is not None
    assert result.match.entity_id == "CUST-038"


def test_legal_suffix_is_ignored_when_matching(registry: EntityRegistry) -> None:
    assert registry.resolve("Nova Foods").status is ResolutionStatus.EXACT


def test_unknown_company_is_not_found(registry: EntityRegistry) -> None:
    result = registry.resolve("Umbrella Corporation")
    assert result.status is ResolutionStatus.NOT_FOUND
    assert result.candidates == ()


def test_empty_query_is_not_found(registry: EntityRegistry) -> None:
    assert registry.resolve("   ").status is ResolutionStatus.NOT_FOUND


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("SilverLine Auto Parts", "silverline auto parts"),
        ("  Apex   Legal,  Advisors ", "apex legal advisors"),
        ("Nova-Foods (LLC)", "nova foods llc"),
    ],
)
def test_normalize(raw: str, expected: str) -> None:
    assert normalize(raw) == expected
