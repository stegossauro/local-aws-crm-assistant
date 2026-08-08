"""Conflict detection.

Most of these tests are about what the detector must *not* flag. A conflict
report that fires on an SLA table listing different response times per priority
teaches a reader to ignore conflict reports, which is worse than not having one.
"""

from __future__ import annotations

from crm_assistant.conflicts import extract_claims, find_conflicts
from crm_assistant.models import Chunk, SourceType


def chunk(
    record_id: str,
    text: str,
    *,
    customer_id: str = "",
    company_name: str = "",
    source_type: SourceType = SourceType.DOCUMENT,
) -> Chunk:
    return Chunk(
        chunk_id=f"{source_type}:{record_id}",
        source_type=source_type,
        source_path=f"{record_id}.txt",
        record_id=record_id,
        customer_id=customer_id,
        company_name=company_name,
        text=text,
    )


# ------------------------------------------------------------ true positives --


def test_disjoint_ranges_are_a_conflict() -> None:
    """The disagreement the delivered dataset actually plants."""
    conflicts = find_conflicts(
        [
            chunk("proposal", "Most CRM projects require 3 to 5 weeks."),
            chunk("NOTE-009", "Said go-live should happen in 2 weeks."),
        ]
    )
    assert len(conflicts) == 1
    assert conflicts[0].kind == "quantity"
    assert conflicts[0].topic == "implementation timeline"
    assert {value for value, _ in conflicts[0].positions} == {"2 weeks", "3 to 5 weeks"}
    assert "[document:NOTE-009]" in conflicts[0].describe()


def test_a_customer_claim_is_compared_against_company_wide_documents() -> None:
    """The useful case: this account was told something the standard contradicts."""
    conflicts = find_conflicts(
        [
            chunk("proposal", "Most CRM projects require 3 to 5 weeks."),
            chunk(
                "meeting_note_04",
                "- Extra note: client said go-live should happen in 2 weeks.",
                customer_id="CUST-019",
                source_type=SourceType.MEETING_NOTE,
            ),
        ]
    )
    assert len(conflicts) == 1
    assert conflicts[0].topic == "implementation timeline for CUST-019"


def test_naming_disagreement_is_reported() -> None:
    """CUST-018 is "CloudNest Solutions" in the CRM and "...FZ-LLC" on TKT-007."""
    conflicts = find_conflicts(
        [
            chunk(
                "CUST-018", "CloudNest Solutions is a customer.",
                customer_id="CUST-018", company_name="CloudNest Solutions",
                source_type=SourceType.CUSTOMER,
            ),
            chunk(
                "TKT-007", "Ticket for CloudNest Solutions FZ-LLC.",
                customer_id="CUST-018", company_name="CloudNest Solutions FZ-LLC",
                source_type=SourceType.TICKET,
            ),
        ]
    )
    assert [c.kind for c in conflicts] == ["naming"]
    assert "CUST-018" in conflicts[0].topic


# ----------------------------------------------------------- false positives --


def test_overlapping_ranges_are_not_a_conflict() -> None:
    """"2 to 4 weeks" and "3 to 5 weeks" are compatible, not contradictory.

    Both proposals in the delivered dataset say something like this. Flagging
    them would put a conflict warning on almost every timeline question.
    """
    assert not find_conflicts(
        [
            chunk("allmessage", "Deployments usually take 2 to 4 weeks."),
            chunk("crm", "Most CRM projects require 3 to 5 weeks."),
        ]
    )


def test_sla_table_is_not_a_conflict() -> None:
    """Different response times for different priorities describe different things.

    This is the real support_sla.txt layout: the priority is a heading and the
    figure is a bullet underneath it, so the qualifier has to be carried down.
    """
    sla = chunk(
        "support_sla",
        "Response Time Targets:\n"
        "Critical Issues:\n"
        "- First response within 2 hours\n"
        "- Resolution target within 24 hours\n"
        "High Priority Issues:\n"
        "- First response within 6 hours\n"
        "- Resolution target within 48 hours\n",
    )
    assert not find_conflicts([sla])
    # ...and the qualifiers really were picked up, rather than the whole file
    # failing to parse and passing the test by accident.
    assert {(c.topic, c.qualifier) for c in extract_claims(sla)} == {
        ("first response", "critical"),
        ("resolution target", "critical"),
        ("first response", "high"),
        ("resolution target", "high"),
    }


def test_different_units_are_never_converted() -> None:
    """"1 business day" vs "24 hours" needs a working-hours policy we do not have.

    Guessing the conversion would invent conflicts rather than find them.
    """
    assert not find_conflicts(
        [
            chunk("a", "Critical issues: first response within 24 hours."),
            chunk("b", "Critical issues: first response within 1 business day."),
        ]
    )


def test_two_figures_in_one_source_are_a_table_not_a_disagreement() -> None:
    assert not find_conflicts(
        [chunk("a", "Implementation takes 2 weeks for small scopes and 8 weeks otherwise.")]
    )


def test_different_customers_do_not_contradict_each_other() -> None:
    """Four accounts wanting different go-live dates is not a conflict.

    Before scoping was added, three unrelated customers each asking for a
    two-week go-live were reported as one three-way disagreement.
    """
    assert not find_conflicts(
        [
            chunk(
                "NOTE-009", "Said go-live should happen in 2 weeks.",
                customer_id="CUST-034", source_type=SourceType.SALES_NOTE,
            ),
            chunk(
                "NOTE-010", "Implementation may need 4 to 6 weeks.",
                customer_id="CUST-008", source_type=SourceType.SALES_NOTE,
            ),
        ]
    )


def test_numbers_without_a_recognised_topic_are_ignored() -> None:
    """A closed topic list is what keeps unrelated numbers from being grouped."""
    assert not extract_claims(chunk("a", "The team has 12 people and 3 offices."))
    assert not find_conflicts(
        [
            chunk("a", "Company size is 55 users."),
            chunk("b", "Company size is 120 users."),
        ]
    )
