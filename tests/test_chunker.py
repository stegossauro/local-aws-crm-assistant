"""Chunking: readable rendering, stable IDs, and the PII exclusion guarantee."""

from __future__ import annotations

from crm_assistant.ingest import chunker
from crm_assistant.models import Customer, Document, SourceType, Ticket

CUSTOMER = Customer(
    customer_id="CUST-001",
    company_name="Alpha Trading LLC",
    industry="Retail",
    country="UAE",
    contact_name="Ahmed Khan",
    contact_email="ahmed.khan@alphatrading.ae",
    phone="+971-50-410-1001",
    company_size="55",
    current_status="Lead",
)

TICKET = Ticket(
    ticket_id="TKT-001",
    customer_id="CUST-041",
    company_name="WestGate Electronics",
    issue_type="Billing",
    priority="Low",
    subject="Invoice amount mismatch",
    description="Customer claims invoice includes more active seats than agreed.",
    status="In Progress",
    resolution_note="-",
)


def test_customer_rendering_excludes_contact_pii() -> None:
    """Emails and phones stay in SQLite but must never enter the retrieval corpus.

    Anything in a chunk can be selected as context and shipped to Bedrock, so
    excluding PII here is what makes "avoid sending unnecessary customer data"
    true by construction rather than by hope.
    """
    text = chunker.render_customer(CUSTOMER)
    assert "ahmed.khan@alphatrading.ae" not in text
    assert "+971-50-410-1001" not in text
    # The contact's name is retained: it is needed to draft a reply.
    assert "Ahmed Khan" in text
    assert "Alpha Trading LLC" in text
    assert "Retail" in text


def test_row_is_rendered_as_prose_not_csv() -> None:
    """Raw comma-delimited rows embed poorly; sentences embed well."""
    text = chunker.render_ticket(TICKET)
    assert "Support ticket TKT-001 for WestGate Electronics (CUST-041)" in text
    assert "Priority: Low." in text
    assert "," not in text.split(".")[0]  # first clause is prose, not a CSV row


def test_placeholder_resolution_note_is_omitted() -> None:
    assert "Resolution:" not in chunker.render_ticket(TICKET)


def test_chunk_ids_are_deterministic() -> None:
    """Re-indexing must be idempotent and citations must survive a rebuild."""
    first = chunker.chunk_ticket(TICKET, "tickets.csv")
    second = chunker.chunk_ticket(TICKET, "tickets.csv")
    assert first.chunk_id == second.chunk_id == "ticket:TKT-001"


def test_chunk_carries_metadata_for_filtering_and_citation() -> None:
    chunk = chunker.chunk_ticket(TICKET, "tickets/support_tickets_80.csv")
    assert chunk.source_type is SourceType.TICKET
    assert chunk.customer_id == "CUST-041"  # enables entity-filtered retrieval
    assert chunk.record_id == "TKT-001"
    assert chunk.citation() == "[ticket:TKT-001]"


def test_faq_splits_into_one_chunk_per_question() -> None:
    document = Document(
        doc_id="faq.txt",
        title="Implementation FAQ",
        doc_kind="faq",
        body=(
            "Implementation FAQ\n\n"
            "Q: How long does implementation take?\n"
            "A: Between two and four weeks.\n\n"
            "Q: Is data migration supported?\n"
            "A: Yes.\n"
        ),
        source_path="faq.txt",
    )
    chunks = chunker.chunk_document(document)
    assert len(chunks) == 3  # title block + two Q/A pairs
    qa = [c for c in chunks if "Q:" in c.text]
    assert len(qa) == 2
    assert all(c.title == "Implementation FAQ" for c in chunks)


def test_document_chunks_are_prefixed_with_their_title() -> None:
    """'First response within 2 hours' is meaningless without its document title."""
    document = Document(
        doc_id="sla.txt",
        title="Support SLA Policy",
        doc_kind="policy",
        body="Support SLA Policy\n\nCritical Issues:\n- First response within 2 hours\n",
        source_path="sla.txt",
    )
    for chunk in chunker.chunk_document(document):
        assert "Support SLA Policy" in chunk.text


def test_long_document_is_split_but_sections_stay_intact() -> None:
    body = "Big Doc\n\n" + "\n\n".join(f"Section {i}: " + "x" * 400 for i in range(10))
    document = Document(
        doc_id="big.txt", title="Big Doc", doc_kind="document", body=body, source_path="big.txt"
    )
    chunks = chunker.chunk_document(document)
    assert len(chunks) > 1
    # No section header may be lost across the split boundaries.
    joined = " ".join(c.text for c in chunks)
    for i in range(10):
        assert f"Section {i}:" in joined
