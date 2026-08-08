"""Chunking: domain models -> retrievable, citable text.

Two ideas do most of the work here.

1. Structured rows are rendered to natural-language sentences before embedding.
   A raw CSV row ("TKT-001,CUST-041,Billing,Low,...") embeds badly -- the vector
   captures comma-delimited noise rather than meaning. A sentence embeds well.

2. Chunk IDs are deterministic functions of the record they came from, so
   re-indexing is idempotent and a citation survives a rebuild.

Contact emails and phone numbers are deliberately *excluded* from chunk text.
They stay in SQLite for exact lookup, but never enter the retrieval corpus, so
they cannot ride along to Bedrock as incidental context.
"""

from __future__ import annotations

from crm_assistant.config import settings
from crm_assistant.models import (
    Chunk,
    Customer,
    Document,
    EmailMessage,
    Lead,
    MeetingNote,
    SalesNote,
    SourceType,
    Ticket,
)

# Target size for document chunks, in characters. The corpus is small and the
# documents are short, so this mostly keeps whole sections intact rather than
# aggressively splitting them.
_DOC_TARGET_CHARS = 1200


def _clean(*parts: str) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def render_customer(customer: Customer) -> str:
    size = f"{customer.company_size} employees" if customer.company_size else ""
    text = _clean(
        f"Customer {customer.customer_id}: {customer.company_name}.",
        f"Industry: {customer.industry}." if customer.industry else "",
        f"Country: {customer.country}." if customer.country else "",
        f"Company size: {size}." if size else "",
        f"Current status: {customer.current_status}." if customer.current_status else "",
        f"Plan interest: {customer.plan_interest}." if customer.plan_interest else "",
        f"Lead source: {customer.lead_source}." if customer.lead_source else "",
        f"Assigned sales rep: {customer.assigned_sales_rep}."
        if customer.assigned_sales_rep
        else "",
        f"Primary contact: {customer.contact_name}." if customer.contact_name else "",
        f"Created: {customer.created_at}." if customer.created_at else "",
    )
    # Off by default; the flag exists so the choice is visible and reversible
    # rather than silently baked into the renderer.
    if settings.index_contact_pii and customer.contact_email:
        text = _clean(text, f"Contact email: {customer.contact_email}.")
    return text


def render_lead(lead: Lead) -> str:
    return _clean(
        f"Lead {lead.lead_id}: {lead.company_name}.",
        f"Interest area: {lead.interest_area}." if lead.interest_area else "",
        f"Budget range: {lead.budget_range}." if lead.budget_range else "",
        f"Urgency: {lead.urgency}." if lead.urgency else "",
        f"Lead source: {lead.lead_source}." if lead.lead_source else "",
        f"Status: {lead.status}." if lead.status else "",
        f"Contact: {lead.contact_name}." if lead.contact_name else "",
        f"Notes: {lead.notes}" if lead.notes else "",
    )


def render_ticket(ticket: Ticket) -> str:
    return _clean(
        f"Support ticket {ticket.ticket_id} for {ticket.company_name}"
        f" ({ticket.customer_id}).",
        f"Issue type: {ticket.issue_type}." if ticket.issue_type else "",
        f"Priority: {ticket.priority}." if ticket.priority else "",
        f"Status: {ticket.status}." if ticket.status else "",
        f"Subject: {ticket.subject}." if ticket.subject else "",
        f"Description: {ticket.description}" if ticket.description else "",
        f"Assigned to: {ticket.assigned_to}." if ticket.assigned_to else "",
        f"Created: {ticket.created_at}." if ticket.created_at else "",
        f"Resolution: {ticket.resolution_note}"
        if ticket.resolution_note and ticket.resolution_note != "-"
        else "",
    )


def render_sales_note(note: SalesNote) -> str:
    return _clean(
        f"Sales note {note.note_id} for {note.company_name} ({note.customer_id}),",
        f"recorded by {note.sales_rep}" if note.sales_rep else "",
        f"on {note.meeting_date}." if note.meeting_date else ".",
        note.note_text,
    )


def render_email(message: EmailMessage) -> str:
    return _clean(
        f"Email thread {message.thread_id} with {message.company_name}"
        f" ({message.customer_id}), subject: {message.subject}.",
        f"Message {message.seq} from {message.from_name} to {message.to_name}"
        f" on {message.timestamp}:",
        message.body,
    )


def render_meeting_note(note: MeetingNote) -> str:
    return _clean(
        f"Meeting note for {note.company_name} ({note.customer_id})"
        f" on {note.meeting_date}.",
        f"Industry: {note.industry}." if note.industry else "",
        f"Country: {note.country}." if note.country else "",
        f"Attendees: {note.attendees}." if note.attendees else "",
        note.body,
    )


def chunk_customer(customer: Customer, source_path: str) -> Chunk:
    return Chunk(
        chunk_id=f"customer:{customer.customer_id}",
        source_type=SourceType.CUSTOMER,
        source_path=source_path,
        record_id=customer.customer_id,
        customer_id=customer.customer_id,
        company_name=customer.company_name,
        title=customer.company_name,
        text=render_customer(customer),
    )


def chunk_lead(lead: Lead, source_path: str) -> Chunk:
    return Chunk(
        chunk_id=f"lead:{lead.lead_id}",
        source_type=SourceType.LEAD,
        source_path=source_path,
        record_id=lead.lead_id,
        company_name=lead.company_name,
        title=lead.company_name,
        text=render_lead(lead),
    )


def chunk_ticket(ticket: Ticket, source_path: str) -> Chunk:
    return Chunk(
        chunk_id=f"ticket:{ticket.ticket_id}",
        source_type=SourceType.TICKET,
        source_path=source_path,
        record_id=ticket.ticket_id,
        customer_id=ticket.customer_id,
        company_name=ticket.company_name,
        title=ticket.subject,
        text=render_ticket(ticket),
    )


def chunk_sales_note(note: SalesNote, source_path: str) -> Chunk:
    return Chunk(
        chunk_id=f"sales_note:{note.note_id}",
        source_type=SourceType.SALES_NOTE,
        source_path=source_path,
        record_id=note.note_id,
        customer_id=note.customer_id,
        company_name=note.company_name,
        title=f"Sales note {note.note_id}",
        text=render_sales_note(note),
    )


def chunk_email(message: EmailMessage, source_path: str) -> Chunk:
    return Chunk(
        chunk_id=f"email:{message.message_id}",
        source_type=SourceType.EMAIL_THREAD,
        source_path=source_path,
        record_id=message.message_id,
        customer_id=message.customer_id,
        company_name=message.company_name,
        title=message.subject,
        text=render_email(message),
    )


def chunk_meeting_note(note: MeetingNote) -> Chunk:
    return Chunk(
        chunk_id=f"meeting_note:{note.note_id}",
        source_type=SourceType.MEETING_NOTE,
        source_path=note.source_path,
        record_id=note.note_id,
        customer_id=note.customer_id,
        company_name=note.company_name,
        title=f"Meeting with {note.company_name} on {note.meeting_date}",
        text=render_meeting_note(note),
    )


def _split_faq(body: str) -> list[str]:
    """One chunk per Q/A pair -- each is a self-contained answer."""
    pairs: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        if line.strip().startswith("Q:") and current:
            pairs.append("\n".join(current).strip())
            current = [line]
        else:
            current.append(line)
    if current:
        pairs.append("\n".join(current).strip())
    return [p for p in pairs if p.strip()]


def _pack_sections(body: str, target: int = _DOC_TARGET_CHARS) -> list[str]:
    """Greedily merge blank-line-separated sections up to `target` characters.

    Keeps whole sections intact (so an SLA tier never gets split from its
    heading) while avoiding one-line chunks that carry no context.
    """
    sections = [s.strip() for s in body.split("\n\n") if s.strip()]
    packed: list[str] = []
    buffer: list[str] = []
    size = 0
    for section in sections:
        if buffer and size + len(section) > target:
            packed.append("\n\n".join(buffer))
            buffer, size = [], 0
        buffer.append(section)
        size += len(section)
    if buffer:
        packed.append("\n\n".join(buffer))
    return packed or [body.strip()]


def chunk_document(document: Document) -> list[Chunk]:
    """Split a document, prefixing every chunk with its title.

    The title prefix matters: a chunk reading "First response within 2 hours"
    is meaningless on its own, but "Support SLA Policy -- ..." is retrievable
    and self-explanatory once it reaches the model.
    """
    from .classify import is_faq

    parts = _split_faq(document.body) if is_faq(document.body) else _pack_sections(document.body)
    return [
        Chunk(
            chunk_id=f"document:{document.doc_id}#{index}",
            source_type=SourceType.DOCUMENT,
            source_path=document.source_path,
            record_id=f"{document.title} (part {index + 1})"
            if len(parts) > 1
            else document.title,
            title=document.title,
            text=f"{document.title} -- {part}" if not part.startswith(document.title) else part,
        )
        for index, part in enumerate(parts)
    ]
