"""Typed domain models.

Every record parsed out of the dataset becomes one of these before it reaches
the store or the chunker, so downstream layers never handle raw dicts.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class SourceType(StrEnum):
    """What a file (and every chunk derived from it) actually is.

    Derived from file *content*, never from its path -- the delivered layout
    already diverges from the assignment spec, and the system must survive the
    dataset being reorganised.
    """

    CUSTOMER = "customer"
    LEAD = "lead"
    TICKET = "ticket"
    SALES_NOTE = "sales_note"
    EMAIL_THREAD = "email_thread"
    MEETING_NOTE = "meeting_note"
    DOCUMENT = "document"
    UNKNOWN = "unknown"


class EntityType(StrEnum):
    """Customers and leads are separate namespaces.

    Only 2 of 50 lead company names also appear as customers, and all eleven
    near-duplicate name pairs in the dataset straddle this boundary
    (e.g. Apex Legal Advisors is a customer, Apex Legal Consultants is a lead).
    """

    CUSTOMER = "customer"
    LEAD = "lead"


class Base(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Customer(Base):
    customer_id: str
    company_name: str
    industry: str = ""
    country: str = ""
    contact_name: str = ""
    contact_email: str = ""
    phone: str = ""
    company_size: str = ""
    current_status: str = ""
    plan_interest: str = ""
    lead_source: str = ""
    created_at: str = ""
    assigned_sales_rep: str = ""


class Lead(Base):
    lead_id: str
    company_name: str
    contact_name: str = ""
    email: str = ""
    interest_area: str = ""
    budget_range: str = ""
    urgency: str = ""
    lead_source: str = ""
    status: str = ""
    notes: str = ""


class Ticket(Base):
    ticket_id: str
    customer_id: str
    company_name: str
    issue_type: str = ""
    priority: str = ""
    subject: str = ""
    description: str = ""
    status: str = ""
    created_at: str = ""
    assigned_to: str = ""
    resolution_note: str = ""


class SalesNote(Base):
    note_id: str
    customer_id: str
    company_name: str
    sales_rep: str = ""
    meeting_date: str = ""
    note_text: str = ""


class EmailMessage(Base):
    """One message inside a thread. Threads are split per message so a citation
    can point at the specific message that supports a claim."""

    message_id: str
    thread_id: str
    customer_id: str
    company_name: str
    subject: str
    seq: int
    from_name: str = ""
    from_email: str = ""
    to_name: str = ""
    to_email: str = ""
    timestamp: str = ""
    body: str = ""


class MeetingNote(Base):
    note_id: str
    customer_id: str
    company_name: str
    meeting_date: str = ""
    industry: str = ""
    country: str = ""
    attendees: str = ""
    body: str = ""
    source_path: str = ""


class Document(Base):
    """Unstructured company knowledge: policies, FAQs, product docs, proposals."""

    doc_id: str
    title: str
    doc_kind: str  # policy | faq | service | proposal | document
    body: str
    source_path: str


class Chunk(Base):
    """A retrievable unit of text plus the metadata that makes it citable.

    `chunk_id` is deterministic so re-running ingestion is idempotent and a
    citation stays valid across rebuilds.
    """

    chunk_id: str
    source_type: SourceType
    source_path: str
    record_id: str
    text: str
    title: str = ""
    customer_id: str = ""
    company_name: str = ""

    def citation(self) -> str:
        """Short human-readable reference shown alongside an answer."""
        label = self.record_id or self.title or self.source_path
        return f"[{self.source_type}:{label}]"


class EntityMatch(Base):
    entity_id: str
    entity_type: EntityType
    canonical_name: str
    # Non-identifying attributes used only to tell candidates apart when a
    # clarifying question has to be asked. Two customers in this dataset share
    # the name "Alpha Trading LLC", so the name alone cannot distinguish them.
    # Deliberately excludes contact name, email, and phone: a disambiguation
    # prompt does not need PII to be useful.
    detail: str = ""


class ResolutionStatus(StrEnum):
    EXACT = "exact"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"


class Resolution(Base):
    """Result of turning a user-supplied company name into an entity.

    AMBIGUOUS is a first-class outcome, not an error: the assistant is required
    to say so and ask, rather than silently picking one of the candidates.
    """

    status: ResolutionStatus
    query: str
    candidates: tuple[EntityMatch, ...] = Field(default=())

    @property
    def match(self) -> EntityMatch | None:
        return self.candidates[0] if self.status is ResolutionStatus.EXACT else None


class IngestStats(Base):
    """Counts returned by a pipeline run; also what the CLI prints."""

    model_config = ConfigDict(frozen=False, extra="forbid")

    files_seen: int = 0
    files_classified: dict[str, int] = Field(default_factory=dict)
    customers: int = 0
    leads: int = 0
    tickets: int = 0
    sales_notes: int = 0
    email_messages: int = 0
    meeting_notes: int = 0
    documents: int = 0
    chunks: int = 0
    warnings: list[str] = Field(default_factory=list)
