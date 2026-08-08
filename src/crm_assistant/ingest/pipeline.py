"""Ingestion orchestration.

    walk -> classify (by content) -> parse -> resolve entities -> chunk -> store

No LLM is involved anywhere in this path, so the whole layer is deterministic
and unit-testable, and a re-index is a single fast command during the demo.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from crm_assistant.config import settings
from crm_assistant.logging import get_logger
from crm_assistant.models import (
    Chunk,
    Customer,
    Document,
    EmailMessage,
    IngestStats,
    Lead,
    MeetingNote,
    SalesNote,
    SourceType,
    Ticket,
)

from . import chunker, parsers, store
from .classify import classify, iter_data_files
from .entities import EntityRegistry

log = get_logger(__name__)


class Ingested:
    """Everything parsed out of the dataset, before it is written."""

    def __init__(self) -> None:
        self.customers: list[Customer] = []
        self.leads: list[Lead] = []
        self.tickets: list[Ticket] = []
        self.sales_notes: list[SalesNote] = []
        self.emails: list[EmailMessage] = []
        self.meeting_notes: list[MeetingNote] = []
        self.documents: list[Document] = []
        self.chunks: list[Chunk] = []
        self.warnings: list[str] = []


def collect(root: Path) -> tuple[Ingested, dict[str, int]]:
    """Walk the dataset and parse every recognised file."""
    data = Ingested()
    counts: dict[str, int] = {}

    for path in iter_data_files(root):
        source_type = classify(path)
        counts[str(source_type)] = counts.get(str(source_type), 0) + 1
        rel = parsers._rel(path, root)

        match source_type:
            case SourceType.CUSTOMER:
                data.customers.extend(parsers.parse_customers(path, data.warnings))
            case SourceType.LEAD:
                data.leads.extend(parsers.parse_leads(path, data.warnings))
            case SourceType.TICKET:
                data.tickets.extend(parsers.parse_tickets(path, data.warnings))
            case SourceType.SALES_NOTE:
                data.sales_notes.extend(parsers.parse_sales_notes(path, data.warnings))
            case SourceType.EMAIL_THREAD:
                data.emails.extend(parsers.parse_email_threads(path, data.warnings))
            case SourceType.MEETING_NOTE:
                if note := parsers.parse_meeting_note(path, root, data.warnings):
                    data.meeting_notes.append(note)
            case SourceType.DOCUMENT:
                data.documents.append(parsers.parse_document(path, root))
            case SourceType.UNKNOWN:
                # Never fatal: an unrecognised file is reported and skipped so a
                # new data type added later cannot break the whole ingest.
                data.warnings.append(f"{rel}: unrecognised format, skipped")
                log.warning("unrecognised_file", path=rel)

        log.debug("classified", path=rel, source_type=str(source_type))

    return data, counts


def build_chunks(data: Ingested, source_paths: dict[str, str]) -> list[Chunk]:
    """Turn parsed records into retrievable chunks."""
    chunks: list[Chunk] = []
    chunks += [chunker.chunk_customer(c, source_paths.get("customer", "")) for c in data.customers]
    chunks += [chunker.chunk_lead(x, source_paths.get("lead", "")) for x in data.leads]
    chunks += [chunker.chunk_ticket(t, source_paths.get("ticket", "")) for t in data.tickets]
    chunks += [
        chunker.chunk_sales_note(n, source_paths.get("sales_note", "")) for n in data.sales_notes
    ]
    chunks += [
        chunker.chunk_email(m, source_paths.get("email_thread", "")) for m in data.emails
    ]
    chunks += [chunker.chunk_meeting_note(n) for n in data.meeting_notes]
    for document in data.documents:
        chunks.extend(chunker.chunk_document(document))
    return chunks


def _source_paths(root: Path) -> dict[str, str]:
    """Remember which file each structured type came from, for citations."""
    mapping: dict[str, str] = {}
    for path in iter_data_files(root):
        source_type = classify(path)
        if source_type not in (SourceType.UNKNOWN, SourceType.DOCUMENT, SourceType.MEETING_NOTE):
            mapping.setdefault(str(source_type), parsers._rel(path, root))
    return mapping


def run(root: Path | None = None, db_path: Path | None = None) -> IngestStats:
    """Full rebuild of the structured store and the chunk manifest."""
    root = root or settings.data_dir
    db_path = db_path or settings.db_path

    log.info("ingest_started", root=str(root), db=str(db_path))
    data, counts = collect(root)

    registry = EntityRegistry.build(data.customers, data.leads)
    data.chunks = build_chunks(data, _source_paths(root))

    conn = store.connect(db_path)
    try:
        store.initialise(conn)
        store.write_customers(conn, data.customers)
        store.write_leads(conn, data.leads)
        store.write_tickets(conn, data.tickets)
        store.write_sales_notes(conn, data.sales_notes)
        store.write_email_messages(conn, data.emails)
        store.write_meeting_notes(conn, data.meeting_notes)
        store.write_documents(conn, data.documents)
        store.write_entities(conn, registry.all_entities)
        store.write_chunks(conn, data.chunks)
        conn.commit()
    except sqlite3.Error:
        conn.rollback()
        log.exception("ingest_failed")
        raise
    finally:
        conn.close()

    stats = IngestStats(
        files_seen=sum(counts.values()),
        files_classified=counts,
        customers=len(data.customers),
        leads=len(data.leads),
        tickets=len(data.tickets),
        sales_notes=len(data.sales_notes),
        email_messages=len(data.emails),
        meeting_notes=len(data.meeting_notes),
        documents=len(data.documents),
        chunks=len(data.chunks),
        warnings=data.warnings,
    )
    log.info(
        "ingest_completed",
        files=stats.files_seen,
        chunks=stats.chunks,
        entities=len(registry),
        warnings=len(stats.warnings),
    )
    return stats
