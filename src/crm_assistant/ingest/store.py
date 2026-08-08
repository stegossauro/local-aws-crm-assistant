"""SQLite persistence.

Structured records land in real tables so that aggregation questions -- "which
customers have open critical tickets?" -- can be answered by a scan with a
predicate, exactly and completely. Top-k vector search cannot do that: it has no
completeness guarantee and no way to know it missed a row.

Ingestion is a full rebuild rather than an upsert. That is the only way a
*deleted* source file also disappears from the index, and it keeps "rebuild when
files are added or changed" a single, obviously-correct operation.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from crm_assistant.models import (
    Chunk,
    Customer,
    Document,
    EmailMessage,
    EntityMatch,
    Lead,
    MeetingNote,
    SalesNote,
    Ticket,
)

SCHEMA = """
CREATE TABLE customers (
    customer_id        TEXT PRIMARY KEY,
    company_name       TEXT NOT NULL,
    industry           TEXT, country        TEXT,
    contact_name       TEXT, contact_email  TEXT, phone TEXT,
    company_size       TEXT, current_status TEXT,
    plan_interest      TEXT, lead_source    TEXT,
    created_at         TEXT, assigned_sales_rep TEXT
);
CREATE TABLE leads (
    lead_id       TEXT PRIMARY KEY,
    company_name  TEXT NOT NULL,
    contact_name  TEXT, email       TEXT,
    interest_area TEXT, budget_range TEXT, urgency TEXT,
    lead_source   TEXT, status      TEXT, notes   TEXT
);
CREATE TABLE tickets (
    ticket_id    TEXT PRIMARY KEY,
    customer_id  TEXT, company_name TEXT,
    issue_type   TEXT, priority     TEXT,
    subject      TEXT, description  TEXT,
    status       TEXT, created_at   TEXT,
    assigned_to  TEXT, resolution_note TEXT
);
CREATE TABLE sales_notes (
    note_id      TEXT PRIMARY KEY,
    customer_id  TEXT, company_name TEXT,
    sales_rep    TEXT, meeting_date TEXT, note_text TEXT
);
CREATE TABLE email_messages (
    message_id   TEXT PRIMARY KEY,
    thread_id    TEXT, customer_id TEXT, company_name TEXT,
    subject      TEXT, seq INTEGER,
    from_name    TEXT, from_email  TEXT,
    to_name      TEXT, to_email    TEXT,
    timestamp    TEXT, body        TEXT
);
CREATE TABLE meeting_notes (
    note_id      TEXT PRIMARY KEY,
    customer_id  TEXT, company_name TEXT, meeting_date TEXT,
    industry     TEXT, country      TEXT, attendees    TEXT,
    body         TEXT, source_path  TEXT
);
CREATE TABLE documents (
    doc_id      TEXT PRIMARY KEY,
    title       TEXT, doc_kind TEXT, body TEXT, source_path TEXT
);
CREATE TABLE chunks (
    chunk_id     TEXT PRIMARY KEY,
    source_type  TEXT NOT NULL,
    source_path  TEXT,
    record_id    TEXT,
    title        TEXT,
    customer_id  TEXT,
    company_name TEXT,
    text         TEXT NOT NULL
);
CREATE TABLE entities (
    entity_id      TEXT PRIMARY KEY,
    entity_type    TEXT NOT NULL,
    canonical_name TEXT NOT NULL,
    -- Non-identifying attributes used to distinguish same-named records when
    -- the assistant has to ask which company was meant. See EntityMatch.
    detail         TEXT NOT NULL DEFAULT ''
);

-- Indexes on the columns the aggregation tools actually filter by.
CREATE INDEX idx_tickets_customer ON tickets(customer_id);
CREATE INDEX idx_tickets_priority ON tickets(priority);
CREATE INDEX idx_tickets_status   ON tickets(status);
CREATE INDEX idx_notes_customer   ON sales_notes(customer_id);
CREATE INDEX idx_emails_customer  ON email_messages(customer_id);
CREATE INDEX idx_meetings_customer ON meeting_notes(customer_id);
CREATE INDEX idx_chunks_customer  ON chunks(customer_id);
CREATE INDEX idx_chunks_type      ON chunks(source_type);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a connection with row access by column name.

    `check_same_thread=False` because FastAPI runs synchronous endpoints in a
    worker threadpool, so the thread that answers a request is not the thread
    that opened the connection at startup. Without this, any question that
    touches the database -- an entity profile or a ticket aggregation -- fails
    with "SQLite objects created in a thread can only be used in that same
    thread", while purely vector-based questions succeed. A confusing,
    intent-dependent failure.

    Disabling the check makes cross-thread use legal, not safe: callers must
    still serialise access. Assistant holds a lock for exactly that (the module
    reports sqlite3.threadsafety == 3 here, but the lock keeps correctness from
    depending on how the interpreter's SQLite happened to be compiled).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def initialise(conn: sqlite3.Connection) -> None:
    """Drop and recreate every table. See module docstring on full rebuilds."""
    existing = [
        row["name"]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table','index')"
            " AND name NOT LIKE 'sqlite_%'"
        )
    ]
    for name in existing:
        conn.execute(f"DROP TABLE IF EXISTS {name}")
    conn.executescript(SCHEMA)
    conn.commit()


def _insert(
    conn: sqlite3.Connection, table: str, columns: Sequence[str], rows: Iterable[Any]
) -> int:
    placeholders = ",".join("?" * len(columns))
    payload = [tuple(getattr(row, column) for column in columns) for row in rows]
    if not payload:
        return 0
    conn.executemany(
        f"INSERT OR REPLACE INTO {table} ({','.join(columns)}) VALUES ({placeholders})",
        payload,
    )
    return len(payload)


def write_customers(conn: sqlite3.Connection, rows: list[Customer]) -> int:
    return _insert(conn, "customers", list(Customer.model_fields), rows)


def write_leads(conn: sqlite3.Connection, rows: list[Lead]) -> int:
    return _insert(conn, "leads", list(Lead.model_fields), rows)


def write_tickets(conn: sqlite3.Connection, rows: list[Ticket]) -> int:
    return _insert(conn, "tickets", list(Ticket.model_fields), rows)


def write_sales_notes(conn: sqlite3.Connection, rows: list[SalesNote]) -> int:
    return _insert(conn, "sales_notes", list(SalesNote.model_fields), rows)


def write_email_messages(conn: sqlite3.Connection, rows: list[EmailMessage]) -> int:
    return _insert(conn, "email_messages", list(EmailMessage.model_fields), rows)


def write_meeting_notes(conn: sqlite3.Connection, rows: list[MeetingNote]) -> int:
    return _insert(conn, "meeting_notes", list(MeetingNote.model_fields), rows)


def write_documents(conn: sqlite3.Connection, rows: list[Document]) -> int:
    return _insert(conn, "documents", list(Document.model_fields), rows)


def write_entities(conn: sqlite3.Connection, rows: list[EntityMatch]) -> int:
    return _insert(conn, "entities", list(EntityMatch.model_fields), rows)


def write_chunks(conn: sqlite3.Connection, rows: list[Chunk]) -> int:
    columns = [
        "chunk_id", "source_type", "source_path", "record_id",
        "title", "customer_id", "company_name", "text",
    ]
    payload = [
        (
            c.chunk_id, str(c.source_type), c.source_path, c.record_id,
            c.title, c.customer_id, c.company_name, c.text,
        )
        for c in rows
    ]
    if not payload:
        return 0
    conn.executemany(
        f"INSERT OR REPLACE INTO chunks ({','.join(columns)})"
        f" VALUES ({','.join('?' * len(columns))})",
        payload,
    )
    return len(payload)


def load_chunks(conn: sqlite3.Connection) -> list[Chunk]:
    """Read every chunk back out -- used by the Phase 2 index builder."""
    return [
        Chunk(
            chunk_id=row["chunk_id"],
            source_type=row["source_type"],
            source_path=row["source_path"] or "",
            record_id=row["record_id"] or "",
            title=row["title"] or "",
            customer_id=row["customer_id"] or "",
            company_name=row["company_name"] or "",
            text=row["text"],
        )
        for row in conn.execute("SELECT * FROM chunks ORDER BY chunk_id")
    ]
