"""Parsers: raw files -> typed domain models.

Each parser is total: a malformed row is skipped with a warning rather than
aborting the run, because a single bad record must not make the whole dataset
unavailable.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

from crm_assistant.models import (
    Customer,
    Document,
    EmailMessage,
    Lead,
    MeetingNote,
    SalesNote,
    Ticket,
)

from .classify import document_kind

_HEADER_FIELD = re.compile(r"^\s*([A-Za-z ]+):\s*(.*)$")


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
        return [
            {(k or "").strip(): (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(handle)
        ]


def parse_customers(path: Path, warn: list[str]) -> list[Customer]:
    out: list[Customer] = []
    for i, row in enumerate(_rows(path), start=2):
        if not row.get("customer_id"):
            warn.append(f"{path.name}:{i} missing customer_id, skipped")
            continue
        out.append(
            Customer(
                customer_id=row["customer_id"],
                company_name=row.get("company_name", ""),
                industry=row.get("industry", ""),
                country=row.get("country", ""),
                contact_name=row.get("contact_name", ""),
                contact_email=row.get("contact_email", ""),
                phone=row.get("phone", ""),
                company_size=row.get("company_size", ""),
                current_status=row.get("current_status", ""),
                plan_interest=row.get("plan_interest", ""),
                lead_source=row.get("lead_source", ""),
                created_at=row.get("created_at", ""),
                assigned_sales_rep=row.get("assigned_sales_rep", ""),
            )
        )
    return out


def parse_leads(path: Path, warn: list[str]) -> list[Lead]:
    out: list[Lead] = []
    for i, row in enumerate(_rows(path), start=2):
        if not row.get("lead_id"):
            warn.append(f"{path.name}:{i} missing lead_id, skipped")
            continue
        out.append(
            Lead(
                lead_id=row["lead_id"],
                company_name=row.get("company_name", ""),
                contact_name=row.get("contact_name", ""),
                email=row.get("email", ""),
                interest_area=row.get("interest_area", ""),
                budget_range=row.get("budget_range", ""),
                urgency=row.get("urgency", ""),
                lead_source=row.get("lead_source", ""),
                status=row.get("status", ""),
                notes=row.get("notes", ""),
            )
        )
    return out


def parse_tickets(path: Path, warn: list[str]) -> list[Ticket]:
    out: list[Ticket] = []
    for i, row in enumerate(_rows(path), start=2):
        if not row.get("ticket_id"):
            warn.append(f"{path.name}:{i} missing ticket_id, skipped")
            continue
        out.append(
            Ticket(
                ticket_id=row["ticket_id"],
                customer_id=row.get("customer_id", ""),
                company_name=row.get("company_name", ""),
                issue_type=row.get("issue_type", ""),
                priority=row.get("priority", ""),
                subject=row.get("subject", ""),
                description=row.get("description", ""),
                status=row.get("status", ""),
                created_at=row.get("created_at", ""),
                assigned_to=row.get("assigned_to", ""),
                resolution_note=row.get("resolution_note", ""),
            )
        )
    return out


def parse_sales_notes(path: Path, warn: list[str]) -> list[SalesNote]:
    out: list[SalesNote] = []
    for i, row in enumerate(_rows(path), start=2):
        if not row.get("note_id"):
            warn.append(f"{path.name}:{i} missing note_id, skipped")
            continue
        out.append(
            SalesNote(
                note_id=row["note_id"],
                customer_id=row.get("customer_id", ""),
                company_name=row.get("company_name", ""),
                sales_rep=row.get("sales_rep", ""),
                meeting_date=row.get("meeting_date", ""),
                note_text=row.get("note_text", ""),
            )
        )
    return out


def parse_email_threads(path: Path, warn: list[str]) -> list[EmailMessage]:
    """Flatten threads into individual messages.

    Per-message granularity means a citation can point at the exact message that
    supports a claim rather than at a whole conversation.
    """
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        warn.append(f"{path.name}: invalid JSON ({exc.msg}), skipped")
        return []

    threads = payload if isinstance(payload, list) else [payload]
    out: list[EmailMessage] = []
    for thread in threads:
        if not isinstance(thread, dict):
            continue
        thread_id = str(thread.get("thread_id", "")) or f"THREAD-{len(out)}"
        messages = thread.get("messages") or []
        if not isinstance(messages, list):
            warn.append(f"{path.name}:{thread_id} has no message list, skipped")
            continue
        for seq, message in enumerate(messages, start=1):
            if not isinstance(message, dict):
                continue
            out.append(
                EmailMessage(
                    message_id=f"{thread_id}-M{seq}",
                    thread_id=thread_id,
                    customer_id=str(thread.get("customer_id", "")),
                    company_name=str(thread.get("company_name", "")),
                    subject=str(thread.get("subject", "")),
                    seq=seq,
                    from_name=str(message.get("from_name", "")),
                    from_email=str(message.get("from_email", "")),
                    to_name=str(message.get("to_name", "")),
                    to_email=str(message.get("to_email", "")),
                    timestamp=str(message.get("timestamp", "")),
                    body=str(message.get("body", "")),
                )
            )
    return out


def parse_meeting_note(path: Path, root: Path, warn: list[str]) -> MeetingNote | None:
    """Parse the `Key: value` header block, then keep the rest as the body."""
    text = path.read_text(encoding="utf-8", errors="replace")
    header: dict[str, str] = {}
    body_start = 0
    lines = text.splitlines()

    for index, line in enumerate(lines):
        if not line.strip():
            # A blank line after we've seen headers marks the end of the block.
            if header:
                body_start = index
                break
            continue
        match = _HEADER_FIELD.match(line)
        if match and len(match.group(1)) < 30:
            header[match.group(1).strip().lower()] = match.group(2).strip()
            body_start = index + 1
        elif header:
            body_start = index
            break

    customer_id = header.get("customer id", "")
    if not customer_id:
        warn.append(f"{path.name}: meeting note without Customer ID, skipped")
        return None

    return MeetingNote(
        note_id=path.stem,
        customer_id=customer_id,
        company_name=header.get("client", ""),
        meeting_date=header.get("date", ""),
        industry=header.get("industry", ""),
        country=header.get("country", ""),
        attendees=header.get("attendees", ""),
        body="\n".join(lines[body_start:]).strip(),
        source_path=_rel(path, root),
    )


def parse_document(path: Path, root: Path) -> Document:
    body = path.read_text(encoding="utf-8", errors="replace").strip()
    # First non-empty line is the title in every document in this dataset;
    # fall back to the filename so a title always exists for citation.
    title = next((ln.strip() for ln in body.splitlines() if ln.strip()), path.stem)
    return Document(
        doc_id=_rel(path, root),
        title=title,
        doc_kind=document_kind(path, body),
        body=body,
        source_path=_rel(path, root),
    )


def _rel(path: Path, root: Path) -> str:
    """Repo-relative POSIX path, so identifiers are stable across machines."""
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return path.as_posix()
