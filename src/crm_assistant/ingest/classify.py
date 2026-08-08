"""Content-based file classification.

The delivered dataset already diverges from the folder layout in the assignment
(`documets/` with a typo, three sibling `documents*/` directories, spaces in
names, a fourth doc tree under `files/`). The spec also hedges -- "organised in
folders *similar to* the following" -- and requires supporting "future additions
without requiring major changes", while the demo may include a live dataset
change.

So classification reads the file to decide what it is. A path is at most a weak
hint for the document sub-kind, never the deciding factor, and an unrecognised
file degrades to a generic document instead of raising.
"""

from __future__ import annotations

import csv
import json
import re
from io import StringIO
from pathlib import Path

from crm_assistant.config import DATA_SUFFIXES, IGNORED_DIRS, IGNORED_FILES
from crm_assistant.models import SourceType

# A CSV is identified by the set of columns present in its header. Order does not
# matter and extra columns are tolerated, so a dataset that gains a column still
# classifies correctly.
_CSV_SIGNATURES: tuple[tuple[frozenset[str], SourceType], ...] = (
    (frozenset({"customer_id", "company_name", "current_status"}), SourceType.CUSTOMER),
    (frozenset({"lead_id", "company_name", "interest_area"}), SourceType.LEAD),
    (frozenset({"ticket_id", "priority", "status"}), SourceType.TICKET),
    (frozenset({"note_id", "sales_rep", "note_text"}), SourceType.SALES_NOTE),
)

# Meeting notes are plain text but carry a machine-readable header block.
_MEETING_HEADER = re.compile(r"^\s*Client:\s*.+$", re.MULTILINE)
_CUSTOMER_ID_HEADER = re.compile(r"^\s*Customer ID:\s*(\S+)\s*$", re.MULTILINE)

# FAQ files are Q:/A: pairs; each pair becomes its own chunk later.
_FAQ_PAIR = re.compile(r"^\s*Q:\s*.+$", re.MULTILINE)

# How much of a file we need to read to classify it.
_SNIFF_BYTES = 4096


def iter_data_files(root: Path) -> list[Path]:
    """Recursively collect candidate data files under `root`.

    Skips our own source tree and tooling directories (IGNORED_DIRS), project
    documentation (IGNORED_FILES), and any extension outside DATA_SUFFIXES.
    Results are sorted so a run is reproducible.
    """
    found: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS or part.startswith(".") for part in path.parts):
            continue
        if path.name.lower() in IGNORED_FILES:
            continue
        if path.suffix.lower() not in DATA_SUFFIXES:
            continue
        found.append(path)
    return sorted(found)


def _read_head(path: Path, limit: int = _SNIFF_BYTES) -> str:
    # errors="replace" so a stray byte degrades one character rather than
    # aborting the whole ingestion run.
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        return handle.read(limit)


def _classify_csv(head: str) -> SourceType:
    try:
        header = next(csv.reader(StringIO(head)))
    except StopIteration:
        return SourceType.UNKNOWN
    columns = {c.strip().lower() for c in header}
    for signature, source_type in _CSV_SIGNATURES:
        if signature <= columns:
            return source_type
    return SourceType.UNKNOWN


def _classify_json(path: Path) -> SourceType:
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (json.JSONDecodeError, OSError):
        return SourceType.UNKNOWN
    records = payload if isinstance(payload, list) else [payload]
    if records and isinstance(records[0], dict):
        keys = set(records[0])
        if "messages" in keys and ("thread_id" in keys or "subject" in keys):
            return SourceType.EMAIL_THREAD
    return SourceType.UNKNOWN


def _classify_text(head: str) -> SourceType:
    if _MEETING_HEADER.search(head) and _CUSTOMER_ID_HEADER.search(head):
        return SourceType.MEETING_NOTE
    return SourceType.DOCUMENT


def classify(path: Path) -> SourceType:
    """Determine what a file is by inspecting its contents.

    Never raises: an unreadable or unrecognised file becomes DOCUMENT (still
    searchable) or UNKNOWN (skipped by the pipeline with a warning).
    """
    suffix = path.suffix.lower()
    try:
        if suffix == ".csv":
            return _classify_csv(_read_head(path))
        if suffix == ".json":
            return _classify_json(path)
        if suffix in {".txt", ".md"}:
            return _classify_text(_read_head(path))
    except OSError:
        return SourceType.UNKNOWN
    return SourceType.UNKNOWN


def document_kind(path: Path, body: str) -> str:
    """Sub-kind for unstructured docs, used for filtering and display only.

    This is the one place a path is consulted, and only as a hint after content
    checks -- getting it wrong costs a label, never correctness.
    """
    if _FAQ_PAIR.search(body):
        return "faq"
    lowered = {part.lower() for part in path.parts}
    for hint in ("policies", "services", "proposals", "faq"):
        if hint in lowered:
            return {"policies": "policy", "services": "service",
                    "proposals": "proposal", "faq": "faq"}[hint]
    return "document"


def is_faq(body: str) -> bool:
    return bool(_FAQ_PAIR.search(body))
