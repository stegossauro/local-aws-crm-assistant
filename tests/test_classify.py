"""Classification must depend on file content, never on directory names."""

from __future__ import annotations

from pathlib import Path

from crm_assistant.ingest.classify import classify, document_kind, is_faq, iter_data_files
from crm_assistant.models import SourceType


def test_classifies_every_structured_type_by_content(dataset: Path) -> None:
    found = {classify(p): p.name for p in iter_data_files(dataset)}
    assert SourceType.CUSTOMER in found
    assert SourceType.LEAD in found
    assert SourceType.TICKET in found
    assert SourceType.SALES_NOTE in found
    assert SourceType.EMAIL_THREAD in found
    assert SourceType.MEETING_NOTE in found
    assert SourceType.DOCUMENT in found


def test_classification_survives_renamed_directories(dataset: Path, tmp_path: Path) -> None:
    """The core guarantee: move a file anywhere, it still classifies the same.

    The delivered dataset already contradicts the folder layout in the spec, and
    the demo may include a live dataset change, so this must hold.
    """
    source = dataset / "crm_records" / "customers.csv"
    assert classify(source) is SourceType.CUSTOMER

    moved = tmp_path / "somewhere" / "totally  different"
    moved.mkdir(parents=True)
    relocated = moved / "not_even_named_customers.csv"
    relocated.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

    assert classify(relocated) is SourceType.CUSTOMER


def test_extra_columns_do_not_break_classification(tmp_path: Path) -> None:
    """Signatures are subset checks, so a dataset that gains a column still works."""
    path = tmp_path / "c.csv"
    path.write_text(
        "customer_id,company_name,current_status,brand_new_column\nX,Y,Lead,Z\n",
        encoding="utf-8",
    )
    assert classify(path) is SourceType.CUSTOMER


def test_unrecognised_file_degrades_instead_of_raising(dataset: Path) -> None:
    assert classify(dataset / "mystery.csv") is SourceType.UNKNOWN


def test_walk_skips_source_and_hidden_directories(dataset: Path) -> None:
    (dataset / "src").mkdir()
    (dataset / "src" / "module.txt").write_text("code", encoding="utf-8")
    (dataset / ".hidden").mkdir()
    (dataset / ".hidden" / "secret.txt").write_text("nope", encoding="utf-8")

    names = {p.name for p in iter_data_files(dataset)}
    assert "module.txt" not in names
    assert "secret.txt" not in names


def test_faq_detection_and_document_kind(dataset: Path) -> None:
    faq = dataset / "documets" / "documents 2" / "policies" / "general_faq.txt"
    body = faq.read_text(encoding="utf-8")
    assert is_faq(body)
    assert document_kind(faq, body) == "faq"
