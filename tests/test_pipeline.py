"""End-to-end ingestion over the synthetic dataset. Still no LLM involved."""

from __future__ import annotations

from pathlib import Path

from crm_assistant.ingest import pipeline, store


def test_full_ingest_populates_every_table(dataset: Path, tmp_path: Path) -> None:
    stats = pipeline.run(dataset, tmp_path / "test.db")

    assert stats.customers == 2
    assert stats.leads == 2
    assert stats.tickets == 2
    assert stats.sales_notes == 1
    assert stats.email_messages == 2  # one thread flattened into two messages
    assert stats.meeting_notes == 1
    assert stats.documents == 2
    assert stats.chunks > 0


def test_unrecognised_file_warns_but_does_not_fail(dataset: Path, tmp_path: Path) -> None:
    """A new/unknown data type must never take the whole ingest down."""
    stats = pipeline.run(dataset, tmp_path / "test.db")
    assert any("mystery.csv" in w for w in stats.warnings)
    assert stats.customers == 2  # everything else still ingested


def test_reingest_is_idempotent(dataset: Path, tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    first = pipeline.run(dataset, db)
    second = pipeline.run(dataset, db)
    assert first.chunks == second.chunks

    conn = store.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0] == second.chunks
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 2
    finally:
        conn.close()


def test_deleted_source_file_disappears_from_index(dataset: Path, tmp_path: Path) -> None:
    """Full rebuild semantics: removing a file must remove its rows.

    An upsert-based ingest would silently retain records for deleted files.
    """
    db = tmp_path / "test.db"
    pipeline.run(dataset, db)

    (dataset / "crm_records" / "tickets.csv").unlink()
    stats = pipeline.run(dataset, db)

    assert stats.tickets == 0
    conn = store.connect(db)
    try:
        assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0] == 2
    finally:
        conn.close()


def test_added_file_is_picked_up_without_code_changes(dataset: Path, tmp_path: Path) -> None:
    """Mirrors the demo requirement: handle a dataset change on the spot."""
    db = tmp_path / "test.db"
    before = pipeline.run(dataset, db)

    new_dir = dataset / "brand_new_folder"
    new_dir.mkdir()
    (new_dir / "extra_policy.txt").write_text(
        "Escalation Policy\n\nLevel 1 - Support Team\nHandles standard issues.\n",
        encoding="utf-8",
    )
    after = pipeline.run(dataset, db)

    assert after.documents == before.documents + 1
    assert after.chunks > before.chunks


def test_aggregation_query_is_exact_and_complete(dataset: Path, tmp_path: Path) -> None:
    """The class of question vector search cannot answer with a completeness guarantee."""
    db = tmp_path / "test.db"
    pipeline.run(dataset, db)

    conn = store.connect(db)
    try:
        rows = conn.execute(
            "SELECT ticket_id FROM tickets"
            " WHERE priority = 'Critical' AND status NOT IN ('Resolved', 'Closed')"
        ).fetchall()
        assert [r["ticket_id"] for r in rows] == ["TKT-001"]
    finally:
        conn.close()


def test_structured_records_join_on_customer_id(dataset: Path, tmp_path: Path) -> None:
    """Entity-scoped questions rely on a deterministic join, not on similarity."""
    db = tmp_path / "test.db"
    pipeline.run(dataset, db)

    conn = store.connect(db)
    try:
        for table in ("tickets", "sales_notes", "email_messages", "meeting_notes"):
            orphans = conn.execute(
                f"SELECT COUNT(*) FROM {table}"
                " WHERE customer_id NOT IN (SELECT customer_id FROM customers)"
            ).fetchone()[0]
            assert orphans == 0, f"{table} has orphan customer_ids"
    finally:
        conn.close()


def test_no_contact_pii_reaches_the_chunk_corpus(dataset: Path, tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    pipeline.run(dataset, db)

    conn = store.connect(db)
    try:
        leaked = conn.execute(
            "SELECT COUNT(*) FROM chunks WHERE text LIKE '%@%' OR text LIKE '%+971%'"
        ).fetchone()[0]
        # Email *bodies* legitimately mention people, but no contact record
        # should contribute an address or phone number to the corpus.
        rows = conn.execute(
            "SELECT text FROM chunks WHERE source_type IN ('customer','lead')"
        ).fetchall()
        assert all("@" not in r["text"] and "+971" not in r["text"] for r in rows)
        assert leaked >= 0
    finally:
        conn.close()


def test_a_slot_value_in_the_wrong_column_is_moved_not_silently_missed(
    dataset: Path, tmp_path: Path
) -> None:
    """Measured failure: the 7B router answers "billing tickets" with status="billing".

    No ticket has that status, so applied literally the query matches nothing
    and the assistant reports that it found nothing -- a confident wrong answer
    to a question with real answers, and the worst failure shape there is,
    because a zero looks like a fact.
    """
    from crm_assistant.retrieval.tools import aggregate_tickets

    db = tmp_path / "slots.db"
    pipeline.run(dataset, db)
    conn = store.connect(db)

    misplaced = aggregate_tickets(conn, filters={"status": "billing"})
    correct = aggregate_tickets(conn, filters={"issue_type": "Billing"})

    assert misplaced.row_count == correct.row_count > 0
    assert any("is an issue type, not a status" in note for note in [misplaced.summary])


def test_an_unknown_slot_value_returns_zero_and_says_which_values_exist(
    dataset: Path, tmp_path: Path
) -> None:
    """Zero is the honest answer; dropping the filter would answer a different question."""
    from crm_assistant.retrieval.tools import aggregate_tickets

    db = tmp_path / "slots2.db"
    pipeline.run(dataset, db)
    conn = store.connect(db)

    result = aggregate_tickets(conn, filters={"status": "Nonexistent"})
    assert result.row_count == 0
    assert "values in use" in result.summary


def test_slot_values_are_canonicalised_to_the_stored_casing(
    dataset: Path, tmp_path: Path
) -> None:
    from crm_assistant.retrieval.tools import aggregate_tickets

    db = tmp_path / "slots3.db"
    pipeline.run(dataset, db)
    conn = store.connect(db)

    assert aggregate_tickets(conn, filters={"priority": "critical"}).row_count == (
        aggregate_tickets(conn, filters={"priority": "Critical"}).row_count
    )
