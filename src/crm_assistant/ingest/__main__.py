"""CLI: `python -m crm_assistant.ingest` rebuilds the index."""

from __future__ import annotations

import argparse
from pathlib import Path

from crm_assistant.config import settings
from crm_assistant.logging import configure_logging

from .pipeline import run


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild the CRM assistant index.")
    parser.add_argument("--data-dir", type=Path, default=settings.data_dir)
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--log-level", default=settings.log_level)
    parser.add_argument("--pretty", action="store_true", help="human-readable logs")
    args = parser.parse_args()

    configure_logging(args.log_level, json_output=not args.pretty)
    stats = run(args.data_dir, args.db)

    print("\nIngestion complete")
    print(f"  files seen     : {stats.files_seen}")
    for source_type, count in sorted(stats.files_classified.items()):
        print(f"      {source_type:<14}: {count}")
    print(f"  customers      : {stats.customers}")
    print(f"  leads          : {stats.leads}")
    print(f"  tickets        : {stats.tickets}")
    print(f"  sales notes    : {stats.sales_notes}")
    print(f"  email messages : {stats.email_messages}")
    print(f"  meeting notes  : {stats.meeting_notes}")
    print(f"  documents      : {stats.documents}")
    print(f"  CHUNKS         : {stats.chunks}")
    if stats.warnings:
        print(f"\n  warnings ({len(stats.warnings)}):")
        for warning in stats.warnings[:10]:
            print(f"    - {warning}")


if __name__ == "__main__":
    main()
