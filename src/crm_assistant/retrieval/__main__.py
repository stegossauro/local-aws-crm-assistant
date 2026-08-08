"""CLI: `python -m crm_assistant.retrieval` builds the vector + BM25 index."""

from __future__ import annotations

import argparse
from pathlib import Path

from crm_assistant.config import settings
from crm_assistant.ingest import store
from crm_assistant.logging import configure_logging

from .index import HybridIndex


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the hybrid retrieval index.")
    parser.add_argument("--db", type=Path, default=settings.db_path)
    parser.add_argument("--out", type=Path, default=settings.index_dir)
    args = parser.parse_args()

    configure_logging(settings.log_level, json_output=False)
    conn = store.connect(args.db)
    try:
        chunks = store.load_chunks(conn)
    finally:
        conn.close()

    index = HybridIndex.build(chunks)
    index.save(args.out)
    print(f"Index built: {len(index)} chunks -> {args.out}")


if __name__ == "__main__":
    main()
