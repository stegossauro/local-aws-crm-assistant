#!/usr/bin/env python3
"""Data-hygiene report over the indexed corpus. No LLM, no AWS, no network.

Answers two questions a reviewer will reasonably ask about a grounded
assistant, without having to take the README's word for either:

  * Does the dataset contain text that tries to instruct the assistant?
  * Where do the sources disagree with each other?

Both run the same detectors the assistant runs per query, so this is a preview
of what it would flag, not a separate implementation that could drift from it.

Run: `make scan-corpus`
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crm_assistant import safety  # noqa: E402
from crm_assistant.config import settings  # noqa: E402
from crm_assistant.conflicts import find_conflicts  # noqa: E402
from crm_assistant.models import Chunk  # noqa: E402

BOLD, DIM, GREEN, YELLOW, CYAN, RESET = (
    "\033[1m", "\033[2m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"
)


def load_chunks() -> list[Chunk]:
    manifest = settings.index_dir / "chunks.jsonl"
    if not manifest.exists():
        print(f"No index at {manifest}. Run `make reindex` first.", file=sys.stderr)
        raise SystemExit(1)
    return [
        Chunk(**json.loads(line))
        for line in manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    chunks = load_chunks()
    sources = {chunk.source_path for chunk in chunks}
    print(f"{BOLD}Corpus{RESET} {len(chunks)} chunks from {len(sources)} files\n")

    print(f"{BOLD}Prompt-injection scan{RESET}")
    suspicions = safety.scan(chunks)
    if suspicions:
        for suspicion in suspicions:
            print(f"  {YELLOW}!{RESET} {suspicion.ref}  {DIM}{suspicion.origin}{RESET}")
            print(f"      patterns: {', '.join(suspicion.patterns)}")
        print(
            f"  {DIM}Flagged content is still indexed and still answerable. It is "
            f"fenced as data and reported on the answer, never obeyed.{RESET}"
        )
    else:
        print(f"  {GREEN}clean{RESET} - no chunk matches a known override pattern")

    # Whole-corpus conflict detection is a data-quality view, not the per-answer
    # one: at query time only the retrieved handful is compared, so a reader
    # sees the subset relevant to their question.
    print(f"\n{BOLD}Source disagreements{RESET} {DIM}(whole corpus){RESET}")
    conflicts = find_conflicts(chunks)
    if conflicts:
        for conflict in conflicts:
            print(f"  {CYAN}~{RESET} [{conflict.kind}] {conflict.topic}")
            for value, ref in conflict.positions:
                print(f"      {value:<18} {ref}")
    else:
        print(f"  {GREEN}none detected{RESET}")

    print(
        f"\n{DIM}{len(suspicions)} suspicious source(s), {len(conflicts)} "
        f"disagreement(s).{RESET}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
