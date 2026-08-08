#!/usr/bin/env python3
"""Retrieval evaluation: hybrid vs dense-only vs sparse-only, same corpus.

This exists to test the central architectural claim rather than assert it. If
hybrid does not beat dense-only here, the extra machinery is not justified and
should be removed.

Gold labels are chunk-id substrings: a question is satisfied when at least one
chunk whose id contains the expected marker appears in the top-k. Substrings
rather than exact ids so the labels survive re-chunking.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from crm_assistant.retrieval.index import HybridIndex  # noqa: E402


@dataclass(frozen=True)
class GoldQuestion:
    question: str
    expect: str  # substring that must appear in a retrieved chunk_id
    kind: str    # keyword | paraphrase | mixed -- used to break down results


GOLD: list[GoldQuestion] = [
    # --- Exact identifiers and product names. Dense embeddings are famously
    # weak here; this is the half of the corpus BM25 exists to cover.
    GoldQuestion("What is ticket TKT-041 about?", "ticket:TKT-041", "keyword"),
    GoldQuestion("Show me sales note NOTE-057", "sales_note:NOTE-057", "keyword"),
    GoldQuestion("Give me the record for CUST-019", "customer:CUST-019", "keyword"),
    GoldQuestion("What is TKT-005?", "ticket:TKT-005", "keyword"),
    GoldQuestion("Details of lead LEAD-021", "lead:LEAD-021", "keyword"),
    GoldQuestion("What does the Argo Engine do?", "argo_engine", "keyword"),
    GoldQuestion("What channels does AllMessage support?", "allmessage_platform", "keyword"),
    GoldQuestion("Tell me about the AI Agents product", "ai_agents", "keyword"),

    # --- Paraphrase: no lexical overlap with the source wording. This is the
    # half BM25 misses and dense retrieval exists to cover.
    GoldQuestion(
        "How quickly must we reply when something is severely broken?",
        "support_sla", "paraphrase",
    ),
    GoldQuestion("Can a client get their money back?", "refund_policy", "paraphrase"),
    GoldQuestion(
        "What happens if the support team cannot fix a problem themselves?",
        "escalation_policy", "paraphrase",
    ),
    GoldQuestion(
        "How do you keep client information safe?", "data_security_policy", "paraphrase"
    ),
    GoldQuestion(
        "What happens after a new client signs the contract?",
        "onboarding_process", "paraphrase",
    ),
    GoldQuestion("Roughly how much time does a rollout need?", "implementation", "paraphrase"),
    GoldQuestion("How is the product billed?", "pricing_faq", "paraphrase"),
    GoldQuestion(
        "Can it connect to the tools we already use?", "integrations_faq", "paraphrase"
    ),

    # --- Mixed: some literal terms plus some paraphrase.
    GoldQuestion("critical issue first response time", "support_sla", "mixed"),
    GoldQuestion("CRM deployment proposal timeline", "implementation_proposal_crm", "mixed"),
    GoldQuestion("onboarding checklist steps", "onboarding_checklist", "mixed"),
    GoldQuestion("integration guide overview", "integration_guide", "mixed"),
]

MODES = ("hybrid", "dense", "sparse")
KS = (1, 3, 5, 8)


def evaluate(index: HybridIndex, mode: str, k: int) -> tuple[int, dict[str, list[int]]]:
    hits = 0
    per_kind: dict[str, list[int]] = {}
    for gold in GOLD:
        results = index.search(gold.question, top_k=k, mode=mode)
        found = any(gold.expect in hit.chunk.chunk_id for hit in results)
        hits += found
        per_kind.setdefault(gold.kind, []).append(int(found))
    return hits, per_kind


def main() -> int:
    index = HybridIndex.load()
    total = len(GOLD)
    print(f"Retrieval evaluation - {total} questions over {len(index)} chunks\n")

    header = "recall@k   " + "".join(f"{m:>10}" for m in MODES)
    print(header)
    print("-" * len(header))
    results: dict[tuple[str, int], float] = {}
    for k in KS:
        row = f"     k={k:<5}"
        for mode in MODES:
            hits, _ = evaluate(index, mode, k)
            results[(mode, k)] = hits / total
            row += f"{hits / total:>9.0%} "
        print(row)

    print("\nBreakdown at k=5 (where the two retrievers differ most)")
    print(f"{'question type':<14}" + "".join(f"{m:>10}" for m in MODES))
    print("-" * 44)
    breakdowns = {mode: evaluate(index, mode, 5)[1] for mode in MODES}
    for kind in ("keyword", "paraphrase", "mixed"):
        row = f"{kind:<14}"
        for mode in MODES:
            scores = breakdowns[mode][kind]
            row += f"{sum(scores) / len(scores):>9.0%} "
        print(row)

    print("\nQuestions hybrid answers that dense-only misses at k=5:")
    misses = 0
    for gold in GOLD:
        dense_ok = any(
            gold.expect in h.chunk.chunk_id
            for h in index.search(gold.question, top_k=5, mode="dense")
        )
        hybrid_ok = any(
            gold.expect in h.chunk.chunk_id
            for h in index.search(gold.question, top_k=5, mode="hybrid")
        )
        if hybrid_ok and not dense_ok:
            misses += 1
            print(f"  - {gold.question}   (expected {gold.expect})")
    if not misses:
        print("  (none)")

    hybrid5, dense5 = results[("hybrid", 5)], results[("dense", 5)]
    print(
        f"\nVERDICT @k=5: hybrid {hybrid5:.0%} vs dense-only {dense5:.0%}"
        f"  ->  {'hybrid justified' if hybrid5 > dense5 else 'NO GAIN - simplify to dense-only'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
