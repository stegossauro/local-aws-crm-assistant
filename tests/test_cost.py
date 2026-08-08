"""Pricing and the spend ceiling.

The cost cap is a hard requirement of the assignment, so it is tested like one:
these assert that the ceiling actually blocks a call, that an unpriced model is
refused rather than silently billed at zero, and that the ledger survives a
corrupt line without handing back budget that was already spent.

No AWS, no network: the ledger is pure file I/O and the pricing table is data.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from crm_assistant.generation.ledger import BudgetExceededError, CostLedger, report
from crm_assistant.generation.pricing import (
    PRICING,
    ModelPrice,
    UnpricedModelError,
    base_model_id,
    price_for,
)

HAIKU = "eu.anthropic.claude-haiku-4-5-20251001-v1:0"


@pytest.fixture
def ledger(tmp_path: Path) -> CostLedger:
    return CostLedger(path=tmp_path / "usage.jsonl", ceiling_usd=0.10)


def _spend(ledger: CostLedger, usd: float) -> None:
    ledger.record(
        ledger.new_record(
            provider="bedrock",
            model=HAIKU,
            region="eu-central-1",
            operation="complete",
            input_tokens=1000,
            output_tokens=100,
            cost_usd=usd,
        )
    )


def test_inference_profile_prefix_does_not_change_the_price() -> None:
    """eu./us./global. are routing scopes, not different products."""
    assert base_model_id(HAIKU) == "anthropic.claude-haiku-4-5-20251001-v1:0"
    assert price_for(HAIKU) is price_for("us." + base_model_id(HAIKU))


def test_unpriced_model_is_refused_not_billed_at_zero() -> None:
    """A ceiling cannot be enforced against an unknown rate, so we refuse."""
    with pytest.raises(UnpricedModelError, match="No published price"):
        price_for("eu.anthropic.some-unreleased-model-v9:0")


def test_cost_matches_published_rates() -> None:
    price = ModelPrice(input_per_mtok=1.00, output_per_mtok=5.00)
    # 1M input at $1 + 1M output at $5.
    assert price.cost_usd(1_000_000, 1_000_000) == pytest.approx(6.00)
    # Cache reads bill at a tenth of the input rate.
    assert price.cost_usd(0, 0, cache_read_tokens=1_000_000) == pytest.approx(0.10)


def test_haiku_is_priced_so_bedrock_mode_can_start() -> None:
    assert base_model_id(HAIKU) in PRICING


def test_ceiling_blocks_the_next_call(ledger: CostLedger) -> None:
    """Enforced before the request, so it stops spending rather than reporting it."""
    ledger.check_budget("bedrock")  # nothing spent yet
    _spend(ledger, 0.11)
    with pytest.raises(BudgetExceededError, match="spend ceiling reached"):
        ledger.check_budget("bedrock")


def test_total_accumulates_across_processes(tmp_path: Path) -> None:
    """The ledger is re-read from disk, so one ceiling covers CLI + API + eval."""
    path = tmp_path / "usage.jsonl"
    _spend(CostLedger(path=path, ceiling_usd=1.0), 0.02)
    _spend(CostLedger(path=path, ceiling_usd=1.0), 0.03)
    assert CostLedger(path=path, ceiling_usd=1.0).total_usd() == pytest.approx(0.05)


def test_corrupt_line_does_not_refund_spent_budget(ledger: CostLedger) -> None:
    """A parse failure must not silently reset the total to zero."""
    _spend(ledger, 0.04)
    with ledger.path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    _spend(ledger, 0.04)
    assert ledger.total_usd() == pytest.approx(0.08)


def test_ledger_records_no_prompt_or_answer_text(ledger: CostLedger) -> None:
    """Usage accounting must not become a back door for logging CRM content."""
    _spend(ledger, 0.01)
    body = ledger.path.read_text(encoding="utf-8")
    fields = set(__import__("json").loads(body.splitlines()[0]))
    assert fields == {
        "ts", "provider", "model", "region", "operation",
        "input_tokens", "output_tokens", "cost_usd", "trace_id",
    }


def test_report_handles_an_empty_ledger(tmp_path: Path) -> None:
    assert "No Bedrock usage" in report(CostLedger(path=tmp_path / "none.jsonl"))
