"""Spend ledger: every billable call is recorded, and the ceiling is enforced.

The assignment makes cost a hard requirement, so this is a control, not a
report. Two properties matter:

  * **Measured, not estimated.** Token counts come from Bedrock's own `usage`
    block, so the README's cost figure is an observed total rather than
    arithmetic on assumed prompt sizes.
  * **Enforced before the call, not after.** `check_budget` runs before each
    request, so the ceiling stops the *next* call rather than reporting an
    overrun once the money is gone.

The total is re-read from disk on every check rather than cached in memory.
That costs microseconds against a network round trip, and it means the CLI, the
API server, and the eval harness share one ceiling instead of three.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from crm_assistant.config import settings
from crm_assistant.logging import get_logger

from .base import GenerationError

log = get_logger(__name__)


class BudgetExceededError(GenerationError):
    """The configured spend ceiling was reached. Not retryable."""


@dataclass(frozen=True)
class UsageRecord:
    """One billable call. Deliberately carries no prompt or answer text."""

    ts: str
    provider: str
    model: str
    region: str
    operation: str  # complete | classify | health
    input_tokens: int
    output_tokens: int
    cost_usd: float
    trace_id: str = ""


class CostLedger:
    """Append-only usage log plus the spend ceiling that reads from it."""

    def __init__(self, path: Path | None = None, ceiling_usd: float | None = None) -> None:
        self.path = path if path is not None else settings.usage_log
        self.ceiling_usd = (
            ceiling_usd if ceiling_usd is not None else settings.bedrock_budget_usd
        )

    # ------------------------------------------------------------- reading --

    def total_usd(self) -> float:
        """Everything spent so far, from the ledger on disk."""
        if not self.path.exists():
            return 0.0
        total = 0.0
        with self.path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    total += float(json.loads(line).get("cost_usd", 0.0))
                except (json.JSONDecodeError, TypeError, ValueError):
                    # A corrupt line must not silently zero the running total,
                    # which would hand back budget that was actually spent.
                    log.warning("usage_ledger_bad_line", path=str(self.path))
        return total

    def remaining_usd(self) -> float:
        return max(0.0, self.ceiling_usd - self.total_usd())

    def summary(self) -> str:
        spent = self.total_usd()
        return (
            f"${spent:.4f} of ${self.ceiling_usd:.2f} spent "
            f"(EUR {settings.bedrock_budget_eur:.2f} ceiling at "
            f"{settings.usd_per_eur:.2f} USD/EUR); ${self.remaining_usd():.4f} left"
        )

    # ------------------------------------------------------------- writing --

    def check_budget(self, provider: str) -> None:
        """Raise before spending anything more than the ceiling allows."""
        spent = self.total_usd()
        if spent >= self.ceiling_usd:
            raise BudgetExceededError(
                f"Bedrock spend ceiling reached: ${spent:.4f} of "
                f"${self.ceiling_usd:.2f} (EUR {settings.bedrock_budget_eur:.2f}). "
                f"No further AWS calls will be made. Raise BEDROCK_BUDGET_EUR, or "
                f"run with --mode local, or clear {self.path} to reset.",
                provider=provider,
            )

    def record(self, entry: UsageRecord) -> None:
        """Append one call to the ledger. Never raises into the request path."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Single short line, opened in append mode: concurrent writers
            # interleave whole lines rather than corrupting each other.
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(asdict(entry), sort_keys=True) + "\n")
        except OSError as exc:  # pragma: no cover - disk failure
            log.warning("usage_ledger_write_failed", error=str(exc))

    def new_record(
        self,
        *,
        provider: str,
        model: str,
        region: str,
        operation: str,
        input_tokens: int,
        output_tokens: int,
        cost_usd: float,
        trace_id: str = "",
    ) -> UsageRecord:
        return UsageRecord(
            ts=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            provider=provider,
            model=model,
            region=region,
            operation=operation,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=round(cost_usd, 8),
            trace_id=trace_id,
        )


def report(ledger: CostLedger | None = None) -> str:
    """Human-readable spend breakdown, used by `make costs`."""
    ledger = ledger or CostLedger()
    if not ledger.path.exists():
        return f"No Bedrock usage recorded yet ({ledger.path} does not exist)."

    calls = 0
    by_operation: dict[str, tuple[int, float]] = {}
    tokens_in = tokens_out = 0
    with ledger.path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            calls += 1
            tokens_in += int(row.get("input_tokens", 0))
            tokens_out += int(row.get("output_tokens", 0))
            op = str(row.get("operation", "?"))
            count, cost = by_operation.get(op, (0, 0.0))
            by_operation[op] = (count + 1, cost + float(row.get("cost_usd", 0.0)))

    lines = [
        f"Bedrock usage ledger: {ledger.path}",
        f"  calls           {calls}",
        f"  input tokens    {tokens_in:,}",
        f"  output tokens   {tokens_out:,}",
    ]
    for op, (count, cost) in sorted(by_operation.items()):
        lines.append(f"  {op:<15} {count:>4} calls  ${cost:.4f}")
    total = ledger.total_usd()
    lines += [
        f"  {'TOTAL':<15}      ${total:.4f}  (EUR {total / settings.usd_per_eur:.4f})",
        f"  ceiling         ${ledger.ceiling_usd:.2f} "
        f"(EUR {settings.bedrock_budget_eur:.2f})",
    ]
    return "\n".join(lines)
