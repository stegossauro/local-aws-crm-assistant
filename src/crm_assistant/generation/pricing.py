"""Published Bedrock prices, recorded explicitly rather than assumed.

The assignment sets a hard cost ceiling, and a ceiling can only be enforced
against a known price. So this table is a *precondition*, not a convenience: a
model with no entry here cannot be used in Bedrock mode at all (see
`price_for`). Silently reporting $0.00 for an unpriced model would turn the cost
guard into decoration.

Prices are USD per million tokens, taken from the AWS Bedrock pricing page for
Anthropic models on 2026-08-08. They are checked into the repo so the README's
cost estimate is reproducible and auditable, rather than resting on a number
someone remembered.
"""

from __future__ import annotations

from dataclasses import dataclass

# Anthropic's published cache multipliers, relative to the base input rate. The
# system does not use prompt caching today, so these terms evaluate to zero --
# they exist so that enabling caching later cannot silently under-count spend.
CACHE_READ_MULTIPLIER = 0.10
CACHE_WRITE_MULTIPLIER = 1.25

# Cross-region inference profiles prefix the model id with a routing scope.
# Pricing is per model, not per scope, so the prefix is stripped before lookup.
_ROUTING_PREFIXES = ("eu.", "us.", "apac.", "global.", "us-gov.")


@dataclass(frozen=True)
class ModelPrice:
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float

    def cost_usd(
        self,
        input_tokens: int,
        output_tokens: int,
        *,
        cache_read_tokens: int = 0,
        cache_write_tokens: int = 0,
    ) -> float:
        """Cost of one call, in USD."""
        billable_input = (
            input_tokens
            + cache_read_tokens * CACHE_READ_MULTIPLIER
            + cache_write_tokens * CACHE_WRITE_MULTIPLIER
        )
        return (
            billable_input * self.input_per_mtok
            + output_tokens * self.output_per_mtok
        ) / 1_000_000


# Keyed by the bare Bedrock model id, without any inference-profile prefix.
PRICING: dict[str, ModelPrice] = {
    "anthropic.claude-haiku-4-5-20251001-v1:0": ModelPrice(1.00, 5.00),
    "anthropic.claude-sonnet-4-5-20250929-v1:0": ModelPrice(3.00, 15.00),
    "anthropic.claude-3-5-haiku-20241022-v1:0": ModelPrice(0.80, 4.00),
}


class UnpricedModelError(RuntimeError):
    """Raised when a model has no recorded price, so spend cannot be bounded."""


def base_model_id(model_id: str) -> str:
    """Strip a cross-region inference-profile prefix, if present."""
    for prefix in _ROUTING_PREFIXES:
        if model_id.startswith(prefix):
            return model_id[len(prefix) :]
    return model_id


def price_for(model_id: str) -> ModelPrice:
    """Look up a model's price, refusing to proceed when it is unknown.

    Failing here is deliberate. The alternative -- defaulting to zero -- would
    let the assistant run up real charges while reporting that it had spent
    nothing, which is precisely the failure the cost ceiling exists to prevent.
    """
    price = PRICING.get(base_model_id(model_id))
    if price is None:
        known = ", ".join(sorted(PRICING))
        raise UnpricedModelError(
            f"No published price recorded for '{model_id}'. Spend cannot be "
            f"capped for a model whose price is unknown, so Bedrock mode will "
            f"not start. Add it to PRICING in generation/pricing.py (priced "
            f"models: {known})."
        )
    return price
