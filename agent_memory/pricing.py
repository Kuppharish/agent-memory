"""Model pricing tables and exact token-based USD cost accounting."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPricing:
    """USD per 1M tokens."""

    input_per_m: float
    cached_input_per_m: float
    output_per_m: float


# Published API pricing (USD per 1M tokens).
MODEL_PRICING: dict[str, ModelPricing] = {
    "gemini-helium": ModelPricing(
        input_per_m=1.50,
        cached_input_per_m=0.075,
        output_per_m=7.50,
    ),
    "gemini-2.5-pro": ModelPricing(
        input_per_m=1.25,
        cached_input_per_m=0.3125,
        output_per_m=10.00,
    ),
    "gemini-2.5-flash": ModelPricing(
        input_per_m=0.30,
        cached_input_per_m=0.075,
        output_per_m=2.50,
    ),
}


@dataclass(frozen=True)
class CostBreakdown:
    input_tokens: int
    cached_input_tokens: int
    uncached_input_tokens: int
    output_tokens: int
    thoughts_tokens: int
    usd: float


@dataclass
class UsageTotals:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    thoughts_tokens: int = 0
    model_calls: int = 0
    usd: float = 0.0

    def add(self, breakdown: CostBreakdown) -> None:
        self.input_tokens += breakdown.input_tokens
        self.cached_input_tokens += breakdown.cached_input_tokens
        self.output_tokens += breakdown.output_tokens
        self.thoughts_tokens += breakdown.thoughts_tokens
        self.model_calls += 1
        self.usd += breakdown.usd

    @property
    def cache_hit_pct(self) -> float:
        if self.input_tokens <= 0:
            return 0.0
        return 100.0 * self.cached_input_tokens / self.input_tokens

    def to_dict(self) -> dict[str, float | int]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "cache_hit_pct": round(self.cache_hit_pct, 2),
            "output_tokens": self.output_tokens,
            "thoughts_tokens": self.thoughts_tokens,
            "billable_output_tokens": self.output_tokens + self.thoughts_tokens,
            "model_calls": self.model_calls,
            "usd": round(self.usd, 6),
        }


def estimate_cost_usd(
    model: str,
    *,
    input_tokens: int,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
    thoughts_tokens: int = 0,
) -> CostBreakdown:
    """Compute USD cost for one model call.

    In the Gemini API, `prompt_token_count` includes `cached_content_token_count`,
    and `thoughts_token_count` is billed at the output token rate alongside
    `candidates_token_count`.
    """
    pricing = MODEL_PRICING.get(model)
    uncached = max(0, input_tokens - cached_input_tokens)
    billable_output = output_tokens + thoughts_tokens
    if pricing is None:
        usd = 0.0
    else:
        usd = (
            uncached * pricing.input_per_m
            + cached_input_tokens * pricing.cached_input_per_m
            + billable_output * pricing.output_per_m
        ) / 1_000_000.0
    return CostBreakdown(
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        uncached_input_tokens=uncached,
        output_tokens=output_tokens,
        thoughts_tokens=thoughts_tokens,
        usd=usd,
    )
