"""
opencode-compatible cost map derived from the local AcademicAI model catalog.

Exposes the existing per-token pricing of :class:`~academicai.cost_calculation.ModelCatalog`
in the per-1,000,000-token shape expected by opencode's model configuration.

The module is intentionally pure: it performs no network or filesystem access and
never reads the process-wide catalog singleton. Only the catalog passed by the
caller is used.
"""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from academicai.cost_calculation import ModelCatalog, ModelPricing

_TOKENS_PER_MILLION = Decimal(1_000_000)
_LONG_CONTEXT_TIER_NAME = "long_context"


def _per_million(rate: Decimal) -> float:
    """Convert a Decimal per-token rate to an exact float per-1,000,000-token rate."""
    return float(rate * _TOKENS_PER_MILLION)


def _find_long_context_tier(pricing: "ModelPricing") -> Optional[dict[str, Any]]:
    """Return the long-context tier entry when the pricing is tiered, else ``None``."""
    if not pricing.is_tiered:
        return None
    for tier in pricing.tiers:
        if isinstance(tier, dict) and tier.get("name") == _LONG_CONTEXT_TIER_NAME:
            return tier
    return None


def _long_context_rate(tier: dict[str, Any], key: str, model_id: str) -> Decimal:
    """
    Return a required long-context tier rate, failing loud when it is absent.

    A missing rate signals a corrupted catalog. Fabricating a default ``0.0``
    rate would silently publish free long-context pricing, so this raises
    instead of inventing a value.
    """
    if key not in tier:
        raise ValueError(
            f"long_context tier for model {model_id!r} is missing required rate {key!r}"
        )
    return Decimal(str(tier[key]))


def build_opencode_cost_map(catalog: "ModelCatalog") -> dict[str, dict[str, Any]]:
    """
    Build an opencode-compatible cost map (per 1,000,000 tokens) for every catalog model.

    For each model in ``catalog.get_models()`` the returned mapping contains:

    - ``"input"`` / ``"output"``: baseline per-million-token rates in ``float``,
      derived from the lowest per-token rates on the pricing entry.
    - ``"context_over_200k"``: optional ``{"input": float, "output": float}`` emitted
      only when the model has a ``long_context`` pricing tier.

    ``per_request_cost`` has no opencode equivalent and is therefore omitted.
    Conversions stay in :class:`~decimal.Decimal` until the final ``float`` cast to
    avoid binary floating-point noise.

    Args:
        catalog: The model catalog to read. No singleton or side channel is consulted.

    Returns:
        A mapping keyed by model id to its opencode cost entry.

    Raises:
        ValueError: If a model's ``long_context`` tier is missing a required
            ``input_cost_per_token`` or ``output_cost_per_token`` rate. A
            missing rate indicates a corrupted catalog and is never replaced
            by a fabricated ``0.0`` default.
    """
    cost_map: dict[str, dict[str, Any]] = {}

    for model_id, pricing in catalog.get_models().items():
        entry: dict[str, Any] = {
            "input": _per_million(pricing.input_cost_per_token),
            "output": _per_million(pricing.output_cost_per_token),
        }

        long_context_tier = _find_long_context_tier(pricing)
        if long_context_tier is not None:
            entry["context_over_200k"] = {
                "input": _per_million(
                    _long_context_rate(long_context_tier, "input_cost_per_token", model_id)
                ),
                "output": _per_million(
                    _long_context_rate(long_context_tier, "output_cost_per_token", model_id)
                ),
            }

        cost_map[model_id] = entry

    return cost_map
