"""
Unit tests for the opencode-compatible per-million-token cost map
(academicai/opencode_costs.py).

These tests are fully offline: the catalog is built from in-memory
``ModelPricing`` objects backed by a temporary cache file and never triggers
a network call.
"""

from decimal import Decimal

import pytest

from academicai.cost_calculation import ModelCatalog, ModelPricing
from academicai.opencode_costs import build_opencode_cost_map


def _catalog(tmp_path, pricing_map):
    catalog = ModelCatalog(cache_file=tmp_path / "opencode_catalog.json", ttl_seconds=86400)
    catalog._pricing_map = pricing_map
    return catalog


def test_non_tiered_model_emits_per_million_rates(tmp_path):
    catalog = _catalog(
        tmp_path,
        {
            "gpt-4o": ModelPricing(
                model_id="gpt-4o",
                input_cost_per_token=Decimal("0.0000014"),
                output_cost_per_token=Decimal("0.0000044"),
                per_request_cost=Decimal("0.005"),
                currency="EUR",
                is_tiered=False,
            )
        },
    )

    cost_map = build_opencode_cost_map(catalog)

    assert cost_map == {"gpt-4o": {"input": 1.4, "output": 4.4}}
    assert "context_over_200k" not in cost_map["gpt-4o"]


def test_tiered_model_emits_long_context_over_200k(tmp_path):
    catalog = _catalog(
        tmp_path,
        {
            "gemini-2.5-pro": ModelPricing(
                model_id="gemini-2.5-pro",
                # Baseline = lowest / short-context rate
                input_cost_per_token=Decimal("0.0000014"),
                output_cost_per_token=Decimal("0.0000044"),
                per_request_cost=Decimal("0"),
                currency="EUR",
                is_tiered=True,
                tiers=[
                    {
                        "tier": 1,
                        "name": "short_context",
                        "max_prompt_tokens": 128000,
                        "input_cost_per_token": "0.0000014",
                        "output_cost_per_token": "0.0000044",
                    },
                    {
                        "tier": 2,
                        "name": "long_context",
                        "max_prompt_tokens": 1048576,
                        "input_cost_per_token": "0.0000028",
                        "output_cost_per_token": "0.0000088",
                    },
                ],
            )
        },
    )

    cost_map = build_opencode_cost_map(catalog)
    entry = cost_map["gemini-2.5-pro"]

    # Baseline stays the short-context / lowest rates
    assert entry["input"] == 1.4
    assert entry["output"] == 4.4
    assert entry["context_over_200k"] == {"input": 2.8, "output": 8.8}


@pytest.mark.parametrize("missing_key", ["input_cost_per_token", "output_cost_per_token"])
def test_long_context_tier_missing_rate_raises(tmp_path, missing_key):
    long_context_tier = {
        "tier": 2,
        "name": "long_context",
        "max_prompt_tokens": 1048576,
    }
    # Provide every rate except the one under test.
    if missing_key != "input_cost_per_token":
        long_context_tier["input_cost_per_token"] = "0.0000028"
    if missing_key != "output_cost_per_token":
        long_context_tier["output_cost_per_token"] = "0.0000088"

    catalog = _catalog(
        tmp_path,
        {
            "broken-tiered": ModelPricing(
                model_id="broken-tiered",
                input_cost_per_token=Decimal("0.0000014"),
                output_cost_per_token=Decimal("0.0000044"),
                is_tiered=True,
                tiers=[
                    {
                        "tier": 1,
                        "name": "short_context",
                        "max_prompt_tokens": 128000,
                        "input_cost_per_token": "0.0000014",
                        "output_cost_per_token": "0.0000044",
                    },
                    long_context_tier,
                ],
            )
        },
    )

    # A corrupted catalog must fail loud instead of fabricating a 0.0 rate.
    with pytest.raises((KeyError, ValueError)):
        build_opencode_cost_map(catalog)


def test_tiered_model_without_long_context_tier_omits_key(tmp_path):
    catalog = _catalog(
        tmp_path,
        {
            "custom-tiered": ModelPricing(
                model_id="custom-tiered",
                input_cost_per_token=Decimal("0.000001"),
                output_cost_per_token=Decimal("0.000002"),
                is_tiered=True,
                tiers=[
                    {
                        "tier": 1,
                        "name": "standard",
                        "input_cost_per_token": "0.000001",
                        "output_cost_per_token": "0.000002",
                    }
                ],
            )
        },
    )

    entry = build_opencode_cost_map(catalog)["custom-tiered"]
    assert "context_over_200k" not in entry


def test_zero_pricing_model_emits_zeros(tmp_path):
    catalog = _catalog(
        tmp_path,
        {
            "unknown-model": ModelPricing(
                model_id="unknown-model",
                input_cost_per_token=Decimal("0"),
                output_cost_per_token=Decimal("0"),
            )
        },
    )

    assert build_opencode_cost_map(catalog) == {"unknown-model": {"input": 0.0, "output": 0.0}}


def test_multiple_models_keyed_by_model_id(tmp_path):
    catalog = _catalog(
        tmp_path,
        {
            "gpt-5": ModelPricing(
                model_id="gpt-5",
                input_cost_per_token=Decimal("0.0000025"),
                output_cost_per_token=Decimal("0.00001"),
            ),
            "gpt-5-mini": ModelPricing(
                model_id="gpt-5-mini",
                input_cost_per_token=Decimal("0.00000028"),
                output_cost_per_token=Decimal("0.0000022"),
            ),
        },
    )

    cost_map = build_opencode_cost_map(catalog)

    assert set(cost_map.keys()) == {"gpt-5", "gpt-5-mini"}
    assert cost_map["gpt-5"] == {"input": 2.5, "output": 10.0}
    assert cost_map["gpt-5-mini"] == {"input": 0.28, "output": 2.2}


def test_values_are_plain_floats_and_exact(tmp_path):
    catalog = _catalog(
        tmp_path,
        {
            "gpt-4o": ModelPricing(
                model_id="gpt-4o",
                input_cost_per_token=Decimal("0.0000014"),
                output_cost_per_token=Decimal("0.0000044"),
            )
        },
    )

    entry = build_opencode_cost_map(catalog)["gpt-4o"]

    assert type(entry["input"]) is float
    assert type(entry["output"]) is float
    # Exact conversion: 0.0000014 * 1_000_000 == 1.4 (no 1.4000000000000001 noise)
    assert entry["input"] == 1.4
    assert entry["output"] == 4.4
