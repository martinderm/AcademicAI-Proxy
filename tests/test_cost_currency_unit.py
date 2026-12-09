"""T3b: Währung und Einheit maschinenlesbar — USD statt EUR, Zahl unverändert.

Entscheidung des Nutzers (2026-12-09): die Zahlen sind USD-Listenpreise der Quelle
``AcademicAI /api/v1/llm/models``. Die clientseitig sichtbare Header-Änderung ist
gewollt. Keine Umrechnung, kein Kurs, keine neue Abhängigkeit.
"""

import json
import sys
import types
from decimal import Decimal

import pytest

from academicai.cost_calculation import (
    ModelCatalog,
    ModelPricing,
    RequestCost,
    calculate_request_cost,
    parse_model_costs,
)
from academicai.token_limits import LIMIT_IGNORED_HEADER  # noqa: F401  (import sanity)


# ---------------------------------------------------------------------------
# 1. Die Einheit ist maschinenlesbar und benennt, was sie ist
# ---------------------------------------------------------------------------


def test_the_catalog_declares_usd():
    catalog = ModelCatalog()
    assert catalog.currency == "USD"


def test_a_configured_currency_wins_over_the_default(monkeypatch):
    """One source of truth: the configured value must not be overridden.

    The service reads the setting through ``_get_setting``, which prefers
    ``server.COST_CURRENCY`` when the server module is loaded and otherwise falls
    back to ``config``. Both paths are checked here.
    """
    import academicai.cost_calculation as cc
    import academicai.config as config

    # Path 1: no server module -> config decides.
    monkeypatch.delitem(sys.modules, "server", raising=False)
    monkeypatch.setattr(config, "COST_CURRENCY", "CHF", raising=False)
    assert cc.ModelCatalog().currency == "CHF"

    # Path 2: server module present -> its value decides (it is what the app uses).
    fake_server = types.ModuleType("server")
    fake_server.COST_CURRENCY = "GBP"
    monkeypatch.setitem(sys.modules, "server", fake_server)
    assert cc.ModelCatalog().currency == "GBP"


def test_the_settings_default_is_usd():
    """The default is declared once; a dead duplicate literal is a trap."""
    from academicai.config import Settings

    assert Settings.COST_CURRENCY == "USD"


def test_the_module_value_agrees_with_the_declared_default():
    import academicai.config as config
    from academicai.config import Settings

    assert config.COST_CURRENCY == Settings.COST_CURRENCY


def test_the_declared_default_is_used_when_nothing_is_configured(monkeypatch):
    """The fallback branch must be reachable and must yield the declared default.

    Without this, the default could drift in a branch no caller ever executes --
    the dead-duplicate trap this ticket exists to close.
    """
    import academicai.cost_calculation as cc
    import academicai.config as config
    from academicai.config import Settings

    monkeypatch.delitem(sys.modules, "server", raising=False)
    monkeypatch.delattr(config, "COST_CURRENCY", raising=False)

    assert not hasattr(config, "COST_CURRENCY")
    assert cc.ModelCatalog().currency == Settings.COST_CURRENCY
    assert cc.ModelCatalog().currency == "USD"


def test_the_catalog_declares_the_cost_unit_per_token():
    """The stored rate is per token; the source quotes per 1k and is divided once."""
    catalog = ModelCatalog()
    assert catalog.cost_unit == "per_token"


def test_a_raw_rate_from_the_source_becomes_a_per_token_value():
    """1250 per 1k tokens -> 1.25 per token. No second division, no factor."""
    pricing = parse_model_costs(
        "m", [{"costType": "input_tokens", "cost": 1250}]
    )
    assert pricing.input_cost_per_token == Decimal("1.25")


def test_the_documented_example_matches_the_per_million_view():
    """1.25 USD per 1k tokens is 1250 USD per 1m; stated as a test, not a comment."""
    pricing = parse_model_costs(
        "m", [{"costType": "input_tokens", "cost": Decimal("1.25")}]
    )
    per_token = pricing.input_cost_per_token
    assert per_token * Decimal("1000000") == Decimal("1250")


# ---------------------------------------------------------------------------
# 2. Die Zahl bleibt unverändert — das ist die Kernzusage
# ---------------------------------------------------------------------------


def test_the_numeric_value_is_identical_to_before_the_currency_change():
    """USD is a label, not a conversion: same raw cost, same computed rate."""
    pricing = parse_model_costs(
        "gpt-4o",
        [
            {"costType": "input_tokens", "cost": 2.5},
            {"costType": "output_tokens", "cost": 10.0},
        ],
    )
    assert pricing.input_cost_per_token == Decimal("0.0025")
    assert pricing.output_cost_per_token == Decimal("0.01")


def test_a_request_cost_keeps_its_number_when_only_the_label_changes():
    pricing = ModelPricing(
        model_id="gpt-4o",
        input_cost_per_token=Decimal("0.0025"),
        output_cost_per_token=Decimal("0.01"),
    )
    cost = calculate_request_cost(
        "gpt-4o", prompt_tokens=1000, completion_tokens=500,
        pricing_map={"gpt-4o": pricing},
    )
    # 1000 * 0.0025 + 500 * 0.01 = 2.5 + 5 = 7.5
    assert cost.request_cost == Decimal("7.5")
    assert cost.currency == "USD"


# ---------------------------------------------------------------------------
# 3. Der Header liefert USD — gewollt und getestet
# ---------------------------------------------------------------------------


def test_the_cost_header_reports_usd():
    cost = RequestCost(
        model="gpt-4o",
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        input_cost=Decimal("0"),
        output_cost=Decimal("0"),
        per_request_cost=Decimal("0"),
        request_cost=Decimal("0"),
        currency="USD",
    )
    headers = cost.to_headers()
    assert headers["X-AcademicAI-Cost-Currency"] == "USD"


def test_the_catalog_persists_the_unit_and_the_currency(tmp_path):
    cache_file = tmp_path / "catalog.json"
    catalog = ModelCatalog(cache_file=cache_file)
    catalog._pricing_map["m"] = ModelPricing(
        model_id="m",
        input_cost_per_token=Decimal("0.001"),
        output_cost_per_token=Decimal("0.002"),
    )
    catalog._save_to_disk()

    payload = json.loads(cache_file.read_text(encoding="utf-8"))
    assert payload["currency"] == "USD"
    assert payload["cost_unit"] == "per_token"


# ---------------------------------------------------------------------------
# 4. Ein alter Katalog ohne `cost_unit` bricht nicht und schweigt nicht
# ---------------------------------------------------------------------------


def test_an_old_catalog_without_a_cost_unit_still_loads(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "updated_at": "2026-01-01T00:00:00+00:00",
                "ttl_seconds": 86400,
                "currency": "EUR",
                "models": {
                    "m": {
                        "model_id": "m",
                        "input_cost_per_token": "0.001",
                        "output_cost_per_token": "0.002",
                        "currency": "EUR",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    catalog = ModelCatalog(cache_file=path)
    pricing = catalog.get_pricing("m")
    assert pricing is not None
    # A stale "EUR" in the cache is metadata, not a source of truth: it must not
    # outlive the configured currency. Otherwise an upgraded install keeps the
    # wrong label forever and even ACADEMICAI_COST_CURRENCY cannot win.
    assert catalog.currency == "USD"
    assert pricing.currency == "USD"
    assert catalog.persisted_currency == "EUR"
    # And the missing unit is named, not guessed silently.
    assert catalog.cost_unit_source == "assumed_per_token"


def test_a_stale_catalog_label_is_rewritten_on_save(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "updated_at": "2026-01-01T00:00:00+00:00",
                "ttl_seconds": 86400,
                "currency": "EUR",
                "models": {},
            }
        ),
        encoding="utf-8",
    )
    catalog = ModelCatalog(cache_file=path)
    catalog._save_to_disk()

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["currency"] == "USD", payload


def test_a_stale_catalog_cannot_override_a_configured_currency(tmp_path, monkeypatch):
    """The exact round-1 failure: stale EUR file must not beat a configured CHF."""
    import academicai.cost_calculation as cc
    import academicai.config as config

    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "updated_at": "2026-01-01T00:00:00+00:00",
                "ttl_seconds": 86400,
                "currency": "EUR",
                "models": {
                    "gpt-4o": {
                        "model_id": "gpt-4o",
                        "input_cost_per_token": "0.00000275",
                        "output_cost_per_token": "0.000011",
                        "currency": "EUR",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.delitem(sys.modules, "server", raising=False)
    monkeypatch.setattr(config, "COST_CURRENCY", "CHF", raising=False)

    catalog = cc.ModelCatalog(cache_file=path)
    assert catalog.currency == "CHF"
    assert catalog.persisted_currency == "EUR"
    pricing = catalog.get_pricing("gpt-4o")
    assert pricing.currency == "CHF"

    catalog._save_to_disk()
    assert json.loads(path.read_text(encoding="utf-8"))["currency"] == "CHF"


def test_an_explicit_constructor_currency_still_wins(tmp_path):
    """A caller that names a currency explicitly is not overridden by the default."""
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps({"updated_at": "2026-01-01T00:00:00+00:00", "currency": "USD", "models": {}}),
        encoding="utf-8",
    )
    catalog = ModelCatalog(cache_file=path, currency="EUR")
    assert catalog.currency == "EUR"


def test_a_catalog_with_an_unknown_unit_is_marked_as_an_assumption(tmp_path):
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "updated_at": "2026-01-01T00:00:00+00:00",
                "ttl_seconds": 86400,
                "currency": "USD",
                "cost_unit": "per_furlong",
                "models": {},
            }
        ),
        encoding="utf-8",
    )
    catalog = ModelCatalog(cache_file=path)
    assert catalog.cost_unit == "per_token"
    assert catalog.cost_unit_source == "assumed_per_token"


# ---------------------------------------------------------------------------
# 5. Die Doku sagt die Wahrheit
# ---------------------------------------------------------------------------


def test_the_docs_no_longer_claim_one_to_one_without_conversion():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "1:1 ohne Umrechnung" not in readme
    assert "USD" in readme


def test_the_docs_name_the_source_and_the_gpt4o_discrepancy():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    assert "/api/v1/llm/models" in readme
    # The discrepancy is stated with its number, not just the word "10".
    assert "10 %" in readme, "the ~10 % gpt-4o discrepancy is missing or vague"
    assert "2,50 USD" in readme or "2.50" in readme


def test_the_documented_example_number_is_arithmetically_true():
    """The worked example must survive the arithmetic it claims.

    A doc example that is 100x off is how a currency fix becomes a currency bug.
    """
    from pathlib import Path
    import re

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    match = re.search(r"`([0-9.]+)` für `gpt-4o` Input", readme)
    assert match, "the worked gpt-4o example is missing"
    per_1k = Decimal(match.group(1))
    assert per_1k == Decimal("0.00275"), per_1k
    # 0.00275 per 1k -> 2.75 per 1M, which is ~10 % above the public 2.50.
    assert per_1k * Decimal("1000") == Decimal("2.75")


def test_the_docs_do_not_use_a_euro_symbol_for_cost():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for name in ("README.md", "docs/system-map/objects.md", "docs/opencode-openchamber.md"):
        text = (root / name).read_text(encoding="utf-8")
        assert "\u20ac" not in text, name


def test_the_opencode_integration_doc_says_usd():
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / "integrations/opencode/README.md").read_text(encoding="utf-8")
    assert 'currency: "EUR"' not in text
    assert "USD" in text


def test_the_status_endpoint_exposes_the_unit():
    """A machine-readable unit that no endpoint shows is only half machine-readable."""
    catalog = ModelCatalog()
    status = catalog.get_status()
    assert status["cost_unit"] == "per_token"
    assert status["cost_unit_source"] in {"declared", "default", "assumed_per_token"}


def test_a_declared_unit_the_catalog_cannot_honour_is_not_trusted(tmp_path):
    """per_1k_tokens would be a 1000x mislabel; nothing converts it, so refuse the claim."""
    path = tmp_path / "catalog.json"
    path.write_text(
        json.dumps(
            {
                "updated_at": "2026-01-01T00:00:00+00:00",
                "ttl_seconds": 86400,
                "currency": "USD",
                "cost_unit": "per_1k_tokens",
                "models": {},
            }
        ),
        encoding="utf-8",
    )
    catalog = ModelCatalog(cache_file=path)
    assert catalog.cost_unit == "per_token"
    assert catalog.cost_unit_source == "assumed_per_token"


def test_the_opencode_body_does_not_claim_a_per_token_unit():
    """That body carries per-1M floats; the catalog unit does not belong there."""
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    readme = (root / "README.md").read_text(encoding="utf-8")
    objects = (root / "docs/system-map/objects.md").read_text(encoding="utf-8")
    for text in (readme, objects):
        # No JSON example that starts with currency may carry cost_unit: per_token.
        assert '"cost_unit": "per_token",\n      "models"' not in text
        assert '"cost_unit": "per_token", "models"' not in text
