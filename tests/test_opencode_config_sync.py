"""
Unit tests for the opencode config sync adapter
(academicai/opencode_config_sync.py).

The module is intentionally pure at the unit boundary: the catalog is an
in-memory ``ModelCatalog`` (same fixture style as
``tests/test_opencode_costs_unit.py``) and the only filesystem interaction is a
temporary ``opencode.json`` under ``tmp_path``. The proxy MCP/plugin install
directory is derived from ``tmp_path`` at runtime, so no absolute host path is
ever written into this source file.

Covered acceptance criteria:
- A1 idempotency: a second run performs no write and keeps the file byte-identical.
- A2 unrelated keys stay exactly preserved.
- A3 only catalog-listed, configured model ids receive cost.
- A4 parse error, missing file, and missing provider block are safe no-ops with
  a structured log record and no exception escape.
- A5 the stale ``integrations/opencode/`` plugin entry is removed (forward-slash
  normalized comparison) while other entries and an absent ``plugin`` key are left
  untouched.
- Atomic write: temporary file in the target directory, ``fsync`` then
  ``os.replace``; UTF-8 and LF stay stable; unchanged content is not rewritten.
"""

from __future__ import annotations

import json
import logging
import os
from decimal import Decimal
from pathlib import Path

import pytest

from academicai.cost_calculation import ModelCatalog, ModelPricing
from academicai.opencode_config_sync import build_cost_patch, sync_opencode_config

FLAT_MODEL_ID = "gpt-4o"
TIERED_MODEL_ID = "gemini-2.5-pro"
UNKNOWN_MODEL_ID = "mystery-model"
CATALOG_ONLY_MODEL_ID = "catalog-only"

FLAT_COST = {"input": 1.4, "output": 4.4}
TIERED_COST = {
    "input": 1.4,
    "output": 4.4,
    "context_over_200k": {"input": 2.8, "output": 8.8},
}

_REFERENCES = {"docs": ["https://opencode.ai/docs"], "note": "keep-me"}
_PERMISSION = {"bash": "ask", "edit": "allow"}
_OPENAI_PROVIDER = {
    "options": {"apiKey": "{env:OPENAI_API_KEY}"},
    "models": {"gpt-4o": {"name": "OpenAI GPT-4o"}},
}


def _catalog(tmp_path: Path) -> ModelCatalog:
    """Build a pure in-memory catalog with one flat and one long_context model."""
    catalog = ModelCatalog(cache_file=tmp_path / "opencode_catalog.json", ttl_seconds=86400)
    catalog._pricing_map = {
        FLAT_MODEL_ID: ModelPricing(
            model_id=FLAT_MODEL_ID,
            input_cost_per_token=Decimal("0.0000014"),
            output_cost_per_token=Decimal("0.0000044"),
        ),
        TIERED_MODEL_ID: ModelPricing(
            model_id=TIERED_MODEL_ID,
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
                {
                    "tier": 2,
                    "name": "long_context",
                    "max_prompt_tokens": 1048576,
                    "input_cost_per_token": "0.0000028",
                    "output_cost_per_token": "0.0000088",
                },
            ],
        ),
        CATALOG_ONLY_MODEL_ID: ModelPricing(
            model_id=CATALOG_ONLY_MODEL_ID,
            input_cost_per_token=Decimal("0.0000001"),
            output_cost_per_token=Decimal("0.0000002"),
        ),
    }
    return catalog


def _base_config() -> dict:
    """Return a realistic opencode config without any pre-existing cost entries."""
    return {
        "$schema": "https://opencode.ai/config.json",
        "small_model": "academicai/gpt-5-mini",
        "references": dict(_REFERENCES),
        "permission": dict(_PERMISSION),
        "provider": {
            "academicai": {
                "npm": "@academicai/opencode-provider",
                "name": "AcademicAI",
                "options": {"baseURL": "http://127.0.0.1:11435/v1"},
                "models": {
                    FLAT_MODEL_ID: {"name": "GPT-4o", "limit": {"context": 128000, "output": 16384}},
                    TIERED_MODEL_ID: {
                        "name": "Gemini 2.5 Pro",
                        "limit": {"context": 1048576, "output": 65535},
                    },
                    UNKNOWN_MODEL_ID: {"name": "Mystery Model"},
                },
            },
            "openai": json.loads(json.dumps(_OPENAI_PROVIDER)),
        },
        "plugin": ["some-other-plugin"],
    }


def _write_config(path: Path, data: dict) -> None:
    """Serialize ``data`` to ``path`` as UTF-8 with LF endings (opencode default)."""
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_config(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_spy(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Record ``os.fsync`` / ``os.replace`` calls while still performing the write."""
    calls: dict = {"fsync": 0, "replace": []}
    real_fsync = os.fsync
    real_replace = os.replace

    def spy_fsync(fd):
        calls["fsync"] += 1
        return real_fsync(fd)

    def spy_replace(src, dst):
        calls["replace"].append((str(src), str(dst)))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "fsync", spy_fsync)
    monkeypatch.setattr(os, "replace", spy_replace)
    return calls


def _warning_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.WARNING]


# ---------------------------------------------------------------------------
# build_cost_patch (pure mapping)
# ---------------------------------------------------------------------------


def test_build_cost_patch_maps_catalog_models(tmp_path: Path):
    patch = build_cost_patch(_catalog(tmp_path))

    assert patch[FLAT_MODEL_ID] == FLAT_COST, "flat model must map to its baseline rates"
    assert patch[TIERED_MODEL_ID] == TIERED_COST, "tiered model must include context_over_200k"


# ---------------------------------------------------------------------------
# A2 + A3: targeted cost injection, unrelated keys preserved
# ---------------------------------------------------------------------------


def test_sync_sets_costs_and_preserves_unrelated_keys(tmp_path: Path):
    config_path = tmp_path / "opencode.json"
    _write_config(config_path, _base_config())

    sync_opencode_config(config_path, _catalog(tmp_path))

    data = _read_config(config_path)
    models = data["provider"]["academicai"]["models"]

    assert models[FLAT_MODEL_ID]["cost"] == FLAT_COST, "configured flat model must receive cost"
    assert models[TIERED_MODEL_ID]["cost"] == TIERED_COST, "tiered model must receive tiered cost"
    assert "cost" not in models[UNKNOWN_MODEL_ID], "unknown model id must stay untouched"

    assert data["small_model"] == "academicai/gpt-5-mini", "small_model must be preserved"
    assert data["references"] == _REFERENCES, "references must be preserved byte-for-byte"
    assert data["permission"] == _PERMISSION, "permission must be preserved byte-for-byte"
    assert data["provider"]["openai"] == _OPENAI_PROVIDER, "other providers must be preserved"
    assert data["provider"]["academicai"]["name"] == "AcademicAI", "model metadata must survive"


def test_sync_only_patches_configured_model_ids(tmp_path: Path):
    config_path = tmp_path / "opencode.json"
    _write_config(config_path, _base_config())

    sync_opencode_config(config_path, _catalog(tmp_path))

    models = _read_config(config_path)["provider"]["academicai"]["models"]
    assert CATALOG_ONLY_MODEL_ID not in models, "catalog-only models must not be added to config"
    assert set(models) == {FLAT_MODEL_ID, TIERED_MODEL_ID, UNKNOWN_MODEL_ID}


# ---------------------------------------------------------------------------
# A1: idempotency and no rewrite on unchanged content
# ---------------------------------------------------------------------------


def test_sync_is_idempotent_and_skips_second_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_path = tmp_path / "opencode.json"
    _write_config(config_path, _base_config())
    calls = _atomic_spy(monkeypatch)

    sync_opencode_config(config_path, _catalog(tmp_path))
    first_bytes = config_path.read_bytes()
    assert len(calls["replace"]) == 1, "the first run must persist a single atomic write"

    calls["replace"].clear()
    calls["fsync"] = 0
    sync_opencode_config(config_path, _catalog(tmp_path))

    assert config_path.read_bytes() == first_bytes, "second run must be byte-identical"
    assert calls["replace"] == [], "second run must not rewrite an unchanged file"


def test_sync_does_not_rewrite_when_content_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "opencode.json"
    _write_config(config_path, _base_config())
    sync_opencode_config(config_path, _catalog(tmp_path))
    normalized_bytes = config_path.read_bytes()

    calls = _atomic_spy(monkeypatch)
    sync_opencode_config(config_path, _catalog(tmp_path))

    assert calls["replace"] == [], "no-op sync must not call os.replace"
    assert calls["fsync"] == 0, "no-op sync must not fsync"
    assert config_path.read_bytes() == normalized_bytes, "no-op sync must not mutate bytes"


# ---------------------------------------------------------------------------
# A4: safe no-ops with structured logging, no exception escape
# ---------------------------------------------------------------------------


def test_sync_missing_file_is_noop_with_log(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    config_path = tmp_path / "missing" / "opencode.json"

    with caplog.at_level(logging.WARNING):
        sync_opencode_config(config_path, _catalog(tmp_path))

    assert not config_path.exists(), "missing-file no-op must not create the file"
    assert _warning_records(caplog), "missing file must be reported via a warning log record"


def test_sync_parse_error_is_noop_with_log(tmp_path: Path, caplog: pytest.LogCaptureFixture):
    config_path = tmp_path / "opencode.json"
    config_path.write_text("{ this is not valid json", encoding="utf-8")
    before = config_path.read_bytes()

    with caplog.at_level(logging.WARNING):
        sync_opencode_config(config_path, _catalog(tmp_path))

    assert config_path.read_bytes() == before, "parse error must not mutate the file"
    assert _warning_records(caplog), "parse error must be reported via a warning log record"


def test_sync_missing_provider_models_block_is_noop_with_log(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    config_path = tmp_path / "opencode.json"
    config = {"$schema": "https://opencode.ai/config.json", "provider": {"academicai": {"name": "AcademicAI"}}}
    _write_config(config_path, config)
    before = config_path.read_bytes()

    with caplog.at_level(logging.WARNING):
        sync_opencode_config(config_path, _catalog(tmp_path))

    assert config_path.read_bytes() == before, "absent models block must not be created or mutated"
    assert _warning_records(caplog), "absent models block must be reported via a warning log record"


# ---------------------------------------------------------------------------
# A5: dead plugin entry removal
# ---------------------------------------------------------------------------


def test_sync_removes_dead_plugin_entry_and_keeps_others(tmp_path: Path):
    dead_plugin = str(
        tmp_path / "integrations" / "opencode" / "academicai-cost-plugin.js"
    ).replace("/", "\\")
    config_path = tmp_path / "opencode.json"
    config = _base_config()
    config["plugin"] = [dead_plugin, "some-other-plugin"]
    _write_config(config_path, config)

    sync_opencode_config(config_path, _catalog(tmp_path))

    plugin = _read_config(config_path)["plugin"]
    assert plugin == ["some-other-plugin"], "dead plugin path must be removed, others kept"


def test_sync_leaves_empty_plugin_list_when_only_dead_entry(tmp_path: Path):
    dead_plugin = str(
        tmp_path / "integrations" / "opencode" / "academicai-cost-plugin.js"
    ).replace("/", "\\")
    config_path = tmp_path / "opencode.json"
    config = _base_config()
    config["plugin"] = [dead_plugin]
    _write_config(config_path, config)

    sync_opencode_config(config_path, _catalog(tmp_path))

    assert _read_config(config_path)["plugin"] == [], "plugin field must remain as an empty list"


def test_sync_leaves_absent_plugin_key_absent(tmp_path: Path):
    config_path = tmp_path / "opencode.json"
    config = _base_config()
    del config["plugin"]
    _write_config(config_path, config)

    sync_opencode_config(config_path, _catalog(tmp_path))

    data = _read_config(config_path)
    assert "plugin" not in data, "an absent plugin key must stay absent"
    assert data["provider"]["academicai"]["models"][FLAT_MODEL_ID]["cost"] == FLAT_COST


# ---------------------------------------------------------------------------
# Atomic write, encoding and line-ending stability
# ---------------------------------------------------------------------------


def test_sync_write_is_atomic_same_dir_tmp_fsync_then_replace(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    config_path = tmp_path / "opencode.json"
    _write_config(config_path, _base_config())
    calls = _atomic_spy(monkeypatch)

    sync_opencode_config(config_path, _catalog(tmp_path))

    assert len(calls["replace"]) == 1, "exactly one atomic replace is expected"
    src, dst = calls["replace"][0]
    assert Path(dst) == config_path, "os.replace must target the config file"
    assert Path(src) != config_path, "the temporary file must differ from the config file"
    assert Path(src).parent == config_path.parent, "temporary file must live in the target directory"
    assert calls["fsync"] >= 1, "the temporary file must be flushed with fsync before replace"


def test_sync_write_preserves_utf8_and_lf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    config_path = tmp_path / "opencode.json"
    config = _base_config()
    config["references"] = {"note": "Grüße aus Wien"}
    _write_config(config_path, config)
    _atomic_spy(monkeypatch)

    sync_opencode_config(config_path, _catalog(tmp_path))

    raw = config_path.read_bytes()
    assert b"\r" not in raw, "line endings must stay LF, never CRLF"
    text = raw.decode("utf-8")
    data = json.loads(text)
    assert data["references"]["note"] == "Grüße aus Wien", "non-ASCII content must survive as UTF-8"
