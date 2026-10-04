"""
Timezone regression tests for LocalCostStore day/month aggregation (academicai/local_cost_tracker.py).

The ``today`` / ``this_month`` aggregation buckets are keyed by the
Europe/Vienna local calendar day and month (DST-correct: UTC+2 summer, UTC+1
winter), while ``recent_requests`` timestamps and ``updated_at`` stay UTC
ISO-8601. These tests pin that split at two unambiguous, DST-switch-free
boundary instants and require no tzdata dependency.
"""

import json
import re
from datetime import datetime, timezone
from decimal import Decimal

import academicai.local_cost_tracker as local_cost_tracker
from academicai.cost_calculation import RequestCost
from academicai.local_cost_tracker import LocalCostStore


# 2026-06-15T22:30Z -> 2026-06-16T00:30 CEST (UTC+2): local day rolls over.
SUMMER_UTC = datetime(2026, 6, 15, 22, 30, tzinfo=timezone.utc)
# 2026-01-15T22:30Z -> 2026-01-15T23:30 CET (UTC+1): same local day.
WINTER_UTC = datetime(2026, 1, 15, 22, 30, tzinfo=timezone.utc)
# Same Vienna local day as SUMMER_UTC, but the next UTC calendar day.
SUMMER_SAME_LOCAL_DAY_UTC = datetime(2026, 6, 16, 10, 0, tzinfo=timezone.utc)


def _sample_cost(model="gpt-4o", prompt=100, comp=50, cost="0.001", is_est=False):
    """Builds a deterministic RequestCost for aggregation assertions."""
    d_cost = Decimal(cost)
    return RequestCost(
        model=model,
        prompt_tokens=prompt,
        completion_tokens=comp,
        total_tokens=prompt + comp,
        input_cost=d_cost * Decimal("0.4"),
        output_cost=d_cost * Decimal("0.6"),
        per_request_cost=Decimal("0"),
        request_cost=d_cost,
        currency="EUR",
        is_estimated=is_est,
    )


def _patch_clock(monkeypatch, fixed_utc):
    """Freezes the module-level clock seam so ``datetime.now(...)`` yields ``fixed_utc``.

    Patching ``local_cost_tracker.datetime`` keeps the tests agnostic of whether
    production code calls ``datetime.now(timezone.utc)`` directly or through a
    later ``_now()`` seam helper: the module-global ``datetime`` is resolved at
    call time either way.
    """
    real_datetime = local_cost_tracker.datetime

    class _FrozenDateTime(real_datetime):
        @classmethod
        def now(cls, tz=None):
            if tz is None:
                return fixed_utc.replace(tzinfo=None)
            return fixed_utc.astimezone(tz)

    monkeypatch.setattr(local_cost_tracker, "datetime", _FrozenDateTime)


def _persisted_cache(cache_file):
    """Reads the persisted JSON cache (the observable aggregation state)."""
    return json.loads(cache_file.read_text(encoding="utf-8"))


def test_local_day_month_keys_summer_day_rollover():
    """Z1: the helper maps a summer UTC instant to the next Vienna local day."""
    from academicai.local_cost_tracker import local_day_month_keys

    assert local_day_month_keys(SUMMER_UTC) == ("2026-06-16", "2026-06")


def test_local_day_month_keys_winter_same_day():
    """Z1: the helper keeps the same local day for a winter UTC instant."""
    from academicai.local_cost_tracker import local_day_month_keys

    assert local_day_month_keys(WINTER_UTC) == ("2026-01-15", "2026-01")


def test_record_request_buckets_use_vienna_summer_day(tmp_path, monkeypatch):
    """Z2: a summer boundary request is bucketed under the next local day/month."""
    cache_file = tmp_path / "cost_test.json"
    store = LocalCostStore(cache_file=str(cache_file), enabled=True)
    _patch_clock(monkeypatch, SUMMER_UTC)

    store.record_request(_sample_cost(), client_key="tz-summer")

    raw = _persisted_cache(cache_file)
    assert list(raw["today"].keys()) == ["2026-06-16"]
    assert list(raw["this_month"].keys()) == ["2026-06"]


def test_record_request_buckets_keep_winter_local_day(tmp_path, monkeypatch):
    """Z2: a winter boundary request stays on the same local day/month."""
    cache_file = tmp_path / "cost_test.json"
    store = LocalCostStore(cache_file=str(cache_file), enabled=True)
    _patch_clock(monkeypatch, WINTER_UTC)

    store.record_request(_sample_cost(), client_key="tz-winter")

    raw = _persisted_cache(cache_file)
    assert list(raw["today"].keys()) == ["2026-01-15"]
    assert list(raw["this_month"].keys()) == ["2026-01"]


def test_get_status_payload_uses_local_day(tmp_path, monkeypatch):
    """Z3: status lookup follows the local day even after the UTC day changed."""
    cache_file = tmp_path / "cost_test.json"
    store = LocalCostStore(cache_file=str(cache_file), enabled=True)

    _patch_clock(monkeypatch, SUMMER_UTC)
    store.record_request(_sample_cost(), client_key="tz-status")

    _patch_clock(monkeypatch, SUMMER_SAME_LOCAL_DAY_UTC)
    status = store.get_status_payload()

    assert status["today"]["request_count"] == 1
    assert status["this_month"]["request_count"] == 1


def test_get_status_payload_uses_local_month_winter(tmp_path, monkeypatch):
    """Z3: winter status lookup resolves the same local day and month bucket."""
    cache_file = tmp_path / "cost_test.json"
    store = LocalCostStore(cache_file=str(cache_file), enabled=True)
    _patch_clock(monkeypatch, WINTER_UTC)

    store.record_request(_sample_cost(), client_key="tz-status-winter")
    status = store.get_status_payload()

    assert status["today"]["request_count"] == 1
    assert status["this_month"]["request_count"] == 1


def test_recent_requests_and_updated_at_stay_utc(tmp_path, monkeypatch):
    """Z4: ring-buffer timestamps and updated_at remain UTC ISO-8601."""
    cache_file = tmp_path / "cost_test.json"
    store = LocalCostStore(cache_file=str(cache_file), enabled=True)
    _patch_clock(monkeypatch, SUMMER_UTC)

    store.record_request(_sample_cost(), client_key="tz-utc")

    status = store.get_status_payload()
    timestamp = status["recent_requests"][0]["timestamp"]
    assert timestamp == SUMMER_UTC.isoformat()
    assert timestamp.endswith("+00:00")

    raw = _persisted_cache(cache_file)
    assert raw["updated_at"] == SUMMER_UTC.isoformat()
    assert raw["updated_at"].endswith("+00:00")


def test_persisted_bucket_keys_keep_iso_format(tmp_path, monkeypatch):
    """Z5: persisted bucket keys keep the YYYY-MM-DD / YYYY-MM format."""
    cache_file = tmp_path / "cost_test.json"
    store = LocalCostStore(cache_file=str(cache_file), enabled=True)
    _patch_clock(monkeypatch, SUMMER_UTC)

    store.record_request(_sample_cost(), client_key="tz-format")

    raw = _persisted_cache(cache_file)
    assert raw["today"], "expected at least one day bucket"
    assert raw["this_month"], "expected at least one month bucket"
    assert all(re.fullmatch(r"\d{4}-\d{2}-\d{2}", key) for key in raw["today"])
    assert all(re.fullmatch(r"\d{4}-\d{2}", key) for key in raw["this_month"])
