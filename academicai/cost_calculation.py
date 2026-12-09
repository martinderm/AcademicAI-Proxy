"""
AcademicAI Local Cost Calculation & 24h Model Catalog.

Provides:
- ModelEntry / ModelPricing: normalized per-token pricing structure and metadata derived from AcademicAI /api/v1/llm/models
- ModelCatalog: thread-safe, persistent 24h catalog with graceful error fallback and OpenAI /v1/models formatting
- RequestCost: high-precision Decimal cost calculation per LLM request with standardized response headers
- calculate_request_cost: pure calculation function combining token usage and model pricing
"""

import asyncio
import json
import logging
import os
import sys
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional, Union

import httpx
from starlette.concurrency import run_in_threadpool

from academicai.auth import get_base_url, get_headers
import academicai.config as config

log = logging.getLogger("academicai-proxy")

#: Die Zahlen im Katalog sind Listenpreise der Quelle in US-Dollar. Kein Kurs,
#: keine Umrechnung — nur das Etikett, das die Zahl von Anfang an trug. Der Wert
#: steht EINMAL, in ``academicai.config.Settings``; hier gibt es keinen zweiten.

#: Die Einheit des gespeicherten Preises. Die Quelle quotiert pro 1 000 Tokens;
#: ``parse_model_costs`` teilt genau einmal durch 1000, der Katalog hält pro Token.
#: Es gibt genau EINE Einheit, die der Katalog ehrlich beschreiben kann: alles
#: andere wird als Annahme markiert, nicht übernommen — eine deklarierte, aber
#: nicht umgerechnete Einheit wäre eine 1000-fache Fehlbeschriftung.
COST_UNIT_PER_TOKEN = "per_token"
COST_UNITS = (COST_UNIT_PER_TOKEN,)


def _get_setting(name: str, explicit_value: Optional[Any] = None) -> Any:
    if explicit_value is not None:
        return explicit_value

    server_mod = sys.modules.get("server")
    if server_mod is not None and hasattr(server_mod, name):
        return getattr(server_mod, name)

    if hasattr(config, name):
        return getattr(config, name)

    return None


def _format_decimal(d: Decimal) -> str:
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return s if s else "0"


@dataclass
class ModelPricing:
    def __init__(
        self,
        model_id: str,
        input_cost_per_token: Decimal,
        output_cost_per_token: Decimal,
        per_request_cost: Decimal = Decimal("0"),
        currency: Optional[str] = None,
        is_tiered: bool = False,
        raw_costs: Optional[list[dict[str, Any]]] = None,
        context_window: Optional[int] = None,
        output_token_limit: Optional[int] = None,
        tiers: Optional[list[dict[str, Any]]] = None,
    ):
        self.model_id = model_id
        self.input_cost_per_token = input_cost_per_token
        self.output_cost_per_token = output_cost_per_token
        self.per_request_cost = per_request_cost
        self._currency = currency
        self.is_tiered = is_tiered
        self.raw_costs = list(raw_costs or [])
        self.context_window = context_window
        self.output_token_limit = output_token_limit
        self.tiers = list(tiers or [])

    @property
    def currency(self) -> str:
        if self._currency is not None:
            return self._currency
        return get_model_catalog().currency

    @currency.setter
    def currency(self, val: Optional[str]) -> None:
        self._currency = val

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "model_id": self.model_id,
            "input_cost_per_token": str(self.input_cost_per_token),
            "output_cost_per_token": str(self.output_cost_per_token),
            "per_request_cost": str(self.per_request_cost),
            "is_tiered": self.is_tiered,
            "raw_costs": self.raw_costs,
        }
        if self.context_window is not None:
            d["context_window"] = self.context_window
        if self.output_token_limit is not None:
            d["output_token_limit"] = self.output_token_limit
        if self.tiers:
            d["tiers"] = self.tiers
        if self._currency:
            d["currency"] = self._currency
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any], default_currency: Optional[str] = None) -> "ModelPricing":
        curr = data.get("currency") or default_currency
        ctx_win = data.get("context_window")
        out_lim = data.get("output_token_limit")
        tiers = data.get("tiers")
        return cls(
            model_id=str(data.get("model_id", "")),
            input_cost_per_token=Decimal(str(data.get("input_cost_per_token", "0"))),
            output_cost_per_token=Decimal(str(data.get("output_cost_per_token", "0"))),
            per_request_cost=Decimal(str(data.get("per_request_cost", "0"))),
            currency=curr,
            is_tiered=bool(data.get("is_tiered", False)),
            raw_costs=list(data.get("raw_costs", [])),
            context_window=int(ctx_win) if ctx_win is not None else None,
            output_token_limit=int(out_lim) if out_lim is not None else None,
            tiers=list(tiers) if tiers is not None else None,
        )

    def __repr__(self) -> str:
        return (
            f"ModelPricing(model_id={self.model_id!r}, "
            f"context_window={self.context_window}, "
            f"output_token_limit={self.output_token_limit}, "
            f"input_cost_per_token={self.input_cost_per_token}, "
            f"output_cost_per_token={self.output_cost_per_token}, "
            f"per_request_cost={self.per_request_cost}, "
            f"currency={self.currency!r}, "
            f"is_tiered={self.is_tiered}, "
            f"tiers={self.tiers})"
        )


ModelEntry = ModelPricing  # Alias for unified catalog terminology

TIER_THRESHOLD_SHORT_CONTEXT = 128000


def parse_model_costs(
    model_id: str,
    raw_costs: list[dict[str, Any]],
    context_window: Optional[int] = None,
    output_token_limit: Optional[int] = None,
) -> ModelPricing:
    """
    Parses AcademicAI's costs array and model metadata.
    AcademicAI reports input_tokens and output_tokens costs per 1,000 tokens (1k tokens).
    Normalized rate per single token = Decimal(cost) / Decimal(1000).

    Guarantees:
    - input_rates and output_rates are sorted ascending.
    - Baseline rates (input_cost_per_token, output_cost_per_token) always use the LOWEST price.
    - All pricing tiers are structured and sorted under `tiers`.
    """
    input_rates: list[Decimal] = []
    output_rates: list[Decimal] = []
    per_request_rate = Decimal("0")

    # Sort raw costs deterministically by costType then cost
    sorted_raw_costs = sorted(
        [e for e in raw_costs if isinstance(e, dict)],
        key=lambda x: (str(x.get("costType", "")), float(x.get("cost", 0) or 0)),
    )

    for entry in sorted_raw_costs:
        c_type = entry.get("costType")
        c_val = entry.get("cost")
        if c_val is None:
            continue
        try:
            d_val = Decimal(str(c_val))
        except Exception:
            continue

        if c_type == "input_tokens":
            input_rates.append(d_val / Decimal("1000"))
        elif c_type == "output_tokens":
            output_rates.append(d_val / Decimal("1000"))
        elif c_type == "per_request":
            per_request_rate = d_val

    input_rates.sort()
    output_rates.sort()

    is_tiered = len(input_rates) > 1 or len(output_rates) > 1
    # Lowest price is ALWAYS used as the baseline rate
    input_per_token = input_rates[0] if input_rates else Decimal("0")
    output_per_token = output_rates[0] if output_rates else Decimal("0")

    # Build sorted tiers
    tiers: list[dict[str, Any]] = []
    if is_tiered:
        # Tier 1 (Short Context <= 128k tokens, lowest price)
        t1_in = input_rates[0] if input_rates else Decimal("0")
        t1_out = output_rates[0] if output_rates else Decimal("0")
        tiers.append({
            "tier": 1,
            "name": "short_context",
            "max_prompt_tokens": TIER_THRESHOLD_SHORT_CONTEXT,
            "input_cost_per_token": str(t1_in),
            "output_cost_per_token": str(t1_out),
        })
        # Tier 2 (Long Context > 128k tokens)
        t2_in = input_rates[-1] if input_rates else Decimal("0")
        t2_out = output_rates[-1] if output_rates else Decimal("0")
        tiers.append({
            "tier": 2,
            "name": "long_context",
            "max_prompt_tokens": context_window,
            "input_cost_per_token": str(t2_in),
            "output_cost_per_token": str(t2_out),
        })
    else:
        tiers.append({
            "tier": 1,
            "name": "standard",
            "max_prompt_tokens": context_window,
            "input_cost_per_token": str(input_per_token),
            "output_cost_per_token": str(output_per_token),
        })

    return ModelPricing(
        model_id=model_id,
        input_cost_per_token=input_per_token,
        output_cost_per_token=output_per_token,
        per_request_cost=per_request_rate,
        currency=None,
        is_tiered=is_tiered,
        raw_costs=sorted_raw_costs,
        context_window=context_window,
        output_token_limit=output_token_limit,
        tiers=tiers,
    )


@dataclass
class RequestCost:
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    input_cost: Decimal
    output_cost: Decimal
    per_request_cost: Decimal
    request_cost: Decimal
    currency: str
    is_estimated: bool = False

    def to_headers(self) -> dict[str, str]:
        return {
            "X-AcademicAI-Request-Cost": _format_decimal(self.request_cost),
            "X-AcademicAI-Input-Cost": _format_decimal(self.input_cost),
            "X-AcademicAI-Output-Cost": _format_decimal(self.output_cost),
            "X-AcademicAI-Prompt-Tokens": str(self.prompt_tokens),
            "X-AcademicAI-Completion-Tokens": str(self.completion_tokens),
            "X-AcademicAI-Cost-Currency": self.currency,
            "X-AcademicAI-Cost-Estimated": "true" if self.is_estimated else "false",
        }


def calculate_request_cost(
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing_map: Optional[dict[str, ModelPricing]] = None,
    catalog: Optional["ModelCatalog"] = None,
) -> RequestCost:
    """
    Calculates exact request-level cost using Decimal precision.
    """
    pricing: Optional[ModelPricing] = None
    cat = catalog or get_model_catalog()
    if pricing_map is not None:
        pricing = pricing_map.get(model)
    else:
        pricing = cat.get_pricing_with_refresh(model)

    p_tokens = max(0, int(prompt_tokens or 0))
    c_tokens = max(0, int(completion_tokens or 0))
    total = p_tokens + c_tokens
    currency = pricing.currency if pricing else cat.currency

    if pricing is None:
        return RequestCost(
            model=model,
            prompt_tokens=p_tokens,
            completion_tokens=c_tokens,
            total_tokens=total,
            input_cost=Decimal("0"),
            output_cost=Decimal("0"),
            per_request_cost=Decimal("0"),
            request_cost=Decimal("0"),
            currency=currency,
            is_estimated=True,
        )

    p_dec = Decimal(p_tokens)
    c_dec = Decimal(c_tokens)

    input_cost = p_dec * pricing.input_cost_per_token
    output_cost = c_dec * pricing.output_cost_per_token
    per_req = pricing.per_request_cost
    total_cost = input_cost + output_cost + per_req

    return RequestCost(
        model=model,
        prompt_tokens=p_tokens,
        completion_tokens=c_tokens,
        total_tokens=total,
        input_cost=input_cost,
        output_cost=output_cost,
        per_request_cost=per_req,
        request_cost=total_cost,
        currency=currency,
        is_estimated=pricing.is_tiered,
    )


class ModelCatalog:
    """
    Thread-safe and async-safe persistent catalog for AcademicAI models and pricing.
    Single Source of Truth (SSOT) for registered models, token limits, and cost currency.
    """

    def __init__(
        self,
        cache_file: Optional[Union[str, Path]] = None,
        ttl_seconds: Optional[int] = None,
        currency: Optional[str] = None,
        cost_unit: Optional[str] = None,
    ):
        self._lock = threading.RLock()
        self._pricing_map: dict[str, ModelPricing] = {}
        self._last_refreshed_at: Optional[datetime] = None
        self._refresh_in_flight: bool = False
        self._explicit_file = cache_file
        self._explicit_ttl = ttl_seconds
        self._currency: Optional[str] = currency
        self._persisted_currency: Optional[str] = None
        self._cost_unit: Optional[str] = cost_unit
        self._cost_unit_source: str = "declared" if cost_unit else "default"

        self._load_from_disk()

    @property
    def currency(self) -> str:
        with self._lock:
            if self._currency:
                return self._currency
            # Eine Quelle: der konfigurierte Wert (config / .env / server). Der
            # Default steht in academicai.config.Settings, nicht hier.
            configured = _get_setting("COST_CURRENCY")
            if configured:
                return str(configured)
            return str(config.Settings.COST_CURRENCY)

    @currency.setter
    def currency(self, val: str) -> None:
        with self._lock:
            self._currency = val

    @property
    def cost_unit(self) -> str:
        """Die Einheit des gespeicherten Preises (``input_cost_per_token``).

        Die Quelle quotiert pro 1 000 Tokens; der Katalog hält den Wert pro **Token**
        (``parse_model_costs`` teilt genau einmal durch 1000). ``cost_unit`` sagt
        genau das, damit ein Leser nicht raten muss.
        """
        with self._lock:
            return self._cost_unit or COST_UNIT_PER_TOKEN

    @cost_unit.setter
    def cost_unit(self, val: str) -> None:
        with self._lock:
            if val not in COST_UNITS:
                self._cost_unit = COST_UNIT_PER_TOKEN
                self._cost_unit_source = "assumed_per_token"
                return
            self._cost_unit = val
            self._cost_unit_source = "declared"

    @property
    def cost_unit_source(self) -> str:
        """``declared``, ``default`` oder ``assumed_per_token`` — nie still."""
        with self._lock:
            return self._cost_unit_source

    @property
    def persisted_currency(self) -> Optional[str]:
        """Die Währung, die beim letzten Laden in der Datei stand (Cache-Metadatum).

        Nicht die effektive Währung. Nur zur Diagnose — die Datei darf die
        konfigurierte Währung nicht überdauern.
        """
        with self._lock:
            return self._persisted_currency

    @property
    def cache_file_path(self) -> Path:
        if self._explicit_file is not None:
            return Path(self._explicit_file)
        val = _get_setting("MODEL_CATALOG_FILE", "data/model_catalog.json")
        return Path(val)

    @property
    def ttl_seconds(self) -> int:
        if self._explicit_ttl is not None:
            return self._explicit_ttl
        val = _get_setting("MODEL_CATALOG_TTL_SECONDS", 86400)
        return int(val)

    def _load_from_disk(self) -> None:
        p = self.cache_file_path
        if not p.exists():
            return

        with self._lock:
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    return
                # Die Datei ist ein Cache, keine Waehrungsquelle. Ein Katalog aus
                # einer frueheren Installation kann "EUR" tragen, obwohl die Zahlen
                # schon immer USD-Listenpreise waren; wuerde er gewinnen, bliebe die
                # falsche Beschriftung fuer immer. Der konfigurierte Wert gilt.
                persisted = raw.get("currency")
                if persisted:
                    self._persisted_currency = str(persisted)
                    effective = self.currency
                    if str(persisted) != effective:
                        log.warning(
                            "model catalog currency superseded: stored=%s effective=%s "
                            "(the stored label is stale metadata, not a conversion)",
                            persisted,
                            effective,
                        )
                # Ein alter Katalog ohne `cost_unit` ist nicht falsch, aber die
                # Annahme wird benannt statt still gesetzt.
                declared_unit = raw.get("cost_unit")
                if declared_unit is None:
                    self._cost_unit = COST_UNIT_PER_TOKEN
                    self._cost_unit_source = "assumed_per_token"
                else:
                    self.cost_unit = str(declared_unit)
                updated_str = raw.get("updated_at")
                if updated_str:
                    try:
                        self._last_refreshed_at = datetime.fromisoformat(updated_str.replace("Z", "+00:00"))
                    except Exception:
                        pass
                models_dict = raw.get("models")
                if isinstance(models_dict, dict):
                    effective = self.currency
                    for k, v in models_dict.items():
                        if isinstance(v, dict):
                            pricing = ModelPricing.from_dict(v, default_currency=effective)
                            # Eine im Katalog gespeicherte Waehrung ist ebenfalls
                            # Cache-Metadaten. Sie darf die effektive Waehrung
                            # nicht ueberdauern.
                            if pricing.currency != effective:
                                pricing.currency = effective
                            self._pricing_map[k] = pricing
            except Exception as e:
                log.warning(f"failed to load model catalog from disk: {e}")

    def _save_to_disk(self) -> None:
        p = self.cache_file_path
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

        with self._lock:
            payload = {
                "updated_at": self._last_refreshed_at.isoformat() if self._last_refreshed_at else datetime.now(timezone.utc).isoformat(),
                "ttl_seconds": self.ttl_seconds,
                "currency": self.currency,
                "cost_unit": self.cost_unit,
                "models": {k: v.to_dict() for k, v in self._pricing_map.items()},
            }

            temp_file = tempfile.NamedTemporaryFile(
                mode="w",
                dir=p.parent,
                delete=False,
                encoding="utf-8",
                prefix=f".{p.name}.tmp-",
            )
            temp_path = Path(temp_file.name)
            closed = False
            try:
                temp_file.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
                temp_file.flush()
                os.fsync(temp_file.fileno())
                temp_file.close()
                closed = True

                for attempt in range(5):
                    try:
                        os.replace(temp_path, p)
                        break
                    except PermissionError:
                        if attempt == 4:
                            raise
                        import time
                        time.sleep(0.02)
            except Exception as e:
                if not closed:
                    try:
                        temp_file.close()
                    except Exception:
                        pass
                if temp_path.exists():
                    try:
                        temp_path.unlink()
                    except OSError:
                        pass
                log.warning(f"failed to save model catalog to disk: {e}")

    def is_stale(self) -> bool:
        with self._lock:
            if self._last_refreshed_at is None:
                return True
            age = (datetime.now(timezone.utc) - self._last_refreshed_at).total_seconds()
            return age > self.ttl_seconds

    def get_pricing(self, model_id: str) -> Optional[ModelPricing]:
        with self._lock:
            return self._pricing_map.get(model_id)

    def get_model(self, model_id: str) -> Optional[ModelPricing]:
        return self.get_pricing(model_id)

    def get_models(self) -> dict[str, ModelPricing]:
        with self._lock:
            return dict(self._pricing_map)

    def to_openai_models_response(self) -> dict[str, Any]:
        """
        Formats the local catalog into a standard OpenAI /v1/models response.
        """
        with self._lock:
            models_list: list[dict[str, Any]] = []
            for m_id, entry in self._pricing_map.items():
                item: dict[str, Any] = {
                    "id": entry.model_id,
                    "object": "model",
                    "created": 0,
                    "owned_by": "academicai",
                }
                if entry.context_window is not None:
                    item["context_window"] = entry.context_window
                if entry.output_token_limit is not None:
                    item["max_tokens"] = entry.output_token_limit
                if entry.raw_costs:
                    item["costs"] = entry.raw_costs
                models_list.append(item)

            return {
                "object": "list",
                "data": models_list,
            }

    def get_pricing_with_refresh(self, model_id: str) -> Optional[ModelPricing]:
        if self.is_stale() and not self._refresh_in_flight:
            try:
                loop = asyncio.get_running_loop()
                self.trigger_background_refresh()
            except RuntimeError:
                # Synchronous environment (e.g. unit test or worker thread)
                try:
                    self.refresh_sync()
                except Exception as e:
                    log.warning(f"synchronous model catalog refresh failed, falling back to cache: {e}")

        return self.get_pricing(model_id)

    def trigger_background_refresh(self) -> None:
        with self._lock:
            if self._refresh_in_flight:
                return
            self._refresh_in_flight = True

        async def _bg():
            try:
                await run_in_threadpool(self.refresh_sync)
            except Exception as e:
                log.warning(f"background model catalog refresh failed: {e}")
            finally:
                with self._lock:
                    self._refresh_in_flight = False

        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_bg())
        except RuntimeError:
            with self._lock:
                self._refresh_in_flight = False

    def _fetch_from_backend(self) -> dict[str, ModelPricing]:
        base_url = get_base_url().rstrip("/")
        url = f"{base_url}/api/v1/llm/models"
        headers = dict(get_headers() or {})
        headers.setdefault("Accept", "application/json")

        with httpx.Client(timeout=10.0, follow_redirects=True) as client:
            resp = client.get(url, headers=headers)
            resp.raise_for_status()
            payload = resp.json()

        models_list: list[dict[str, Any]] = []
        if isinstance(payload, list):
            models_list = payload
        elif isinstance(payload, dict):
            if isinstance(payload.get("data"), list):
                models_list = payload["data"]
            elif isinstance(payload.get("models"), list):
                models_list = payload["models"]

        fresh_map: dict[str, ModelPricing] = {}
        for m in models_list:
            if not isinstance(m, dict):
                continue
            m_id = m.get("modelName") or m.get("id") or m.get("name")
            if not m_id:
                continue
            raw_costs = m.get("costs") or []
            ctx_win = m.get("contextWindow")
            out_lim = m.get("outputTokenLimit")
            fresh_map[str(m_id)] = parse_model_costs(
                str(m_id),
                raw_costs if isinstance(raw_costs, list) else [],
                context_window=int(ctx_win) if ctx_win is not None else None,
                output_token_limit=int(out_lim) if out_lim is not None else None,
            )

        return fresh_map

    def refresh_sync(self) -> dict[str, ModelPricing]:
        with self._lock:
            fresh_map = self._fetch_from_backend()
            if fresh_map:
                self._pricing_map.update(fresh_map)
                self._last_refreshed_at = datetime.now(timezone.utc)
                self._save_to_disk()
            return dict(self._pricing_map)

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "models_cached": len(self._pricing_map),
                "last_refreshed_at": self._last_refreshed_at.isoformat() if self._last_refreshed_at else None,
                "is_stale": self.is_stale(),
                "ttl_seconds": self.ttl_seconds,
                "currency": self.currency,
                "cost_unit": self.cost_unit,
                "cost_unit_source": self.cost_unit_source,
                "catalog_file": str(self.cache_file_path),
            }


_model_catalog: Optional[ModelCatalog] = None
_model_catalog_lock = threading.RLock()


def get_model_catalog() -> ModelCatalog:
    global _model_catalog
    with _model_catalog_lock:
        if _model_catalog is None:
            _model_catalog = ModelCatalog()
        return _model_catalog

