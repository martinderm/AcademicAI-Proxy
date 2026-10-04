"""
Lifecycle and CLI tests for the opencode config sync adapter.

Covers the two integration seams of the R2 config-sync ticket that are not
covered by the unit tests in ``tests/test_opencode_config_sync.py``:

- L1 lifespan integration (``academicai.app.lifespan``): a best-effort config
  sync runs once at startup, a raised exception is swallowed with a structured
  warning while startup still reaches ``yield``, and the shutdown path stays
  unchanged. The sync hook is always replaced by a spy, so no real config file
  is written and no real catalog is loaded.
- L2 CLI entry point (``python -m academicai.opencode_config_sync --config ...``):
  argument/parse failures exit non-zero with a clear stderr message, a JSON
  parse error exits ``1`` without leaking a traceback, and (once testable) a
  success run prints a concise JSON summary line. The CLI is exercised through
  ``sys.executable`` (the active virtualenv interpreter), never through a
  hardcoded host path.

The production seams (the lifespan hook and the CLI) do not exist yet, so this
file is the genuine TDD red for those seams. Follows the monkeypatch style of
``tests/test_app_unit.py`` (module-level hooks resolved through ``_get_setting``)
and the catalog fixture style of ``tests/test_opencode_config_sync.py``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest

import academicai.app as ai_app
from academicai.app import create_app, lifespan
from academicai.cost_calculation import ModelCatalog, ModelPricing

# Repository root, derived at runtime from this test file. No absolute host path
# is hardcoded; the subprocess CLI cwd/PYTHONPATH are built from this value.
REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_MODULE = "academicai.opencode_config_sync"


def _run(coro):
    """Run a coroutine to completion (mirrors tests/test_app_unit.py)."""
    return asyncio.run(coro)


def _catalog(tmp_path: Path) -> ModelCatalog:
    """Build a pure in-memory catalog with a single flat model price."""
    catalog = ModelCatalog(cache_file=tmp_path / "opencode_catalog.json", ttl_seconds=86400)
    catalog._pricing_map = {
        "gpt-4o": ModelPricing(
            model_id="gpt-4o",
            input_cost_per_token=Decimal("0.0000014"),
            output_cost_per_token=Decimal("0.0000044"),
        ),
    }
    return catalog


def _neutralize_base_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the pre-existing lifespan hooks so only the sync under test runs."""
    monkeypatch.setattr(ai_app, "validate_config", lambda: None)
    monkeypatch.setattr(ai_app, "write_pid_file", lambda: None)
    monkeypatch.setattr(ai_app, "cleanup_pid_file", lambda: None)


def _install_sync_hook(monkeypatch: pytest.MonkeyPatch, hook) -> None:
    """
    Install ``hook`` as the module-level config-sync seam.

    Both the public and the underscore alias are patched (``raising=False`` so
    the file is importable before the production hook exists); whichever name
    the lifespan resolves through ``_get_setting`` will therefore see the spy.
    """
    monkeypatch.setattr(ai_app, "sync_opencode_config", hook, raising=False)
    monkeypatch.setattr(ai_app, "_sync_opencode_config", hook, raising=False)


def _stub_catalog_resolution(monkeypatch: pytest.MonkeyPatch, catalog: ModelCatalog) -> None:
    """Force every catalog resolution path to return the in-memory catalog."""
    monkeypatch.setattr(ai_app, "_get_model_catalog", lambda: catalog)
    monkeypatch.setattr(ai_app, "get_model_catalog", lambda: catalog)
    server_mod = sys.modules.get("server")
    if server_mod is not None:
        monkeypatch.setattr(server_mod, "_get_model_catalog", lambda: catalog, raising=False)
        monkeypatch.setattr(server_mod, "get_model_catalog", lambda: catalog, raising=False)


# ---------------------------------------------------------------------------
# L1: lifespan integration
# ---------------------------------------------------------------------------


def test_lifespan_startup_calls_config_sync_once(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls: list = []

    def _spy(*args, **kwargs):
        calls.append((args, kwargs))

    _neutralize_base_hooks(monkeypatch)
    _install_sync_hook(monkeypatch, _spy)
    catalog = _catalog(tmp_path)
    _stub_catalog_resolution(monkeypatch, catalog)

    async def _scenario():
        async with lifespan(create_app()):
            pass

    _run(_scenario())

    assert len(calls) == 1, "lifespan startup must invoke the config sync exactly once"
    args, kwargs = calls[0]
    path = args[0] if args else kwargs.get("path")
    received_catalog = args[1] if len(args) > 1 else kwargs.get("catalog")
    assert Path(path).name == "opencode.json", "sync must receive the opencode config path"
    assert received_catalog is catalog, "sync must receive the resolved model catalog"


def test_lifespan_sync_exception_is_swallowed_with_warning(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    def _boom(*args, **kwargs):
        raise RuntimeError("simulated config sync failure")

    _neutralize_base_hooks(monkeypatch)
    _install_sync_hook(monkeypatch, _boom)
    _stub_catalog_resolution(monkeypatch, _catalog(tmp_path))

    reached_yield: list = []

    async def _scenario():
        with caplog.at_level(logging.WARNING):
            async with lifespan(create_app()):
                reached_yield.append(True)

    _run(_scenario())

    assert reached_yield == [True], "startup must still yield when the sync raises"
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert warnings, "a failing config sync must be reported via a structured warning"


def test_lifespan_shutdown_cleanup_unaffected_by_sync(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    events: list = []
    monkeypatch.setattr(ai_app, "validate_config", lambda: None)
    monkeypatch.setattr(ai_app, "write_pid_file", lambda: None)
    monkeypatch.setattr(ai_app, "cleanup_pid_file", lambda: events.append("cleanup"))
    _install_sync_hook(monkeypatch, lambda *a, **k: events.append("sync"))
    _stub_catalog_resolution(monkeypatch, _catalog(tmp_path))

    async def _scenario():
        async with lifespan(create_app()):
            assert events == ["sync"], "startup must run the sync before yielding"
        assert events == ["sync", "cleanup"], "shutdown cleanup must run exactly once"

    _run(_scenario())


# ---------------------------------------------------------------------------
# L2: CLI entry point (python -m academicai.opencode_config_sync --config PATH)
# ---------------------------------------------------------------------------


def _run_cli(*args: str) -> subprocess.CompletedProcess:
    """Run the CLI with the active interpreter from the repository root."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", CLI_MODULE, *args],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def test_cli_missing_config_argument_fails_with_stderr():
    result = _run_cli()

    assert result.returncode != 0, "CLI must reject a missing --config argument"
    assert result.stderr.strip() != "", "CLI must report the argument error on stderr"


def test_cli_parse_error_exits_one_without_traceback(tmp_path: Path):
    config_path = tmp_path / "opencode.json"
    config_path.write_text("{ this is not valid json", encoding="utf-8")

    result = _run_cli("--config", str(config_path))

    assert result.returncode == 1, "a JSON parse error must exit with code 1"
    assert "Traceback (most recent call last)" not in result.stderr, (
        "CLI must report a parse error cleanly, without leaking a traceback"
    )
    assert result.stderr.strip() != "", "CLI must report the parse error on stderr"


@pytest.mark.skip(
    reason=(
        "CLI success/no-op needs a catalog source for sync_opencode_config; the "
        "CLI catalog source is out of scope for this phase (R2-T02). Re-enable "
        "once the CLI catalog seam is defined."
    )
)
def test_cli_noop_success_exits_zero(tmp_path: Path):
    """Deferred: a valid config with an academicai block but no catalog source."""
    config_path = tmp_path / "opencode.json"
    config_path.write_text('{"provider": {"academicai": {"models": {}}}}', encoding="utf-8")
    result = _run_cli("--config", str(config_path))
    assert result.returncode == 0


@pytest.mark.skip(
    reason=(
        "The concise JSON summary line (changed/patched_models/"
        "plugin_entries_removed) is only observable on a CLI success run, which "
        "needs the out-of-phase catalog source."
    )
)
def test_cli_success_prints_json_summary_line(tmp_path: Path):
    """Deferred: stdout contract for a successful/no-op CLI run."""
    assert False, "placeholder assertions live with the catalog seam"
