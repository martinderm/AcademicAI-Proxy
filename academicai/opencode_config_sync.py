"""
Synchronize opencode's global config with AcademicAI model pricing.

The module is intentionally small and side-effect-bounded:

- :func:`build_cost_patch` is a pure projection from a
  :class:`~academicai.cost_calculation.ModelCatalog` onto the opencode
  ``models.<id>.cost`` shape. It reuses
  :func:`academicai.opencode_costs.build_opencode_cost_map` instead of
  duplicating the pricing logic.
- :func:`sync_opencode_config` reads a JSON config, injects the catalog cost
  entries for the configured ``provider.academicai.models`` ids, removes the
  dead proxy plugin file entry from ``plugin`` when present, and writes the file
  back atomically -- but only when the serialized bytes actually change.

Failure isolation: a missing file and an unparsable file are logged as
structured warnings and return without mutating anything; no exception escapes
to the caller. This keeps proxy startup best-effort and non-blocking.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

from academicai.opencode_costs import build_opencode_cost_map

if TYPE_CHECKING:
    from academicai.cost_calculation import ModelCatalog

log = logging.getLogger("academicai.opencode_config_sync")

# Relative installation directory of the legacy proxy plugin inside the proxy
# repository. Stored as a relative path fragment on purpose: no absolute host
# path may ever appear in this source file.
_PROXY_PLUGIN_DIR_PARTS = ("integrations", "opencode")

_JSON_INDENT = 2
_LOG_EVENT = "opencode_config_sync"

# ``SyncResult.reason`` values that the CLI must surface as a failure (exit 1)
# with a clear stderr message. ``unchanged`` and ``written`` are the success
# reasons (exit 0).
_ERROR_REASONS = frozenset(
    {
        "missing_file",
        "read_error",
        "decode_error",
        "parse_error",
        "not_an_object",
        "missing_models_block",
    }
)


@dataclass(frozen=True)
class SyncResult:
    """Structured outcome of a :func:`sync_opencode_config` run."""

    changed: bool
    patched_models: list[str] = field(default_factory=list)
    plugin_entries_removed: int = 0
    reason: str = "ok"


def build_cost_patch(catalog: "ModelCatalog") -> dict[str, dict[str, Any]]:
    """
    Return the opencode ``model_id -> cost`` mapping for ``catalog``.

    Pure projection: the pricing math lives in
    :func:`academicai.opencode_costs.build_opencode_cost_map` and is reused, not
    duplicated here.
    """
    return build_opencode_cost_map(catalog)


def _is_dead_proxy_plugin_entry(entry: str) -> bool:
    """
    Return ``True`` for a plugin file path under ``integrations/opencode/``.

    Backslashes are normalized to forward slashes so a Windows path written by
    the legacy installer matches the relative install directory. Only files
    *below* that directory match; a bare package name or the directory itself is
    left untouched.
    """
    normalized = entry.replace("\\", "/")
    parts = [part for part in normalized.split("/") if part not in ("", ".")]
    for index in range(len(parts) - 2):
        if (
            parts[index] == _PROXY_PLUGIN_DIR_PARTS[0]
            and parts[index + 1] == _PROXY_PLUGIN_DIR_PARTS[1]
        ):
            return True
    return False


def _strip_dead_plugin_entries(data: dict[str, Any]) -> int:
    """Remove dead proxy plugin entries in place; return the removed count."""
    plugin = data.get("plugin")
    if not isinstance(plugin, list):
        return 0
    kept = [
        entry
        for entry in plugin
        if not (isinstance(entry, str) and _is_dead_proxy_plugin_entry(entry))
    ]
    removed = len(plugin) - len(kept)
    if removed:
        data["plugin"] = kept
    return removed


def _atomic_write_text(path: Path, text: str) -> None:
    """
    Write ``text`` atomically to ``path``.

    A temporary file is created in the target directory, flushed with ``fsync``
    and then moved into place with ``os.replace``; a short Windows sharing
    retry mirrors the persistence pattern used elsewhere in the proxy.
    """
    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        dir=path.parent,
        delete=False,
        encoding="utf-8",
        newline="\n",
        prefix=f".{path.name}.tmp-",
    )
    temp_path = Path(temp_file.name)
    closed = False
    try:
        temp_file.write(text)
        temp_file.flush()
        os.fsync(temp_file.fileno())
        temp_file.close()
        closed = True

        for attempt in range(5):
            try:
                os.replace(temp_path, path)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02)
    except Exception:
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
        raise


def _warn(reason: str, path: Path) -> None:
    """Emit one structured warning and keep the message stable for log scraping."""
    log.warning(
        "opencode config sync skipped",
        extra={"event": _LOG_EVENT, "reason": reason, "path": str(path)},
    )


def sync_opencode_config(path: Path, catalog: "ModelCatalog") -> SyncResult:
    """
    Sync ``path`` with catalog costs and strip the dead proxy plugin entry.

    The config is read as plain JSON. For every id configured under
    ``provider.academicai.models`` that exists in ``catalog``, ``cost`` is set to
    the catalog value; unknown ids are left untouched and no model is added. A
    plugin entry whose forward-slash-normalized path points at a file under the
    proxy's ``integrations/opencode/`` directory is removed when the ``plugin``
    list exists (an absent key stays absent, an emptied list stays ``[]``).

    The file is rewritten atomically only when the serialized bytes differ from
    what is on disk, so a second run is a byte-identical no-op. A missing file,
    an unreadable/undecodable file, or an absent ``provider.academicai.models``
    block is reported via a structured warning and performs no write.

    Args:
        path: Path to the opencode JSON config.
        catalog: The model catalog whose pricing is projected into the config.

    Returns:
        A :class:`SyncResult` describing what changed.
    """
    path = Path(path)

    try:
        raw_bytes = path.read_bytes()
    except FileNotFoundError:
        _warn("missing_file", path)
        return SyncResult(changed=False, reason="missing_file")
    except OSError as exc:
        log.warning(
            "opencode config sync skipped",
            extra={"event": _LOG_EVENT, "reason": "read_error", "path": str(path), "error": str(exc)},
        )
        return SyncResult(changed=False, reason="read_error")

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        log.warning(
            "opencode config sync skipped",
            extra={"event": _LOG_EVENT, "reason": "decode_error", "path": str(path), "error": str(exc)},
        )
        return SyncResult(changed=False, reason="decode_error")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        log.warning(
            "opencode config sync skipped",
            extra={"event": _LOG_EVENT, "reason": "parse_error", "path": str(path), "error": str(exc)},
        )
        return SyncResult(changed=False, reason="parse_error")

    if not isinstance(data, dict):
        _warn("not_an_object", path)
        return SyncResult(changed=False, reason="not_an_object")

    provider = data.get("provider")
    academicai = provider.get("academicai") if isinstance(provider, dict) else None
    models = academicai.get("models") if isinstance(academicai, dict) else None
    if not isinstance(models, dict):
        _warn("missing_models_block", path)
        return SyncResult(changed=False, reason="missing_models_block")

    patch = build_cost_patch(catalog)

    patched_models: list[str] = []
    for model_id, entry in models.items():
        if model_id not in patch or not isinstance(entry, dict):
            continue
        entry["cost"] = patch[model_id]
        patched_models.append(model_id)

    plugin_entries_removed = _strip_dead_plugin_entries(data)

    serialized = json.dumps(data, ensure_ascii=False, indent=_JSON_INDENT)
    if raw_text.endswith("\n"):
        serialized += "\n"
    new_bytes = serialized.encode("utf-8")

    if new_bytes == raw_bytes:
        return SyncResult(
            changed=False,
            patched_models=patched_models,
            plugin_entries_removed=plugin_entries_removed,
            reason="unchanged",
        )

    _atomic_write_text(path, serialized)
    log.info(
        "opencode config synced",
        extra={
            "event": _LOG_EVENT,
            "reason": "written",
            "path": str(path),
            "patched_models": patched_models,
            "plugin_entries_removed": plugin_entries_removed,
        },
    )
    return SyncResult(
        changed=True,
        patched_models=patched_models,
        plugin_entries_removed=plugin_entries_removed,
        reason="written",
    )


def _isolate_cli_logging() -> None:
    """
    Silence package-level logging for the standalone CLI process.

    Importing ``academicai`` installs root/uvicorn handlers that write timestamp
    lines to stdout and create ``server.log``/``server.err.log`` in the caller
    cwd. The CLI contract reserves stdout for exactly one JSON line and must not
    create log files, so the inherited handlers are detached and closed before
    any work happens. This runs only inside :func:`main`; library importers such
    as the proxy lifespan keep their structured logging untouched.
    """
    root = logging.getLogger()
    targets = [root]
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        targets.append(logging.getLogger(name))

    for target in targets:
        for handler in list(target.handlers):
            target.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass
        if target is not root:
            target.propagate = False

    # Keep the root logger functional but silent: an empty handler list would
    # trigger ``logging.lastResort`` and leak warnings to stderr.
    if not root.handlers:
        root.addHandler(logging.NullHandler())


def _build_arg_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for ``python -m academicai.opencode_config_sync``."""
    parser = argparse.ArgumentParser(
        prog="python -m academicai.opencode_config_sync",
        description="Synchronize opencode model costs from the AcademicAI catalog.",
    )
    parser.add_argument(
        "--config",
        required=True,
        metavar="PATH",
        help="Path to the opencode JSON config to synchronize.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """
    CLI entry point: sync one opencode config and report a JSON summary line.

    Contract:
        - Argument errors are handled by argparse (usage on stderr, exit 2).
        - Parse/read errors exit ``1`` with a clear stderr message, never a
          traceback; unexpected internal failures are converted the same way.
        - A successful run (changed or genuine no-op) prints one compact JSON
          line to stdout and exits ``0``.

    Args:
        argv: Optional argument vector (defaults to ``sys.argv[1:]``).

    Returns:
        The process exit code (``0`` on success, ``1`` on failure).
    """
    _isolate_cli_logging()

    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    try:
        # Reuse the exact catalog access path of ``academicai.app`` (the
        # process-wide singleton loader from ``academicai.cost_calculation``).
        from academicai.cost_calculation import get_model_catalog

        catalog = get_model_catalog()
        result = sync_opencode_config(Path(args.config), catalog)
    except Exception as exc:
        print(f"error: opencode config sync failed: {exc}", file=sys.stderr)
        return 1

    if result.reason in _ERROR_REASONS:
        print(
            f"error: cannot synchronize opencode config {args.config!r}: {result.reason}",
            file=sys.stderr,
        )
        return 1

    print(
        json.dumps(
            {
                "changed": result.changed,
                "patched_models": result.patched_models,
                "plugin_entries_removed": result.plugin_entries_removed,
                "reason": result.reason,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via subprocess
    sys.exit(main())
