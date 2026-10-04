"""
Path-resolution tests for the global opencode config location
(``academicai.app._default_opencode_config_path``).

Resolution hierarchy under test:

- P1: an explicit ``ACADEMICAI_OPENCODE_CONFIG_FILE`` override wins, even when
  ``XDG_CONFIG_HOME`` is also set.
- P2: ``XDG_CONFIG_HOME`` set to a non-empty, non-whitespace value resolves to
  ``<XDG_CONFIG_HOME>/opencode/opencode.json``.
- P3: ``XDG_CONFIG_HOME`` unset, empty or whitespace-only falls back to
  ``Path.home()/.config/opencode/opencode.json``.
- P4: the resolver always returns a ``pathlib.Path`` instance.

The environment is manipulated only through ``monkeypatch`` (no leakage into the
process environment) and no real file is read or written: the resolver is a pure
path computation. This is the TDD red file for the XDG branch (P2); the
remaining cases document the current contract.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from academicai.app import _default_opencode_config_path

_OVERRIDE_ENV_VAR = "ACADEMICAI_OPENCODE_CONFIG_FILE"
_XDG_ENV_VAR = "XDG_CONFIG_HOME"


def test_p1_explicit_env_override_wins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P1: the explicit override beats the XDG fallback when both are set."""
    override = tmp_path / "custom" / "opencode.json"
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(override))
    monkeypatch.setenv(_XDG_ENV_VAR, str(tmp_path / "xdg"))

    assert _default_opencode_config_path() == override


def test_p2_xdg_config_home_is_used_when_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P2: XDG_CONFIG_HOME -> <XDG_CONFIG_HOME>/opencode/opencode.json."""
    monkeypatch.delenv(_OVERRIDE_ENV_VAR, raising=False)
    xdg_base = tmp_path / "xdg-config"
    monkeypatch.setenv(_XDG_ENV_VAR, str(xdg_base))

    expected = xdg_base / "opencode" / "opencode.json"
    assert _default_opencode_config_path() == expected


@pytest.mark.parametrize("xdg_value", [None, "", "   "])
def test_p3_falls_back_to_home_config_when_xdg_unset_or_blank(
    monkeypatch: pytest.MonkeyPatch, xdg_value: str | None
):
    """P3: unset/empty/whitespace XDG falls back to Path.home()/.config."""
    monkeypatch.delenv(_OVERRIDE_ENV_VAR, raising=False)
    if xdg_value is None:
        monkeypatch.delenv(_XDG_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(_XDG_ENV_VAR, xdg_value)

    expected = Path.home() / ".config" / "opencode" / "opencode.json"
    assert _default_opencode_config_path() == expected


def test_p4_returns_path_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """P4: the resolver returns a Path on both the override and fallback branches."""
    monkeypatch.setenv(_OVERRIDE_ENV_VAR, str(tmp_path / "opencode.json"))
    assert isinstance(_default_opencode_config_path(), Path)

    monkeypatch.delenv(_OVERRIDE_ENV_VAR, raising=False)
    monkeypatch.delenv(_XDG_ENV_VAR, raising=False)
    assert isinstance(_default_opencode_config_path(), Path)
