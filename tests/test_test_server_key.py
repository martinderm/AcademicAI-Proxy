"""Key precedence of the isolated proxy test lifecycle (SUI-02 / spec R2).

The machine's process environment may carry a real production
``ACADEMICAI_PROXY_API_KEY``. ``start_test_server.ps1`` must pin the *test*
instance to the test key so the e2e client's test key is accepted. The real
resolution order is:

1. an explicitly set process-env ``ACADEMICAI_TEST_PROXY_API_KEY`` (and
   ``ACADEMICAI_TEST_PORT``) — ``Import-EnvFile -PreserveExisting`` keeps it,
2. otherwise the value in ``.env.localtest``,
3. otherwise an inherited ``ACADEMICAI_PROXY_API_KEY`` stays untouched and the
   server validates it fail-closed.

``start_server.ps1`` (live path) must keep honouring an explicitly set
process-env key.

Safety rules baked into this module:

* The live proxy on ``127.0.0.1:11435`` and the historical test port ``11436``
  are never used; the runtime test allocates its own free loopback port.
* ``.env`` / ``.env.localtest`` contents are never read. When
  ``.env.localtest`` is absent, a comment-only placeholder is written so the
  current file pre-check succeeds, and it is removed again afterwards.
* Cleanup stops only the instance this module started (its own per-port PID
  file) and, as a leak guard, a listener on that port; a recorded PID is killed
  as a fallback.
"""

from __future__ import annotations

import os
import re
import socket
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, Optional

import httpx
import pytest

LANE_ROOT = Path(__file__).resolve().parents[1]
PYTHON = LANE_ROOT / ".venv" / "Scripts" / "python.exe"
START_SCRIPT = LANE_ROOT / "start_server.ps1"
START_TEST_SCRIPT = LANE_ROOT / "start_test_server.ps1"
STOP_SCRIPT = LANE_ROOT / "stop_server.ps1"
TEST_RUNTIME = LANE_ROOT / ".test-runtime"

LIVE_PORT = 11435
RESERVED_PORTS = frozenset({LIVE_PORT, 11436})

TEST_PROXY_KEY = "test-proxy-key-123456"
PRODUCTION_KEY = "production-key-1234567890"

# Auth probe: a verify_key-protected route that answers from local state. Unlike
# /v1/models it never reaches the AcademicAI backend, so a 200 proves the key was
# accepted without needing backend credentials in the lane.
AUTH_PROBE_PATH = "/internal/opencode-models"

PWSH = ("pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File")
HEALTH_TIMEOUT_S = 60.0

pytestmark = pytest.mark.skipif(
    not PYTHON.exists()
    or any(not script.exists() for script in (START_SCRIPT, STOP_SCRIPT, START_TEST_SCRIPT)),
    reason="lane python/venv or lifecycle PowerShell scripts are missing",
)


# ---------------------------------------------------------------------------
# Static pins (text of the PowerShell entry points)
# ---------------------------------------------------------------------------


ASSIGN_KEY_RE = re.compile(r"(?m)^\s*\$env:ACADEMICAI_PROXY_API_KEY\s*=\s*(.*)$")
INVOCATION_RE = re.compile(
    r"&\s*\(\s*Join-Path\s+\$PSScriptRoot\s+[\"']start_server\.ps1[\"']\s*\)"
)
ENV_IMPORT_RE = re.compile(r"Import-EnvFile\s+-Path\s+\$envFile")
PRESERVE_RE = re.compile(r"Import-EnvFile[^\r\n]*-PreserveExisting\s+@\(([^)]*)\)", re.IGNORECASE)


def test_start_test_server_pins_key_from_test_env() -> None:
    """The test instance key must be derived, not inherited, and set last."""
    text = START_TEST_SCRIPT.read_text(encoding="utf-8")

    invocation = INVOCATION_RE.search(text)
    assert invocation is not None, (
        "start_test_server.ps1 no longer invokes start_server.ps1 as expected; "
        "the static key-precedence pin cannot verify the order"
    )

    assignments = [
        (match.start(), match.group(1).strip())
        for match in ASSIGN_KEY_RE.finditer(text)
        if match.start() < invocation.start()
    ]
    assert assignments, (
        "start_test_server.ps1 never assigns $env:ACADEMICAI_PROXY_API_KEY before "
        "invoking start_server.ps1, so a production key from the process environment "
        "wins against the test key"
    )

    rhs = "\n".join(value for _, value in assignments)
    assert "ACADEMICAI_TEST_PROXY_API_KEY" in rhs or "ACADEMICAI_TEST_PROXY_API_KEY" in (
        text[: invocation.start()]
    ), (
        "start_test_server.ps1 assigns ACADEMICAI_PROXY_API_KEY without deriving the "
        "value from ACADEMICAI_TEST_PROXY_API_KEY or the .env.localtest value"
    )
    assert all(value != "$env:ACADEMICAI_PROXY_API_KEY" for _, value in assignments), (
        "start_test_server.ps1 merely copies the inherited ACADEMICAI_PROXY_API_KEY "
        "instead of pinning the test key"
    )

    env_import = ENV_IMPORT_RE.search(text)
    assert env_import is not None, (
        "start_test_server.ps1 no longer imports .env.localtest as expected; the "
        "static key-precedence pin cannot verify the order"
    )
    assert any(position > env_import.start() for position, _ in assignments), (
        "start_test_server.ps1 assigns ACADEMICAI_PROXY_API_KEY before importing "
        ".env.localtest; a proxy key inside the file would override the test key"
    )

    for preserve in PRESERVE_RE.finditer(text):
        assert "ACADEMICAI_PROXY_API_KEY" not in preserve.group(1), (
            "start_test_server.ps1 imports .env.localtest with "
            f"-PreserveExisting ({preserve.group(1).strip()}) containing "
            "ACADEMICAI_PROXY_API_KEY; a production key from the process environment "
            "then beats the value in the file"
        )


def test_start_server_does_not_force_overwrite_process_key() -> None:
    """The live path keeps honouring an explicitly set process-env key."""
    text = START_SCRIPT.read_text(encoding="utf-8")

    forced = ASSIGN_KEY_RE.search(text)
    assert forced is None, (
        "start_server.ps1 assigns $env:ACADEMICAI_PROXY_API_KEY itself "
        f"({forced.group(0).strip()!r}); the live path must keep honouring an "
        "explicitly set process-env key instead of overwriting it"
    )


PWSH_FUNCTION_RE = re.compile(r"(?im)^\s*function\s+[\w-]+")
IMPORT_CALL_RE = re.compile(r"(?im)^\s*Import-EnvFile\s+-Path\s+\$envFile[^\r\n]*$")
TEST_ENV_KEYS = ("ACADEMICAI_TEST_PROXY_API_KEY", "ACADEMICAI_TEST_PORT")


def _ps_function_body(text: str, name: str) -> str:
    """Return the source of the PowerShell ``function <name>`` up to the next one."""
    match = re.search(rf"(?im)^\s*function\s+{re.escape(name)}\b", text)
    if match is None:
        return ""
    remainder = text[match.end() :]
    following = PWSH_FUNCTION_RE.search(remainder)
    end = match.end() + (following.start() if following is not None else len(remainder))
    return text[match.start() : end]


def test_import_env_file_preserves_the_explicit_test_key_and_port() -> None:
    """SUI-FINAL-fix-001: process TEST key/port must survive the env-file import."""
    text = START_TEST_SCRIPT.read_text(encoding="utf-8")

    preserve_calls = PRESERVE_RE.findall(text)
    assert preserve_calls, (
        "start_test_server.ps1 imports .env.localtest without -PreserveExisting; a "
        "TEST_PROXY_API_KEY or TEST_PORT from the file then overwrites the explicit "
        "process value and the key/port resolution is not deterministic"
    )
    preserved = [keys for keys in preserve_calls if all(key in keys for key in TEST_ENV_KEYS)]
    assert preserved, (
        "start_test_server.ps1 imports .env.localtest with -PreserveExisting "
        f"({preserve_calls!r}) but does not preserve both {TEST_ENV_KEYS}; the file can "
        "still overwrite the explicitly set process test key or test port"
    )

    body = _ps_function_body(text, "Import-EnvFile")
    assert body, "could not extract the Import-EnvFile function from start_test_server.ps1"
    assert re.search(r"\[string\[\]\]\s*\$PreserveExisting", body), (
        f"Import-EnvFile has no [string[]]$PreserveExisting parameter:\n{body}"
    )
    guard = re.search(r"(?im)^\s*if\s*\(.*\$PreserveExisting.*\)", body)
    assert guard is not None, (
        f"Import-EnvFile ignores $PreserveExisting; the parameter has no effect:\n{body}"
    )
    assert "$key" in guard.group(0) and "GetEnvironmentVariable" in guard.group(0), (
        "Import-EnvFile does not skip a preserved key only when it is already set in the "
        f"process environment:\n{guard.group(0)}"
    )

    import_call = IMPORT_CALL_RE.search(text)
    assert import_call is not None, "start_test_server.ps1 no longer imports .env.localtest"
    assert "-PreserveExisting" in import_call.group(0), (
        "start_test_server.ps1 calls Import-EnvFile -Path $envFile without "
        f"-PreserveExisting: {import_call.group(0)!r}"
    )


def test_import_env_file_preserve_existing_keeps_process_values(tmp_path: Path) -> None:
    """SUI-FINAL-fix-001: the function itself must not overwrite a set process value.

    Runs the real ``Import-EnvFile`` source from ``start_test_server.ps1`` against
    a controlled env file, so the semantics are pinned even when the checkout has
    no ``.env.localtest`` with conflicting values.
    """
    text = START_TEST_SCRIPT.read_text(encoding="utf-8")
    body = _ps_function_body(text, "Import-EnvFile")
    assert body, "could not extract the Import-EnvFile function from start_test_server.ps1"

    env_file = tmp_path / ".env.localtest"
    env_file.write_text(
        "ACADEMICAI_PROXY_API_KEY=file-production-value\n"
        "ACADEMICAI_TEST_PROXY_API_KEY=file-test-key-987654\n"
        "ACADEMICAI_TEST_PORT=11439\n",
        encoding="utf-8",
    )
    probe = tmp_path / "probe-preserve.ps1"
    probe.write_text(
        body
        + "\n"
        + f"Import-EnvFile -Path '{env_file}' -PreserveExisting @('ACADEMICAI_TEST_PROXY_API_KEY','ACADEMICAI_TEST_PORT')\n"
        + "Write-Output $env:ACADEMICAI_TEST_PROXY_API_KEY\n"
        + "Write-Output $env:ACADEMICAI_TEST_PORT\n"
        + "Write-Output $env:ACADEMICAI_PROXY_API_KEY\n",
        encoding="utf-8",
    )

    env = _clean_env()
    env["ACADEMICAI_TEST_PROXY_API_KEY"] = TEST_PROXY_KEY
    env["ACADEMICAI_TEST_PORT"] = "11499"
    result = subprocess.run(
        [*PWSH, str(probe)],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
        check=False,
    )

    values = [line.strip() for line in (result.stdout or "").splitlines() if line.strip()]
    assert result.returncode == 0, (
        f"Import-EnvFile -PreserveExisting failed: rc={result.returncode} "
        f"stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert values[-3:] == [TEST_PROXY_KEY, "11499", "file-production-value"], (
        "Import-EnvFile did not keep the explicit process TEST key/port while taking the "
        f"file value for the non-preserved production key: {values!r}"
    )


# ---------------------------------------------------------------------------
# Ports, HTTP and process helpers
# ---------------------------------------------------------------------------


def _free_port(exclude: Iterable[int] = ()) -> int:
    excluded = set(exclude)
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_PORTS and port not in excluded:
            return port
    raise RuntimeError("could not allocate a free loopback port")


def _http_get(port: int, path: str, headers: Optional[dict[str, str]] = None) -> Optional[httpx.Response]:
    try:
        return httpx.get(
            f"http://127.0.0.1:{port}{path}",
            headers=headers,
            timeout=5.0,
            trust_env=False,
        )
    except (httpx.HTTPError, OSError):
        return None


def _wait_http_ok(port: int, path: str = "/health", timeout: float = HEALTH_TIMEOUT_S) -> Optional[httpx.Response]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = _http_get(port, path)
        if response is not None and response.status_code == 200:
            return response
        time.sleep(0.25)
    return None


def _wait_port_closed(port: int, timeout: float = 15.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.5)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return True
        time.sleep(0.1)
    return False


def _clean_env() -> dict[str, str]:
    """Inherit the process environment without any ACADEMICAI_* settings."""
    return {key: value for key, value in os.environ.items() if not key.upper().startswith("ACADEMICAI_")}


def _run_script(script: Path, env: dict[str, str], timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [*PWSH, str(script)],
        cwd=str(LANE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _read_pid(path: Path, timeout: float = 10.0) -> Optional[int]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            lines = path.read_text(encoding="utf-8-sig").strip().splitlines()
        except (FileNotFoundError, OSError):
            lines = []
        if lines:
            raw = lines[0].strip()
            if raw.isdigit():
                return int(raw)
        time.sleep(0.1)
    return None


def _port_owners(port: int) -> set[int]:
    command = (
        f"Get-NetTCPConnection -LocalPort {int(port)} -State Listen "
        "-ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess"
    )
    completed = subprocess.run(
        ["pwsh", "-NoProfile", "-Command", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    owners: set[int] = set()
    for line in (completed.stdout or "").splitlines():
        raw = line.strip()
        if raw.isdigit():
            owners.add(int(raw))
    return owners


def _taskkill(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/F"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@contextmanager
def _env_localtest_placeholder() -> Iterator[Path]:
    """Satisfy the script's current file pre-check without reading its contents."""
    path = LANE_ROOT / ".env.localtest"
    created = not path.exists()
    if created:
        path.write_text(
            "# placeholder written by tests/test_test_server_key.py\n",
            encoding="utf-8",
        )
    try:
        yield path
    finally:
        if created:
            try:
                path.unlink()
            except FileNotFoundError:
                pass


@dataclass
class ServerInstance:
    port: int
    pid_file: Path
    pid: Optional[int]
    stdout: str
    stderr: str


@pytest.fixture(scope="module")
def test_instance(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ServerInstance]:
    tmp_path = tmp_path_factory.mktemp("test-server-key")
    port = _free_port()
    pid_file = TEST_RUNTIME / f"server-{port}.pid"
    assert not pid_file.exists(), f"precondition: stale test pid file {pid_file} exists"

    env = _clean_env()
    env.update(
        {
            # The conflicting production key the machine may really carry.
            "ACADEMICAI_PROXY_API_KEY": PRODUCTION_KEY,
            "ACADEMICAI_TEST_PROXY_API_KEY": TEST_PROXY_KEY,
            "ACADEMICAI_TEST_PORT": str(port),
            "ACADEMICAI_HEALTH_CHECK_BACKEND": "false",
            "ACADEMICAI_ENABLE_COST_MONITORING": "false",
            "ACADEMICAI_ENABLE_LOCAL_COST_TRACKING": "false",
            "ACADEMICAI_OPENCODE_CONFIG_FILE": str(tmp_path / "no-opencode.json"),
            "ACADEMICAI_PROXY_LOG_FILE": str(tmp_path / "instance-server.log"),
            "ACADEMICAI_PROXY_ERR_FILE": str(tmp_path / "instance-server.err.log"),
        }
    )

    pid: Optional[int] = None
    with _env_localtest_placeholder():
        result = _run_script(START_TEST_SCRIPT, env, timeout=120.0)
        instance = ServerInstance(
            port=port,
            pid_file=pid_file,
            pid=None,
            stdout=result.stdout or "",
            stderr=result.stderr or "",
        )
        try:
            assert result.returncode == 0, (
                f"start_test_server.ps1 failed: rc={result.returncode} "
                f"stdout={instance.stdout!r} stderr={instance.stderr!r}"
            )
            assert _wait_http_ok(port) is not None, (
                f"test instance on port {port} did not answer GET /health with 200; "
                f"stdout={instance.stdout!r} stderr={instance.stderr!r}"
            )
            pid = _read_pid(pid_file, timeout=10.0)
            instance.pid = pid
            yield instance
        finally:
            stop_env = _clean_env()
            stop_env["ACADEMICAI_PROXY_PORT"] = str(port)
            stop_env["ACADEMICAI_PID_FILE"] = str(pid_file)
            _run_script(STOP_SCRIPT, stop_env, timeout=90.0)

            # Fallback: kill the PID this module recorded, then any leftover
            # listener on the port this module chose. No other PID is touched.
            fallback_pids = set(_port_owners(port))
            if pid is not None:
                fallback_pids.add(pid)
            for fallback_pid in sorted(fallback_pids):
                _taskkill(fallback_pid)
            _wait_port_closed(port)
            for leftover in (pid_file, TEST_RUNTIME / f"server-{port}.console.log"):
                try:
                    leftover.unlink()
                except FileNotFoundError:
                    pass


# ---------------------------------------------------------------------------
# Runtime tests
# ---------------------------------------------------------------------------


def test_test_instance_accepts_test_key_despite_production_key(
    test_instance: ServerInstance,
) -> None:
    """The e2e test key must authenticate against the test instance (no 401)."""
    response = _http_get(
        test_instance.port,
        AUTH_PROBE_PATH,
        headers={"Authorization": f"Bearer {TEST_PROXY_KEY}"},
    )
    assert response is not None, (
        f"GET {AUTH_PROBE_PATH} on the test instance (port {test_instance.port}) did not answer; "
        f"stdout={test_instance.stdout!r} stderr={test_instance.stderr!r}"
    )
    assert response.status_code == 200, (
        "the test instance rejected ACADEMICAI_TEST_PROXY_API_KEY with "
        f"HTTP {response.status_code}: a production ACADEMICAI_PROXY_API_KEY from the "
        "process environment won against the test key; "
        f"body={response.text!r} stdout={test_instance.stdout!r}"
    )


def test_test_instance_rejects_production_key(
    test_instance: ServerInstance,
) -> None:
    """The test instance is pinned to the test key, not the production key."""
    response = _http_get(
        test_instance.port,
        AUTH_PROBE_PATH,
        headers={"Authorization": f"Bearer {PRODUCTION_KEY}"},
    )
    assert response is not None, (
        f"GET {AUTH_PROBE_PATH} on the test instance (port {test_instance.port}) did not answer; "
        f"stdout={test_instance.stdout!r} stderr={test_instance.stderr!r}"
    )
    assert response.status_code == 401, (
        "the test instance accepted the production ACADEMICAI_PROXY_API_KEY "
        f"(HTTP {response.status_code}); it must be pinned to the test key; "
        f"body={response.text!r}"
    )


def test_explicit_test_port_and_key_win_over_env_localtest(
    test_instance: ServerInstance,
) -> None:
    """SUI-FINAL-fix-001: the instance listens on, and accepts, the process values.

    ``test_instance`` sets ``ACADEMICAI_TEST_PROXY_API_KEY`` and
    ``ACADEMICAI_TEST_PORT`` explicitly and starts the instance while a real
    ``.env.localtest`` is present (the checkout's file or a placeholder). If the
    import could overwrite either value, the instance would answer on the file's
    port or reject the process test key; both make this test fail regardless of
    what the checkout's file contains.
    """
    assert (LANE_ROOT / ".env.localtest").exists(), (
        "precondition: .env.localtest is not present; the precedence over a real file "
        "cannot be proven"
    )
    assert test_instance.port not in RESERVED_PORTS, (
        f"the module fixture picked a reserved port {test_instance.port}"
    )

    assert _wait_http_ok(test_instance.port, timeout=5.0) is not None, (
        f"no instance answers on the explicitly set ACADEMICAI_TEST_PORT "
        f"{test_instance.port}; a value from .env.localtest or ACADEMICAI_PROXY_PORT "
        f"won instead. stdout={test_instance.stdout!r} stderr={test_instance.stderr!r}"
    )
    assert _port_owners(test_instance.port), (
        f"no listener owns the explicitly set ACADEMICAI_TEST_PORT {test_instance.port}"
    )

    response = _http_get(
        test_instance.port,
        AUTH_PROBE_PATH,
        headers={"Authorization": f"Bearer {TEST_PROXY_KEY}"},
    )
    assert response is not None and response.status_code == 200, (
        "the instance on the explicitly set test port rejected the explicitly set "
        f"ACADEMICAI_TEST_PROXY_API_KEY: status="
        f"{response.status_code if response is not None else 'no response'}; "
        "a key from .env.localtest or the production key won instead; "
        f"stdout={test_instance.stdout!r} stderr={test_instance.stderr!r}"
    )
