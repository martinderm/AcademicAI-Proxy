"""E2E-Fixture fuer die isolierte Testinstanz.

Die Fixture startet und stoppt ausschliesslich ihre eigene Instanz: Port und
PID-Datei werden aus der Testbasis (``tests/_local_env.BASE``) abgeleitet und
ueber ``ACADEMICAI_TEST_PORT``, ``ACADEMICAI_PROXY_PORT`` und
``ACADEMICAI_PID_FILE`` an die Skripte uebergeben. Die Live-Instanz auf Port
11435 und eine bereits laufende fremde Testinstanz bleiben unangetastet.
"""

import os
import shutil
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pytest

from _local_env import BASE, MODEL, auth_headers

# Port des Live-Dienstes; die Fixture darf ihn weder starten noch stoppen.
LIVE_PROXY_PORT = 11435


def _backend_env_available() -> bool:
    return bool(
        os.environ.get("ACADEMICAI_BASE_URL")
        and os.environ.get("ACADEMICAI_CLIENT_ID")
        and os.environ.get("ACADEMICAI_CLIENT_SECRET")
    )


def _health_url() -> str:
    return f"{BASE}/health"


def _is_server_up(timeout: float = 1.0) -> bool:
    try:
        response = httpx.get(_health_url(), timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def _shell_executable() -> str:
    return shutil.which("pwsh") or shutil.which("powershell") or "pwsh"


def _instance_port() -> int:
    """Liefert den Port der Fixture-Instanz aus der Testbasis."""
    port = urlparse(BASE).port
    if port is None:
        raise RuntimeError(f"ACADEMICAI_TEST_BASE_URL {BASE!r} enthaelt keinen expliziten Port")
    return port


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _pid_file(repo_root: Path, port: int) -> Path:
    return repo_root / ".test-runtime" / f"server-{port}.pid"


def _start_env(repo_root: Path, port: int) -> dict[str, str]:
    env = os.environ.copy()
    env["ACADEMICAI_TEST_PORT"] = str(port)
    env["ACADEMICAI_PID_FILE"] = str(_pid_file(repo_root, port))
    return env


def _stop_env(repo_root: Path, port: int) -> dict[str, str]:
    env = os.environ.copy()
    env["ACADEMICAI_PROXY_PORT"] = str(port)
    env["ACADEMICAI_PID_FILE"] = str(_pid_file(repo_root, port))
    return env


def _run_script(script_path: Path, env: dict[str, str]) -> int:
    proc = subprocess.run(
        [
            _shell_executable(),
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script_path),
        ],
        cwd=str(script_path.parent),
        env=env,
        check=False,
    )
    return proc.returncode


@pytest.fixture(scope="session")
def e2e_server() -> dict:
    if not _backend_env_available():
        pytest.skip(
            "E2E requires ACADEMICAI_BASE_URL, ACADEMICAI_CLIENT_ID and "
            "ACADEMICAI_CLIENT_SECRET"
        )

    port = _instance_port()
    if port == LIVE_PROXY_PORT:
        pytest.fail(
            "E2E test base points at the live proxy port "
            f"{LIVE_PROXY_PORT}; the fixture never starts or stops the live instance"
        )

    repo_root = _repo_root()
    start_script = repo_root / "start_test_server.ps1"
    stop_script = repo_root / "stop_server.ps1"

    started_here = False
    if not _is_server_up():
        rc = _run_script(start_script, _start_env(repo_root, port))
        if rc != 0:
            pytest.fail("Could not start local proxy for E2E tests")
        started_here = True

        deadline = time.time() + 20
        while time.time() < deadline:
            if _is_server_up(timeout=2.0):
                break
            time.sleep(0.5)
        else:
            pytest.fail("Local proxy did not become healthy in time")

    try:
        yield {"base": BASE, "headers": auth_headers(), "model": MODEL}
    finally:
        # Nur die eigene Instanz stoppen: eine bereits laufende (fremde)
        # Testinstanz wird nie beendet.
        if started_here:
            _run_script(stop_script, _stop_env(repo_root, port))
