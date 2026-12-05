"""Process-isolation coverage for the proxy test lifecycle (ISO-01 / R1).

The tests exercise the real PowerShell entry points (``start_server.ps1``,
``stop_server.ps1``, ``start_test_server.ps1``) with per-instance ports and PID
files on free, foreign ports.

Safety rules baked into this module:

* The live proxy on ``127.0.0.1:11435`` (and the historical test port ``11436``)
  is never used as a test port. ``11435`` is only *observed* read-only (owner
  lookup, socket probe) or passed as an argument the scripts reject before they
  bind anything; the tests never start, stop or reconfigure the live instance.
* The tests themselves never read ``.env`` / ``.env.localtest`` contents and
  never assert on their values. When ``.env.localtest`` is absent, a
  comment-only placeholder is written so the current ``start_test_server.ps1``
  pre-check succeeds, and it is removed afterwards. The script under test may
  still import backend credentials from ``.env``; that is the script's behaviour,
  not a value the tests inspect.
* Cleanup terminates only PIDs this test read from its own per-instance PID
  files, a listener on one of the ports the test itself chose (failure-path
  leak guard), or the foreign listener the test started itself. The lane-root
  ``server.pid`` is never a PID source: it is killed (and the file removed) only
  when its PID is one of those recorded PIDs. An unknown lane-root PID is left
  untouched and is reported in the failure message only when the test already
  failed.
"""

from __future__ import annotations

import inspect
import os
import re
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import httpx
import pytest

LANE_ROOT = Path(__file__).resolve().parents[1]
PYTHON = LANE_ROOT / ".venv" / "Scripts" / "python.exe"
START_SCRIPT = LANE_ROOT / "start_server.ps1"
STOP_SCRIPT = LANE_ROOT / "stop_server.ps1"
START_TEST_SCRIPT = LANE_ROOT / "start_test_server.ps1"
LANE_PID_FILE = LANE_ROOT / "server.pid"
TEST_RUNTIME = LANE_ROOT / ".test-runtime"

LIVE_PORT = 11435
RESERVED_PORTS = frozenset({LIVE_PORT, 11436})

PROXY_KEY = "isolation-test-key-123456"
PWSH = ("pwsh", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File")

HEALTH_TIMEOUT_S = 45.0

pytestmark = pytest.mark.skipif(
    not PYTHON.exists() or any(not script.exists() for script in (START_SCRIPT, STOP_SCRIPT, START_TEST_SCRIPT)),
    reason="lane python/venv or lifecycle PowerShell scripts are missing",
)


# ---------------------------------------------------------------------------
# Ports and HTTP helpers
# ---------------------------------------------------------------------------


def _free_port(exclude: Iterable[int] = ()) -> int:
    """Return a currently free loopback port that is not a live/test port."""
    excluded = set(exclude)
    for _ in range(50):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = int(sock.getsockname()[1])
        if port not in RESERVED_PORTS and port not in excluded:
            return port
    raise RuntimeError("could not allocate a free loopback port")


def _port_open(port: int, timeout: float = 0.5) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(timeout)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _http_get(port: int, path: str = "/health") -> Optional[httpx.Response]:
    try:
        return httpx.get(
            f"http://127.0.0.1:{port}{path}",
            timeout=1.5,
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
        if not _port_open(port):
            return True
        time.sleep(0.1)
    return not _port_open(port)


# ---------------------------------------------------------------------------
# Environment and script helpers
# ---------------------------------------------------------------------------


def _clean_env() -> dict[str, str]:
    """Inherit the process environment without any ACADEMICAI_* settings."""
    return {key: value for key, value in os.environ.items() if not key.upper().startswith("ACADEMICAI_")}


def _proxy_env(
    tmp_path: Path,
    *,
    port: int,
    pid_file: Optional[Path] = None,
    test_port: Optional[int] = None,
) -> dict[str, str]:
    env = _clean_env()
    env.update(
        {
            "ACADEMICAI_PROXY_API_KEY": PROXY_KEY,
            "ACADEMICAI_HEALTH_CHECK_BACKEND": "false",
            "ACADEMICAI_ENABLE_COST_MONITORING": "false",
            "ACADEMICAI_ENABLE_LOCAL_COST_TRACKING": "false",
            "ACADEMICAI_OPENCODE_CONFIG_FILE": str(tmp_path / "no-opencode.json"),
            "ACADEMICAI_PROXY_LOG_FILE": str(tmp_path / "instance-server.log"),
            "ACADEMICAI_PROXY_ERR_FILE": str(tmp_path / "instance-server.err.log"),
            "ACADEMICAI_PROXY_PORT": str(port),
        }
    )
    if pid_file is not None:
        env["ACADEMICAI_PID_FILE"] = str(pid_file)
    if test_port is not None:
        env["ACADEMICAI_TEST_PORT"] = str(test_port)
    return env


def _run_script(script: Path, env: dict[str, str], timeout: float = 90.0) -> subprocess.CompletedProcess[str]:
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


def _owning_pids(port: int, state: str = "Listen") -> set[int]:
    """Return process IDs that own a TCP socket on ``port`` in ``state``.

    Uses ``Get-NetTCPConnection`` through PowerShell, the same primitive the
    lifecycle scripts rely on, and falls back to an empty set on any failure.
    """
    command = (
        f"Get-NetTCPConnection -LocalPort {int(port)} -State {state} "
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


def _write_pid_file(path: Path, pid: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"{int(pid)}\n", encoding="utf-8")


def _process_identity(pid: int) -> Optional[tuple[str, str]]:
    """Return ``(name, command line)`` of a live process, or ``None``.

    Uses ``Get-CimInstance`` like the lifecycle scripts so a test can assert its
    own precondition: the process the scripts would inspect is a python whose
    command line carries the lookalike argument.
    """
    command = (
        f"$p = Get-CimInstance Win32_Process -Filter 'ProcessId = {int(pid)}' "
        "-ErrorAction SilentlyContinue; "
        "if ($p) { Write-Output $p.Name; Write-Output $p.CommandLine }"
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
    lines = (completed.stdout or "").splitlines()
    if not lines or not lines[0].strip():
        return None
    name = lines[0].strip()
    command_line = lines[1].strip() if len(lines) > 1 else ""
    return name, command_line


def _start_server_python(port: int, cwd: Path) -> Optional[subprocess.Popen[str]]:
    """Start a foreign, non-repository python listener on ``port``.

    Returns the python process, but note that on Windows ``python -m
    http.server`` may hand the listener to a child; callers use
    :func:`_owning_pids` for the real owner.
    """
    process = subprocess.Popen(
        [str(PYTHON), "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        cwd=str(cwd),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    if _wait_http_ok(port, path="/", timeout=30.0) is None:
        process.kill()
        process.wait(timeout=10.0)
        return None
    return process


def _kill_pids(processes: Iterable[Optional[subprocess.Popen[str]]], owners: Iterable[int]) -> None:
    for process in processes:
        if process is not None and process.poll() is None:
            process.kill()
            try:
                process.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                pass
    for pid in sorted(set(owners)):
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
# Cleanup bookkeeping
# ---------------------------------------------------------------------------


_RECORDED_PIDS: set[int] = set()

LANE_PID_SECTION = "isolation lane-root server.pid"


def _lane_pid_file_pid() -> Optional[int]:
    """Return the PID named in the lane-root ``server.pid``, if it holds one."""
    if not LANE_PID_FILE.exists():
        return None
    try:
        lines = LANE_PID_FILE.read_text(encoding="utf-8-sig").strip().splitlines()
    except (FileNotFoundError, OSError):
        return None
    raw = lines[0].strip() if lines else ""
    return int(raw) if raw.isdigit() else None


class LanePidFileReporter:
    """Report an unowned lane-root ``server.pid`` in the message of a failure.

    Registered by the ``isolation`` fixture, so it only observes tests that use
    the cleanup bookkeeping. It never touches the file or the process: an entry
    that no test recorded was left alone, and saying so is all this hook does.
    """

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: pytest.CallInfo[None]):
        report = yield
        if not report.failed:
            return report
        leftover = _lane_pid_file_pid()
        already_reported = any(title == LANE_PID_SECTION for title, _ in report.sections)
        if leftover is not None and leftover not in _RECORDED_PIDS and not already_reported:
            report.sections.append(
                (
                    LANE_PID_SECTION,
                    f"{LANE_PID_FILE} holds PID {leftover}, which this test did not start; "
                    "it was left untouched (no taskkill, file kept).",
                )
            )
        return report


class IsolationCleanup:
    """Kills only PIDs this test recorded from its own per-instance PID files.

    A lane-root ``server.pid`` is only ever killed and removed when the PID it
    names is one of those recorded PIDs. The file is never used to *discover* a
    PID: an unknown entry is left untouched and, if the test already failed, is
    reported as an extra failure section instead of being terminated.
    """

    def __init__(self) -> None:
        self._pids: set[int] = set()

    def record(self, pid: Optional[int]) -> None:
        if pid is not None and pid > 0:
            self._pids.add(int(pid))
            _RECORDED_PIDS.add(int(pid))

    def record_file(self, path: Path, timeout: float = 10.0) -> Optional[int]:
        pid = _read_pid(path, timeout=timeout)
        self.record(pid)
        return pid

    def kill_all(self) -> None:
        for pid in sorted(self._pids):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
        # The lane-root file is never a source of PIDs to kill: only remove it
        # when it names a process this test recorded and already terminated.
        lane_pid = _lane_pid_file_pid()
        if lane_pid is not None and lane_pid in self._pids:
            try:
                LANE_PID_FILE.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Lane-root server.pid classification (SUI-01 / R1)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProcessIdentity:
    """The ``Win32_Process`` fields the lifecycle scripts compare, plus the PID."""

    name: str
    command_line: str
    pid: Optional[int] = None


def classify_lane_pid_file(
    *,
    exists: bool,
    identity: Optional[ProcessIdentity],
    repo_root: Path,
    listener_pids: Optional[Iterable[int]] = None,
    live_port: int = LIVE_PORT,
) -> str:
    """Return ``"absent"``, ``"foreign"`` or ``"live"`` for a lane-root pid file.

    Pure decision: it mirrors ``Test-IsRepositoryServerProcess`` in
    ``start_server.ps1`` without touching the file system or the process table.
    ``live`` means a running python whose command line names this repository's
    ``server.py`` at a real path boundary (so a ``server.py.bak`` lookalike
    stays ``foreign``) **and** whose PID owns the listener on ``live_port``.

    ``listener_pids`` are the PIDs that own the ``Listen`` socket on
    ``live_port`` (``None`` or an empty set means ownership could not be
    established). A process that merely carries the repository path in its
    command line is a lookalike or a leftover, never a live instance; without
    the ownership gate a stale lane-root ``server.pid`` would silently skip all
    isolation tests forever.
    """
    if not exists:
        return "absent"
    if not 0 < int(live_port) < 65536:
        raise ValueError(f"live_port must be a TCP port, got {live_port!r}")
    if identity is None:
        return "foreign"
    if not identity.name or not identity.name.lower().startswith("py"):
        return "foreign"
    command_line = (identity.command_line or "").replace("/", "\\").strip()
    if not command_line:
        return "foreign"
    expected = str(Path(repo_root) / "server.py").replace("/", "\\")
    # Same anchoring as the lifecycle scripts: a boundary before the path
    # (start, whitespace, quote, opening paren) and one after it (end,
    # whitespace, quote, closing paren), so server.py.bak is not server.py.
    separator = r"(?:^|[\s\"'(])"
    end_boundary = r"(?=$|[\s\"')])"
    pattern = re.compile(separator + re.escape(expected) + end_boundary, re.IGNORECASE)
    if not pattern.search(command_line):
        return "foreign"
    owners = {int(pid) for pid in (listener_pids or ())}
    if identity.pid is None or int(identity.pid) not in owners:
        return "foreign"
    return "live"


def _lane_pid_file_verdict() -> str:
    """Classify the repository-root ``server.pid`` of this checkout.

    The single seam the ``isolation`` fixture and the lane-PID precondition
    read, so tests can inject a verdict without touching the real file. The
    listener ownership of the live port is resolved through the same
    ``Get-NetTCPConnection`` primitive the lifecycle scripts use.
    """
    if not LANE_PID_FILE.exists():
        return classify_lane_pid_file(exists=False, identity=None, repo_root=LANE_ROOT)
    pid = _lane_pid_file_pid()
    identity: Optional[ProcessIdentity] = None
    if pid is not None:
        resolved = _process_identity(pid)
        if resolved is not None:
            identity = ProcessIdentity(name=resolved[0], command_line=resolved[1], pid=pid)
    return classify_lane_pid_file(
        exists=True,
        identity=identity,
        repo_root=LANE_ROOT,
        listener_pids=_owning_pids(LIVE_PORT),
        live_port=LIVE_PORT,
    )


LIVE_LANE_SKIP_MESSAGE = (
    "lane-root server.pid belongs to the running live proxy on 11435; "
    "instance-bound isolation tests run in a disposable lane"
)


def _require_lane_pid_file_is_free() -> None:
    """Precondition of the lane-root PID test: only an absent file is writable.

    SUI-01 (R1.1/R1.2): a ``live`` verdict is a legitimate running instance and
    skips the instance-bound test; a ``foreign`` entry stays a hard error because
    the test would otherwise clobber an unexplained PID file.
    """
    verdict = _lane_pid_file_verdict()
    if verdict == "live":
        pytest.skip(LIVE_LANE_SKIP_MESSAGE)
    if verdict == "foreign":
        pytest.fail("precondition: lane-root server.pid exists")


@pytest.fixture()
def isolation(request: pytest.FixtureRequest) -> Iterable[IsolationCleanup]:
    verdict = _lane_pid_file_verdict()
    if verdict == "live":
        pytest.skip(LIVE_LANE_SKIP_MESSAGE)
    if verdict == "foreign":
        pytest.fail(
            "precondition: lane-root server.pid already exists; refusing to run "
            "isolation tests where a foreign/live instance could be stopped"
        )
    # start_server.ps1 redirects the child's console output into the lane. Those
    # files are gitignored; remove only ones this test created, after the PIDs
    # are gone so no live child recreates or locks them.
    lane_artifacts = (
        LANE_ROOT / "console.log",
        LANE_ROOT / "server.log",
        LANE_ROOT / "server.err.log",
    )
    preexisting = {path for path in lane_artifacts if path.exists()}
    cleanup = IsolationCleanup()
    reporter = LanePidFileReporter()
    request.config.pluginmanager.register(reporter, "iso-lane-pid-reporter")
    try:
        yield cleanup
    finally:
        # Cleanup kills only recorded PIDs; the lane-root file is never read as a
        # source of PIDs to terminate. An unknown entry stays and is reported by
        # the reporter above only if the test already failed.
        cleanup.kill_all()
        request.config.pluginmanager.unregister(reporter)
        for path in lane_artifacts:
            if path in preexisting:
                continue
            for _ in range(20):
                if not path.exists():
                    break
                try:
                    path.unlink()
                except OSError:
                    time.sleep(0.1)


@pytest.fixture()
def env_localtest_placeholder() -> Iterable[Path]:
    """Satisfy start_test_server.ps1's current file pre-check without reading it."""
    path = LANE_ROOT / ".env.localtest"
    created = not path.exists()
    if created:
        path.write_text(
            "# placeholder written by tests/test_server_isolation.py\n",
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


class ProxyInstance:
    """One isolated proxy started through start_server.ps1."""

    def __init__(self, name: str, port: int, pid_file: Path, tmp_path: Path) -> None:
        self.name = name
        self.port = port
        self.pid_file = Path(pid_file)
        self.env = _proxy_env(tmp_path, port=port, pid_file=self.pid_file)
        self.process: Optional[subprocess.Popen[str]] = None
        self.output = ""

    def launch(self) -> None:
        self.process = subprocess.Popen(
            [*PWSH, str(START_SCRIPT)],
            cwd=str(LANE_ROOT),
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def collect(self, timeout: float = 90.0) -> int:
        assert self.process is not None
        output, _ = self.process.communicate(timeout=timeout)
        self.output = output or ""
        return int(self.process.returncode)

    def start(self) -> int:
        self.launch()
        return self.collect()


def _assert_instance_healthy(
    instance: ProxyInstance,
    isolation: IsolationCleanup,
    timeout: float = HEALTH_TIMEOUT_S,
) -> httpx.Response:
    response = _wait_http_ok(instance.port, timeout=timeout)
    isolation.record_file(instance.pid_file, timeout=2.0)
    assert response is not None, (
        f"instance {instance.name} on port {instance.port} did not answer GET /health with 200. "
        f"start_server.ps1 output: {instance.output!r}; "
        f"lane-root server.pid exists: {LANE_PID_FILE.exists()}; "
        f"instance pid file exists: {instance.pid_file.exists()}"
    )
    return response


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_two_instances_run_concurrently_with_isolated_pid_files(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    port_a = _free_port()
    port_b = _free_port((port_a,))

    instance_a = ProxyInstance("A", port_a, tmp_path / "instance-a.pid", tmp_path)
    instance_b = ProxyInstance("B", port_b, tmp_path / "instance-b.pid", tmp_path)

    # A is started first, then B is started while A is already serving: both
    # instances must be live at the same time on their own foreign ports.
    returncode_a = instance_a.start()
    _assert_instance_healthy(instance_a, isolation)

    returncode_b = instance_b.start()
    _assert_instance_healthy(instance_b, isolation)

    pid_a = _read_pid(instance_a.pid_file, timeout=2.0)
    pid_b = _read_pid(instance_b.pid_file, timeout=2.0)
    isolation.record(pid_a)
    isolation.record(pid_b)

    assert returncode_a == 0, f"start_server.ps1 for A failed: rc={returncode_a} output={instance_a.output!r}"
    assert returncode_b == 0, f"start_server.ps1 for B failed: rc={returncode_b} output={instance_b.output!r}"

    assert pid_a is not None, f"instance A did not record its PID in {instance_a.pid_file}"
    assert pid_b is not None, f"instance B did not record its PID in {instance_b.pid_file}"
    assert pid_a != pid_b, f"instances A and B share the same recorded PID ({pid_a})"

    # Concurrent liveness after both starts.
    assert _wait_http_ok(port_a, timeout=5.0) is not None, "instance A stopped answering after instance B started"
    assert _wait_http_ok(port_b, timeout=5.0) is not None, "instance B is not reachable"

    assert not LANE_PID_FILE.exists(), (
        "start_server.ps1 wrote the shared lane-root server.pid for an isolated instance; "
        "per-instance ACADEMICAI_PID_FILE must be used"
    )


def test_stopping_instance_a_keeps_b_and_removes_only_a_pid_file(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    port_a = _free_port()
    port_b = _free_port((port_a,))

    instance_a = ProxyInstance("A", port_a, tmp_path / "instance-a.pid", tmp_path)
    instance_b = ProxyInstance("B", port_b, tmp_path / "instance-b.pid", tmp_path)

    instance_a.start()
    _assert_instance_healthy(instance_a, isolation)

    instance_b.start()
    _assert_instance_healthy(instance_b, isolation)

    pid_a = _read_pid(instance_a.pid_file, timeout=2.0)
    pid_b = _read_pid(instance_b.pid_file, timeout=2.0)
    isolation.record(pid_a)
    isolation.record(pid_b)
    assert pid_a is not None and pid_b is not None
    assert pid_a != pid_b

    stop_result = _run_script(STOP_SCRIPT, instance_a.env)

    assert _wait_port_closed(port_a), (
        f"instance A on port {port_a} is still listening after stop_server.ps1; "
        f"output={stop_result.stdout!r}"
    )
    assert _wait_http_ok(port_b, timeout=10.0) is not None, (
        "stopping instance A also stopped instance B; output="
        f"{stop_result.stdout!r}"
    )
    assert not instance_a.pid_file.exists(), (
        f"stop_server.ps1 did not remove A's per-instance pid file {instance_a.pid_file}"
    )
    assert instance_b.pid_file.exists(), (
        f"stop_server.ps1 removed B's unrelated pid file {instance_b.pid_file}"
    )
    assert not LANE_PID_FILE.exists(), "stop_server.ps1 touched the shared lane-root server.pid"


def test_stop_does_not_kill_foreign_listener(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    assert not LANE_PID_FILE.exists(), (
        "precondition: lane-root server.pid exists; refusing to invoke stop_server.ps1 "
        "where it could stop an unrelated process"
    )
    port = _free_port()
    missing_pid_file = tmp_path / "never-created.pid"

    foreign = subprocess.Popen(
        [str(PYTHON), "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        cwd=str(tmp_path),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    try:
        assert _wait_http_ok(port, path="/", timeout=30.0) is not None, (
            "the foreign http.server listener did not come up"
        )
        assert foreign.poll() is None

        stop_result = _run_script(
            STOP_SCRIPT,
            _proxy_env(tmp_path, port=port, pid_file=missing_pid_file),
        )

        try:
            foreign.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass

        assert foreign.poll() is None, (
            "stop_server.ps1 killed a foreign listener that merely owned the configured port; "
            f"output={stop_result.stdout!r}"
        )
        assert _wait_http_ok(port, path="/", timeout=5.0) is not None, (
            "the foreign listener stopped answering after stop_server.ps1 ran"
        )
        assert not missing_pid_file.exists()
        assert not LANE_PID_FILE.exists()
    finally:
        if foreign.poll() is None:
            foreign.kill()
            foreign.wait(timeout=10.0)


def test_start_test_server_uses_test_runtime_pid_file(
    tmp_path: Path,
    isolation: IsolationCleanup,
    env_localtest_placeholder: Path,
) -> None:
    port = _free_port()
    expected_pid_file = TEST_RUNTIME / f"server-{port}.pid"
    assert not expected_pid_file.exists(), f"precondition: stale test pid file {expected_pid_file} exists"

    # ACADEMICAI_TEST_PORT is the advertised contract. ACADEMICAI_PROXY_PORT is a
    # second free port the current script would inherit instead; observing the
    # instance on ACADEMICAI_TEST_PORT therefore proves the test port is honoured
    # rather than flushed through, and keeps the run off the live port.
    proxy_port = _free_port((port,))
    env = _proxy_env(tmp_path, port=proxy_port, test_port=port)
    start_result = _run_script(START_TEST_SCRIPT, env, timeout=120.0)

    try:
        # Only per-instance pid files name PIDs of this test. The lane-root
        # server.pid is never read as a PID source, not even on the failure path.
        for pid_file in (expected_pid_file, TEST_RUNTIME / f"server-{proxy_port}.pid"):
            if pid_file.exists():
                isolation.record_file(pid_file, timeout=2.0)

        assert start_result.returncode == 0, (
            f"start_test_server.ps1 failed: rc={start_result.returncode} "
            f"stdout={start_result.stdout!r} stderr={start_result.stderr!r}"
        )
        assert _wait_http_ok(port, timeout=HEALTH_TIMEOUT_S) is not None, (
            f"start_test_server.ps1 instance on ACADEMICAI_TEST_PORT={port} did not answer 200 "
            f"(ACADEMICAI_PROXY_PORT={proxy_port} answered: "
            f"{_wait_http_ok(proxy_port, timeout=3.0) is not None}); "
            f"stdout={start_result.stdout!r}. The test instance must honour ACADEMICAI_TEST_PORT."
        )

        assert expected_pid_file.exists(), (
            f"start_test_server.ps1 did not create {expected_pid_file}; the test instance must honour "
            f"ACADEMICAI_TEST_PORT and use its own .test-runtime pid file. "
            f"lane-root server.pid exists: {LANE_PID_FILE.exists()}"
        )
        assert not LANE_PID_FILE.exists(), (
            "start_test_server.ps1 wrote the lane-root server.pid; the test instance must not "
            "touch the live PID file"
        )
        pid = _read_pid(expected_pid_file, timeout=2.0)
        assert pid is not None, f"test pid file {expected_pid_file} does not contain a PID"
        isolation.record(pid)

        stop_result = _run_script(
            STOP_SCRIPT,
            _proxy_env(tmp_path, port=port, pid_file=expected_pid_file),
        )

        assert _wait_port_closed(port), (
            f"scoped stop_server.ps1 did not stop the test instance on port {port}; "
            f"output={stop_result.stdout!r}"
        )
        assert not expected_pid_file.exists(), (
            "scoped stop_server.ps1 did not remove its own .test-runtime pid file"
        )
        assert not LANE_PID_FILE.exists(), "scoped stop_server.ps1 touched the lane-root server.pid"
    finally:
        # Failure-path leak guard: the two ports this test chose are the only
        # additional PID source. A lane-root server.pid entry is still ignored.
        for owner in _owning_pids(port) | _owning_pids(proxy_port):
            isolation.record(owner)


# ---------------------------------------------------------------------------
# Fix-round regressions (review findings MAJOR 1/2, MINOR 3/4/5/6)
# ---------------------------------------------------------------------------


def _unresolvable_pid() -> Optional[int]:
    """Return a live PID whose command line cannot be resolved (Windows PID 4)."""
    if os.name != "nt":
        return None
    command = (
        "(Get-CimInstance Win32_Process -Filter 'ProcessId = 4' "
        "-ErrorAction SilentlyContinue).CommandLine"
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
    if completed.returncode == 0 and not (completed.stdout or "").strip():
        return 4
    return None


def test_unresolvable_command_line_is_not_already_running(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MAJOR 1: a live PID with a null command line must not count as ours."""
    unresolvable = _unresolvable_pid()
    if unresolvable is None:
        pytest.skip("no live PID with an unresolvable command line on this host")

    port = _free_port()
    pid_file = tmp_path / "instance-unresolvable.pid"
    _write_pid_file(pid_file, unresolvable)
    instance = ProxyInstance("unresolvable", port, pid_file, tmp_path)

    try:
        start_result = instance.start()
        assert start_result == 0, (
            f"start_server.ps1 refused to start over an unresolvable PID {unresolvable} "
            f"(treated as already running): rc={start_result} output={instance.output!r}"
        )
        assert "laeuft bereits" not in instance.output.lower(), (
            f"start_server.ps1 reported the instance as already running for a null command line: "
            f"{instance.output!r}"
        )
        _assert_instance_healthy(instance, isolation)
        recorded = _read_pid(pid_file, timeout=2.0)
        assert recorded is not None and recorded != unresolvable, (
            f"pid file {pid_file} was not replaced; it still holds the unresolvable PID {unresolvable}"
        )
    finally:
        isolation.record_file(pid_file, timeout=0.5)


def test_stop_does_not_kill_other_instance_listening_on_its_own_port(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MAJOR 2: instance A's pid file naming B's server PID must not stop B."""
    port_a = _free_port()
    port_b = _free_port((port_a,))

    pid_file_a = tmp_path / "instance-a" / "server.pid"
    pid_file_a.parent.mkdir(parents=True, exist_ok=True)
    instance_b = ProxyInstance("B", port_b, tmp_path / "instance-b.pid", tmp_path)

    try:
        returncode_b = instance_b.start()
        assert returncode_b == 0, f"start_server.ps1 for B failed: rc={returncode_b} output={instance_b.output!r}"
        _assert_instance_healthy(instance_b, isolation)

        pid_b = _read_pid(instance_b.pid_file, timeout=2.0)
        isolation.record(pid_b)
        assert pid_b is not None, "instance B did not record its PID"
        assert pid_b in _owning_pids(port_b), (
            f"precondition: recorded PID {pid_b} does not own the listener on B's port {port_b}"
        )

        # A's pid file names B's live repository server process.
        _write_pid_file(pid_file_a, pid_b)

        stop_result = _run_script(
            STOP_SCRIPT,
            _proxy_env(tmp_path, port=port_a, pid_file=pid_file_a),
        )

        assert _wait_http_ok(port_b, timeout=10.0) is not None, (
            "stop_server.ps1 stopped instance B although B only listens on its own port "
            f"{port_b} and A's port is {port_a}; output={stop_result.stdout!r}"
        )
        assert pid_b in _owning_pids(port_b), (
            f"instance B (PID {pid_b}) is no longer the owner of its listener on port {port_b}"
        )
        assert pid_file_a.exists(), (
            f"stop_server.ps1 removed {pid_file_a} although it refused/failed to stop PID {pid_b}"
        )
        assert _read_pid(pid_file_a) == pid_b, f"stop_server.ps1 rewrote {pid_file_a}"
    finally:
        isolation.record_file(instance_b.pid_file, timeout=0.5)


def test_stop_keeps_pid_file_of_non_server_process(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MINOR 3: a refused stop must leave the foreign pid file untouched."""
    port = _free_port()
    pid_file = tmp_path / "foreign.pid"

    foreign: Optional[subprocess.Popen[str]] = None
    owner_pids: set[int] = set()
    try:
        foreign = _start_server_python(port, tmp_path)
        assert foreign is not None, "the foreign python listener did not come up"
        owner_pids = _owning_pids(port)
        assert owner_pids, f"could not determine the owner of foreign listener on port {port}"

        foreign_pid = sorted(owner_pids)[0]
        isolation.record(foreign_pid)
        _write_pid_file(pid_file, foreign_pid)

        stop_result = _run_script(
            STOP_SCRIPT,
            _proxy_env(tmp_path, port=port, pid_file=pid_file),
        )

        assert pid_file.exists(), (
            f"stop_server.ps1 removed {pid_file} even though it refused to stop foreign PID {foreign_pid}; "
            f"output={stop_result.stdout!r}"
        )
        assert _read_pid(pid_file) == foreign_pid, f"stop_server.ps1 rewrote {pid_file}"
        assert _wait_http_ok(port, path="/", timeout=5.0) is not None, (
            "the foreign listener was stopped although it is not a repository server"
        )
    finally:
        if pid_file.exists():
            try:
                pid_file.unlink()
            except OSError:
                pass
        _kill_pids([foreign], owner_pids)


def test_stop_refuses_foreign_listener_with_lookalike_server_py_argument(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MAJOR 2: ``<repo>\\server.py.bak`` in argv must not count as our server.

    A real foreign listener owns a free port and carries the lookalike path as an
    argument, so only the anchored path boundary decides. Loosening the regex to a
    substring match makes ``stop_server.ps1`` kill this process.
    """
    port = _free_port()
    pid_file = tmp_path / "lookalike.pid"
    lookalike = LANE_ROOT / "server.py.bak"
    assert not lookalike.exists(), f"precondition: {lookalike} exists"
    assert not LANE_PID_FILE.exists(), (
        "precondition: lane-root server.pid exists; refusing to invoke stop_server.ps1 "
        "where it could stop an unrelated process"
    )

    listener_code = (
        "import socket,time;"
        f"s=socket.socket();s.bind(('127.0.0.1',{port}));s.listen(5);time.sleep(300)"
    )
    foreign = subprocess.Popen(
        [str(PYTHON), "-c", listener_code, str(lookalike)],
        cwd=str(tmp_path),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    owner_pids: set[int] = set()
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not _port_open(port):
            assert foreign.poll() is None, f"the lookalike listener exited early (rc={foreign.returncode})"
            time.sleep(0.1)
        assert _port_open(port), f"the lookalike listener never bound port {port}"
        # ``.venv/Scripts/python.exe`` is a shim that hands the socket to a child
        # interpreter; the real listener (and the PID the scripts would inspect)
        # is the owner reported by Get-NetTCPConnection.
        owner_pids = _owning_pids(port)
        assert owner_pids, f"could not determine the owner of the lookalike listener on port {port}"
        foreign_pid = sorted(owner_pids)[0]

        _write_pid_file(pid_file, foreign_pid)

        stop_result = _run_script(
            STOP_SCRIPT,
            _proxy_env(tmp_path, port=port, pid_file=pid_file),
        )
        combined = f"{stop_result.stdout}\n{stop_result.stderr}"
        lower = combined.lower()

        try:
            foreign.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass

        assert foreign.poll() is None, (
            f"stop_server.ps1 killed the listener shim {foreign.pid} although its command line only "
            f"contains the lookalike path {lookalike}; output={combined!r}"
        )
        assert foreign_pid in _owning_pids(port), (
            f"stop_server.ps1 killed the lookalike listener PID {foreign_pid}, whose command line "
            f"only contains {lookalike} instead of {LANE_ROOT / 'server.py'}; output={combined!r}"
        )
        assert "keinem server.py" in lower, (
            f"stop_server.ps1 did not report the lookalike process as not being a repository "
            f"server: output={combined!r}"
        )
        assert "es wird kein prozess beendet" in lower, (
            f"stop_server.ps1 did not state that it stops nothing: output={combined!r}"
        )
        assert pid_file.exists(), (
            f"stop_server.ps1 removed {pid_file} although it refused to stop PID {foreign_pid}"
        )
        assert _read_pid(pid_file) == foreign_pid, f"stop_server.ps1 rewrote {pid_file}"
        assert _port_open(port), f"the lookalike listener on port {port} stopped listening"
    finally:
        _kill_pids([foreign], owner_pids)


def test_start_replaces_pid_file_of_other_instance_and_serves_own_port(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MINOR 3: an own pid file naming *another* instance must not block the start."""
    port_a = _free_port()
    port_b = _free_port((port_a,))

    pid_file_a = tmp_path / "instance-a.pid"
    instance_a = ProxyInstance("A", port_a, pid_file_a, tmp_path)
    instance_b = ProxyInstance("B", port_b, tmp_path / "instance-b.pid", tmp_path)

    try:
        returncode_b = instance_b.start()
        assert returncode_b == 0, f"start_server.ps1 for B failed: rc={returncode_b} output={instance_b.output!r}"
        _assert_instance_healthy(instance_b, isolation)
        pid_b = _read_pid(instance_b.pid_file, timeout=2.0)
        isolation.record(pid_b)
        assert pid_b is not None, "instance B did not record its PID"
        assert pid_b in _owning_pids(port_b), (
            f"precondition: recorded PID {pid_b} does not own the listener on B's port {port_b}"
        )

        # A's own pid file names B, a live repository server on a different port.
        _write_pid_file(pid_file_a, pid_b)

        returncode_a = instance_a.start()
        assert returncode_a == 0, (
            f"start_server.ps1 for A refused to start with B's PID {pid_b} in A's pid file: "
            f"rc={returncode_a} output={instance_a.output!r}"
        )
        assert "laeuft bereits" not in instance_a.output.lower(), (
            f"start_server.ps1 reported A as already running because its pid file named B "
            f"(PID {pid_b}, port {port_b}): output={instance_a.output!r}"
        )
        _assert_instance_healthy(instance_a, isolation)

        pid_a = _read_pid(pid_file_a, timeout=2.0)
        isolation.record(pid_a)
        assert pid_a is not None, f"A's pid file {pid_file_a} does not contain a PID after start"
        assert pid_a != pid_b, (
            f"A's pid file still names B's PID {pid_b}; the start did not record its own instance"
        )

        assert _wait_http_ok(port_a, timeout=5.0) is not None, "instance A is not reachable on its own port"
        assert _wait_http_ok(port_b, timeout=5.0) is not None, (
            "starting A disturbed instance B"
        )
        assert LANE_PID_FILE.exists() is False, (
            "start_server.ps1 wrote the lane-root server.pid while starting an isolated instance"
        )
    finally:
        isolation.record_file(instance_a.pid_file, timeout=0.5)
        isolation.record_file(instance_b.pid_file, timeout=0.5)


def test_invalid_proxy_port_fails_closed(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MINOR 4: an invalid ACADEMICAI_PROXY_PORT must exit 1, never fall back."""
    live_owners = _owning_pids(LIVE_PORT)
    if not live_owners:
        pytest.skip("live port 11435 has no listener; the pre-fix fallback could bind it during a red run")

    pid_file = tmp_path / "invalid-port.pid"

    for invalid in ("notaport", "0", "65536", "70000", "-7"):
        env = _proxy_env(tmp_path, port=0, pid_file=pid_file)
        env["ACADEMICAI_PROXY_PORT"] = invalid
        result = _run_script(START_SCRIPT, env)
        combined = f"{result.stdout}\n{result.stderr}"
        assert result.returncode != 0, (
            f"start_server.ps1 accepted ACADEMICAI_PROXY_PORT={invalid!r}: "
            f"rc={result.returncode} output={combined!r}"
        )
        # The script's own rejection wording, independent of whether 11435 is
        # occupied: rejection must be explicit, not a downstream bind failure.
        assert "Ungueltiger ACADEMICAI_PROXY_PORT" in combined, (
            f"start_server.ps1 did not reject ACADEMICAI_PROXY_PORT={invalid!r} with its own "
            f"validation wording: output={combined!r}"
        )
        assert "1-65535" in combined, (
            f"start_server.ps1 did not state the accepted port range 1-65535 for "
            f"ACADEMICAI_PROXY_PORT={invalid!r}: output={combined!r}"
        )
        # The pre-fix behaviour silently used the live port and only failed because
        # 11435 was occupied. Neither the fallback message nor the live port may appear.
        assert "Verwende Default-Port" not in combined, (
            f"start_server.ps1 fell back to a default port for ACADEMICAI_PROXY_PORT={invalid!r}: "
            f"output={combined!r}"
        )
        assert str(LIVE_PORT) not in combined, (
            f"start_server.ps1 fell back to the live port {LIVE_PORT} for the invalid value {invalid!r}: "
            f"output={combined!r}"
        )
        assert not pid_file.exists(), (
            f"start_server.ps1 wrote {pid_file} for the invalid port {invalid!r}"
        )
        assert not LANE_PID_FILE.exists(), (
            f"start_server.ps1 wrote the lane-root server.pid for the invalid port {invalid!r}"
        )

    stop_env = {key: value for key, value in _clean_env().items()}
    stop_env["ACADEMICAI_PROXY_PORT"] = "notaport"
    stop_result = _run_script(STOP_SCRIPT, stop_env)
    assert stop_result.returncode != 0, (
        f"stop_server.ps1 accepted ACADEMICAI_PROXY_PORT='notaport': rc={stop_result.returncode} "
        f"output={stop_result.stdout!r}"
    )


def test_invalid_test_port_fails_closed(
    tmp_path: Path,
    isolation: IsolationCleanup,
    env_localtest_placeholder: Path,
) -> None:
    """MAJOR 1: a bad ACADEMICAI_TEST_PORT (incl. the live port) must be rejected.

    The assertions are on the script's own rejection wording, so they hold
    regardless of whether anything listens on ``11435``: the live port is never
    bound by this test, only named as a value the script must refuse.
    """
    baseline = set(TEST_RUNTIME.glob("server-*.pid")) if TEST_RUNTIME.exists() else set()
    free_proxy_port = _free_port()
    live_pid_file = TEST_RUNTIME / f"server-{LIVE_PORT}.pid"
    assert not live_pid_file.exists(), f"precondition: stale test pid file {live_pid_file} exists"
    try:
        for invalid in ("notaport", "0", "65536", "70000", "-7", str(LIVE_PORT)):
            env = _proxy_env(tmp_path, port=free_proxy_port, test_port=0)
            env["ACADEMICAI_TEST_PORT"] = invalid
            result = _run_script(START_TEST_SCRIPT, env, timeout=120.0)
            combined = f"{result.stdout}\n{result.stderr}"
            lower = combined.lower()

            assert result.returncode != 0, (
                f"start_test_server.ps1 accepted ACADEMICAI_TEST_PORT={invalid!r}: "
                f"rc={result.returncode} output={combined!r}"
            )
            # No fallback may reach the start path at all: neither the success
            # banner nor the "port already in use" message may appear. The latter
            # is exactly what a fallback to the occupied live port would print.
            assert "starte academicai proxy" not in lower, (
                f"start_test_server.ps1 entered the start path for ACADEMICAI_TEST_PORT={invalid!r}: "
                f"output={combined!r}"
            )
            assert "bereits belegt" not in lower, (
                f"start_test_server.ps1 fell back to an occupied default port for "
                f"ACADEMICAI_TEST_PORT={invalid!r}: output={combined!r}"
            )

            if invalid == str(LIVE_PORT):
                # The live port is rejected explicitly, independent of who owns it.
                assert "live-port" in lower, (
                    f"start_test_server.ps1 did not name the live port as the reason for rejecting "
                    f"ACADEMICAI_TEST_PORT={LIVE_PORT}: output={combined!r}"
                )
                assert "gesperrt" in lower, (
                    f"start_test_server.ps1 did not report the live port as blocked for "
                    f"ACADEMICAI_TEST_PORT={LIVE_PORT}: output={combined!r}"
                )
            else:
                assert "ungueltiger academicai_test_port" in lower, (
                    f"start_test_server.ps1 did not reject ACADEMICAI_TEST_PORT={invalid!r} as invalid: "
                    f"output={combined!r}"
                )
                assert "1-65535" in combined, (
                    f"start_test_server.ps1 did not state the accepted port range for "
                    f"ACADEMICAI_TEST_PORT={invalid!r}: output={combined!r}"
                )
            assert str(LIVE_PORT) not in combined or invalid == str(LIVE_PORT), (
                f"start_test_server.ps1 mentioned the live port {LIVE_PORT} for the invalid value "
                f"{invalid!r}: output={combined!r}"
            )

            assert not live_pid_file.exists(), (
                f"start_test_server.ps1 wrote {live_pid_file} for ACADEMICAI_TEST_PORT={invalid!r}"
            )
            assert not (TEST_RUNTIME / f"server-{free_proxy_port}.pid").exists(), (
                f"start_test_server.ps1 honoured ACADEMICAI_PROXY_PORT={free_proxy_port} although "
                f"ACADEMICAI_TEST_PORT={invalid!r} is invalid: output={combined!r}"
            )
            assert not LANE_PID_FILE.exists(), (
                f"start_test_server.ps1 wrote the lane-root server.pid for TEST_PORT={invalid!r}"
            )
            # A pre-fix fallback to 11436 leaves a real instance behind; reap only
            # PID files this test created so the next iteration stays meaningful.
            _reap_new_test_runtime(baseline, isolation)
    finally:
        _reap_new_test_runtime(baseline, isolation)


def _reap_new_test_runtime(baseline: set[Path], isolation: IsolationCleanup) -> None:
    if not TEST_RUNTIME.exists():
        return
    for pid_file in TEST_RUNTIME.glob("server-*.pid"):
        if pid_file in baseline:
            continue
        pid = _read_pid(pid_file, timeout=1.0)
        isolation.record(pid)
        if pid is not None:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
        try:
            pid_file.unlink()
        except OSError:
            pass


def test_lifecycle_scripts_default_to_live_port_and_lane_pid_file() -> None:
    """MINOR 4/5: static defaults must stay 11435/server.pid when unset."""
    start_text = START_SCRIPT.read_text(encoding="utf-8")
    stop_text = STOP_SCRIPT.read_text(encoding="utf-8")

    for name, text in (("start_server.ps1", start_text), ("stop_server.ps1", stop_text)):
        assert re.search(r"\$port\s*=\s*11435\b", text), (
            f"{name} no longer defaults ACADEMICAI_PROXY_PORT to 11435"
        )
        assert re.search(r'Join-Path\s+\$repoRoot\s+"server\.pid"', text), (
            f"{name} no longer defaults ACADEMICAI_PID_FILE to server.pid in the repo root"
        )

    assert re.search(r"\$testPort\s*=\s*11436\b", START_TEST_SCRIPT.read_text(encoding="utf-8")), (
        "start_test_server.ps1 no longer defaults ACADEMICAI_TEST_PORT to 11436"
    )


def test_start_fails_without_a_listener_owned_by_server_py(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MINOR 5: a start that never binds must not report success."""
    port = _free_port()
    pid_file = tmp_path / "never-binds.pid"

    env = _proxy_env(tmp_path, port=port, pid_file=pid_file)
    # A structurally broken key makes server.py exit during config validation,
    # so nothing can bind the port and no repository server process exists.
    env["ACADEMICAI_PROXY_API_KEY"] = "changeme"

    result = _run_script(START_SCRIPT, env, timeout=120.0)

    try:
        assert result.returncode != 0, (
            f"start_server.ps1 reported success although no server.py ever bound port {port}: "
            f"rc={result.returncode} output={result.stdout!r}"
        )
        assert not pid_file.exists(), (
            f"start_server.ps1 wrote {pid_file} although no listener was established"
        )
    finally:
        if pid_file.exists():
            isolation.record_file(pid_file, timeout=0.5)


def test_start_ignores_command_line_suffix_after_server_py(
    tmp_path: Path,
    isolation: IsolationCleanup,
) -> None:
    """MINOR 6: ``<repo>\\server.py.bak`` must not match the repo's ``server.py``.

    The lookalike is a real listener that owns the test port, so the
    port-ownership gate alone would already reject it. Writing its owner PID into
    A's own pid file forces the command-line decision first: only the anchored
    path boundary keeps ``start_server.ps1`` from reporting "laeuft bereits" and
    returning 0. With a loosened (substring) match the start would instead
    succeed and this test fails.
    """
    port = _free_port()
    pid_file = tmp_path / "instance-suffix.pid"
    lookalike = LANE_ROOT / "server.py.bak"
    assert not lookalike.exists(), f"precondition: {lookalike} exists"
    assert not LANE_PID_FILE.exists(), "precondition: lane-root server.pid exists"

    listener_code = (
        "import socket,time;"
        f"s=socket.socket();s.bind(('127.0.0.1',{port}));s.listen(5);time.sleep(300)"
    )
    foreign = subprocess.Popen(
        [str(PYTHON), "-c", listener_code, str(lookalike)],
        cwd=str(tmp_path),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    owner_pids: set[int] = set()
    instance = ProxyInstance("suffix", port, pid_file, tmp_path)
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not _port_open(port):
            assert foreign.poll() is None, f"the lookalike listener exited early (rc={foreign.returncode})"
            time.sleep(0.1)
        assert _port_open(port), f"the lookalike listener never bound port {port}"
        # The venv python may hand the socket to a child interpreter; the real
        # owner reported by Get-NetTCPConnection is what the scripts inspect.
        owner_pids = _owning_pids(port)
        assert owner_pids, f"could not determine the owner of the lookalike listener on port {port}"
        foreign_pid = sorted(owner_pids)[0]

        identity = _process_identity(foreign_pid)
        assert identity is not None, (
            f"precondition: the lookalike listener PID {foreign_pid} has no resolvable identity; "
            "start_server.ps1 could not compare its command line"
        )
        name, command_line = identity
        assert name.lower().startswith("py"), (
            f"precondition: the lookalike listener PID {foreign_pid} runs as {name!r}, so "
            "start_server.ps1 rejects it before the path check and this test proves nothing"
        )
        assert str(lookalike) in command_line, (
            f"precondition: the lookalike listener PID {foreign_pid} has no {lookalike} in its "
            f"command line: {command_line!r}"
        )

        _write_pid_file(pid_file, foreign_pid)

        start_result = instance.start()
        lower = instance.output.lower()

        assert "laeuft bereits" not in lower, (
            f"start_server.ps1 matched the lookalike command line {lookalike} as the repository "
            f"server and reported A as already running: rc={start_result} output={instance.output!r}"
        )
        assert "keinem server.py" in lower, (
            f"start_server.ps1 did not classify the lookalike PID {foreign_pid} as not being a "
            f"repository server: rc={start_result} output={instance.output!r}"
        )
        assert start_result == 1, (
            f"start_server.ps1 did not fail closed with rc=1 although the foreign lookalike "
            f"listener owns port {port}: rc={start_result} output={instance.output!r}"
        )
        assert "bereits belegt" in lower, (
            f"start_server.ps1 did not report port {port} as already in use: "
            f"output={instance.output!r}"
        )
        assert foreign.poll() is None, "start_server.ps1 killed the lookalike listener shim"
        assert foreign_pid in _owning_pids(port), (
            f"the lookalike listener PID {foreign_pid} no longer owns port {port}"
        )
        assert _port_open(port), f"the lookalike listener on port {port} stopped listening"
    finally:
        _kill_pids([foreign], owner_pids)


def test_stop_removes_pid_file_only_after_rechecking_its_content() -> None:
    """MINOR 3: removal must be guarded by re-reading the stopped PID."""
    stop_text = STOP_SCRIPT.read_text(encoding="utf-8")
    removal_index = stop_text.find("Remove-Item -LiteralPath $pidFile")
    assert removal_index >= 0, "stop_server.ps1 no longer removes the pid file at all"

    before_removal = stop_text[:removal_index]
    assert "$currentRaw" in before_removal, (
        "stop_server.ps1 removes the pid file without re-reading it after the kill"
    )
    assert re.search(r"\$currentRaw[^\n]*\$targetPid|\[int\]\$currentRaw\s*-eq\s*\$targetPid", before_removal), (
        "stop_server.ps1 does not compare the re-read pid file content with the stopped PID"
    )


def test_test_runtime_directory_is_gitignored() -> None:
    """The runtime directory of isolated test instances stays out of git."""
    probe = TEST_RUNTIME / "server-1.pid"
    completed = subprocess.run(
        ["git", "check-ignore", "--quiet", str(probe)],
        cwd=str(LANE_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, (
        f"{probe} is not gitignored (git check-ignore rc={completed.returncode}); "
        f"stdout={completed.stdout!r} stderr={completed.stderr!r}"
    )


def test_unknown_lane_pid_file_entry_is_left_untouched() -> None:
    """MINOR 4: cleanup must not treat an unrecorded lane-root PID as its own."""
    _require_lane_pid_file_is_free()
    port = _free_port()
    # A live listener the cleanup bookkeeping never recorded. Writing its PID into
    # the lane-root file must not make cleanup kill it or delete the file.
    stranger = subprocess.Popen(
        [str(PYTHON), "-m", "http.server", str(port), "--bind", "127.0.0.1"],
        cwd=str(LANE_ROOT),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    owner_pids: set[int] = set()
    cleanup = IsolationCleanup()
    try:
        assert _wait_http_ok(port, path="/", timeout=30.0) is not None, "the stranger listener did not come up"
        owner_pids = _owning_pids(port)
        assert owner_pids, f"could not determine the owner of the stranger listener on port {port}"
        LANE_PID_FILE.write_text(f"{stranger.pid}\n", encoding="utf-8")

        cleanup.kill_all()

        try:
            stranger.wait(timeout=1.5)
        except subprocess.TimeoutExpired:
            pass
        assert stranger.poll() is None, (
            f"cleanup killed PID {stranger.pid} only because the lane-root server.pid named it, "
            "although no test recorded that PID"
        )
        assert owner_pids <= _owning_pids(port), (
            f"cleanup killed the unrecorded listener {sorted(owner_pids)} on port {port}"
        )
        assert LANE_PID_FILE.exists(), (
            "cleanup removed the lane-root server.pid although its PID was never recorded by a test"
        )
        assert _lane_pid_file_pid() == stranger.pid, "cleanup rewrote the unowned lane-root server.pid"
    finally:
        try:
            LANE_PID_FILE.unlink()
        except OSError:
            pass
        _kill_pids([stranger], owner_pids)


# ---------------------------------------------------------------------------
# Fix-round regressions (ISO-FINAL): start-timeout tree teardown and the
# documented e2e base-URL conflict behaviour
# ---------------------------------------------------------------------------

DOCS_MAP = LANE_ROOT / "docs" / "system-map"
PROCESSES_DOC = DOCS_MAP / "processes.md"
EFFECTS_DOC = DOCS_MAP / "effects.md"
README_DOC = LANE_ROOT / "README.md"

TREE_KILL_HELPER = "Stop-StartAttemptProcessTree"
TREE_KILL_CALL = "Stop-StartAttemptProcessTree -RootProcessId $result.ProcessId"
WRAPPER_ONLY_KILL = "Stop-Process -Id $result.ProcessId"

# The two failure branches of start_server.ps1 after a successful WMI create:
# a listener owned by something else, and no listener at all after the timeout.
BRANCH_FOREIGN_LISTENER = "die kein server.py dieses Repositorys ist"
BRANCH_NO_LISTENER = "kein server.py-Prozess dieses Repositorys besitzt den Listener"

_PS_FUNCTION = re.compile(r"(?i)^\s*function\s+[\w-]+")


def _brace_delta(line: str) -> int:
    """Return the net brace count of one PowerShell line, ignoring strings/comments."""
    depth = 0
    quote = ""
    index = 0
    while index < len(line):
        char = line[index]
        if quote:
            if char == "`":  # backtick escape inside a double-quoted string
                index += 1
            elif char == quote:
                quote = ""
        elif char in ("'", '"'):
            quote = char
        elif char == "#":  # inline comment runs to the end of the line
            break
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        index += 1
    return depth


def _brace_block(lines: list[str], start: int) -> list[str]:
    """Return the lines of the brace block opened on ``lines[start]``."""
    body: list[str] = []
    depth = 0
    opened = False
    for index in range(start, len(lines)):
        line = lines[index]
        body.append(line)
        delta = _brace_delta(line)
        depth += delta
        if delta > 0:
            opened = True
        if opened and depth <= 0:
            return body
    return body


def _ps_function_body(text: str, name: str) -> str:
    """Return the source of the PowerShell ``function <name>`` brace block."""
    pattern = re.compile(rf"(?i)^\s*function\s+{re.escape(name)}\b")
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if pattern.match(line):
            return "\n".join(_brace_block(lines, index))
    return ""


def _lines_after(text: str, marker: str, window: int = 8) -> str:
    """Return the ``window`` lines that follow the first line holding ``marker``."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        if marker in line:
            return "\n".join(lines[index : index + window])
    return ""


def _start_text() -> str:
    assert START_SCRIPT.is_file(), f"{START_SCRIPT} does not exist"
    return START_SCRIPT.read_text(encoding="utf-8")


def _doc(path: Path) -> str:
    assert path.is_file(), f"{path} does not exist"
    return path.read_text(encoding="utf-8")


def test_start_failure_branches_tear_down_the_whole_process_tree() -> None:
    """ISO-FINAL: both failed-start branches must kill the tree, not the wrapper.

    Reverting to a wrapper-only ``Stop-Process -Id $result.ProcessId`` leaves the
    python child alive; it can bind the port later and leave a PID file without a
    listener. Each branch message must therefore be followed by the tree kill.
    """
    text = _start_text()

    for branch in (BRANCH_FOREIGN_LISTENER, BRANCH_NO_LISTENER):
        assert branch in text, (
            f"start_server.ps1 no longer reports the failed-start branch {branch!r}; "
            "the tree teardown of that branch cannot be pinned"
        )
        after = _lines_after(text, branch)
        assert TREE_KILL_CALL in after, (
            f"the start_server.ps1 failure branch {branch!r} does not call "
            f"{TREE_KILL_HELPER}; a failed start would leave the wrapper's python child "
            f"running:\n{after}"
        )

    call_sites = text.count(TREE_KILL_CALL)
    assert call_sites >= 2, (
        f"start_server.ps1 has {call_sites} tree-kill call site(s) for $result.ProcessId; "
        "both failure branches (foreign listener and no listener after the timeout) "
        "must tear down the process tree"
    )

    assert WRAPPER_ONLY_KILL not in text, (
        f"start_server.ps1 still contains a wrapper-only kill ({WRAPPER_ONLY_KILL}); "
        "that leaves the python child of the start attempt alive"
    )


def test_start_attempt_tree_kill_helper_uses_taskkill_with_tree_flag() -> None:
    """ISO-FINAL: the helper exists and really kills with ``taskkill ... /T``."""
    text = _start_text()
    body = _ps_function_body(text, TREE_KILL_HELPER)

    # Anti-vacuity: prove the extraction captured this helper and not the whole
    # file or an empty string.
    assert body, f"could not extract the body of the PowerShell function {TREE_KILL_HELPER}"
    assert body.splitlines()[0].lower().lstrip().startswith("function"), (
        f"the extracted block does not start at a function definition: {body.splitlines()[:1]!r}"
    )
    assert "param(" in body, f"{TREE_KILL_HELPER} body has no param block: {body!r}"
    assert "$RootProcessId" in body, f"{TREE_KILL_HELPER} body does not use $RootProcessId: {body!r}"
    assert "$port = 11435" not in body, (
        f"the extraction of {TREE_KILL_HELPER} ran past the function into the script body"
    )

    assert "taskkill" in body, (
        f"{TREE_KILL_HELPER} no longer invokes taskkill; only a shell-level kill would remain"
    )
    assert re.search(r"['\"]/T['\"]", body), (
        f"{TREE_KILL_HELPER} passes no quoted /T argument to taskkill, so it kills only the "
        f"wrapper instead of the process tree:\n{body}"
    )
    # The taskkill branch must really execute: a constant or inverted availability
    # check would keep the text while silently degrading to the wrapper-only kill.
    assert re.search(r"\$hasTaskkill\s*=\s*Test-Path\s+-LiteralPath\s+\$taskkill", body), (
        f"{TREE_KILL_HELPER} no longer derives its taskkill availability from the taskkill "
        f"executable; a constant would disable the tree kill:\n{body}"
    )
    # The resolved binary must be the real taskkill, not an arbitrary path.
    assert re.search(r'Join-Path\s+\$env:SystemRoot\s+"System32\\taskkill\.exe"', body), (
        f"{TREE_KILL_HELPER} no longer resolves System32\\taskkill.exe; a wrong path makes "
        f"the tree kill a silent no-op:\n{body}"
    )
    assert re.search(r"if\s*\(\s*\$hasTaskkill\s*\)", body), (
        f"{TREE_KILL_HELPER} does not guard the taskkill call with $hasTaskkill:\n{body}"
    )
    assert re.search(r"Start-Process\s+-FilePath\s+\$taskkill[^\n]*'/T'", body), (
        f"{TREE_KILL_HELPER} has no Start-Process taskkill invocation carrying '/T':\n{body}"
    )

    # The helper's own Stop-Process is a fallback, not the primary kill.
    assert re.search(r"Stop-Process\s+-Id\s+\$target", body), (
        f"{TREE_KILL_HELPER} lost its per-target Stop-Process fallback:\n{body}"
    )

    # All Stop-Process usage of start_server.ps1 lives inside the helper: a kill
    # added to a failure branch would show up here.
    assert text.count("Stop-Process") == body.count("Stop-Process"), (
        "start_server.ps1 uses Stop-Process outside "
        f"{TREE_KILL_HELPER}; failed-start teardown must go through the tree kill"
    )


def test_processes_doc_documents_the_base_url_abort() -> None:
    """ISO-FINAL: processes.md must document the abort, not a silent default."""
    text = _doc(PROCESSES_DOC)
    lowered = text.lower()

    assert "falls nicht vorbelegt" not in lowered, (
        "docs/system-map/processes.md still claims the e2e base URL is only set if not "
        "pre-set; the runner aborts on a conflicting pre-set value instead"
    )

    base_lines = [line for line in text.splitlines() if "ACADEMICAI_TEST_BASE_URL" in line]
    assert base_lines, "docs/system-map/processes.md no longer mentions ACADEMICAI_TEST_BASE_URL"
    conflicting = [
        line
        for line in base_lines
        if ("abgebrochen" in line.lower() or re.search(r"(?i)\bbricht\b.*\bab\b", line))
    ]
    assert conflicting, (
        "docs/system-map/processes.md does not document that the e2e run aborts on a "
        f"conflicting ACADEMICAI_TEST_BASE_URL: {base_lines!r}"
    )
    assert any("11435" in line for line in conflicting), (
        "docs/system-map/processes.md does not name the live port 11435 as a conflicting "
        f"base URL: {conflicting!r}"
    )


def test_effects_doc_states_pid_file_is_written_before_bind() -> None:
    """ISO-FINAL: effects.md must name the pre-bind PID file, not deny it exists."""
    text = _doc(EFFECTS_DOC)

    assert "schreibt keine PID-Datei" not in text, (
        "docs/system-map/effects.md still claims start_server.ps1 writes no PID file at all; "
        "a failed start can leave the PID file the lifespan wrote before the bind"
    )

    pre_bind_lines = [
        line
        for line in text.splitlines()
        if "PID-Datei" in line and "Bind" in line and re.search(r"(?i)\bvor\b", line)
    ]
    assert pre_bind_lines, (
        "docs/system-map/effects.md does not state that the lifespan writes the PID file "
        "before the socket bind"
    )


def test_readme_documents_the_validated_base_url_contract() -> None:
    """ISO-FINAL: README must not claim the base URL is taken from .env.localtest unvalidated."""
    text = _doc(README_DOC)

    assert "ACADEMICAI_TEST_BASE_URL" in text, "README.md no longer mentions ACADEMICAI_TEST_BASE_URL"

    legacy_claim = re.search(
        r"ACADEMICAI_TEST_PROXY_API_KEY`\s*/\s*`ACADEMICAI_TEST_BASE_URL`\s+from\s+`?\.env\.localtest`?",
        text,
    )
    assert legacy_claim is None, (
        "README.md still claims ACADEMICAI_TEST_BASE_URL is simply taken from .env.localtest; "
        "the runner validates it before a run"
    )

    base_lines = [line for line in text.splitlines() if "ACADEMICAI_TEST_BASE_URL" in line]
    unvalidated = [
        line
        for line in base_lines
        if re.search(r"(?i)from\s+`?\.env\.localtest`?", line)
        and not re.search(r"(?i)validat|abort|pin", line)
    ]
    assert not unvalidated, (
        "README.md still claims the e2e base URL comes from .env.localtest without "
        f"validation: {unvalidated!r}"
    )
    assert any(re.search(r"(?i)validat", line) for line in base_lines), (
        "README.md does not state that ACADEMICAI_TEST_BASE_URL is validated before a run"
    )
    assert any(re.search(r"(?i)abort", line) for line in base_lines), (
        "README.md does not state that a conflicting pre-set ACADEMICAI_TEST_BASE_URL aborts"
    )


# ---------------------------------------------------------------------------
# SUI-01: a live lane-root server.pid is a legitimate instance, not a defect
# ---------------------------------------------------------------------------

MODULE = sys.modules[__name__]

OWNER_PID = 43210


def _identity(name: str, command_line: str, pid: Optional[int] = None) -> ProcessIdentity:
    return ProcessIdentity(name=name, command_line=command_line, pid=pid)


def _inject_verdict(monkeypatch: pytest.MonkeyPatch, verdict: str) -> None:
    """Drive the shared seam, so no real repo-root file is read or written."""
    monkeypatch.setattr(MODULE, "_lane_pid_file_verdict", lambda: verdict)


def test_classifier_reports_absent_without_a_pid_file() -> None:
    assert classify_lane_pid_file(exists=False, identity=None, repo_root=LANE_ROOT) == "absent"


def test_classifier_reports_foreign_when_the_pid_is_dead() -> None:
    assert classify_lane_pid_file(exists=True, identity=None, repo_root=LANE_ROOT) == "foreign"


def test_classifier_reports_foreign_for_a_non_python_process() -> None:
    identity = _identity(
        "powershell.exe",
        f'pwsh -File "{LANE_ROOT / "server.py"}"',
        OWNER_PID,
    )

    assert (
        classify_lane_pid_file(
            exists=True,
            identity=identity,
            repo_root=LANE_ROOT,
            listener_pids={OWNER_PID},
        )
        == "foreign"
    )


def test_classifier_reports_live_only_when_the_pid_owns_the_live_port() -> None:
    identity = _identity(
        "python.exe",
        f'"{PYTHON}" "{LANE_ROOT / "server.py"}"',
        OWNER_PID,
    )

    assert (
        classify_lane_pid_file(
            exists=True,
            identity=identity,
            repo_root=LANE_ROOT,
            listener_pids={OWNER_PID},
            live_port=LIVE_PORT,
        )
        == "live"
    )


def test_classifier_keeps_a_repository_server_that_does_not_own_the_live_port_foreign() -> None:
    """A stale PID that only looks like this repo's server must not skip tests."""
    identity = _identity(
        "python.exe",
        f'"{PYTHON}" "{LANE_ROOT / "server.py"}"',
        OWNER_PID,
    )

    assert (
        classify_lane_pid_file(
            exists=True,
            identity=identity,
            repo_root=LANE_ROOT,
            listener_pids={OWNER_PID + 1},
            live_port=LIVE_PORT,
        )
        == "foreign"
    )
    # Without an ownership proof (no owners resolvable) the verdict is the same.
    assert (
        classify_lane_pid_file(
            exists=True,
            identity=identity,
            repo_root=LANE_ROOT,
            listener_pids=set(),
            live_port=LIVE_PORT,
        )
        == "foreign"
    )


def test_classifier_keeps_a_server_py_bak_lookalike_foreign() -> None:
    lookalike = LANE_ROOT / "server.py.bak"
    identity = _identity(
        "python.exe",
        f'"{PYTHON}" "{lookalike}"',
        OWNER_PID,
    )

    assert (
        classify_lane_pid_file(
            exists=True,
            identity=identity,
            repo_root=LANE_ROOT,
            listener_pids={OWNER_PID},
            live_port=LIVE_PORT,
        )
        == "foreign"
    )


def test_isolation_fixture_skips_but_does_not_fail_for_a_live_lane_pid_file(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_verdict(monkeypatch, "live")

    with pytest.raises(pytest.skip.Exception) as excinfo:
        request.getfixturevalue("isolation")

    message = str(excinfo.value)
    assert "live" in message.lower(), f"the skip message does not name the live instance: {message!r}"
    assert "lane" in message.lower(), f"the skip message does not point at a lane: {message!r}"


def test_isolation_fixture_still_fails_for_a_foreign_lane_pid_file(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_verdict(monkeypatch, "foreign")

    with pytest.raises(pytest.fail.Exception):
        request.getfixturevalue("isolation")


def test_isolation_fixture_reads_the_classifier_seam() -> None:
    """The fixture must decide through the injectable seam, not a bare exists()."""
    source = inspect.getsource(MODULE.isolation)

    assert "_lane_pid_file_verdict()" in source, (
        "the isolation fixture no longer classifies the lane-root server.pid through "
        f"{_lane_pid_file_verdict.__name__}:\n{source}"
    )
    assert "if LANE_PID_FILE.exists()" not in source, (
        "the isolation fixture is back to a bare existence check, which cannot tell a live "
        f"instance from foreign garbage:\n{source}"
    )


def _static_pin_tests() -> list:
    """Static pins that must run under a live instance."""
    names = (
        "test_start_failure_branches_tear_down_the_whole_process_tree",
        "test_start_attempt_tree_kill_helper_uses_taskkill_with_tree_flag",
        "test_processes_doc_documents_the_base_url_abort",
        "test_effects_doc_states_pid_file_is_written_before_bind",
        "test_readme_documents_the_validated_base_url_contract",
        "test_lifecycle_scripts_default_to_live_port_and_lane_pid_file",
        "test_stop_removes_pid_file_only_after_rechecking_its_content",
        "test_test_runtime_directory_is_gitignored",
    )
    return [getattr(MODULE, name) for name in names]


def test_static_pins_are_not_gated_by_the_isolation_fixture() -> None:
    """R1.3: tree-kill/doc pins keep running when a live instance exists."""
    isolation_fixture = MODULE.isolation
    # pytest <9 spells the marker ``_pytestfixturefunction``, pytest 9
    # ``_fixture_function_marker``; a missing marker is itself a failure.
    marker = getattr(isolation_fixture, "_fixture_function_marker", None) or getattr(
        isolation_fixture, "_pytestfixturefunction", None
    )
    assert marker is not None, (
        "could not read the fixture marker of isolation; the autouse gate below would be vacuous"
    )
    assert not marker.autouse, (
        "the isolation fixture became autouse; it would skip the static pins as well"
    )

    for pin in _static_pin_tests():
        parameters = inspect.signature(pin).parameters
        assert "isolation" not in parameters, (
            f"{pin.__name__} depends on the isolation fixture, so a live lane-root "
            "server.pid would skip this static pin"
        )
        assert "request" not in parameters, (
            f"{pin.__name__} takes request and could pull the isolation fixture indirectly"
        )
        assert not getattr(pin, "pytestmark", ()), (
            f"{pin.__name__} is gated by a pytest marker: {pin.pytestmark!r}"
        )


def test_unknown_lane_pid_entry_skips_for_live_and_fails_for_foreign(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SUI-01: the writable-root test skips on live, but foreign stays a hard error."""
    _inject_verdict(monkeypatch, "live")
    with pytest.raises(pytest.skip.Exception) as excinfo:
        _require_lane_pid_file_is_free()
    assert "live" in str(excinfo.value).lower(), (
        f"the skip message does not name the live instance: {str(excinfo.value)!r}"
    )

    _inject_verdict(monkeypatch, "foreign")
    with pytest.raises(pytest.fail.Exception):
        _require_lane_pid_file_is_free()

    _inject_verdict(monkeypatch, "absent")
    assert _require_lane_pid_file_is_free() is None


def test_unknown_lane_pid_entry_uses_the_shared_seam() -> None:
    source = inspect.getsource(MODULE.test_unknown_lane_pid_file_entry_is_left_untouched)

    assert "_require_lane_pid_file_is_free()" in source, (
        "test_unknown_lane_pid_file_entry_is_left_untouched no longer gates on the shared "
        f"verdict helper:\n{source}"
    )
    assert "assert not LANE_PID_FILE.exists()" not in source, (
        "test_unknown_lane_pid_file_entry_is_left_untouched is back to a bare existence "
        f"check, which fails in the primary checkout:\n{source}"
    )


# ---------------------------------------------------------------------------
# SUI-FINAL-fix-001 MINOR 2: the seam itself reads the PID file and resolves the
# listener owners of 11435 (no live listener required)
# ---------------------------------------------------------------------------


def test_lane_pid_file_verdict_is_absent_for_a_missing_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(MODULE, "LANE_PID_FILE", tmp_path / "server.pid")

    assert _lane_pid_file_verdict() == "absent"


def _exited_python_pid(tmp_path: Path) -> Optional[int]:
    """Return the PID of a python that has exited and no longer resolves."""
    for _ in range(3):
        exited = subprocess.Popen(
            [str(PYTHON), "-c", "pass"],
            cwd=str(tmp_path),
            env=_clean_env(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        exited.wait(timeout=60.0)
        if _process_identity(exited.pid) is None:
            return exited.pid
    return None


def test_lane_pid_file_verdict_is_foreign_for_a_dead_pid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pid = _exited_python_pid(tmp_path)
    if pid is None:
        pytest.skip("the host recycled every exited python PID within the retry budget")

    pid_file = tmp_path / "server.pid"
    _write_pid_file(pid_file, pid)
    monkeypatch.setattr(MODULE, "LANE_PID_FILE", pid_file)

    assert _lane_pid_file_verdict() == "foreign", (
        f"a lane-root server.pid naming dead PID {pid} was not classified foreign"
    )


def test_lane_pid_file_verdict_is_foreign_for_a_repository_server_py_without_the_port(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Repo path in the command line is not enough: the PID must own 11435.

    A real python child carries ``<LANE_ROOT>/server.py`` as an argument but
    listens on no port. Without the ownership gate the seam reported ``live``
    and every instance-bound isolation test skipped forever.
    """
    server_py = str(LANE_ROOT / "server.py")
    child = subprocess.Popen(
        [str(PYTHON), "-c", "import time;time.sleep(30)", server_py],
        cwd=str(tmp_path),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    pid_file = tmp_path / "server.pid"
    try:
        deadline = time.monotonic() + 30.0
        identity: Optional[tuple[str, str]] = None
        while time.monotonic() < deadline:
            identity = _process_identity(child.pid)
            if (
                identity is not None
                and identity[0].lower().startswith("py")
                and server_py in identity[1]
            ):
                break
            assert child.poll() is None, (
                f"the decoy python {child.pid} exited early (rc={child.returncode})"
            )
            time.sleep(0.2)

        assert identity is not None, (
            f"precondition: PID {child.pid} of the decoy python is not resolvable"
        )
        name, command_line = identity
        assert name.lower().startswith("py"), (
            f"precondition: the decoy process runs as {name!r}, so the classifier "
            "would reject it before the path check"
        )
        assert server_py in command_line, (
            f"precondition: the decoy command line does not carry {server_py}: "
            f"{command_line!r}"
        )
        assert child.pid not in _owning_pids(LIVE_PORT), (
            f"precondition: the decoy PID {child.pid} owns the listener on the live "
            f"port {LIVE_PORT}"
        )

        _write_pid_file(pid_file, child.pid)
        monkeypatch.setattr(MODULE, "LANE_PID_FILE", pid_file)

        assert _lane_pid_file_verdict() == "foreign", (
            f"PID {child.pid} carries {server_py} in its command line but does not own "
            f"the listener on {LIVE_PORT}; the seam reported it as a live instance and "
            "would skip every instance-bound isolation test"
        )
    finally:
        if child.poll() is None:
            subprocess.run(
                ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )


def test_lane_pid_file_verdict_is_live_for_the_process_owning_the_listener(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """SUI-FINAL-fix-002: the positive arm must resolve the listener owner, not argv.

    A real python child binds the (monkeypatched) live port and carries
    ``<LANE_ROOT>/server.py`` in its command line, so both halves of the verdict
    are genuine: the repository path and the listen-socket ownership. The PID
    written to the pid file is the socket owner reported by
    ``Get-NetTCPConnection``; ``Popen.pid`` is only the venv launcher and owns no
    socket. Dropping ``pid=`` from ``ProcessIdentity`` or passing
    ``listener_pids=None`` makes the same input classify as ``foreign``, which
    would stop every legitimate live instance from skipping the isolation tests.
    """
    port = _free_port()
    server_py = str(LANE_ROOT / "server.py")
    listener_code = (
        "import socket,time;"
        f"s=socket.socket();s.bind(('127.0.0.1',{port}));s.listen(5);time.sleep(300)"
    )
    child = subprocess.Popen(
        [str(PYTHON), "-c", listener_code, server_py],
        cwd=str(tmp_path),
        env=_clean_env(),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    pid_file = tmp_path / "server.pid"
    owner_pids: set[int] = set()
    try:
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline and not _port_open(port):
            assert child.poll() is None, f"the live-port listener exited early (rc={child.returncode})"
            time.sleep(0.1)
        assert _port_open(port), f"the live-port listener never bound port {port}"

        # ``.venv/Scripts/python.exe`` is a launcher shim: the PID that owns the
        # socket is the child interpreter, never ``child.pid``.
        owner_pids = _owning_pids(port)
        assert owner_pids, f"could not determine the owner of the listener on port {port}"
        owner_pid = sorted(owner_pids)[0]

        identity = _process_identity(owner_pid)
        assert identity is not None, (
            f"precondition: the listener owner PID {owner_pid} is not resolvable, so the "
            "seam could not compare its command line"
        )
        name, command_line = identity
        assert name.lower().startswith("py"), (
            f"precondition: the listener owner PID {owner_pid} runs as {name!r}, so the "
            "classifier would reject it before the path check"
        )
        assert server_py in command_line, (
            f"precondition: the listener owner PID {owner_pid} does not carry {server_py} "
            f"in its command line: {command_line!r}"
        )

        _write_pid_file(pid_file, owner_pid)
        monkeypatch.setattr(MODULE, "LANE_PID_FILE", pid_file)
        monkeypatch.setattr(MODULE, "LIVE_PORT", port)

        assert _lane_pid_file_verdict() == "live", (
            f"PID {owner_pid} carries {server_py} in its command line and owns the listen "
            f"socket on port {port}, but the seam did not classify it as a live instance; "
            "the isolation tests would fail in the primary checkout instead of skipping"
        )
    finally:
        if child.poll() is None:
            subprocess.run(
                ["taskkill", "/PID", str(child.pid), "/T", "/F"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
                check=False,
            )
        _kill_pids([child], owner_pids - {child.pid})


# ---------------------------------------------------------------------------
# SUI-FINAL-fix-002 F2: the docs must not over-claim what "live" means
# ---------------------------------------------------------------------------


def _isolation_claim_line(path: Path, anchor: str) -> str:
    """Return the doc line that states the isolation precondition, or ``""``."""
    for line in _doc(path).splitlines():
        if anchor in line and ("server.pid" in line or "server.pid`" in line):
            return line
    return ""


@pytest.mark.parametrize(
    ("path", "anchor"),
    (
        (EFFECTS_DOC, "Isolationstests"),
        (PROCESSES_DOC, "Isolationstests"),
        (README_DOC, "isolation tests"),
    ),
    ids=("effects.md", "processes.md", "README.md"),
)
def test_isolation_docs_require_listener_ownership_for_live(path: Path, anchor: str) -> None:
    """A repo ``server.py`` without the socket must be foreign, never skip-worthy."""
    line = _isolation_claim_line(path, anchor)
    assert line, f"{path.name} has no isolation precondition line mentioning server.pid"
    lowered = line.lower()

    assert "11435" in line, (
        f"{path.name} does not name the live port 11435 in its isolation precondition: {line!r}"
    )
    ownership = (
        "listen-socket" in lowered
        or "listen socket" in lowered
        or "owns the listen" in lowered
        or "besitzt den listen" in lowered
        or "besitzt den listen-socket" in lowered
    )
    assert ownership, (
        f"{path.name} does not state that the PID must own the listen socket on 11435: {line!r}"
    )
    foreign = "fremd" in lowered or "foreign" in lowered
    assert foreign, (
        f"{path.name} does not state that a server.py without the socket is foreign: {line!r}"
    )
    hard = "harter fehler" in lowered or "hard failure" in lowered or "hard error" in lowered
    assert hard, (
        f"{path.name} does not state that the foreign case stays a hard failure: {line!r}"
    )
    assert "skip" in lowered, (
        f"{path.name} no longer says that only the live case skips the isolation tests: {line!r}"
    )


def test_readme_scopes_the_process_test_key_rule_to_start_test_server() -> None:
    """README: the preserving import belongs to start_test_server.ps1, not the runner."""
    text = _doc(README_DOC)

    direct = [
        line
        for line in text.splitlines()
        if "start_test_server.ps1" in line and "PreserveExisting" in line
    ]
    assert direct, "README no longer documents the preserving import of start_test_server.ps1"
    assert any(re.search(r"(?i)\bdirect", line) for line in direct), (
        "README presents the preserving key/port rule without scoping it to direct "
        f"start_test_server.ps1 calls: {direct!r}"
    )

    runner = [
        line
        for line in text.splitlines()
        if "run_local_tests.ps1" in line and ".env.localtest" in line
    ]
    assert runner, "README does not mention run_local_tests.ps1 and .env.localtest together"
    non_preserving = [
        line
        for line in runner
        if re.search(r"(?i)non-preserving|own, non-preserving|nicht erhaltend", line)
    ]
    assert non_preserving, (
        "README does not state that run_local_tests.ps1 has its own non-preserving "
        f"Import-EnvFile, so .env.localtest wins there: {runner!r}"
    )
    assert any(re.search(r"(?i)win", line) for line in non_preserving), (
        "README does not state that the .env.localtest value wins in the runner path: "
        f"{non_preserving!r}"
    )


RUNNER_SCRIPT = LANE_ROOT / "run_local_tests.ps1"


def test_runner_import_env_file_really_does_not_preserve_process_values() -> None:
    """Anti-vacuity for the README claim: the runner's import has no preserve guard."""
    assert RUNNER_SCRIPT.is_file(), f"{RUNNER_SCRIPT} does not exist"
    text = RUNNER_SCRIPT.read_text(encoding="utf-8")
    body = _ps_function_body(text, "Import-EnvFile")

    assert body, "could not extract Import-EnvFile from run_local_tests.ps1"
    assert "PreserveExisting" not in body, (
        "run_local_tests.ps1's Import-EnvFile gained a PreserveExisting guard; the README "
        f"statement that .env.localtest wins there would be wrong:\n{body}"
    )
    calls = re.findall(r"(?im)^\s*Import-EnvFile\s+-Path[^\r\n]*$", text)
    assert calls, "run_local_tests.ps1 no longer imports an env file"
    assert all("-PreserveExisting" not in call for call in calls), (
        f"run_local_tests.ps1 calls Import-EnvFile with -PreserveExisting: {calls!r}"
    )


