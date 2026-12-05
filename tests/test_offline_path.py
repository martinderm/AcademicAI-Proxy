"""Structural tests for the isolated offline test path (ISO-02 / spec R2).

The tests in this module are intentionally purely static. They read the
PowerShell entry point and the pytest support modules as text/AST and never
import them, never start or stop a server and never contact the live proxy on
port ``11435``. Every assertion is phrased so that it fails on the pre-fix
files for the missing isolation, not for an environment reason.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Iterator

LANE_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = LANE_ROOT / "tests"

OFFLINE_RUNNER = LANE_ROOT / "run_local_tests.ps1"
TOOL_ROLES = TESTS_DIR / "test_tool_roles.py"
E2E_FIXTURE = TESTS_DIR / "_e2e.py"
CONFTEST = TESTS_DIR / "conftest.py"

# ``pytest -m "not e2e"``, ``-m 'not e2e'`` and the argument-array form
# ``'-m', 'not e2e'`` all select via the ``not e2e`` marker expression.
_MARKER_SELECTION = re.compile(r"(?i)(?:^|\s)-m\b[^\n]*?not\s+e2e")
_FIXED_TEST_FILE_REF = re.compile(r"tests[/\\]test_[A-Za-z0-9_]+\.py")
_OFFLINE_HEADER = re.compile(
    r"(?i)(?:\$Mode\s*-(?:in|eq|match)\b[^\n]*['\"]offline['\"])"
    r"|(?:^\s*['\"]offline['\"]\s*\{)"
)
_MODE_DISPATCH = re.compile(r"(?i)\$Mode\s*-(?:in|eq|match)\b|switch\s*\(\s*\$Mode\s*\)")
_SERVER_SCRIPT = re.compile(r"(?i)(?:start_test_server|start_server|stop_server)\.ps1")
_COMMENT_LINE = re.compile(r"^\s*#")
_FUNCTION_START = re.compile(r"(?i)^\s*function\s+[\w-]+")

_NETWORK_REQUEST_METHODS = frozenset(
    {"get", "post", "put", "patch", "delete", "head", "request", "stream"}
)
_NETWORK_LIBRARY_HINTS = ("httpx", "requests", "urllib", "urllib3", "aiohttp")

# Mirrors the spirit of ``academicai.config.INSECURE_PROXY_KEYS`` without
# importing that module (its import calls ``load_dotenv()`` and would read
# ``.env``).
_PLACEHOLDER_KEYS = frozenset(
    {
        "",
        "changeme",
        "change-me",
        "academicai-proxy",
        "sk-xxx",
        "your-secret-key-here",
        "replace-with-strong-key",
    }
)


# ---------------------------------------------------------------------------
# Reading helpers
# ---------------------------------------------------------------------------


def _read(path: Path) -> str:
    assert path.is_file(), f"{path} does not exist"
    return path.read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# PowerShell structure helpers
# ---------------------------------------------------------------------------


def _brace_delta(line: str) -> int:
    """Return the net brace count of one line, ignoring strings and comments."""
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


def _executable_lines(text: str) -> list[str]:
    """Return the script lines without comments and without function bodies.

    Helper definitions may keep existing for the e2e path; only their
    *invocations* in the offline path matter for R2.2/R2.3.
    """
    lines = text.splitlines()
    kept: list[str] = []
    depth = 0
    index = 0
    while index < len(lines):
        line = lines[index]
        if _FUNCTION_START.match(line):
            start_depth = depth
            depth += _brace_delta(line)
            index += 1
            while index < len(lines) and depth > start_depth:
                depth += _brace_delta(lines[index])
                index += 1
            continue
        if _COMMENT_LINE.match(line):
            index += 1
            continue
        kept.append(line)
        depth += _brace_delta(line)
        index += 1
    return kept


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


def _first_mode_dispatch(lines: list[str]) -> int | None:
    for index, line in enumerate(lines):
        if _MODE_DISPATCH.search(line):
            return index
    return None


def _offline_branch(lines: list[str]) -> list[str]:
    for index, line in enumerate(lines):
        if _OFFLINE_HEADER.search(line):
            return _brace_block(lines, index)
    return []


def _offline_path_segments(text: str) -> dict[str, str]:
    """Split the runner into the parts that also execute in ``-Mode offline``.

    ``pre`` is everything before the first ``-Mode`` dispatch: it runs
    unconditionally, so offline runs it too. ``branch`` is the body of the
    offline mode branch itself.
    """
    lines = _executable_lines(text)
    assert lines, "run_local_tests.ps1 contains no executable lines"

    dispatch = _first_mode_dispatch(lines)
    assert dispatch is not None, (
        "run_local_tests.ps1 no longer dispatches on -Mode; the offline path cannot be "
        "separated from the e2e path"
    )

    branch = _offline_branch(lines)
    assert branch, (
        "could not locate an offline (-Mode offline) branch in run_local_tests.ps1; "
        "the offline path must be an explicit, inspectable mode"
    )

    return {
        "before the -Mode dispatch (also runs in offline mode)": "\n".join(lines[:dispatch]),
        "in the offline branch": "\n".join(branch),
    }


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _dotted_name(node: ast.AST) -> str:
    """Return the dotted name of an attribute/name chain, or ``""``."""
    parts: list[str] = []
    current = node
    while isinstance(current, ast.Attribute):
        parts.append(current.attr)
        current = current.value
    if isinstance(current, ast.Name):
        parts.append(current.id)
    else:
        return ""
    parts.reverse()
    return ".".join(parts)


def _walk_without_nested_defs(node: ast.AST) -> Iterator[ast.AST]:
    """Walk ``node`` but do not descend into nested functions/classes."""
    stack: list[ast.AST] = [node]
    while stack:
        current = stack.pop()
        yield current
        for child in ast.iter_child_nodes(current):
            if isinstance(
                child,
                (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef),
            ):
                continue
            stack.append(child)


def _network_call_callee(call: ast.Call) -> str | None:
    """Return the callee name of a module-level HTTP call, or ``None``."""
    callee = _dotted_name(call.func)
    if not callee:
        return None
    parts = callee.split(".")
    last = parts[-1]
    if last in {"urlopen", "urlretrieve"}:
        return callee
    if last == "Request" and any(hint in parts for hint in _NETWORK_LIBRARY_HINTS):
        return callee
    if last in _NETWORK_REQUEST_METHODS and any(
        hint in parts for hint in _NETWORK_LIBRARY_HINTS
    ):
        return callee
    return None


def _module_level_network_calls(tree: ast.Module) -> list[str]:
    """Return the callee names of HTTP calls executed at import/collection time."""
    violations: list[str] = []
    for stmt in tree.body:
        if isinstance(
            stmt,
            (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom),
        ):
            continue
        for node in _walk_without_nested_defs(stmt):
            if not isinstance(node, ast.Call):
                continue
            callee = _network_call_callee(node)
            if callee is not None:
                violations.append(callee)
    return violations


def _is_pytest_e2e_marker(node: ast.AST) -> bool:
    if isinstance(node, ast.Call):
        return _is_pytest_e2e_marker(node.func)
    if not isinstance(node, ast.Attribute) or node.attr != "e2e":
        return False
    return _dotted_name(node.value) == "pytest.mark"


def _has_e2e_marker(tree: ast.Module) -> bool:
    """True if the module marks its tests as e2e (decorator or ``pytestmark``)."""
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if any(_is_pytest_e2e_marker(decorator) for decorator in stmt.decorator_list):
                return True
        elif isinstance(stmt, ast.Assign):
            if not any(
                isinstance(target, ast.Name) and target.id == "pytestmark"
                for target in stmt.targets
            ):
                continue
            if any(_is_pytest_e2e_marker(node) for node in ast.walk(stmt.value)):
                return True
        elif isinstance(stmt, ast.AnnAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id == "pytestmark":
                if stmt.value is not None and any(
                    _is_pytest_e2e_marker(node) for node in ast.walk(stmt.value)
                ):
                    return True
    return False


def _const_str(node: ast.AST | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _env_subscript_key(node: ast.AST) -> str | None:
    if isinstance(node, ast.Subscript) and _dotted_name(node.value) in {
        "os.environ",
        "environ",
    }:
        return _const_str(node.slice)
    return None


def _conftest_env_values(tree: ast.Module) -> dict[str, str]:
    """Collect literal ``os.environ`` assignments made outside test functions."""
    values: dict[str, str] = {}

    def record(key: str | None, value: str | None) -> None:
        if key and value is not None:
            values.setdefault(key, value)

    def scan(node: ast.AST) -> None:
        for child in ast.walk(node):
            if isinstance(child, ast.Assign):
                for target in child.targets:
                    record(_env_subscript_key(target), _const_str(child.value))
            elif isinstance(child, ast.Call):
                callee = _dotted_name(child.func)
                if callee in {"os.environ.setdefault", "os.putenv"} and len(child.args) >= 2:
                    record(_const_str(child.args[0]), _const_str(child.args[1]))
                elif callee == "os.environ.update" and child.args:
                    mapping = child.args[0]
                    if isinstance(mapping, ast.Dict):
                        for key_node, value_node in zip(mapping.keys, mapping.values):
                            record(_const_str(key_node), _const_str(value_node))

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Plugin hooks run before any test is collected or executed.
            if stmt.name in {"pytest_configure", "pytest_sessionstart"}:
                scan(stmt)
            continue
        if isinstance(stmt, ast.ClassDef):
            continue
        scan(stmt)
    return values


# ---------------------------------------------------------------------------
# R2.1 - marker selection instead of a fixed offline allowlist
# ---------------------------------------------------------------------------


def test_offline_runner_uses_marker_selection() -> None:
    code = "\n".join(_executable_lines(_read(OFFLINE_RUNNER)))

    assert _MARKER_SELECTION.search(code), (
        'run_local_tests.ps1 does not select the offline suite via pytest markers '
        '(-m "not e2e"); R2.1 requires marker selection so every offline-capable '
        "module runs."
    )
    assert "$offlineTests" not in code, (
        "run_local_tests.ps1 still drives the offline run from the fixed $offlineTests "
        "file list; R2.1 requires marker selection instead."
    )
    file_refs = _FIXED_TEST_FILE_REF.findall(code)
    assert len(file_refs) <= 2, (
        "run_local_tests.ps1 still enumerates test files "
        f"({len(file_refs)} references, e.g. {file_refs[:3]}); the offline path must be "
        "selected by marker, not by a fixed allowlist."
    )


# ---------------------------------------------------------------------------
# R2.2 - offline runs without .env and without backend credentials
# ---------------------------------------------------------------------------


def test_offline_runner_does_not_load_backend_credentials() -> None:
    segments = _offline_path_segments(_read(OFFLINE_RUNNER))

    for where, segment in segments.items():
        lowered = segment.lower()
        for helper in ("import-envfile", "import-backendcredsfromenvfile"):
            assert helper not in lowered, (
                f"run_local_tests.ps1 invokes {helper} {where}; R2.2 requires the offline "
                "path to run without .env and without backend credentials."
            )

    offline = segments["in the offline branch"]
    assert not re.search(r"\.env\b", offline, re.IGNORECASE), (
        "the offline branch references an .env file; R2.2 forbids reading .env in offline mode."
    )


# ---------------------------------------------------------------------------
# R2.2 - offline runs without starting or stopping a server
# ---------------------------------------------------------------------------


def test_offline_runner_does_not_start_or_stop_a_server() -> None:
    text = _read(OFFLINE_RUNNER)
    segments = _offline_path_segments(text)

    for where, segment in segments.items():
        match = _SERVER_SCRIPT.search(segment)
        assert match is None, (
            f"run_local_tests.ps1 invokes {match.group(0) if match else ''} {where}; "
            "R2.2 forbids starting or stopping a server in offline mode."
        )

    # Regression guard: the e2e mode must still manage exactly its own instance.
    assert _SERVER_SCRIPT.search(text) is not None, (
        "run_local_tests.ps1 no longer starts or stops any test instance for -Mode e2e; "
        "R2.3 requires the e2e path to manage its own isolated instance."
    )


# ---------------------------------------------------------------------------
# R2.4 - tests/test_tool_roles.py must be import- and collection-safe
# ---------------------------------------------------------------------------


def test_tool_roles_has_no_import_time_network_call() -> None:
    tree = ast.parse(_read(TOOL_ROLES), filename=str(TOOL_ROLES))
    violations = _module_level_network_calls(tree)

    assert not violations, (
        "tests/test_tool_roles.py executes network calls at import/collection time: "
        f"{sorted(set(violations))}. R2.4 requires the HTTP request to happen inside an "
        "e2e-marked test against the isolated test base, never at module import."
    )


def test_tool_roles_is_e2e_marked() -> None:
    tree = ast.parse(_read(TOOL_ROLES), filename=str(TOOL_ROLES))

    assert _has_e2e_marker(tree), (
        "tests/test_tool_roles.py is not marked as e2e (no @pytest.mark.e2e decorator and "
        "no pytestmark assignment); R2.4 requires it to run only in the isolated e2e mode."
    )


# ---------------------------------------------------------------------------
# R2.5 - tests/_e2e.py binds start/stop to its own fixture instance
# ---------------------------------------------------------------------------


def test_e2e_fixture_binds_start_and_stop_to_its_instance() -> None:
    text = _read(E2E_FIXTURE)
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))

    assert re.search(r"ACADEMICAI_(?:TEST_PORT|PROXY_PORT)\b", code), (
        "tests/_e2e.py does not bind the start/stop scripts to a fixture-owned port "
        "(ACADEMICAI_TEST_PORT / ACADEMICAI_PROXY_PORT); R2.5 forbids acting on a "
        "shared or live instance."
    )
    assert "ACADEMICAI_PID_FILE" in code, (
        "tests/_e2e.py does not bind the start/stop scripts to its own PID file "
        "(ACADEMICAI_PID_FILE); the fixture may only stop the instance it started."
    )
    assert re.search(r"\benv\s*=", code) or "os.environ[" in code, (
        "tests/_e2e.py never passes an instance-bound environment to the start/stop "
        "scripts; the stop call is therefore not scoped to the fixture's own instance."
    )


# ---------------------------------------------------------------------------
# ISO-02 #4 - an explicit test proxy key for the suite
# ---------------------------------------------------------------------------


def test_conftest_sets_explicit_test_proxy_key() -> None:
    assert CONFTEST.is_file(), (
        "tests/conftest.py does not exist; the suite would depend on the proxy key "
        "default that ISO-03 makes fail-closed."
    )

    tree = ast.parse(_read(CONFTEST), filename=str(CONFTEST))
    key = _conftest_env_values(tree).get("ACADEMICAI_PROXY_API_KEY")

    assert key is not None, (
        "tests/conftest.py does not set ACADEMICAI_PROXY_API_KEY before the tests run; "
        "the offline suite must not depend on an implicit key default."
    )
    assert key.strip(), "tests/conftest.py sets an empty ACADEMICAI_PROXY_API_KEY."

    placeholder = key.strip().lower() in _PLACEHOLDER_KEYS
    assert not placeholder, (
        f"tests/conftest.py sets the placeholder key {key!r} as ACADEMICAI_PROXY_API_KEY; "
        "the test key must be an explicit, non-placeholder value."
    )
    assert len(key.strip()) >= 16, (
        f"tests/conftest.py sets a {len(key.strip())}-character ACADEMICAI_PROXY_API_KEY; "
        "the configured key must satisfy the >=16 character validation contract."
    )


# ---------------------------------------------------------------------------
# ISO-FINAL MAJOR 2 - the e2e base URL must follow the resolved test port
# ---------------------------------------------------------------------------

_BASE_URL_ASSIGNMENT = re.compile(
    r"(?i)\$env:ACADEMICAI_TEST_BASE_URL\s*=\s*\"(?P<url>[^\"]*)\""
)
_TEST_PORT_REFERENCE = re.compile(r"\$\{?testPort\}?")


def _enclosing_if_conditions(lines: list[str], index: int) -> list[str]:
    """Return the ``if`` conditions whose brace block contains ``lines[index]``."""
    conditions: list[str] = []
    for start, line in enumerate(lines):
        if start >= index:
            break
        if not re.match(r"(?i)^\s*if\s*\(", line):
            continue
        block = _brace_block(lines, start)
        if start + len(block) > index:
            conditions.append(line)
    return conditions


def test_e2e_runner_pins_base_url_to_resolved_test_port() -> None:
    """The e2e branch must *always* advertise the port it actually starts on.

    ``Import-EnvFile`` runs before the port resolution, so a ``.env.localtest``
    value (or a pre-set process variable) can carry a base URL that names a
    different port than ``ACADEMICAI_TEST_PORT``. The runner must therefore
    overwrite ``ACADEMICAI_TEST_BASE_URL`` unconditionally after the port is
    resolved, and reject a pre-set base that names another port.
    """
    lines = _executable_lines(_read(OFFLINE_RUNNER))
    assert lines, "run_local_tests.ps1 contains no executable lines"

    assignments = [
        (index, match)
        for index, line in enumerate(lines)
        for match in [_BASE_URL_ASSIGNMENT.search(line)]
        if match is not None
    ]
    assert len(assignments) == 1, (
        "run_local_tests.ps1 must assign $env:ACADEMICAI_TEST_BASE_URL exactly once "
        f"(found {len(assignments)}); several assignments make the effective base "
        "ambiguous."
    )

    assignment_index, assignment = assignments[0]
    url = assignment.group("url")

    # The guard is the defect: with `if (-not $env:ACADEMICAI_TEST_BASE_URL)` the
    # value imported from .env.localtest survives and can name a foreign port.
    guards = [
        condition
        for condition in _enclosing_if_conditions(lines, assignment_index)
        if "ACADEMICAI_TEST_BASE_URL" in condition
    ]
    assert not guards, (
        "run_local_tests.ps1 assigns $env:ACADEMICAI_TEST_BASE_URL inside a conditional "
        f"that inspects the existing value ({guards[0].strip()!r}); the base URL must be "
        "set unconditionally from the resolved test port, otherwise an imported base "
        "keeps pointing at a different port than the started instance."
    )

    assert url.lower().startswith("http://127.0.0.1:"), (
        f"the e2e base URL {url!r} is not a loopback URL with an explicit port."
    )
    assert _TEST_PORT_REFERENCE.search(url), (
        f"the e2e base URL {url!r} is not derived from the resolved $testPort; a hardcoded "
        "port can disagree with ACADEMICAI_TEST_PORT."
    )

    # The assignment must come after the port resolution and after the env import.
    port_default = next(
        (index for index, line in enumerate(lines) if re.search(r"\$testPort\s*=\s*11436\b", line)),
        None,
    )
    assert port_default is not None, "run_local_tests.ps1 no longer defaults $testPort to 11436"
    port_override = next(
        (index for index, line in enumerate(lines) if re.search(r"\$testPort\s*=\s*\$parsedPort\b", line)),
        None,
    )
    assert port_override is not None, (
        "run_local_tests.ps1 no longer resolves $testPort from ACADEMICAI_TEST_PORT"
    )
    env_import = next(
        (index for index, line in enumerate(lines) if re.search(r"(?i)Import-EnvFile\s+-Path", line)),
        None,
    )
    assert env_import is not None, "run_local_tests.ps1 no longer imports .env.localtest in e2e mode"
    assert env_import < assignment_index, (
        "the base URL is assigned before .env.localtest is imported; the import could "
        "overwrite the port-bound value again."
    )
    assert port_default < assignment_index and port_override < assignment_index, (
        "the base URL is assigned before the test port is resolved; it cannot follow "
        "$testPort."
    )

    # A pre-set base naming another port must be rejected, not silently overridden.
    conflict_lines = [
        (index, line)
        for index, line in enumerate(lines)
        if "ACADEMICAI_TEST_BASE_URL" in line and re.search(r"(?i)\[Console\]::Error|Write-Error", line)
    ]
    assert conflict_lines, (
        "run_local_tests.ps1 does not reject a pre-set ACADEMICAI_TEST_BASE_URL that names "
        "a different port; it would silently retarget the suite."
    )
    conflict_index, conflict_line = conflict_lines[0]
    assert conflict_index < assignment_index, (
        "the conflicting-base check runs after the unconditional assignment, so it can "
        "never see the pre-set value."
    )
    assert "abgebrochen" in conflict_line.lower(), (
        f"the conflicting-base message {conflict_line.strip()!r} does not state that the e2e "
        "run was aborted."
    )

