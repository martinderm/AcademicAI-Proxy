"""T5: reproduzierbarer Neuaufbau — eine gepinnte Datei hält den verifizierten Stand.

Spec T5: requirements.txt bleibt die Absichtsdeklaration (Grenzen), requirements.lock
liefert die exakten Auflösungen. Ein Neuaufbau aus der Lock-Datei ergibt exakt dieselben
Versionen, und keine Version weicht vom verifizierten Ist-Stand ab.
"""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
LOCK = ROOT / "requirements.lock"
REQUIREMENTS = ROOT / "requirements.txt"

#: Packages that only exist in the test environment, not in a service install.
#: They are pinned too, but a "rebuild gives the same versions" check must not treat
#: their absence from a minimal install as drift.
PIN_PATTERN = re.compile(r"^(?P<name>[A-Za-z0-9_.-]+)==(?P<version>[^\s;]+)$")


def _lock_entries() -> dict[str, str]:
    assert LOCK.is_file(), "requirements.lock is missing"
    entries: dict[str, str] = {}
    seen_lines: dict[str, str] = {}
    for raw in LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.strip().strip("\\")
        if not line or line.startswith("#"):
            continue
        match = PIN_PATTERN.match(line)
        assert match, f"unpinned or unparseable line in requirements.lock: {raw!r}"
        name = _normalise(match.group("name"))
        # A duplicate silently overwrites the earlier pin, so a contradictory pair
        # would pass every contract test on the strength of the last line.
        assert name not in entries, (
            f"{name} is pinned twice in requirements.lock: "
            f"{entries.get(name)!r} and {match.group('version')!r}"
        )
        entries[name] = match.group("version")
        seen_lines[name] = line
    return entries


def _normalise(name: str) -> str:
    from packaging.utils import canonicalize_name

    return canonicalize_name(name).lower()


def _installed() -> dict[str, str]:
    result = subprocess.run(
        [sys.executable, "-m", "pip", "freeze", "--all"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, result.stderr[:400]
    out: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if "==" not in line or line.startswith("#"):
            continue
        name, version = line.split("==", 1)
        if "@" in version:  # editable installs carry a URL, not a version
            continue
        out[_normalise(name.strip())] = version.strip()
    return out


# ---------------------------------------------------------------------------
# 1. Die Lock-Datei ist vollständig und exakt gepinnt
# ---------------------------------------------------------------------------


def test_every_line_is_an_exact_pin():
    for raw in LOCK.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        assert "==" in line, f"not an exact pin: {line!r}"
        assert ">=" not in line and "~=" not in line and ">" not in line, f"range in lock: {line!r}"


def test_the_lock_covers_every_installed_distribution():
    """Spec T5: the lock must cover every installed distribution, without exception."""
    lock = _lock_entries()
    installed = _installed()
    missing = sorted(set(installed) - set(lock))
    assert not missing, f"installed but not pinned: {missing}"


def test_the_lock_carries_no_extra_distribution():
    lock = _lock_entries()
    installed = _installed()
    extra = sorted(set(lock) - set(installed))
    assert not extra, f"pinned but not installed: {extra}"


def test_the_locked_versions_equal_the_installed_versions():
    lock = _lock_entries()
    installed = _installed()
    drift = {
        name: (lock[name], installed[name])
        for name in lock
        if name in installed and lock[name] != installed[name]
    }
    assert not drift, f"version drift between lock and environment: {drift}"


# ---------------------------------------------------------------------------
# 2. Die Absichtsdeklaration bleibt die Absichtsdeklaration
# ---------------------------------------------------------------------------


def test_requirements_txt_stays_a_range_declaration():
    text = REQUIREMENTS.read_text(encoding="utf-8")
    assert "==" not in text, "requirements.txt must not carry exact pins"
    assert ">=" in text


def test_requirements_txt_points_at_the_lock():
    """The relation between intent and resolution must be documented, not implied.

    The install instruction specifically must name the lock; a passing mention in
    prose is not enough, because prose does not install anything.
    """
    text = REQUIREMENTS.read_text(encoding="utf-8")
    assert "-r requirements.lock" in text, "no install line pointing at the lock"
    assert "requirements.lock" in text


def _intent_requirements():
    """Every declared requirement, parsed, with its specifier intact."""
    from packaging.requirements import Requirement

    parsed = []
    for raw in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        parsed.append(Requirement(line))
    return parsed


def _intent_names() -> list[str]:
    return [_normalise(req.name) for req in _intent_requirements()]


def test_every_intent_requirement_is_pinned():
    """A declared dependency that never reaches the lock is exactly the drift this
    workflow claims to catch. Without this test the intent file is never read by
    anything, and an added range would install from nowhere.
    """
    lock = _lock_entries()
    declared = _intent_names()
    assert declared, "requirements.txt declares nothing"
    missing = sorted(name for name in declared if name not in lock)
    assert not missing, f"declared in requirements.txt but not pinned in the lock: {missing}"


def test_the_locked_version_satisfies_every_declared_floor():
    """A raised floor is drift too.

    Checking only the name lets `httpx>=0.27.0` become `httpx>=0.30.0` while the lock
    still pins 0.29.0 -- the intent would claim a version the lock cannot deliver.
    """
    from packaging.version import Version

    lock = _lock_entries()
    unsatisfied = {}
    for req in _intent_requirements():
        name = _normalise(req.name)
        if name not in lock:
            continue
        locked = Version(lock[name])
        if req.specifier and not req.specifier.contains(locked, prereleases=True):
            unsatisfied[name] = (str(req.specifier), lock[name])
    assert not unsatisfied, (
        "the lock does not satisfy the declared intent: " + repr(unsatisfied)
    )


def test_the_intent_has_no_duplicate_declaration():
    declared = _intent_names()
    duplicates = sorted({name for name in declared if declared.count(name) > 1})
    assert not duplicates, f"declared twice in requirements.txt: {duplicates}"


# ---------------------------------------------------------------------------
# 3. Der Neuaufbau ist reproduzierbar (ohne Netz, aus dem lokalen Cache)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (ROOT / "requirements.lock").is_file(), reason="no lock file"
)
def test_a_fresh_venv_from_the_lock_resolves_the_same_versions(tmp_path):
    """Spec T5: a rebuild from the lock yields exactly the same versions.

    A fresh venv is created and the locked packages are installed from the lock
    file alone (no ranges). The new interpreter must then report the locked
    versions. When the wheels are not reachable offline the check is reported as a
    skip with its reason -- a silent pass would be worse than a skip.
    """
    lock = _lock_entries()
    venv_dir = tmp_path / "venv"
    created = subprocess.run(
        [sys.executable, "-m", "venv", str(venv_dir)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert created.returncode == 0, created.stderr[:400]
    python = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    assert python.is_file(), "fresh interpreter missing"

    installed = subprocess.run(
        [str(python), "-m", "pip", "install", "--quiet", "--no-input",
         "-r", str(LOCK)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if installed.returncode != 0:
        pytest.skip(
            "cannot install from the lock without network/wheel cache: "
            + installed.stderr.strip().splitlines()[-1][:200]
            if installed.stderr.strip() else "install failed"
        )

    freeze = subprocess.run(
        [str(python), "-m", "pip", "freeze"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    assert freeze.returncode == 0, freeze.stderr[:400]

    got = {}
    for line in freeze.stdout.splitlines():
        if "==" in line:
            name, version = line.split("==", 1)
            got[_normalise(name)] = version.strip()

    # Set equality in BOTH directions. A one-directional check passes when the fresh
    # venv pulls in a distribution the lock does not pin (a transitive dependency of
    # a pinned package would do exactly that), which would make the lock incomplete
    # without anyone noticing.
    assert lock, "the lock is empty; a rebuild comparison would be vacuous"
    expected = {name for name in lock if name != "pip"}
    actual = set(got) - {"pip"}
    missing = sorted(expected - actual)
    unexpected = sorted(actual - expected)
    assert not missing, f"pinned but absent after the rebuild: {missing}"
    assert not unexpected, f"present after the rebuild but not pinned: {unexpected}"

    drift = {
        name: (lock[name], got[name])
        for name in expected
        if got[name] != lock[name]
    }
    assert not drift, f"a rebuild from the lock drifted: {drift}"
