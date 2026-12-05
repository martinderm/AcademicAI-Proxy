"""Testweite Voreinstellungen fuer den Offline-Testpfad (ISO-02 / spec R2.2).

Der explizite Test-Schluessel wird vor dem Import der Testmodule gesetzt, damit
die Suite nicht von einem impliziten Proxy-Key-Default abhaengt, der seit ISO-03
fail-closed ist.

Backend-Zugangsdaten (ACADEMICAI_BASE_URL, ACADEMICAI_CLIENT_ID,
ACADEMICAI_CLIENT_SECRET) werden bewusst *nicht* gesetzt: der Offline-Lauf darf
keine Backend-Credentials vorfinden, und die e2e-Fixture soll ohne echte
Credentials sauber skippen statt gegen ein Backend zu laufen.
"""

import os

# Vorhandene Werte bleiben erhalten; ein fehlender oder leerer Wert wird durch
# den expliziten Test-Schluessel ersetzt.
os.environ.setdefault("ACADEMICAI_PROXY_API_KEY", "test-proxy-key-123456")
if not os.environ.get("ACADEMICAI_PROXY_API_KEY", "").strip():
    os.environ["ACADEMICAI_PROXY_API_KEY"] = "test-proxy-key-123456"

# Gleicher Schluessel fuer die isolierte Testbasis (tests/_local_env.py), damit
# Client und Testserver garantiert denselben Wert verwenden.
os.environ.setdefault("ACADEMICAI_TEST_PROXY_API_KEY", "test-proxy-key-123456")
if not os.environ.get("ACADEMICAI_TEST_PROXY_API_KEY", "").strip():
    os.environ["ACADEMICAI_TEST_PROXY_API_KEY"] = "test-proxy-key-123456"
