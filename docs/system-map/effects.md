# System Map — Effects (Seiteneffekte, Grenzen & Umwelt)

> **Komponente**: Externe Einflüsse, Dateisystem-Mutationen, Ports und Sicherheitsgrenzen  
> **Kontext**: [`README.md`](README.md)

---

## 1. Externe Netzwerk-Aufrufe (Egress)

| Ziel | Protokoll | Zweck | Auth & Secrets |
| :--- | :--- | :--- | :--- |
| **AcademicAI Backend** | HTTPS (REST) | Ausführung der Chat-Completions | `X-Client-ID`, `X-Client-Secret` im Header |
| **Azure OpenAI Infrastructure** | HTTPS (via AcademicAI) | Prefix Caching & Inference | Indirekt über AcademicAI-Routing |

- **Timeout:** 120 Sekunden Standard-Timeout via `httpx.AsyncClient`.
- **Fehlerbehandlung:** HTTP 401/403/500 des AcademicAI-Backends werden in standardisierte OpenAI-Error-JSON-Payloads übersetzt ([`academicai/errors.py`](../../academicai/errors.py)).

---

## 2. Ports, Bindings & Prozess-Lifecycle

- **Standard Live-Port:** `127.0.0.1:11435`
  - Gesteuert über Umgebungsvariable `ACADEMICAI_PROXY_PORT`.
- **E2E-Test-Port & Test-Fallback:** `127.0.0.1:11436`
  - Strikt getrennt, damit Tests den produktiven Agentenbetrieb nicht unterbrechen. `tests/_local_env.py` nutzt `11436` als Default-Fallback (`ACADEMICAI_TEST_BASE_URL`), wodurch versehentliche Zugriffe auf die Live-Instanz auf Port `11435` bei ungesetzten Env-Variablen ausgeschlossen sind.
- **Prozess-Steuerung (`server.pid`):**
  - Beim Start via [`start_server.ps1`](../../start_server.ps1) wird die Prozess-ID in `server.pid` hinterlegt.
  - [`stop_server.ps1`](../../stop_server.ps1) liest `server.pid` und beendet den Dienst sauber (`Stop-Process`).

---

## 3. Dateisystem-Mutationen (Schreiboperationen)

| Datei / Pfad | Auslöser | Verhalten |
| :--- | :--- | :--- |
| `server.log` | Jeder HTTP-Request | Tägliche Log-Rotation; automatische Bereinigung von Logs älter als 30 Tage. |
| `server.pid` | Start / Stop | Speichert die PID des laufenden Uvicorn-Prozesses. |
| `data/local_cost_cache.json` | Nach jedem LLM-Request | Atomares Schreiben (`tempfile` + `os.replace` mit Windows-Retry) lokaler Kosten-Aggregate und des Request-Ringpuffers. |
| `data/cost_cache.json` | Polling der AcademicAI Cost-API | Atomares Schreiben des Upstream-Kosten-Snapshots (falls Berechtigung vorhanden). |
| Globale opencode-Config (Auflösung: `ACADEMICAI_OPENCODE_CONFIG_FILE` > `XDG_CONFIG_HOME/opencode/opencode.json` > `~/.config/opencode/opencode.json`) | Proxy-Startup (Lifespan `run_opencode_config_sync`) und CLI `python -m academicai.opencode_config_sync --config <pfad>` | Atomares, idempotentes Schreiben (`tempfile` + `fsync` + `os.replace` mit Windows-Retry): setzt `provider.academicai.models.<id>.cost` aus dem lokalen Katalog und entfernt den toten Plugin-Eintrag. Bei fehlender/unlesbarer/unparsbarer Datei oder fehlendem Anbieter-Block **kein Write**, nur eine strukturierte Warnung (`event: opencode_config_sync`). |
| `last_backend_request.json` | Bei `ACADEMICAI_DEBUG_DUMPS=true` | Überschreibt bei jedem Request den Rohpayload zum Debugging. |

- **opencode-Config (Nutzer-global, außerhalb des Repos):** Das Schreibziel liegt im Benutzerverzeichnis und wird auflösungsnah beschrieben: `ACADEMICAI_OPENCODE_CONFIG_FILE` (Override) → `XDG_CONFIG_HOME/opencode/opencode.json` → `~/.config/opencode/opencode.json`; im Quellcode steht kein absoluter Host-Pfad. Der Sync ist best-effort und darf den Proxy-Start nie blockieren. Er schreibt ausschließlich `provider.academicai.models.<id>.cost` und entfernt den unwirksamen Plugin-Dateieintrag aus `plugin`. Details: [`../decisions/0002-opencode-v2-cost-sync.md`](../decisions/0002-opencode-v2-cost-sync.md).

---

## 4. Sicherheitsgrenzen & Hard Guardrails

1. **Klartext-Redaction ([`academicai/security.py`](../../academicai/security.py)):**  
   Alle Log-Ausgaben filtern Passwörter, API-Keys (`sk-...`), Client-Secrets und Authorization-Header heraus (`[REDACTED]`).
2. **Fast-Fail bei unsicheren Keys:**  
   Wenn `ACADEMICAI_PROXY_API_KEY` fehlt, kürzer als 16 Zeichen ist oder bekannte Standardwerte (`changeme`, `replace-with-strong-key`) enthält, verweigert der Server den Start mit Exit-Code 1.
3. **Request- & Payload-Limits (413 / 422 Guardrails):**  
   Schützt Proxy und Backend vor Memory Exhaustion und unkontrollierten Payloads:
   - Tool-Obergrenze: `ACADEMICAI_MAX_TOOLS` (Default: 64)
   - Tool-Schema-Größe: `ACADEMICAI_MAX_TOOL_SCHEMA_CHARS` (Default: 100.000 Chars)
   - Message-Textlänge: `ACADEMICAI_MAX_MESSAGE_TEXT_CHARS` (Default: 500.000 Chars)
   - Gesamt-JSON-Payload: `ACADEMICAI_MAX_REQUEST_JSON_CHARS` (Default: 2.000.000 Chars)
   - Nachrichtenanzahl: `ACADEMICAI_MAX_MESSAGES` (Default: 200)
   - Bei Überschreitung wird der Request mit `413 Content Too Large` abgewiesen und mit exakten Zählwerten in `server.log` protokolliert.
4. **Datenschutz & Anonymisierung bei lokaler Kostenberechnung:**  
   Die Request-Historie (`recent_requests`) speichert ausschließlich Zählwerte, Timestamps, Modell-IDs und berechnete Kosten. Prompts, Completions, Tool-Argumente und rohe API-Keys werden unter keinen Umständen persistiert. Client-Schlüssel werden als unumkehrbare SHA-256 Hashes (`client_<hash[:8]>`) anonymisiert.
