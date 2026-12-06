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
- **Test-Runner-Modi ([`run_local_tests.ps1`](../../run_local_tests.ps1)):**
  - `-Mode offline` (Default) startet keinen Server und liest weder `.env` noch `.env.localtest`; es laufen ausschließlich die `not e2e`-markierten Tests über die bestehende `tests/`-Discovery.
  - `-Mode e2e` startet eine eigene Instanz über [`start_test_server.ps1`](../../start_test_server.ps1) auf `ACADEMICAI_TEST_PORT` (Default `11436`) mit PID-Datei `.test-runtime/server-<port>.pid`. Vor dem Start prüft der Runner eine bereits gesetzte `ACADEMICAI_TEST_BASE_URL` (Prozess-Env oder `.env.localtest`): nennt sie den Live-Port `11435`, einen anderen Port als `ACADEMICAI_TEST_PORT` oder ist sie nicht parsebar, bricht er mit Exit 1 ab. Andernfalls überschreibt er die Basis **unbedingt** mit `http://127.0.0.1:<port>`. Im `finally` beendet sie die Instanz über [`stop_server.ps1`](../../stop_server.ps1) mit passendem `ACADEMICAI_PROXY_PORT`/`ACADEMICAI_PID_FILE`. Ein laufender Live-Dienst oder eine fremde Testinstanz wird dabei nicht berührt.
- **Instanzbindung von Port und PID-Datei:**
  - Jede Instanz liest ihren Port aus `ACADEMICAI_PROXY_PORT` (Default `11435`) und ihre PID-Datei aus `ACADEMICAI_PID_FILE` (Default `server.pid` im Repo-Wurzelverzeichnis). Ohne die Variablen bleibt der Live-Pfad unverändert.
  - Ein gesetzter, aber ungültiger Port bricht fail-closed ab (Exit 1, kein Fallback auf `11435`); das gilt für `ACADEMICAI_PROXY_PORT` in Start und Stop sowie für `ACADEMICAI_TEST_PORT` im Teststart. `ACADEMICAI_TEST_PORT=11435` (Live-Port) wird explizit abgelehnt.
  - Der Teststart ([`start_test_server.ps1`](../../start_test_server.ps1)) setzt beides selbst: Port aus `ACADEMICAI_TEST_PORT` (Default `11436`) und PID-Datei `.test-runtime/server-<port>.pid`. Er liest und schreibt die Live-PID-Datei `server.pid` nie, sodass mehrere Testinstanzen parallel laufen können.
  - Der Teststart löst Schlüssel und Port der Testinstanz in dieser Reihenfolge auf: ein explizit im Prozess-Env gesetzter `ACADEMICAI_TEST_PROXY_API_KEY` bzw. `ACADEMICAI_TEST_PORT` gewinnt gegen `.env.localtest` (`Import-EnvFile -PreserveExisting`), sonst gilt der Testwert aus der Datei, und nur wenn nirgends ein Testschlüssel auflösbar ist, bleibt ein geerbter Produktionsschlüssel (`ACADEMICAI_PROXY_API_KEY`) unverändert stehen; der Server validiert ihn dann fail-closed, statt still den Testschlüssel zu akzeptieren. Der Live-Pfad [`start_server.ps1`](../../start_server.ps1) respektiert dagegen weiterhin einen explizit gesetzten Prozess-Env-Schlüssel.
  - Instanzgebundene Isolationstests ([`tests/test_server_isolation.py`](../../tests/test_server_isolation.py)) laufen in einer wegwerfbaren Lane. „Live“ verlangt **beides**: eine `server.pid` im Repo-Root, deren PID zu einem lebenden `server.py` dieses Repositorys gehört, **und** dass genau diese PID den Listen-Socket auf `11435` besitzt (ermittelt über `Get-NetTCPConnection -LocalPort 11435 -State Listen` → `OwningProcess`). Erfüllt ein `server.py` dieses Repositorys das Eigentumsmerkmal nicht — etwa eine veraltete PID oder ein Prozess, der den Port nie gebunden hat —, gilt er als fremd und die Tests bleiben ein harter Fehler. Nur im echten Live-Fall skippen die Tests mit Begründung; eine nicht zuordenbare PID ist ebenfalls ein harter Fehler. Die statischen Pins (Tree-Kill, Doku-Vertrag) laufen unabhängig davon.
  - Eine stale, fremde oder unlesbare PID-Datei der eigenen Instanz wird beim Start ersetzt. „Läuft bereits“ gilt nur, wenn die PID der eigenen PID-Datei lebt, zu einem `server.py` **dieses** Repositorys gehört **und** den Listen-Socket auf dem Instanz-Port besitzt; geprüft wird über `Get-NetTCPConnection -LocalPort <port> -State Listen` und dessen Ausgabeeigenschaft `OwningProcess`. Eine unauflösbare Kommandozeile gilt nie als unsere Instanz; die PID-Datei einer anderen Instanz blockiert keinen Start.
  - Der Start meldet nur Erfolg, wenn danach ein `server.py` dieses Repositorys den Listener auf dem Port besitzt. Ohne diesen Nachweis endet er mit Exit 1. Wichtig: die Lifespan von [`academicai/app.py`](../../academicai/app.py) schreibt die PID-Datei **vor** dem Socket-Bind, deshalb kann eine fehlgeschlagene Instanz ihre PID-Datei bereits geschrieben haben. Nach einem Fehlschlag schreibt `start_server.ps1` keine eigene PID-Datei und löscht auch die zurückgebliebene nicht; sie ist stale, belegt keine laufende Instanz und wird beim nächsten Start erkannt und ersetzt.
  - Schlägt der Startversuch fehl (Port von einem fremden Prozess belegt oder nach dem Timeout kein Listener), beendet `start_server.ps1` den gesamten Prozessbaum des Startversuchs: `taskkill /PID <Wrapper> /T /F` über `Start-Process -Wait`, ergänzt um die rekursiv ermittelten Nachfahren-PIDs (`Get-DescendantProcessIds`, deckt ein bereits abgekoppeltes `python`-Kind ab), mit `Stop-Process` als Fallback. Ein langsames `python`-Kind kann den Port dadurch nicht nachträglich binden; weitere Dateien entfernt der Abbau nicht.
  - Bei eigener PID-Datei (`ACADEMICAI_PID_FILE`) schreibt die Instanz ihre Konsolenausgabe in `<pid-datei>.console.log` neben der PID-Datei; der Live-Default bleibt `console.log` im Repo-Wurzelverzeichnis. So blockieren parallele Instanzen einander nicht.
- **Prozess-Steuerung (`server.pid` / `ACADEMICAI_PID_FILE`):**
  - Beim Start via [`start_server.ps1`](../../start_server.ps1) wird die Prozess-ID in die konfigurierte PID-Datei geschrieben (Standard: `server.pid`).
  - [`stop_server.ps1`](../../stop_server.ps1) liest ausschließlich diese PID-Datei und beendet den Prozess nur, wenn die PID lebt, ihre Kommandozeile auf `server.py` dieses Repositorys zeigt (Identitätsprüfung) und sie den Listener auf dem Instanz-Port besitzt. Die Kommandozeilenprüfung ist pfadverankert (Start-/Trennergrenze vor und Trennergrenze nach dem Pfad), damit etwa `server.py.bak` nicht als `server.py` gilt.
  - Die PID-Datei wird nur entfernt, wenn sie nach dem Stoppen noch immer die gestoppte PID nennt; eine zwischenzeitlich ersetzte Datei bleibt erhalten.
  - Fehlt die PID-Datei oder passt ihr Eintrag nicht zur Instanz, passiert nichts: es gibt keinen Port-Owner-Fallback und ein fremder Listener auf dem konfigurierten Port wird nie beendet.

---

## 3. Dateisystem-Mutationen (Schreiboperationen)

| Datei / Pfad | Auslöser | Verhalten |
| :--- | :--- | :--- |
| `server.log` | Jeder HTTP-Request | Tägliche Log-Rotation; automatische Bereinigung von Logs älter als 30 Tage. |
| `server.pid` | Start / Stop | Speichert die PID des laufenden Uvicorn-Prozesses. Bei gesetztem `ACADEMICAI_PID_FILE` wird stattdessen diese Datei verwendet. |
| `.test-runtime/server-<port>.pid` | Teststart (`start_test_server.ps1`) | PID-Datei je Testinstanz; von Git ausgeschlossen, damit Testläufe die Live-PID-Datei nicht berühren. |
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
   - `tool_choice`-Teilmenge: dieselben Grenzen wie `tools` für `allowed_tools.tools` / `tools` (`MAX_TOOLS` Einträge, `MAX_TOOL_SCHEMA_CHARS` je Eintrag), geprüft **vor** der Auswertung der Toolwahl
   - Bei Überschreitung wird der Request mit `413 Content Too Large` abgewiesen und mit exakten Zählwerten in `server.log` protokolliert. Ein Eintrag der `tool_choice`-Teilmenge, der kein Objekt ist, ist dagegen `422` — derselbe Schemafehler wie ein fehlerhaftes Tool.
4. **Datenschutz & Anonymisierung bei lokaler Kostenberechnung:**  
   Die Request-Historie (`recent_requests`) speichert ausschließlich Zählwerte, Timestamps, Modell-IDs und berechnete Kosten. Prompts, Completions, Tool-Argumente und rohe API-Keys werden unter keinen Umständen persistiert. Client-Schlüssel werden als unumkehrbare SHA-256 Hashes (`client_<hash[:8]>`) anonymisiert.
