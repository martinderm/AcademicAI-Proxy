# System Map — Processes (Verben, Workflows & Pipelines)

> **Komponente**: Kontrollflüsse, Pipelines und dynamische Transformationen  
> **Kontext**: [`README.md`](README.md)

---

## 1. Server Startup & Request Lifecycle (`academicai/app.py`, `server.py`)

### Server Startup & Lifespan Pipeline
Der Server-Lifecycle wird modern über FastAPI Lifespan Events gesteuert:

```
[Server Process Launch (server.py / uvicorn)]
       │
       ▼
 1. Lifespan Startup (academicai/app.py: lifespan):
    ├─ validate_config() (Proxy-API-Key Integritätsprüfung)
    ├─ write_pid_file() (Registrierung der aktuellen PID in server.pid)
    └─ run_opencode_config_sync() (Best-effort-Sync der opencode-Config; Fehler → strukturierte Warnung, Startup läuft weiter)
       │
       ▼
  2. Request Handling Phase (Active HTTP Server):
     ├─ GET /health (Backend Health Check & Latenzmessung)
     ├─ GET /internal/cost-status (Cost Status Snapshot aus Cache)
     ├─ GET /internal/opencode-models (opencode-kompatible Modell-Kostenkarte aus lokalem Katalog)
     ├─ GET /v1/models (Modell-Discovery)
     ├─ POST /v1/chat/completions (OpenAI Chat Completions via _execute_completion_pipeline)
     └─ POST /v1/responses (OpenAI Responses API für Codex CLI & Desktop via _execute_completion_pipeline)
        │
        ▼
  3. Lifespan Shutdown (academicai/app.py: lifespan finally):
     └─ cleanup_pid_file() (Sicheres Entfernen der PID-Datei bei passendem PID-Match)
```

### Shared Execution Engine: `_execute_completion_pipeline`
Sowohl `POST /v1/chat/completions` als auch `POST /v1/responses` nutzen intern dieselbe zentrale Ausführungspipeline in [`academicai/app.py`](../../academicai/app.py):
1. **Normalisierung:** `/v1/responses` normalisiert `instructions`, `input` und Tools via `academicai.responses.normalize_responses_request` in das kanonische Format (`messages`, `tools`).
2. **Ausführung:** `_execute_completion_pipeline` führt Message-Normalisierung, Sticky-System-Prepending, Tool-Injektion, LLM-Backend-Call, Tool-Call-Parsing und optionale Humanisierung durch und liefert ein typisiertes `CanonicalResult`.
3. **Formatierung:**
   - Chat Completions: Formatiert als Standard-OpenAI-Response (`build_tool_calls_response` oder `build_tool_calls_sse_chunks`).
   - Responses API: Formatiert als OpenAI-Responses-Objekt (`build_responses_output`) oder Responses-SSE-Events (`build_responses_sse_events`).

### Request Lifecycle: `POST /v1/chat/completions`

Jeder Chat-Completion-Request durchläuft eine 8-Stufen-Pipeline in [`academicai/app.py`](../../academicai/app.py) (exponiert über [`server.py`](../../server.py)), gesteuert durch die zentralen Richtlinien und Limits aus [`academicai/config.py`](../../academicai/config.py):

```
[Inbound Client Request]
       │
       ▼
 1. Authentifizierung & Insecure-Key-Check (Bearer Token via API_KEY aus academicai/config.py)
       │
       ▼
 2. Payload-Validierung & Schutzgrenzen (academicai/request_guards.py & Rate-Limiting):
    ├─ JSON-Größe vs. ACADEMICAI_MAX_REQUEST_JSON_CHARS via validate_request_json_size (413 bei Übergröße)
    ├─ Nachrichtenanzahl & Textlänge vs. ACADEMICAI_MAX_MESSAGES / MAX_MESSAGE_TEXT_CHARS via validate_chat_request_body (413)
    ├─ Tools-Anzahl & Schema-Größe vs. ACADEMICAI_MAX_TOOLS / MAX_TOOL_SCHEMA_CHARS (413)
    ├─ tool_choice-Teilmenge (allowed_tools.tools / tools) an denselben Grenzen, vor der Auswertung (413; Nicht-Objekt-Eintrag 422)
    ├─ Strukturiertes Logging in server.log bei jeder Abweisung (413/422/400)
    └─ Token-Bucket Rate-Limiting mit periodischem TTL-Sweep (academicai/request_guards.py) vs. RATE_LIMIT_PER_MINUTE / RATE_LIMIT_WINDOW_SECONDS (429)
       │
       ▼
 3. Message-Normalisierung & Heuristiken (academicai/transformation.py & humanization.py & tool_emulation.py):
    ├─ last_user_text & extract_text_content (Plain-Text-Extraktion via academicai/transformation.py)
    ├─ is_human_readable_target (Human Channel vs. Cron)
    └─ apply_post_tool_guard (Fehler-Schutz nach Tool-Result in academicai/tool_emulation.py)
       │
       ▼
 4. Toolwahl-Durchsetzung & Tool-Injektion (academicai/tool_choice_enforcement.py & tool_emulation.py)
    ├─ translate_tool_choice (Tabelle TOOL_CHOICE_FORMS, interpretierender Rohleser)
    ├─ validate_canonical + canonical_tool_choice (Wrapper) + normalize_tool_choice + plan_tools
    │  (none | auto | required | named | allowed; invalid bzw. 400 bei Konflikt)
    ├─ inject_tools_into_messages: nur die angebotenen Signaturen; unter "none" entfaellt der Katalog
    └─ 400 tool_choice_violation / unsupported_tool_choice bei nicht auslieferbarer Wahl
       │
       ▼
 5. AcademicAI-Backend HTTP-Aufruf (academicai.provider)
    └─ Übertragung mit X-Client-ID / X-Client-Secret & Azure Prefix Cache
       │
       ▼
 6. Parsing & Antwortpruefung:
    ├─ parse_tool_calls (Extraktion von ```json ... ``` Calls)
    └─ validate_result: Pflichtaufruf, erlaubter Name, parallel_tool_calls, Argument-Objekt (400 bei Verstoss)
       │
       ▼
 7. Humanisierung & Response-Glättung (academicai/humanization.py):
    └─ Optionaler 2. LLM-Pass (run_humanization_pass / build_humanization_messages) bei ENABLE_HUMANIZATION_PASS auf Human-Kanälen
       │
       ▼
 8. Response-Formatierung & Lokale Kostenabrechnung:
    ├─ Lokale Kostenberechnung (academicai/cost_calculation.py: calculate_request_cost via Decimal)
    ├─ Genau-einmal-Buchung & Aggregation (academicai/local_cost_tracker.py: record_request)
    ├─ Injektion standardisierter X-AcademicAI-*-Cost Header
    ├─ Streaming: SSE-Chunk-Generator (build_tool_calls_sse_chunks oder build_responses_sse_events)
    └─ Non-Streaming: JSON Response (build_tool_calls_response oder build_responses_output)
       │
       ▼
[Outbound Client Response]
```

---

## 2. Tool-Emulation Pipeline ([`academicai/tool_emulation.py`](../../academicai/tool_emulation.py))

> Detailliertes Architektur- und Entwurfskonzept: [`../architecture/concept-tool-emulation.md`](../architecture/concept-tool-emulation.md)  
> *Hinweis:* Die Kernheuristiken der Tool-Emulation wurden während der Modularisierung nicht verhaltensändernd modifiziert.

Da das AcademicAI-Backend native Tool-Calling-Felder ignoriert, nutzt der Proxy eine synthetische Emulation:

1. **High-Density TypeScript Signatures (`_compact_tool_def`):**  
   Komprimiert Tool-Definitionen in einzeilige TypeScript-Signaturen mit Enums als Unions, getypten Arrays (`string[]`, `number[]`), Defaults und flachen Objekten (`filter?: {query, tags}`).
2. **Prompt-Injektion (`inject_tools_into_messages`):**  
   Injiziert **nur die nach der Toolwahl angebotenen** Tools in den System-Prompt. Ergänzend wird eine JSON-Erinnerungsnachricht ans Nachrichtenende angehängt.
3. **Toolwahl-Durchsetzung (`academicai/tool_choice_enforcement.py`):**  
   Prüfpfad **vor** der Serialisierung, gemeinsam für Chat-Completions (`/v1/chat/completions`) und Responses (`/v1/responses`). Zwei Schichten, beide total; `canonical_tool_choice` ist nur noch der dünne Wrapper darüber:
   - `translate_tool_choice(raw, *, parallel_tool_calls=None)` ist **Schicht 1 und der interpretierende Rohleser im Paket** (die einzige weitere Lesestelle ist `limit_tool_choice_subset`, rein begrenzend, vor jeder Auswertung): er wertet die Übersetzungstabelle `TOOL_CHOICE_FORMS` generisch aus (kein `if`-Zweig pro Form) und liefert genau einen Zustand `mode` | `single_name` | `allowed_names` | `parallel_ok` | `requires_call`, sonst `400`. `app.py` und `responses.py` reichen `body.get("tool_choice")` nur in diesen Normalisierer und interpretieren die Rohschlüssel nicht selbst; `tool_emulation.py` nimmt ausschließlich den kanonischen Zustand entgegen.
   - `validate_canonical(state)` ist **Schicht 2**: prüft ausschließlich den kanonischen Zustand und liest **keine** Rohdaten; ein in sich widersprüchlicher Zustand (unbekannter `mode`, `named` ohne Namen, `allowed` ohne Namen, nicht-boolesches `requires_call`) ist ein `400`.
   - **Die Tabelle ist die Quelle der Wahrheit:** `TOOL_CHOICE_FORMS` ist eine Sequenz von Zeilen, je eine pro akzeptierter Form, mit `form_id`, `top_keys`, `nested` (Pfad → Schlüssel jedes verschachtelten Objekts), `value_types`, `required`/`enum`, `matches`, `mode` und einem ausführbaren `example`. Ein generischer Matcher wählt die Zeile, prüft ihre Deklaration rekursiv und bildet daraus den Zustand. Eine weitere Form ist eine Datenänderung, kein Codepfad.
   - **Akzeptierte tool_choice-Formen** (Quelle der Wahrheit ist `TOOL_CHOICE_FORMS`; alles andere ist `400`): `absent` (keine Angabe) → `auto`; `string-auto`/`string-none`/`string-required` → `auto`/`none`/`required`; `string-named` → `named`; `object-auto`/`object-none`/`object-required` (top: `type`) → `auto`/`none`/`required`; `named-object` (top: `type`,`function`,`name`; `function`: `name`) und `named-flat` (top: `type`,`name`) → `named`; `allowed-nested` (top: `type`,`allowed_tools`; `allowed_tools`: `mode`,`tools`; `allowed_tools.tools[i]`: `type`,`function`,`name`; `…tools[i].function`: `name`) und `allowed-flat` (top: `type`,`mode`,`tools`; `tools[i]` wie oben) → `allowed`. Ein Tool-Eintrag darf zusätzlich die Standardfelder `description`, `parameters`, `strict` mitschicken (typgeprüft, aber keine Wahl-Angabe). **JSON-Schlüssel sind case-sensitiv**; nur `type`-**Werte** werden normalisiert.
   - **Schlüssel-Eigentum ist rekursiv:** jede Zeile deklariert die Schlüssel jeder Ebene (oberste Ebene, `allowed_tools`, `function`, jeder Tool-Eintrag). Ein Schlüssel außerhalb ist ein `400` mit **vollem Pfad** — `allowed_tools.Mode`, `tools[0].foo`, `function.bogus` — auch ein Tippfehler. `mode`/`tools` sind damit **nur** in der flachen `allowed_tools`-Form legal. **JSON-Schlüssel sind case-sensitiv** (`Mode` ist ein Tippfehler, kein Alias); nur **Werte** von `type` werden normalisiert (`strip` + `lower`).
   - **Uninterpretierbare Werte sind immer `400`**, nie „nichts deklariert" (Ausnahme, nur HTTP: ein Nicht-Objekt-Eintrag der Teilmenge wird vom Request-Guard vorher `422`): `{"type":"auto","function":"alpha"}`, `{"allowed_tools":"auto"}`, `{"name":5}` und ein `tools`-Eintrag, der kein Objekt ist, nennen Pfad und Typ.
   - **Doppelnamen:** `function.name` und flach `name` sind eine Angabe in zwei Schreibweisen; ein Widerspruch ist ein `400` auf oberster Ebene **und** auf Tool-Eintragsebene, eine identische Doppelung wird als *eine* Deklaration akzeptiert.
   - `normalize_tool_choice` ist der dünne Adapter auf denselben Zustand: `none` | `auto` | `required` | `named{name}` | `allowed{names}` | `invalid{reason}`; die nicht interpretierbare Angabe wird erst in `plan_tools` als `400` ausgeliefert.
   - `plan_tools` bestimmt den tatsächlichen Katalog: `none` → leer, JSON-Mode aus; `named` → genau eine Signatur; `allowed_tools` → nur die Teilmenge (alles-oder-nichts: ein unbrauchbarer Eintrag oder eine leere Liste → `400`; doppelte Namen in Client-Reihenfolge entdoppelt); `auto`/`required` → alle.
   - `academicai/tool_emulation.py` legt die Wahl **nicht** ein zweites Mal aus: `_extract_specific_tool_name` liest den Namen allein aus dem kanonischen Feld `single_name`, `build_json_mode_system_prompt`/`inject_tools_into_messages` nehmen den Zustand (oder den Adapter `ToolChoiceDecision`); eine dort noch übergebene Rohangabe läuft durch `canonical_tool_choice`, nie durch direktes Schlüssellesen.
   - `validate_result` prüft die Modellantwort: Pflichtaufruf, erlaubter Name, höchstens ein Aufruf bei `parallel_tool_calls: false`, Argumente als JSON-Objekt und — fehlt der `arguments`-Schlüssel — die Pflichtparameter des registrierten Schemas (`400`, wenn das Schema Pflichtparameter deklariert; sonst `{}`).
   - **Verstoss** → HTTP `400` mit dem Body `{"error": {"code": ..., "message": ...}}` (die Größengrenzen der Teilmenge antworten dagegen `413`/`422`, siehe Request-Guards) (`code: tool_choice_violation` bzw. `unsupported_tool_choice`) und Klartextgrund. Kein stilles Umbiegen: `tool_choice: "none"` liefert ein tool-förmiges Modellresultat als **Text** aus, und eine reine Textantwort bei `required`/benannter Wahl ist ein Fehler statt eines normalen Textendes. Ein hosted tool (`{"type": "web_search"}`) ist ebenfalls fail-closed `400`, weil die Emulation nur Funktions-Tools abbildet.
4. **Standardisierte Observation Tags (`academicai/transformation.py`):**  
   Vorherige Tool-Ergebnisse werden als strukturierte `<tool_result id="{id}" name="{name}">\n{content}\n</tool_result>` Blöcke in die Benutzerhistorie überführt. Unter `tool_choice: "none"` bleiben die Ergebnisse erhalten, die Aufruf-Records entfallen.
5. **JSON-Repair & Extraktion (`parse_tool_calls`, `_repair_and_load_json`):**  
   Entfernt Trailing Commas, repariert unescapte Steuerzeichen/Newlines via `strict=False`, korrigiert Backslash-Escapes und isoliert `tool_call` bzw. `tool_calls` Payloads.
6. **Fallback-Handling:**  
   Falls das Modell JSON ausgibt, obwohl ein Mensch im Chat sitzt ([`is_human_readable_target`](../../academicai/humanization.py)), formatiert [`format_arbitrary_json_for_humans`](../../academicai/tool_emulation.py) das JSON in lesbaren Fließtext um. Ein tool-förmiges Resultat auf diesem Pfad unterliegt derselben Toolwahl-Prüfung. Diese Umschreibung greift **nur** im JSON-Mode (Request mit angebotenen Tools) und auf dem reinen Textpfad, wenn `tool_choice: "none"` **und** der Request tatsächlich Tools mitgeschickt hat. `tool_choice: "none"` **ohne** Tools sowie ein Chat **ohne** Tools und ohne Textpfad-Wahl liefern die Modellantwort unverändert (Byte für Byte) aus.

---

## 3. Post-Tool Result Guard (`_apply_post_tool_guard`)

Verhindert Endlos-Schleifen oder falsche Erfolgsmeldungen:
- **Fehler im Tool-Result (`error:`, `cannot parse`, `failed`):**  
  Injiziert eine System-Warning: *"TOOL_RESULT_ERROR: The latest tool result contains an error. Do NOT claim success. Issue a corrected tool call or report the failure."*
- **Erfolg im Tool-Result:**  
  Injiziert: *"NO_FURTHER_TOOL_CALLS: Produce the final user-facing answer."*

---

## 4. Resilience & Retry-Schleife ([`academicai/provider.py`](../../academicai/provider.py))

HTTP-Aufrufe an das AcademicAI-Backend sind gegen transiente Netzwerkfehler abgesichert:
- **Retry-Limit:** `ACADEMICAI_RETRY_MAX` (Default: 2 Wiederholungen).
- **Backoff:** Exponentielles Backoff (`RETRY_BASE_MS * 2^attempt`) bei HTTP 502/503/504 oder `httpx.TransportError`.
- **Fast-Fail:** HTTP 401/403 bricht sofort ab (kein Retry bei Auth-Fehlern).

---

## 5. Cost-Monitoring & Lazy Cache Lifecycle ([`academicai/cost_monitoring.py`](../../academicai/cost_monitoring.py))

Das Modul überwacht Kosten und Quoten des AcademicAI-Backends non-blocking:
1. **Cache Read & Stale Evaluation (`get_cost_cache_with_lazy_refresh`, `is_cost_cache_stale`):**
   - Eingehende Requests lesen den bestehenden Cache via `read_cost_cache`.
   - Ist der Cache älter als `COST_CACHE_TTL_SECONDS` (Default: 600s), wird ein asynchroner Refresh im Hintergrund angestoßen (`refresh_cost_cache_background`).
2. **Asynchroner Live-Snapshot (`fetch_cost_snapshot`):**
   - Ruft `GET /api/v1/cost/` am AcademicAI-Backend mit konfigurierten Credentials ab.
   - Extrahiert `total_cost`, `total_clients` und `cost_entries` via `_extract_cost_summary`.
3. **Atomares Schreiben (`write_cost_cache`):**
   - Schreibt den neuen Cache atomar (`tempfile` + `os.replace` mit Windows-Retry und `_cost_lock`), um Race Conditions zwischen parallelen Requests zu verhindern.
4. **Header-Generierung (`build_cost_headers`):**
   - Injiziert `X-AcademicAI-Total-Cost`, `X-AcademicAI-Total-Clients`, `X-AcademicAI-Cost-Entries`, `X-AcademicAI-Cost-Updated-At` und `X-AcademicAI-Cost-Stale` in ausgehende Chat-Responses.

---

## 6. Runtime-Lifecycle & Health-Check-Pipeline ([`academicai/runtime.py`](../../academicai/runtime.py))

Verwaltet den Server-Daemon-Lifecycle und die Überwachung der Upstream-Verbindung:

1. **Server-Startup (`_on_startup`):**
   - Ruft `validate_config()` zur Integritätsprüfung des Proxy-API-Keys auf.
   - Ruft `_write_pid_file()` auf, stellt sicher, dass das Zielverzeichnis existiert, und schreibt die aktuelle Prozess-PID atomar in `PID_FILE`.
2. **Server-Shutdown (`_on_shutdown`):**
   - Ruft `_cleanup_pid_file()` auf. Prüft, ob die Datei existiert und deren Inhalt exakt der aktuellen PID entspricht, bevor sie gelöscht wird (verhindert Löschung fremder/neuerer Daemon-Dateien).
3. **Health-Check-Workflow (`GET /health`):**
   - Ruft `_check_backend_health()` auf:
     - Prüft `HEALTH_CHECK_BACKEND`. Falls deaktiviert, Rückgabe von `{"enabled": False, "ok": None}`.
     - Falls aktiviert: HTTP-GET auf AcademicAI `/api/v1/llm/models` mit Timeout `HEALTH_CHECK_TIMEOUT_SECONDS` und Auth-Headern.
     - Ermittelt Antwortstatus und misst Request-Latenz via `time.perf_counter()`.
   - Übergibt das Ergebnis an `get_health_payload(backend)`:
     - Berechnet Gesamtstatus (`"ok"` bzw. `"degraded"` bei `enabled=True` und `ok=False`).
     - Liefert standardisiertes JSON-Payload für Monitoring und Health-Probes.

---

## 7. Logging-Initialisierung & Uvicorn-Wiring ([`academicai/logging_config.py`](../../academicai/logging_config.py))

Das Logging-Subsystem wird zentral über `configure_logging()` orchestriert:

1. **Dynamische Pfadauflösung & Vorbereitung:**
   - Ermittelt `LOG_FILE_PATH` und `ERR_FILE_PATH` über explizite Argumente, Attribute auf dem `server`-Modul oder `academicai.config`.
   - Stellt sicher, dass Zielverzeichnisse für Log-Dateien existieren (`Path.mkdir(parents=True, exist_ok=True)`).
2. **Sauberes Teardown existierender Handler (`close_handlers`):**
   - Schließt offene File-Handler und dereferenziert sie vom Root-Logger sowie allen Uvicorn-Loggern, um gesperrte Dateihandles unter Windows zu vermeiden.
3. **Handler-Initialisierung & Root-Logger-Konfiguration:**
   - Instanziiert `TimedRotatingFileHandler` für Standard-Logs (täglich, 30 Tage Retention, UTF-8, `delay=True`) und Error-Logs (täglich, 30 Tage Retention, Level `ERROR`, UTF-8, `delay=True`); mit `delay=True` entsteht die Log-Datei erst beim ersten Log-Record.
   - Instanziiert `StreamHandler(sys.stdout)` für Konsolen-Ausgaben.
   - Formatiert alle Handler mit `%(asctime)s %(levelname)s %(message)s`.
   - Registriert alle drei Handler am Python Root-Logger (`logging.getLogger()`).
4. **Uvicorn-Logger-Wiring:**
   - Konfiguriert die Logger `uvicorn`, `uvicorn.error` und `uvicorn.access`.
   - Setzt `propagate = False` und weist ihnen die gemeinsamen rotierenden File- und Konsolen-Handler zu.
5. **Server-Synchronisation:**
   - Spiegelt die aktiven Handler- und Logger-Instanzen (`info_handler`, `error_handler`, `console_handler`, `root_logger`, `log`) auf das `server`-Modul für vollständige Rückwärtskompatibilität.

---

## 8. Humanization Flow & Zweiter Pass ([`academicai/humanization.py`](../../academicai/humanization.py))

Verwandelt strukturierte Tool-Ausgaben für menschliche Chat-Kanäle in natürliche Konversationstexte:

1. **Zielkanal-Klassifizierung (`is_human_readable_target`):**
   - Prüft System-Prompts auf bekannte Messenger- und Chat-Tags (`channel=whatsapp`, `telegram`, `signal`, `discord`, `slack` etc.) sowie OpenClaw-Metadaten (`conversation info`, `is_group_chat`, `sender`).
   - Maschinen-Override: Enthält die Benutzeranfrage ein Cron-Präfix (`[cron:`), wird Humanisierung strikt unterdrückt (`False`).
2. **User-Query-Extraktion (`last_user_text`):**
   - Extrahiert die letzte Benutzeranfrage aus der Historie (unterstützt Plain-String und strukturierte Content-Parts via `extract_text_content`).
3. **Zweiter LLM-Pass (`run_humanization_pass`, `build_humanization_messages`):**
   - Bei aktiver Humanisierung (`ENABLE_HUMANIZATION_PASS=True`) und erkanntem Human-Kanal:
   - Erstellt einen dedizierten Prompt (`build_humanization_messages`), der das Modell anweist, strukturierte JSON-/Tool-Ergebnisse in eine prägnante, natürliche Antwort ohne Metadaten oder Codeblöcke umzuschreiben.
   - Führt den Request asynchron über `run_in_threadpool(completion, ...)` aus (unterstützt synchrone und asynchrone Callables).
   - Bei Fehlern oder leerer Rückgabe erfolgt ein fehlertoleranter Fallback auf die First-Pass-Antwort.

---

## 9. Test- & Regressionsarchitektur ([`tests/`](../../tests/))

Die Test-Suiten decken die sensiblen Transformations- und Sicherheitsheuristiken ab und sichern die Schnittstellenverträge vor Refactorings:

| Test-Suite | Testfokus & Schutzbereich |
| :--- | :--- |
| `test_characterization_endpoints.py` | Charakterisierungssuite für öffentliche Schnittstellenverträge (`GET /health`, `GET /internal/cost-status`, `GET /internal/opencode-models`, `GET /v1/models`, `POST /v1/chat/completions`) mittels `fastapi.testclient.TestClient`. |
| `test_tool_emulation.py` | E2E- & Kern-Tests für JSON-Mode Responses und Fallback-Formatierer. |
| `test_tool_emulation_unit.py` | Unit-Tests für TypeScript-Style Tool-Signaturen, Prompt-Injektion je Toolwahl, JSON-Repair Sanitization (Trailing Commas, Escapes) und `<tool_result>` XML-Tags. |
| `test_tool_choice_enforcement.py` | Vertrag der Toolwahl-Durchsetzung auf beiden Routen (JSON **und** SSE): `none`, benannte Wahl, `required`, `auto`, `allowed_tools` (verschachtelt und flach, `auto` und `required`), `parallel_tool_calls` (`false`, explizit `true`, unset, nicht-boolescher Wert), nicht-objektfähige Argumente, fehlender `arguments`-Schlüssel (mit und ohne Pflichtparameter im Schema), nicht interpretierbare Wahl und hosted tools (parametrisiert über den `_HOSTED_TOOL_TYPES`-Satz des Moduls). Gegen stille Koerzierung: ein Tool-Name neben `auto`/`none`/`required` und der Schlüssel `allowed_tools` neben einem anderen Typ (`none`, `required`, `function`, `web_search`) sind `400` `unsupported_tool_choice` auf beiden Routen, mit Positivkontrolle für die gültigen `allowed_tools`-Formen und `{"type":"Required"}`. Jeder Upstream-Aufruf wird mitgeschnitten, sodass Abweisungen belegen, dass kein Backend-Call stattfand, und Angebotsprüfungen („nur diese Signatur im Prompt“, „kein Katalog unter `none`“) direkt am abgefangenen `messages`-Body laufen; Erfolgs- und SSE-Fälle prüfen die Client-Antwort. Dazu die Regressionen, dass ein Chat **ohne** Tools **und** ein `none`-Request **ohne** Tools eine JSON-Antwort unverändert ausliefern, während `none` **mit** Tools die dokumentierte Human-Umschreibung behält. |
| `test_tool_choice_strict_schema.py` | Tabellenvertrag der Spec T1d: jede Zeile deklariert zu jedem Schlüssel einen Typ, jede Ebene einen Schlüsselsatz, jedes `example` selektiert sich selbst und erzeugt den deklarierten Zustand; Fremd-/Tippfehl-Schlüssel sind auf **jeder** Ebene ein `400` mit vollem Pfad; falsche Werttypen, leere/Whitespace-Werte und hosted/unbekannte Typen werden mit Pfad und Erwartung benannt; `validate_canonical` liest keine Rohdaten; das Entfernen einer Tabellenzeile macht ihre Form unkenntlich (Mutationsprobe). Dazu die Fix-Runde zu Review PR #13: Messung gegen die Traversierung (`parameters` wird nie betreten, 20/40/80 Einträge × Tiefe 300 und Tiefe 900 bleiben unter einer Sekunde bzw. werden abgewiesen, kein `RecursionError`), die Eintrags- und Größenprüfung der `tool_choice`-Teilmenge im Request-Guard (vor jeder Auswertung; `413` für Größe, `422` für einen Nicht-Objekt-Eintrag — statt der 48-Sekunden-Blockade) und die Entry-`type`-Aufzählung (nur `function`, hosted Eintrags-Typ ist ein eigener `400`). |
| `test_tool_choice_canonical.py` | Strukturvertrag der Restrukturierung (Spec T1b + T1c): `translate_tool_choice` als **interpretierender Rohleser**, die dokumentierte Präzedenz je ein Test, die **Totalität** über das Kreuzprodukt aus `type` (fehlend/String/Case-Varianten/`function`/`allowed_tools`/hosted/unbekannt/Nicht-String) × `allowed_tools` (fehlend/leer/eins/mehrere/überlappend/ungültiger `mode`) × `function`-Name (fehlend/leer/gesetzt/geflacht) × `parallel_tool_calls` (fehlend/`true`/`false`/Nicht-Bool) gegen einen unabhängigen Orakel-Ausdruck („gültiger Zustand" oder „400 mit benanntem Grund", nie eine stille Auslegung). Dazu die T1c-Achsen: **Schlüssel-Eigentum** je Form (jeder Fremd-/Tippfehl-Schlüssel ist ein `400`, das ihn und die erlaubten Schlüssel nennt), `mode`/`tools` **nur** in der flachen `allowed_tools`-Form, zwei widersprüchliche Namensschreibweisen → `400`, `allowed_tools` alles-oder-nichts (ein unbrauchbarer Eintrag oder leere Liste → `400`; Duplikate in Client-Reihenfolge entdoppelt) und ein erweitertes Kreuzprodukt aus `type` × flachem `mode`/`tools` × zweitem Namen × `allowed_tools`-Einträgen × `parallel_tool_calls`. Baseline-Kompatibilität (`{"type":"auto"}` wie `"auto"`, benannte Wahl in drei Schreibweisen, `{"type":"function"}` ohne Namen ist ein Fehler) und fünf AST-Guards: `app.py`/`responses.py` lesen die Rohschlüssel nicht, kein anderes Paketmodul die beiden wahl-exklusiven Schlüssel (`allowed_tools`/`mode`) liest, und `type`/`function`/`name` nur in den vier gescannten Modulen geprüft werden (`app.py`, `responses.py`, Enforcement, `tool_emulation.py`), im Enforcement-Modul liest außer `translate_tool_choice` (samt delegierter Helfer) nur die **benannte** Ausnahme `limit_tool_choice_subset` (und nur `allowed_tools`, rein begrenzend), und ein **receiver-agnostischer** Scan tötet den umbenannten Parameter-Leser (`payload.get("type")`) in den Tool-Choice-Helfern von `tool_emulation.py` — mit einer Nicht-Vakuum-Gegenprobe. |
| `test_multi_step_tool_emulation.py` | Mehrstufige Handoffs: Tool Call → Result → Next Call → Final Answer. |
| `test_post_tool_guard.py` | Verhindert Endlosschleifen nach Tool-Fehlern oder phantomhaften Folgeaufrufen. |
| `test_humanization_flow.py` | Unit- & Integrationstests für `academicai/humanization.py`: Zielkanal-Erkennung (`is_human_readable_target`: Messenger/OpenClaw vs. Cron-Override), User-Text-Extraktion (`last_user_text`: String, Multi-Part, Fallbacks), Prompt-Konstruktion (`build_humanization_messages`), Pass-Ausführung (`run_humanization_pass`: Erfolg, Fehler-Fallback, Empty-Content, Async-Callables) sowie Chat-Endpoint-Integration (`ENABLE_HUMANIZATION_PASS` Toggle). |
| `test_hardening_security_runtime.py` | Schutz gegen Klartext-Leakage, Insecure Key Detection, Request-Guards & Payload-Limits. |
| `test_transformation_sticky_system.py` | Korrektes Prependen von System-Prompts an erste User-Message (Azure Prefix Caching). |
| `test_config.py` | Validiert Standardwerte, Env-Override, sicheren Import ohne fatalen Crash, Insecure-Key-Validierung und Rückwärtskompatibilität. |
| `test_request_guards.py` | Validiert Inbound-Payloads (422/413), JSON-Größenlimits, Token-Bucket Rate-Limiting (429), Bucket-Sweep / TTL-Cleanup gegen unbegrenztes Speicherwachstum sowie Server-Re-Exports. |
| `test_cost_monitoring_unit.py` | Unit-Tests für akademische Kostenüberwachung: Parsing (`_safe_float`, `_parse_iso_ts`), Payload-Extraktion (`_extract_cost_summary`), Stale-Prüfung (`is_cost_cache_stale`), Header-Generierung (`build_cost_headers`), atomare Cache-Roundtrips, Thread-Sicherheit und Server-Re-Exports. |
| `test_cost_calculation_unit.py` | Unit-Tests für 24h-Modellkatalog (`ModelCatalog`) und hochpräzise `Decimal`-Kostenberechnung (`calculate_request_cost`): 1k-Token-Normalisierung, 24h-TTL, atomare JSON-Dateipersistenz, per-request-Kosten, Tiered-Model-Erkennung, Token-Grenzwerte (`context_window`, `output_token_limit`), OpenAI-Format-Generierung und Header-Formatierung. |
| `test_opencode_costs_unit.py` | Unit-Tests für die opencode-kompatible Kostenzuordnung (`build_opencode_cost_map`): exakte pro-1.000.000-Token-Konvertierung (kein Float-Rauschen), Baseline-Raten, optionale `context_over_200k`-Ausgabe nur bei vorhandener `long_context`-Preisstufe, Null-Preise und Multi-Modell-Keying. |
| `test_local_cost_tracker_unit.py` | Unit-Tests für persistenten lokalen Kosten-Speicher (`LocalCostStore`): Exakt-einmal-Abrechnung, Aggregationen (`all_time`, `today`, `this_month`, `by_model`, `by_client`), Ringpuffer-Grenzwerte (500), Datenschutz-Sanitization (keine Prompts/Keys), atomare Dateipersistenz und Thread-Sicherheit. |
| `test_local_cost_tracker_tz.py` | Zeit-Semantik für Wien-Lokalzeit: `local_day_month_keys` (DST-korrekt CEST/CET, Tages-/Monatsgrenzen), Bucket-Zuordnung in `record_request`/`get_status_payload` über lokalen Key, UTC-Restregression (`recent_requests`/`updated_at`) und Persistenz-Format-Guard. |
| `test_cost_headers.py` | Integrationstests für Kosten-Header: Überprüfung aller `X-AcademicAI-*-Cost`-Header in Chat Completions, SSE-Streaming, Responses API und Deaktivierungs-Toggle (`ENABLE_LOCAL_COST_TRACKING=False`). |
| `test_runtime_unit.py` | Unit-Tests für Laufzeit-Lifecycle: PID-File-Erstellung und -Bereinigung mit PID-Matching, Backend-Health-Checks (Erfolg, Timeout, Fehler, Deaktivierung), Health-Payload-Generierung (`ok`/`degraded`) und Server-Re-Exports. |
| `test_logging_config_unit.py` | Unit-Tests für Logging-Konfiguration: Formatter, rotierende File-Handler (Info & Error), Konsolen-Handler, Uvicorn-Logger-Wiring (propagate=False), dynamische Pfadauflösung, Windows-kompatibles Schließen via close_handlers und Server-Re-Exports. |
| `test_app_unit.py` | Unit-Tests für Application Factory (`create_app`), modernen ASGI-Lifespan (Startup/Shutdown Hooks, Starlette TestClient), Routing-Delegation (`/health`, `/internal/cost-status`, `/internal/opencode-models`, `/v1/models`, `/v1/chat/completions`), Fehlerbehandlung (502) sowie `apply_post_tool_guard` und Server-Re-Exports. |
| `test_responses_api.py` | Umfassende Suite für OpenAI Responses API (`POST /v1/responses`): Normalisierung (Top-level instructions, strukturierte input-Items, flat/nested tools), Validierung (422/413), Non-Streaming Serialization, vollständige SSE-Event-Sequenz, Rust-kompatibles Token-Accounting (`input_tokens`/`output_tokens`), Authentifizierung und Multi-Turn-Tool-Roundtrip mit sandbox-basiertem `function_call_output`. |
| `run_local_tests.ps1` | Lokaler Test-Runner mit drei Modi: **offline** (Default) führt `pytest -q -m "not e2e"` über den Discovery-Scope `tests/` aus, ganz ohne `.env`/Backend-Zugangsdaten und ohne Serverstart; **e2e** startet eine eigene Instanz auf `ACADEMICAI_TEST_PORT` (Default `11436`), führt `pytest -q -m e2e` aus und stoppt im `finally` nur diese Instanz; **all** führt offline und danach e2e aus. |


### Offline-/E2E-Ausführung (`run_local_tests.ps1`)
- **Offline (`-Mode offline`, Default):** `pytest -q -m "not e2e"` über den Discovery-Scope `tests/` (`pytest.ini`: `testpaths = tests`). Die Auswahl erfolgt über den Marker, nicht über eine feste Dateiliste, sodass alle nicht-e2e-Module mitlaufen. Der Lauf lädt weder `.env` noch `.env.localtest`, benötigt keine Backend-Zugangsdaten und startet oder stoppt keinen Server; der Exit-Code ist der von pytest.
- **E2E (`-Mode e2e`):** benötigt `ACADEMICAI_BASE_URL`, `ACADEMICAI_CLIENT_ID` und `ACADEMICAI_CLIENT_SECRET` (Prozess-Env, sonst `.env.localtest`, sonst `.env`; nur dieser Zweig liest die Dateien). Der Runner wählt den Port aus `ACADEMICAI_TEST_PORT` (Default `11436`), setzt `ACADEMICAI_TEST_BASE_URL=http://127.0.0.1:<port>` **immer** aus dem aufgelösten Port und bricht vorher mit Exit 1 ab, wenn eine vorbelegte Basis-URL einen anderen Port oder den Live-Port `11435` nennt. Danach startet `start_test_server.ps1` (PID-Datei `.test-runtime/server-<port>.pid`) und `pytest -q -m e2e` läuft. Im `finally` beendet `stop_server.ps1` mit `ACADEMICAI_PROXY_PORT=<port>` und `ACADEMICAI_PID_FILE=.test-runtime/server-<port>.pid` ausschließlich diese Instanz.
- **All (`-Mode all`):** erst offline, dann e2e.
- **Marker & Fixtures:** `tests/test_tool_roles.py` ist `e2e`-markiert und import-/collection-sicher (der HTTP-Aufruf liegt im Test, nicht beim Import); die isolierte Testbasis liefert `tests/_local_env.py`. `tests/conftest.py` setzt vor jedem Lauf einen expliziten Test-Proxy-Schlüssel (`ACADEMICAI_PROXY_API_KEY`), damit die Suite nicht vom fail-closed Default abhängt. Die Testinstanz löst ihren Schlüssel in der Reihenfolge Prozess-`ACADEMICAI_TEST_PROXY_API_KEY` > Testwert aus `.env.localtest` > geerbter Produktionsschlüssel (dann Fail-closed-Validierung) auf; siehe [`effects.md`](effects.md) §2.
- **Instanzgebundene Isolationstests:** `tests/test_server_isolation.py` startet echte Server auf freien Fremdports und braucht einen schreibbaren Repo-Root. „Live“ verlangt **beides**: eine `server.pid` im Repo-Root, deren PID zu einem lebenden `server.py` dieses Repositorys gehört, **und** dass genau diese PID den Listen-Socket auf `11435` besitzt (`Get-NetTCPConnection -LocalPort 11435 -State Listen` → `OwningProcess`). Trägt ein `server.py` dieses Repositorys den Port nicht selbst, ist es fremd und bleibt ein harter Fehler ebenso wie eine nicht zuordenbare PID; nur im echten Live-Fall skippen diese Tests mit klarer Begründung. In einer wegwerfbaren Lane laufen sie vollständig.


### Sicherheits-Baselines der Testumgebung
- **Test-Discovery-Scope (`pytest.ini`):** Über `testpaths = tests` wird Pytest angewiesen, Tests ausschließlich im Verzeichnis `tests/` zu suchen. Dadurch werden Diagnose- und Connectivity-Skripte im Root-Verzeichnis (wie `test_models_connectivity.py`) von der Testausführung ausgeschlossen.
- **Test-Port-Isolation (`tests/_local_env.py`):** Als Fallback für `ACADEMICAI_TEST_BASE_URL` ist Port `11436` (`http://127.0.0.1:11436`) vorkonfiguriert. Dies verhindert versehentliche Netzwerkaufrufe gegen eine parallel laufende produktive Instanz auf Port `11435`, falls Umgebungsvariablen nicht explizit gesetzt sind.


---

## 10. opencode-Config-Sync (opencode V2) ([`academicai/opencode_config_sync.py`](../../academicai/opencode_config_sync.py))

Hält die statischen `cost`-Felder der globalen opencode-Config mit dem lokalen Modellkatalog synchron (Ersatz der Plugin-Mechanik ab opencode 2.0; siehe [`../decisions/0002-opencode-v2-cost-sync.md`](../decisions/0002-opencode-v2-cost-sync.md)).

### Lifespan-Startup-Schritt (`run_opencode_config_sync`)
1. Nach `write_pid_file()` läuft im Lifespan [`academicai/app.py`](../../academicai/app.py) ein **best-effort** `run_opencode_config_sync()`.
2. Der Lauf löst `_default_opencode_config_path()` auf (Hierarchie: Env `ACADEMICAI_OPENCODE_CONFIG_FILE` → `XDG_CONFIG_HOME/opencode/opencode.json` → home-relativ `~/.config/opencode/opencode.json`), lädt den `ModelCatalog` (`get_model_catalog`) und ruft `sync_opencode_config(path, catalog)` auf.
3. Jede Exception wird zu einer strukturierten Warnung (`event: opencode_config_sync`) degradiert; der Proxy-Start wird nie blockiert.

### Sync-Ablauf (`sync_opencode_config`)
1. **Read & Parse:** Datei als reines JSON lesen; fehlende/unlesbare/unparsbare Datei oder fehlender Anbieter-Block → Warnung, kein Write.
2. **Patch:** Für jede ID in `provider.academicai.models`, die im Katalogpreis-Mapping (`build_cost_patch`) vorkommt, `cost` setzen; unbekannte IDs unverändert.
3. **Dead-Plugin-Entry-Removal:** Einträge, deren forward-slash-normalisierter Pfad auf eine Datei unter `integrations/opencode/` zeigt, aus `plugin` entfernen (leere Liste bleibt `[]`).
4. **Idempotenz:** Nur bei tatsächlicher Byte-Änderung atomar schreiben (`tempfile` + `fsync` + `os.replace` mit Windows-Sharing-Retry).

### CLI-Runbook (`python -m academicai.opencode_config_sync`)
- **Aufruf:** `python -m academicai.opencode_config_sync --config <pfad>`.
- **Exit-Codes:** `0` = Erfolg/No-op (genau eine JSON-Zeile auf stdout), `1` = Parse-/Schreibfehler (Meldung auf stderr, kein Traceback), `2` = Argumentfehler (argparse).
- **Logging-Isolation:** Die CLI hängt Root-/Uvicorn-Handler ab und nutzt einen `NullHandler`, damit kein Logfile im cwd entsteht und stdout nur die JSON-Zeile enthält.
- **Idempotenz-Prüfung:** Ein zweiter Lauf gegen dieselbe Datei liefert `changed: false` und schreibt nicht.



