# AcademicAI Proxy — System Map

> **Typ**: ICM Form 6 (`system-map`)  
> **Ziel**: Kompakte, agentenlesbare Architekturkarte des `AcademicAI-Proxy` zur Vermeidung von Context-Bloat und Attention Drift bei Refactorings und Feature-Erweiterungen.  
> **Gültig für**: Repository Root (relativ)

---

## 1. Systemübersicht

Der **AcademicAI Proxy** ist ein lokaler HTTP-Reverse-Proxy (FastAPI/Uvicorn), der das universitäre Backend von [AcademicAI](https://www.acomarket.at/de/portfolio/projekte/academic-ai) als OpenAI-kompatible API auf Port `11435` bereitstellt. Er emuliert Function Calling / Tool Calling für Agenten-Harnesses (wie OpenClaw, Antigravity, Codex, OpenCode), da das Backend selbst keine nativen Tools unterstützt. Für OpenCode liefert der Endpoint `GET /internal/opencode-models` zusätzlich die Modellpreise. Auf **opencode 1.18.x** injiziert das Client-Plugin `integrations/opencode/` sie in den Session-Kostenzähler (`$ Spent`); ab **opencode ≥ 2.0** schreibt der Proxy-Config-Sync die Preise direkt in die globale opencode-Config ([ADR 0002](../decisions/0002-opencode-v2-cost-sync.md)).

```
┌──────────────────────────────────────────────┐
│ Clients (OpenClaw, Antigravity, Curated UI)  │
└──────────────────────┬───────────────────────┘
                       │ OpenAI-kompatibler HTTP / SSE
                       ▼
┌──────────────────────────────────────────────┐
│ AcademicAI Proxy (Port 11435 / Test: 11436)  │
│  ├─ server.py (CLI Runner & Re-Exports)      │
│  ├─ academicai/app.py (FastAPI App & Routes) │
│  └─ academicai/ (Config, Guards, Emulation,  │
│                  Cost, Runtime, Logging, ...)│
└──────────────────────┬───────────────────────┘
                       │ AcademicAI REST API + Azure Prefix Cache
                       ▼
┌──────────────────────────────────────────────┐
│ AcademicAI Backend (Azure OpenAI Stack)      │
└──────────────────────────────────────────────┘
```

---

## 2. Navigationsmatrix der System Map

Die Architektur ist nach dem dreidimensionalen ICM-Kartenmodell (`objects`, `processes`, `effects`) strukturiert:

| Dimension | Dokument | Inhalt |
| :--- | :--- | :--- |
| **Nomen** (Struktur & Zustand) | [`objects.md`](objects.md) | Datenmodelle, Inbound-/Outbound-Schemas, Token-/Error-Typen, Config-Strukturen |
| **Verben** (Ablauf & Transformation) | [`processes.md`](processes.md) | Request-Lifecycle, Tool-Emulation-Pipeline, SSE-Streaming-Generator, Heuristiken |
| **Seiteneffekte** (Umwelt & Grenzen) | [`effects.md`](effects.md) | AcademicAI-Netzwerkcalls, Port-Bindings (11435/11436), Daily Log Rotation, File-Locks |
| **Architektur-Konzepte** | [`../architecture/concept-tool-emulation.md`](../architecture/concept-tool-emulation.md) | Detailliertes Architekturkonzept zur Tool-Emulation |
| **Modularisierungsplan** | [`../architecture/modularization-plan.md`](../architecture/modularization-plan.md) | Zusammenfassung der Modularisierung von `server.py` in Domänenmodule |

---

## 3. Architektur-Invarianten für Agenten

1. **Tool-Emulation ist heuristisch:** Tool-Aufrufe werden über Prompt-Injektion und JSON-Extraktion emuliert ([`academicai/tool_emulation.py`](../../academicai/tool_emulation.py)), nicht deterministisch im Modellkern. Die grundlegenden Emulations-Heuristiken wurden nicht intentionally verändert.
2. **Port-Isolation beachten:** Der reguläre Service bindet `11435`. Automatische Tests laufen isoliert auf Port `11436` ([`run_local_tests.ps1`](../../run_local_tests.ps1)).
3. **Keine verhaltensändernden Eingriffe in Tool-Logik:** Client-Sicherheitsregeln und Tool-Ausführungsprüfungen gehören in die aufrufenden Agenten-Harnesses; der Proxy emuliert standardkonforme Schnittstellenverträge und hält Inbound-Schutzgrenzen ein.
4. **Azure Prefix Caching:** System-Prompts werden an den Kopf der ersten User-Message gemergt, um den Cache-Hit am AcademicAI Azure-Backend zu sichern.
5. **Relative Pfade:** Generell keine absoluten maschinen- oder benutzerspezifischen Pfade (`C:\...`, `D:\...`) in Code oder Doku verwenden; alle Pfade müssen relativ zum Repository-Root sein (öffentliches GitHub-Repository).
