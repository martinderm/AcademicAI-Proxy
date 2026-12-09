# ADR 0002: opencode-V2-Kostensynchronisation (Config-Sync statt Plugin)

- **Status:** Accepted
- **Nachtrag 2026-12-09 (Währung):** Die in §Konsequenzen genannte 1:1-Übernahme
  („Werte sind EUR") ist überholt. Die Zahlen sind **USD-Listenpreise der Quelle
  `AcademicAI /api/v1/llm/models`**, ohne Umrechnung und ohne Kurs; der
  Cost-Header meldet `USD`. Siehe T3b.
- **Datum:** 2026-10-04
- **Kontext:** AcademicAI-Proxy / opencode-Integration (V2)
- **Vorgänger:** [ADR 0001](0001-opencode-cost-integration.md) (Plugin-Mechanik, gültig für opencode 1.18.x)
- **Betroffene Artefakte:** `academicai/opencode_config_sync.py`, `academicai/app.py` (Lifespan-Startup), `academicai/cost_calculation.py` (Modellkatalog), globale opencode-Config

## Kontext

ADR 0001 band die Preis-Injektion an den `config`-Hook eines opencode-Plugins
(JS/ESM). Dieser Mechanismus funktioniert nur auf der damals verifizierten
opencode-1.18.31-Linie. Gegen den echten opencode-2.0.22-Binary (hermetisch,
Mock-OpenAI-Backend auf Port 11499) verifizierte Spike-Ergebnisse:

1. **v1-Plugin-Shape wird abgelehnt.** Named-Export-Plugins (`export const X = …`)
   scheitern beim Laden mit
   `Plugin must export a default definition with an id and an effect or setup function. (Missing key at ["default"]["effect"]/["setup"])`.
2. **`plugin`-Array erwartet Verzeichnisse.** Ein Dateipfad-Eintrag führt zu
   `configured plugin path must be a directory`, gefolgt von Warnung und
   Load-Abbruch.
3. **`config`-Hook wird in 2.0.22 nicht aufgerufen.** Ein valides
   `{id, setup}`-Plugin lädt fehlerfrei, der Hook wird jedoch nie ergriffen
   (Proof-File fehlt); `cost` bleibt `0`.
4. **`provider.models`-Hook (`ProviderHook`) wird in 2.0.22 nicht angerufen**
   (gleicher Proof-Mechanismus).
5. **Statische Config-`cost` wirkt exakt.** opencode 2.0.22 berechnet
   Session-Kosten als
   `(nonCacheInput·input + cacheRead·cache_read + (output+reasoning)·output) / 1e6`
   und wendet `context_over_200k` als `tier {type: "context", size: 200000}` an.
6. **opencode 2 beobachtet die Config** (Event `config.updated`) und lädt sie
   zur Laufzeit neu.

Damit ist der Plugin-Weg auf 2.0.22 tot, während die **statische**
`provider.academicai.models.<id>.cost`-Konfiguration die Session-Kosten exakt
wiedergibt. Preishoheit und -berechnung bleiben im Proxy.

## Entscheidung

1. Der **Proxy synchronisiert** die statischen `cost`-Felder in die **globale
   opencode-Config** (`provider.academicai.models.<id>.cost`) — kein Plugin.
2. Zielpfad-Auflösung (`_default_opencode_config_path`):
   1. Override-Umgebungsvariable `ACADEMICAI_OPENCODE_CONFIG_FILE` (setzt den
      Pfad vollständig, gewinnt immer);
   2. `XDG_CONFIG_HOME` (nicht-leer) → `<XDG>/opencode/opencode.json`
      (das ist auf dem Einsatzhost die reale Config-Lage);
   3. sonst home-relativ `~/.config/opencode/opencode.json`.
3. Der Sync (`academicai/opencode_config_sync.py`, `sync_opencode_config`) ist
   **idempotent** (nur Schreiben bei tatsächlicher Byte-Änderung) und **atomar**
   (`tempfile` + `fsync` + `os.replace` mit Windows-Sharing-Retry).
4. Der Sync **entfernt den toten Plugin-Datei-Eintrag** aus `plugin`
   (forward-slash-normalisierter Vergleich auf das Installationsverzeichnis
   `integrations/opencode/`); eine leere Liste bleibt als `[]` bestehen.
5. Nur IDs, die **sowohl** in `provider.academicai.models` **als auch** im
   Katalog vorkommen, werden gepatcht; unbekannte IDs bleiben unverändert. Kein
   `provider.academicai.models`-Block → No-op (kein Anlegen).
6. Bei fehlender, undekodierbarer oder unparsbarer Datei bzw. fehlendem
   Anbieter-Block: strukturierte Warnung, **kein Write**. Der Aufruf ist
   best-effort und blockiert den Proxy-Start nie.
7. CLI: `python -m academicai.opencode_config_sync --config <pfad>`
   (Exit `0` bei Erfolg/No-op, `1` bei Parse-/Schreibfehler ohne Traceback,
   genau eine JSON-Zeile auf stdout).
8. Die Plugin-Datei `integrations/opencode/academicai-cost-plugin.js` bleibt
   **nur für opencode-1.18.x-Bestandsinstallationen** erhalten und wird dort als
   veraltet geführt. Der Veraltet-Status ist im Header von
   [`integrations/opencode/README.md`](../../integrations/opencode/README.md) und
   in [ADR 0001](0001-opencode-cost-integration.md) dokumentiert; die Plugin-Datei
   selbst bleibt für 1.18.x unverändert.

## Optionen

| Option | Bewertung |
| :--- | :--- |
| **A: Proxy-Config-Sync** (gewählt) | Statische `cost`-Felder wirken auf 2.0.22 exakt, inkl. `context_over_200k`-Tier; Preishoheit bleibt in Python; deterministisch und ohne Fremd-Laufzeit. Preis: der Proxy editiert eine Nutzerkonfiguration. |
| B: opencode-V2-Plugin (`{id, setup}`) | Wird von 2.0.22 geladen, aber `config`-/`provider.models`-Hooks werden nicht aufgerufen — keine Kostenwirkung. Verworfen. |
| C: Plugin-Datei im `plugin`-Array | 2.0.22 verlangt Verzeichnis-Einträge; ein Datei-Eintrag bricht den Load ab. Verworfen. |
| D: Manuelles Pflegen der Config | Sofort veraltet und fehleranfällig. Verworfen. |

## Begründung

- Die hermetischen Spike-Läufe belegen, dass nur die **statische** Config-`cost`
  auf 2.0.22 wirkt; genau diese schreibt der Proxy-Sync.
- Der Sync wiederverwendet die bestehende Projektion
  `build_opencode_cost_map` aus `academicai/opencode_costs.py` — die Preislogik
  bleibt SSOT in Python, es entsteht keine zweite Rechenquelle.
- Atomares, idempotentes Schreiben und das Dead-Entry-Removal halten die
  Nutzerkonfiguration stabil und räumen den unwirksamen Plugin-Eintrag auf.

## Konsequenzen

- **Positiv:** `$ Spent` zeigt auf opencode 2.0.22 die realen Proxy-Kosten
  (statische Config wirkt exakt); die Long-Context-Rate wird angewandt; der
  Proxy-Start bleibt ausfallsicher (Warnung statt Abbruch); kein Secret in
  Dateien.
- **Grenzen (dokumentiert):**
  - **Cache-Preise bleiben `0`.** Der Proxy kennt keine Cache-Preisstufen; die
    Formel gewichtet `cacheRead` dann mit `0`, wodurch `$ Spent` bei Cache-Hits
    **unterschätzt**.
  - Anzeige ist `$`, Werte sind EUR (1:1, keine Umrechnung).
  - `per_request_cost` ist im opencode-Schema nicht abbildbar.
  - `context_over_200k` wirkt auf 2.0.22 **als Tier `size: 200000`** (hermetisch:
    `300000/500` auf `gpt-5.5` → `3.32475` = `11.0/49.5`); auf 1.18.31 war es
    inert (historischer Befund aus [ADR 0001](0001-opencode-cost-integration.md)).
  - Wirkt nur für neue Assistant-Messages; Alt-Sessions bleiben bei `0`.
- **Monatsstand bleibt proxy-seitig.** Kein neuer Endpoint; `GET
  /internal/cost-status` liefert unter `local_cost_tracking.this_month` einen
  Aggregations-Bucket (`request_count`, Prompt-/Completion-/Total-Tokens,
  `input_cost`/`output_cost`/`request_cost`) für den laufenden
  **Wien-Lokalmonat**. Intern ist der Bucket unter einem `YYYY-MM`-Monatsschlüssel
  abgelegt; der Reset erfolgt implizit zum Monatswechsel um **00:00 Ortszeit
  (Europe/Vienna)**, da nur der aktuelle Monat gefüllt wird (Human-Gate
  „Ortszeit Wien" durch den User 2026-10-04 entschieden; `today` folgt
  derselben Lokalzeit-Semantik; Zeitstempel-/`updated_at`-Felder bleiben UTC).

## Verifikation

- Hermetische Spikes gegen opencode 2.0.22 (Mock-Backend Port 11499):
  - v1-Shape abgelehnt (Named-Export-Fehler), Verzeichnis-Pflicht im
    `plugin`-Array, `config`-/`provider.models`-Hooks nicht beobachtet.
  - Statische Config-`cost`: `1000/500` → `0.022` (= 5.5/33.0).
  - `context_over_200k` → Tier `size 200000`: `300000/500` → `3.32475`
    (= 11.0/49.5).
  - Cache-Test: `105000 prompt (100000 cached) / 500 out` → `0.0465`.
- Modul-Ebene: `academicai/opencode_config_sync.py` ist per TDD abgesichert
  (Idempotenz, atomares Schreiben, Dead-Entry-Removal, Fehlerpfade,
  Lifespan-Integration; Tests unter `tests/`).

## Referenzen

- `integrations/opencode/README.md` — Plugin-Hinweis (1.18.x) & Verweis
- `docs/opencode-openchamber.md` — OpenCode/OpenChamber-Setup (V2)
- `docs/system-map/objects.md`, `processes.md`, `effects.md` — Modul, Ablauf, Schreibziel
- [ADR 0001](0001-opencode-cost-integration.md) — Vorgänger (opencode 1.18.x)
- opencode-Custom-Provider-Kosten (Upstream-Issue #17223), models.dev cost shape
