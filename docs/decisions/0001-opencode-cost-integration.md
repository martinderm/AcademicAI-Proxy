# ADR 0001: AcademicAI-Kosten im opencode Session-Panel (`$ Spent`)

> **Abgelöst für opencode ≥ 2.0 durch [ADR 0002](0002-opencode-v2-cost-sync.md).**
> In opencode 2.0.22 werden die v1-Plugin-Hooks `config` und `provider.models`
> nicht mehr aufgerufen; ab opencode 2.0 übernimmt der Proxy-Config-Sync die
> Kostenpflege. Die hier dokumentierte Plugin-Mechanik gilt nur noch für
> **opencode 1.18.x**.
>
> **Nachtrag 2026-12-09 (Währung):** Die hier beschriebene 1:1-Übernahme ist
> inhaltlich überholt. Die Zahlen sind **USD-Listenpreise der Quelle
> `AcademicAI /api/v1/llm/models`**; der Proxy rechnet nicht um und führt keinen
> Kurs. Der Cost-Header meldet `USD`. Siehe T3b und `README.md` §Preismechanik.

- **Status:** Accepted (für opencode 1.18.x; für opencode ≥ 2.0 ersetzt durch [ADR 0002](0002-opencode-v2-cost-sync.md))
- **Datum:** 2026-09-20
- **Kontext:** AcademicAI-Proxy / opencode-Integration
- **Betroffene Artefakte:** `academicai/opencode_costs.py`, `GET /internal/opencode-models`, `integrations/opencode/` (Plugin-Pfad, opencode 1.18.x)

## Kontext

Der Proxy berechnet pro Request exakte AcademicAI-Kosten (`Decimal`, EUR pro
Token, Tiers ab 128k) und persistiert sie in `data/local_cost_cache.json`.
opencode berechnet die Session-Kosten (`$ Spent`) jedoch selbst aus
`model.cost × tokens`. Für den Custom-Provider `academicai`
(`@ai-sdk/openai-compatible`) fehlen Preisdaten, weshalb der Zähler bei `0`
blieb (verifiziert an `ses_f6a6bb01...`: 4.995 Input- / 2.707 Output-Tokens,
`cost=0.0`).

Ziel: Der im Chat sichtbare `$ Spent`-Wert soll die realen Proxy-Kosten
widerspiegeln. Preishoheit und -berechnung bleiben im Proxy.

## Entscheidung

1. Der Proxy exponiert seinen `ModelCatalog` in opencodes Pro-1.000.000-Token-
   Konvention über den authentifizierten Endpoint `GET /internal/opencode-models`
   (`{"currency", "models"}`).
2. Ein schlankes **opencode-Plugin in JavaScript**
   (`integrations/opencode/academicai-cost-plugin.js`) holt diesen Endpoint beim
   Start und injiziert `cost` per `config`-Hook in die konfigurierten
   `academicai`-Modelle.
3. Die Werte werden **1:1 numerisch** übernommen (EUR-Zahlen als `$`-Anzeige),
   ohne Währungsumrechnung.
4. Die Entscheidung ist als diese ADR dokumentiert; das Verhalten wird in
   `integrations/opencode/README.md` und `README.md` beschrieben.

## Optionen

| Option | Bewertung |
| :--- | :--- |
| **A: JS-Plugin + Preis-Endpoint** (gewählt) | Laufzeit-Injektion, bleibt mit dem 24h-Katalog frisch, kein Config-Editieren, keine Duplizierung der Preislogik (Python bleibt SSOT). Preis: JavaScript in einem Python-Repo. |
| B: Statische `cost`-Felder in `opencode.json` | Einfach, aber manuell zu pflegen und sofort veraltet; `per_request`/Tiers bleiben ebenfalls limitiert. |
| C: Python-Sync-Skript schreibt `cost` in die opencode-Config | Python-nativ und deterministisch, aber es editiert Nutzerkonfiguration, erzeugt Drift und ist nur bei manuellem Lauf frisch. Als **Fallback** vorgesehen, falls A nicht funktioniert. |
| D: OpenChamber-`Settings → Usage`-Provider | Zeigt Aggregat-/Quota-Sicht statt Session-Kosten; Custom-Provider sind dort upstream nicht unterstützt (OpenChamber Issue #2327, offen) — benötigt Fork/Patch. Verworfen. |
| E: Kosten aus Response-Headern lesen | Der Proxy sendet `X-AcademicAI-Request-Cost`, aber der AI-SDK-Stack von opencode reicht Custom-Header nicht an die Kostenrechnung durch. Nicht umsetzbar ohne Upstream-Änderung. |
| F: Direkt in `opencode.db` schreiben | Fragil, greift in fremde Persistenz ein, keine Upstream-Garantie. Verworfen. |

## Begründung

- opencode ist eine Bun/Node-Anwendung; sein Plugin-System ist JS/TS-only. Der
  `config`-Hook ist der einzige Laufzeit-Weg, Preise ohne manuelles
  Config-Editieren zu injizieren.
- Der Gate-Spike (siehe `runs/…/evidence/T01.md`) bewies, dass opencode 1.18.31
  ein per Konfiguration gesetztes `cost` bei einem Custom-Provider anwendet
  (hermetisch: exakt `0.0036` bei 1000/500 Tokens und `cost.input=1.4`).
- Die Preislogik bleibt vollständig in Python; JS ist ein dünner Konsument des
  Endpoints.

## Konsequenzen

- **Positiv:** `$ Spent` zeigt reale Proxy-Kosten pro Session/Modell; Preise
  bleiben über den 24h-Katalog aktuell; kein Secret in Dateien (Key nur per
  Header); ausfallsicher (Warnung statt Startabbruch).
- **Grenzen (dokumentiert):**
  - Anzeige ist `$`, Werte sind EUR (1:1).
  - `per_request_cost` sowie Cache-Preise sind im opencode-Cost-Schema nicht
    abbildbar; `$ Spent` kann unterschätzen.
  - `context_over_200k`: Auf **opencode 1.18.31** wurde das Feld bei der
    Kostenrechnung nicht angewandt (T05, hermetisch verifiziert — historischer
    Befund); >200k-Requests liefen dort zu Baseline-Raten. Auf **opencode
    2.0.22** baut opencode daraus `tier {type: "context", size: 200000}` und
    wendet die Long-Context-Rate an (hermetisch: `300000/500` auf `gpt-5.5` →
    `3.32475` = `11.0/49.5`; siehe [ADR 0002](0002-opencode-v2-cost-sync.md)).
    Das Feld bleibt schema-konform injiziert.
  - Long-Context-Stufen (`cost.tiers`) waren auf **1.18.31** für Custom-Provider
    generell nicht abbildbar: auch das models.dev-Format `cost.tiers` (mit
    `tier: {type: "context", size: N}`) wurde ignoriert (hermetisch verifiziert,
    300k-Input-Test). Praktische Auswirkung ~0, solange der Client-Standard
    `limit.context: 128000` gilt, da Tier 2 dann nie erreicht wird.
    Auf **opencode 2.0.22** wirkt die Tier-/`context_over_200k`-Logik exakt
    (siehe [ADR 0002](0002-opencode-v2-cost-sync.md)).
    **Follow-up erledigt:** Der V2-Pfad ist mit ADR 0002 umgesetzt.
  - Wirkt nur für neue Assistant-Messages; Alt-Sessions bleiben bei `0`.
- **Wartung:** Das Plugin ist versionengebunden an opencodes Hook-API und gilt
  nur noch für **opencode 1.18.x**. Ab opencode 2.0 übernimmt der
  Proxy-Config-Sync ([ADR 0002](0002-opencode-v2-cost-sync.md)); die
  Plugin-Tests (`node --test`) bleiben für Bestandsinstallationen erhalten.

## Verifikation

- T01-Gate (hermetisch): Plugin-Mechanismus bestätigt.
- T02/T03: Modul + Endpoint, TDD, Proxy-Suite 240 passed.
- T04: Plugin, TDD (`node:test`, 24 Tests), drei Review-Runden, APPROVE.
- T05 (hermetisch, echtes Plugin gegen echten Test-Port 11436):
  - `gpt-5-mini`, 1000/500 Tokens → `cost = 0.00138` (exakt Baseline).
  - `gpt-5.5`, 300000/500 Tokens → `cost = 1.6665` (exakt Baseline; belegt,
    dass `context_over_200k` nicht angewandt wird).
  - Zusatztest mit Config-`cost.tiers` (`tier.size = 200000`), 300000/500
    Tokens → ebenfalls `1.6665` (auch `tiers` wird von 1.18.31 ignoriert).

## Referenzen

- `integrations/opencode/README.md` — Installation & Grenzen
- `docs/system-map/objects.md` — Endpoint & Modul
- `docs/opencode-openchamber.md` — OpenCode/OpenChamber-Setup
- opencode-Custom-Provider-Kosten (Upstream-Issue #17223), models.dev cost shape
