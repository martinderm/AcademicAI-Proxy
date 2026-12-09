# AcademicAI opencode Cost Plugin

> **Nur für opencode 1.18.x.** Ab opencode 2.0 werden die v1-Plugin-Hooks
> (`config`, `provider.models`) nicht mehr aufgerufen (2.0.22 verlangt zudem
> Verzeichnis-Pfade im `plugin`-Array). Der AcademicAI-Proxy synchronisiert die
> `cost`-Felder stattdessen direkt in die globale opencode-Config; dieses Plugin
> bleibt nur für **opencode-1.18.x-Bestandsinstallationen** erhalten. Details,
> Formel `(nonCacheInput·input + cacheRead·cache_read + (output+reasoning)·output)/1e6`
> und Migration: [ADR 0002](../../docs/decisions/0002-opencode-v2-cost-sync.md).

opencode kennt die Token-Preise des Custom-Providers `academicai` nicht. Ohne
`cost`-Felder bleibt der Session-Zähler `$ Spent` bei `0`. Dieses Plugin lädt
beim Start die Modellpreise des AcademicAI-Proxy und injiziert sie in die
konfigurierten Modelle.

## Dateien

- `academicai-cost-plugin.js` — das Plugin (ESM, keine Abhängigkeiten, nur Node-22+-Built-ins).
- `academicai-cost-plugin.test.mjs` — Tests mit `node:test` und `node:assert/strict`.

## Voraussetzungen

- Node.js 22 oder neuer.
- Laufender AcademicAI-Proxy (Standard: `http://127.0.0.1:11435`).
- In `opencode.json` konfigurierter Provider (Standard-ID `academicai`).

## Installation

Das Plugin ist reines ESM ohne Abhängigkeiten. Es gibt zwei gleichwertige Wege.

### Variante A — Plugin-Verzeichnis (Auto-Discovery)

opencode lädt `*.js`/`*.ts` automatisch aus den Plugin-Verzeichnissen:

- global (kanonisch): `~/.config/opencode/plugins/`
- projektlokal: `.opencode/plugins/`

opencode 1.18.31 findet zusätzlich das Singular-Verzeichnis `plugin/`
(`~/.config/opencode/plugin/` bzw. `.opencode/plugin/`). Kopieren oder
symlinken Sie die Plugin-Datei dorthin:

```text
~/.config/opencode/plugins/academicai-cost-plugin.js
```

### Variante B — `plugin`-Array in `opencode.json`

Alternativ referenzieren Sie die Datei direkt aus dem `plugin`-Array. Erlaubt
sind ein relativer Pfad (relativ zur deklarierenden Config-Datei), eine
`file://`-URL oder eine npm-Spezifikation; die Tupel-Form mit Optionen
(`["name", { ... }]`) wird ebenfalls unterstützt:

```jsonc
{
  "$schema": "https://opencode.ai/config.json",
  "plugin": ["./integrations/opencode/academicai-cost-plugin.js"]
}
```

### Umgebungsvariablen

| Variable | Pflicht | Standard | Bedeutung |
| :--- | :--- | :--- | :--- |
| `ACADEMICAI_PROXY_API_KEY` | ja | — | API-Key für `GET /internal/opencode-models`. Ohne Key wird nur gewarnt und nichts geändert. |
| `ACADEMICAI_PROXY_BASE_URL` | nein | `http://127.0.0.1:11435` | Basis-URL des Proxy. Ein abschließender `/` wird entfernt. |
| `ACADEMICAI_OPENCODE_PROVIDER` | nein | `academicai` | Provider-ID in der opencode-Konfiguration. |

Der Key wird ausschließlich als `Authorization: Bearer <key>`-Header gesendet
und niemals geloggt.

## Wirkung

Beim Start ruft das Plugin `GET {base}/internal/opencode-models` auf. Für jede
Modell-ID, die **sowohl** in der Proxy-Antwort als auch in
`provider.<id>.models` der opencode-Konfiguration vorkommt, wird gesetzt:

```jsonc
"cost": {
  "input": 1.4,
  "output": 4.4,
  // nur wenn der Proxy eine Long-Context-Stufe liefert:
  "context_over_200k": { "input": 2.8, "output": 8.8 }
}
```

Nicht konfigurierte Modelle werden nie ergänzt, bestehende Felder (`name`,
`limit`, `tool_call`, `reasoning`, …) bleiben unverändert.

Das Plugin ist bewusst ausfallsicher: Bei fehlendem Key, Netzwerkfehler,
Timeout, Nicht-2xx-Status oder ungültiger Antwort wird nur eine Warnung
ausgegeben und die Konfiguration unverändert gelassen. opencode startet in
jedem Fall.

## Semantik & Grenzen (Semantics & limits, opencode 1.18.x)

- **USD, keine Umrechnung.** Der Proxy liefert `currency: "USD"` — die
  Listenpreise der Quelle `AcademicAI /api/v1/llm/models`. opencode rendert
  `$ Spent` und rechnet nicht um; die Zahlen stimmen und tragen jetzt auch das
  richtige Währungssymbol. `gpt-4o` liegt rund 10 % über dem öffentlichen
  OpenAI-Listenpreis.
- **Raten pro 1.000.000 Token.** Die injizierten `input`/`output`-Raten sind
  Preise pro 1.000.000 Token (opencode-Konvention).
- **Keine Cache-Preise.** `cache_read`/`cache_write` werden nicht injiziert, da
  der Proxy keine Cache-Preisstufen kennt. Greift beim Modell Caching, kann
  `$ Spent` den tatsächlichen Aufwand unterschätzen.
- **`context_over_200k` wurde von opencode 1.18.31 nicht angewandt.** Das Feld
  bleibt schema-konform injiziert; 1.18.31 ignorierte es jedoch bei der
  Session-Kostenrechnung, wodurch Requests mit mehr als 200k Input-Tokens zu
  niedrig (Baseline) geschätzt wurden. Der Proxy meldet die Long-Context-Stufe
  ab 128k. (Hermetisch verifiziert: 300k Input / 500 Output auf `gpt-5.5` ergab
  exakt den Baseline-Preis, nicht den Long-Context-Preis — historischer Befund.)
  Auf **opencode 2.0.22** wirkt `context_over_200k` als
  `tier {type: "context", size: 200000}`; dort übernimmt der Proxy-Config-Sync
  (siehe [ADR 0002](../../docs/decisions/0002-opencode-v2-cost-sync.md)).
- **Auch das models.dev-Format `cost.tiers` griff auf 1.18.31 nicht.** Eine
  Konfiguration mit `tiers: [{ "input": 11.0, "output": 49.5, "tier": { "type":
  "context", "size": 200000 } }]` ergab im selben 300k-Test exakt den
  Baseline-Preis. Tier-Genauigkeit war für Custom-Provider auf 1.18.31 daher
  nicht abbildbar; solange der Client-Standard `limit.context: 128000` gilt,
  wird die Long-Context-Stufe ohnehin nie erreicht und die Baseline ist exakt.
  Auf **opencode 2.0.22** mappt opencode `tier.size` korrekt; dort liefert der
  Proxy-Config-Sync die exakte Abbildung ([ADR 0002](../../docs/decisions/0002-opencode-v2-cost-sync.md)).
- **Vorhandenes `cost` wird überschrieben.** Ein bereits am Modell
  konfiguriertes `cost`-Feld wird durch den injizierten Wert ersetzt.

## Tests

```bash
node --test "integrations/opencode/*.test.mjs"
```

Alternativ aus dem Repository-Root genügt `node --test` (die Standard-Suche
findet die Testdatei).

> Hinweis: `node --test integrations/opencode/` (Verzeichnis als Argument)
> funktioniert seit Node 21 nicht mehr. Node behandelt positionale Argumente
> von `--test` als Glob-Muster, weshalb die Verzeichnisform fehlschlägt.
> Stattdessen ein gequotetes Glob-Muster wie
> `"integrations/opencode/*.test.mjs"` verwenden.
