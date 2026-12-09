# Backlog: E2E-Streaming-Test ist flaky (ReadTimeout gegen Live-Upstream)

**Angelegt:** 2026-12-09
**Herkunft:** T5 Pre-Merge-Gate, Run `runs/AcademicAI-Proxy/2026-12-09-t5/`
**Status:** offen, nicht Teil von T5

## Befund

| Feld | Wert |
| :--- | :--- |
| Test | `tests/test_openclaw_style.py::test_top_level_system_streaming` |
| Markierung | `@pytest.mark.e2e` (echter Live-Aufruf, kein Mock) |
| Fehlerbild | `httpx.ReadTimeout: timed out` |
| Exit | 1 |
| Laufzeit des Laufs | 288 s für die Vollsuite |
| Reproduktion | nicht deterministisch: derselbe Lauf am selben Commit war danach grün (3922 passed, Exit 0) |
| Gegenprobe Dienst | `/health` 200, `backend.ok=true`, Backend-Latenz 618 ms |

**Rohdaten:** `runs/AcademicAI-Proxy/2026-12-09-t5/primary-suite-candidate.log`
(rot, Exit 1) und `primary-suite-gate.log` (grün, Exit 0). Beide bleiben unverändert.

## Warum das ein Backlog-Punkt ist und kein T5-Defekt

Der T5-Diff (`763552d..b952749`) berührt fünf Dateien: Workflow, `requirements.lock`,
`requirements.txt`, `tests/test_requirements_lock.py`, `README.md`. Kein
Produktmodul. Ein Timeout im Streaming-Pfad kann daraus nicht folgen. Der Test
hängt an einer echten Upstream-Verbindung, und die war beim Fehlschlag nachweislich
gesund — der Ausrutscher lag also zwischen Proxy und Upstream, nicht im Kandidaten.

## Vorschlag

1. **Retry mit begrenzter Wiederholung** für `@pytest.mark.e2e`-Tests (z. B. 2
   Versuche, nur bei `httpx.ReadTimeout`/`ConnectError`). Ein Live-E2E ohne Retry
   misst die Netzqualität, nicht die Software.
2. **Timeout realistisch setzen.** Der Test nutzt den Fixture-Default; ein
   Streaming-Aufruf mit langem Prompt braucht mehr als ein normaler Request.
   Explizites, dokumentiertes Timeout statt implizitem Default.
3. **Flake-Markierung trennen.** Ein Retry darf einen echten Regressionsbefund nicht
   verdecken: nach dem letzten Versuch muss der Fehler sichtbar bleiben (kein
   stilles Grün), und ein wiederholtes Auftreten desselben Tests in mehreren Läufen
   sollte auffallen.

## Abgrenzung

Kein Bezug zu den T4b/T3b/T5-Änderungen. Der Befund trat im Rahmen von T5 auf, ist
aber unabhängig davon. Er wird hier festgehalten, damit er nicht stillschweigend als
„Flake" verschwindet.
