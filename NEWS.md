# llauncher — Neuigkeiten / What's New

Diese Datei hält die aktuelle Neuigkeit, die beim Start von llauncher
als Fenster angezeigt wird (`ui/whats_new.py`). Pro Sprache ein
Abschnitt: `## Deutsch` und `## English`. Ändert sich der Inhalt,
sieht die Neuigkeit jeder Anwender erneut — auch die, die bei der
vorherigen Neuigkeit "Nicht mehr anzeigen" angekreuzt hatten.

## Deutsch

**Neu: "Was ist neu"-Fenster**

Beim Start von llauncher erscheint jetzt ein Fenster mit den aktuellen
Neuigkeiten. Quelle ist die Datei `NEWS.md` im Repo-Stammverzeichnis.

- Neue Features einfach hier eintragen — kein Code-Eingriff nötig.
- "Nicht mehr anzeigen" blendet die Neuigkeit aus, bis sich die Datei
  wieder ändert.
- Der zur App-Sprache passende Abschnitt (`## Deutsch` / `## English`)
  wird angezeigt; fehlt der Abschnitt, greift der erste.

## English

**New: "What's New" window**

When llauncher starts, a window now shows the current news. The source
is the file `NEWS.md` in the repository root.

- Just add new features here — no code changes needed.
- "Don't show again" hides the news until the file changes again.
- The section matching the app language (`## Deutsch` / `## English`)
  is shown; if it is missing, the first section is used.