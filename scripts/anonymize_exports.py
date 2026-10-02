"""De-identify raw Empirica exports for public release.

Run once, by the research team, on the original (non-public) exports:

    python scripts/anonymize_exports.py <raw_exports_dir> data/exports

<raw_exports_dir> holds one sub-folder per Empirica export
(``bayesian-role-specialization-<timestamp>/``), each with the standard
Empirica CSVs (player.csv, game.csv, round.csv, ...).

What is removed or coarsened
----------------------------
* ``player.participantIdentifier`` -- the participant's Prolific ID.
* ``player.urlParams`` -- holds PROLIFIC_PID, STUDY_ID and SESSION_ID.
* Absolute timestamps on the player record (``lobbyEnteredAt``,
  ``introDoneAt``, ``gameStartedAt``, ``gameEndedAt``). Durations are kept.
* Every ``*LastChangedAt`` column (Empirica bookkeeping timestamps).
* ``player.exitSurvey``: free-text answers (``strategy``, ``feedback``),
  ``nationality`` and ``education`` are dropped; ``age`` is binned into
  decades (``21-29``, ``30-39``, ``40-49``, ``50+``; the top
  bins are merged so that no bin holds only a handful of people). ``gender`` and
  ``coordinationQuality`` (1-7 rating) are kept.

Empirica's own random player/game IDs are kept: they are not linked to
any external identity and are needed to join the tables.

The script refuses to write output that still contains any Prolific ID.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

csv.field_size_limit(sys.maxsize)

PLAYER_DROP = {
    "participantIdentifier",
    "urlParams",
    "lobbyEnteredAt",
    "introDoneAt",
    "gameStartedAt",
    "gameEndedAt",
}
SURVEY_KEEP = {"gender", "coordinationQuality"}


def age_bin(age: str) -> str:
    try:
        a = int(float(age))
    except (TypeError, ValueError):
        return ""
    if a >= 50:
        return "50+"
    lo = max(21, (a // 10) * 10)
    return f"{lo}-{(a // 10) * 10 + 9}"


def clean_survey(raw: str) -> str:
    if not raw:
        return raw
    survey = json.loads(raw)
    out = {k: survey[k] for k in SURVEY_KEEP if k in survey}
    if "age" in survey:
        out["ageBin"] = age_bin(survey["age"])
    return json.dumps(out, sort_keys=True)


def collect_prolific_ids(raw_root: Path) -> set[str]:
    ids = set()
    for player_csv in raw_root.glob("*/player.csv"):
        with open(player_csv, newline="") as f:
            for row in csv.DictReader(f):
                pid = (row.get("participantIdentifier") or "").strip()
                if pid:
                    ids.add(pid)
                params = row.get("urlParams") or ""
                if params:
                    for v in json.loads(params).values():
                        if v:
                            ids.add(str(v))
    return ids


def anonymize_table(src: Path, dst: Path) -> None:
    is_player = src.name == "player.csv"
    with open(src, newline="") as f:
        reader = csv.DictReader(f)
        fields = [
            c for c in reader.fieldnames
            if not c.endswith("LastChangedAt")
            and not (is_player and c in PLAYER_DROP)
        ]
        rows = []
        for row in reader:
            out = {c: row[c] for c in fields}
            if is_player and "exitSurvey" in out:
                out["exitSurvey"] = clean_survey(out["exitSurvey"])
            rows.append(out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(raw_root: Path, out_root: Path) -> None:
    export_dirs = sorted(d for d in raw_root.iterdir() if d.is_dir())
    if not export_dirs:
        sys.exit(f"No export folders found in {raw_root}")

    identifiers = collect_prolific_ids(raw_root)
    print(f"Found {len(identifiers)} external identifiers to scrub.")

    for export in export_dirs:
        for table in sorted(export.glob("*.csv")):
            anonymize_table(table, out_root / export.name / table.name)
        print(f"  {export.name}")

    # Safety check: no external identifier may survive anywhere in the output.
    pattern = re.compile("|".join(re.escape(i) for i in identifiers if len(i) >= 8))
    leaks = [
        p for p in out_root.rglob("*.csv")
        if pattern.search(p.read_text())
    ]
    if leaks:
        for p in leaks:
            p.unlink()
        sys.exit(f"Identifier found in {leaks}; offending files deleted.")
    print(f"Wrote {len(export_dirs)} anonymized exports to {out_root}; "
          "no identifiers remain.")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]))
