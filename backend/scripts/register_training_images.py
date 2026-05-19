"""
Registriert lokal heruntergeladene Trainingsbilder (training_data/images/) in der DB.

Nutzung (wenn App läuft):
  docker compose exec backend python scripts/register_training_images.py

Optionen:
  --metadata PATH   Pfad zur metadata.jsonl  [/training_data/images/metadata.jsonl]
  --images-dir DIR  Verzeichnis mit Bilddateien   [/training_data/images/]
  --output-dir DIR  Zielordner für outputs         [/data/outputs/]
  --db-url URL      PostgreSQL-URL
  --dry-run         Nur Vorschau, kein Schreiben
"""

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

CATEGORY_TO_GAIT = {
    "Tolting_Icelandic_horses": "Tölt",
    "Icelandic_horse_racing": "Rennpass",
    "Icelandic_horses_in_motion": None,
    "Icelandic_horse": None,
    "Gaited_horses": None,
}


def main():
    parser = argparse.ArgumentParser(description="Trainingsbilder in DB registrieren")
    parser.add_argument("--metadata", default="/training_data/images/metadata.jsonl")
    parser.add_argument("--images-dir", default="/training_data/images/")
    parser.add_argument("--output-dir", default="/data/outputs/")
    parser.add_argument(
        "--db-url",
        default=os.getenv(
            "DATABASE_URL",
            "postgresql+psycopg://toeltonaut:toeltonaut-dev@db:5432/toeltonaut",
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    images_dir = Path(args.images_dir)
    output_dir = Path(args.output_dir)

    if not metadata_path.exists():
        print(f"FEHLER: metadata.jsonl nicht gefunden: {metadata_path}", file=sys.stderr)
        sys.exit(1)

    entries = []
    with open(metadata_path) as f:
        for line in f:
            line = line.strip()
            if line:
                entries.append(json.loads(line))

    print(f"Gefunden: {len(entries)} Einträge in metadata.jsonl")

    if args.dry_run:
        for e in entries:
            gait = CATEGORY_TO_GAIT.get(e.get("category", ""), None)
            print(f"  [{e['category']}] {e['filename']} → gait={gait or '–'} | {e['license']}")
        print("--dry-run: nichts geschrieben.")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    db_url_sync = args.db_url.replace("postgresql+psycopg://", "postgresql://", 1)
    try:
        import psycopg  # type: ignore
    except ImportError:
        print("FEHLER: psycopg nicht installiert", file=sys.stderr)
        sys.exit(1)

    inserted = 0
    skipped = 0

    with psycopg.connect(db_url_sync) as conn:
        with conn.cursor() as cur:
            for entry in entries:
                src = images_dir / entry["filename"]
                if not src.exists():
                    print(f"  SKIP (Datei fehlt): {entry['filename']}")
                    skipped += 1
                    continue

                job_id = str(uuid.uuid4())
                ext = src.suffix.lower()
                dest_name = f"{job_id}{ext}"
                dest = output_dir / dest_name
                shutil.copy2(src, dest)

                gait = CATEGORY_TO_GAIT.get(entry.get("category", ""), None)
                title = entry.get("title", entry["filename"]).removeprefix("File:").strip()
                source_url = entry.get("source_url", "")
                license_str = entry.get("license", "")
                author = entry.get("author", "")
                # Lizenz + Autor als Notiz im Dateinamen-Feld
                display_name = f"{title} [{license_str}, {author}]" if author else f"{title} [{license_str}]"

                cur.execute(
                    """
                    INSERT INTO videos
                        (job_id, filename, gait_label, gait_detected, status, progress,
                         message, output_path, is_training_contribution, training_consent)
                    VALUES (%s, %s, %s, %s, 'done', 100,
                            'Wikimedia-Import', %s, TRUE, TRUE)
                    ON CONFLICT (job_id) DO NOTHING
                    """,
                    (job_id, display_name, gait, gait, str(dest), ),
                )
                cur.execute(
                    """
                    INSERT INTO frames (video_id, frame_nr, timestamp_ms)
                    VALUES (%s, 0, 0.0)
                    ON CONFLICT DO NOTHING
                    """,
                    (job_id,),
                )
                print(f"  ✓ {title[:50]:50s} → {job_id[:8]} gait={gait or '–'}")
                inserted += 1

        conn.commit()

    print(f"\nFertig: {inserted} Bilder importiert, {skipped} übersprungen.")


if __name__ == "__main__":
    main()
