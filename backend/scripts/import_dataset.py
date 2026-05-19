#!/usr/bin/env python3
"""Dataset-Import-Pipeline für Töltonaut.

Lädt frei lizenzierte Bilder von Islandpferden von Wikimedia Commons herunter,
speichert sie in outputs/ und legt DB-Einträge an (Video + Frame 0) – bereit
für manuelles Annotieren im Annotations-Tool.

Lizenz-Filter: Nur CC BY und CC BY-SA Dateien werden heruntergeladen.

Verwendung:
    python -m backend.scripts.import_dataset [Optionen]
    python backend/scripts/import_dataset.py [Optionen]

Optionen:
    --category TEXT      Wikimedia-Kategorie (default: "Tolting Icelandic horses")
    --max-images N       Maximale Anzahl Bilder (default: 50)
    --dry-run            Nur Metadaten ausgeben, nichts herunterladen/speichern
    --output-dir PATH    Zielverzeichnis für Bilder (default: aus OUTPUTS_DIR / /data/outputs)
    --db-url TEXT        PostgreSQL-DSN (default: aus DATABASE_URL-Umgebungsvariable)
"""

import argparse
import json
import logging
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from uuid import uuid4

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("import_dataset")

# ── Konstanten ─────────────────────────────────────────────────────────────────

WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "Toeltonaut/0.1 (hobby project; Wikimedia dataset import; toeltonaut)"

# Erlaubte Bilddatei-Endungen
ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}

# HTTP-Timeout in Sekunden
HTTP_TIMEOUT = 30

# Pause zwischen Downloads (höflich gegenüber Wikimedia)
DOWNLOAD_DELAY_S = 0.5

# Bekannte Kategorien
KNOWN_CATEGORIES = {
    "Tolting Icelandic horses": "Tölt",
    "Icelandic horse": "Allgemein",
    "Icelandic horses in motion": "Bewegung",
}

DEFAULT_CATEGORY = "Tolting Icelandic horses"
DEFAULT_MAX_IMAGES = 50


# ── HTTP-Hilfsfunktionen ────────────────────────────────────────────────────────

def _api_get(params: dict) -> dict:
    """Führt einen GET-Request an die Wikimedia-API durch."""
    qs = urllib.parse.urlencode(params)
    url = f"{WIKIMEDIA_API}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_bytes(url: str) -> bytes:
    """Lädt eine Datei von einer URL herunter."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as resp:
        return resp.read()


# ── Wikimedia-API-Hilfsfunktionen ───────────────────────────────────────────────

def fetch_category_members(category: str, limit: int) -> list[str]:
    """Gibt Dateinamen (z.B. 'File:Horse_tolt.jpg') aus der Kategorie zurück."""
    titles: list[str] = []
    params: dict = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmlimit": min(limit, 500),
        "cmtype": "file",
        "format": "json",
    }
    while len(titles) < limit:
        data = _api_get(params)
        members = data.get("query", {}).get("categorymembers", [])
        titles.extend(m["title"] for m in members)
        cont = data.get("continue", {})
        if not cont:
            break
        params.update(cont)
    return titles[:limit]


def fetch_image_info(titles: list[str]) -> list[dict]:
    """Holt URL + Lizenz-Metadaten für eine Liste von File:-Titeln.

    Returns eine Liste von Dicts mit:
        title, url, license, author
    """
    results: list[dict] = []
    chunk_size = 50
    for i in range(0, len(titles), chunk_size):
        chunk = titles[i : i + chunk_size]
        params = {
            "action": "query",
            "titles": "|".join(chunk),
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|canonicaltitle",
            "iiextmetadatafilter": "License|LicenseShortName|Artist",
            "format": "json",
        }
        data = _api_get(params)
        for page in data.get("query", {}).get("pages", {}).values():
            infos = page.get("imageinfo", [])
            if not infos:
                continue
            info = infos[0]
            meta = info.get("extmetadata", {})
            license_raw = (
                meta.get("LicenseShortName", {}).get("value", "")
                or meta.get("License", {}).get("value", "")
            )
            artist = meta.get("Artist", {}).get("value", "") or ""
            results.append({
                "title": page.get("title", ""),
                "url": info.get("url", ""),
                "license": license_raw,
                "author": artist,
            })
    return results


def _is_allowed_license(license_str: str) -> bool:
    """Gibt True zurück wenn die Lizenz CC BY oder CC BY-SA ist."""
    normalized = license_str.lower().strip()
    return (
        normalized.startswith("cc by-sa")
        or normalized.startswith("cc by ")
        or normalized.startswith("cc-by-sa")
        or normalized.startswith("cc-by ")
        or normalized == "cc by"
        or normalized == "cc-by"
    )


# ── Datenbank-Hilfsfunktionen ───────────────────────────────────────────────────

def _get_db_url() -> str:
    url = os.getenv(
        "DATABASE_URL",
        "postgresql+psycopg://toeltonaut:toeltonaut@localhost:5432/toeltonaut",
    )
    # psycopg3 sync braucht postgresql:// (ohne +psycopg)
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


def _insert_image_to_db(
    conn,
    job_id: str,
    filename: str,
    output_path: str,
    title: str,
) -> int:
    """Legt Video-Zeile + Frame-0-Zeile an. Gibt frame.id zurück (-1 bei Konflikt)."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO videos (
                job_id, filename, horse_name, gait_label, camera_angle,
                status, gait_detected, progress, message, output_path,
                user_id, is_training_contribution, training_consent
            ) VALUES (
                %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s,
                %s, %s, %s
            )
            ON CONFLICT (job_id) DO NOTHING
            """,
            (
                job_id,
                filename,
                None,           # horse_name – unbekannt
                None,           # gait_label – muss annotiert werden
                None,           # camera_angle
                "done",
                None,           # gait_detected
                100,
                f"Wikimedia-Import: {title}",
                output_path,
                None,           # user_id
                True,           # is_training_contribution
                True,           # training_consent (Wikimedia CC = öffentlich lizenziert)
            ),
        )
        cur.execute(
            """
            INSERT INTO frames (video_id, frame_nr, timestamp_ms, gait, is_side_view)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (video_id, frame_nr) DO NOTHING
            RETURNING id
            """,
            (job_id, 0, 0.0, None, None),
        )
        row = cur.fetchone()
    conn.commit()
    return row[0] if row else -1


# ── Haupt-Import-Logik ──────────────────────────────────────────────────────────

def run_import(
    category: str,
    max_images: int,
    output_dir: Path,
    db_url: str,
    dry_run: bool = False,
) -> dict:
    """Führt den kompletten Import durch.

    Returns:
        dict mit keys: downloaded (int), skipped (int), errors (int)
    """
    stats = {"downloaded": 0, "skipped": 0, "errors": 0}
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Lade Kategorie-Mitglieder: Category:%s (max %d)", category, max_images)
    try:
        titles = fetch_category_members(category, max_images * 3)
    except Exception as exc:
        log.error("Kategorie-Abruf fehlgeschlagen: %s", exc)
        return stats

    log.info("  %d Dateinamen gefunden", len(titles))

    image_titles = [
        t for t in titles
        if Path(t.split(":")[-1]).suffix.lower() in ALLOWED_SUFFIXES
    ]
    log.info("  %d Bilddateien (nach Suffix-Filter)", len(image_titles))

    if not image_titles:
        log.warning("Keine Bilddateien in der Kategorie gefunden.")
        return stats

    log.info("Hole Bild-Metadaten (URL + Lizenz)…")
    try:
        image_infos = fetch_image_info(image_titles[:max_images * 3])
    except Exception as exc:
        log.error("Metadaten-Abruf fehlgeschlagen: %s", exc)
        return stats

    allowed = [i for i in image_infos if _is_allowed_license(i["license"])]
    rejected = len(image_infos) - len(allowed)
    log.info(
        "  %d geprüft: %d OK, %d abgelehnt (Lizenz nicht CC BY/SA)",
        len(image_infos), len(allowed), rejected,
    )
    stats["skipped"] += rejected

    candidates = allowed[:max_images]

    if dry_run:
        log.info("=== DRY RUN – kein Download, keine DB-Operationen ===")
        for info in candidates:
            log.info(
                "  [dry-run] %s | %s | %s",
                info["title"], info["license"], info["url"],
            )
        stats["downloaded"] = len(candidates)
        return stats

    # DB-Verbindung
    try:
        import psycopg  # type: ignore
        conn = psycopg.connect(db_url)
    except Exception as exc:
        log.error("Datenbankverbindung fehlgeschlagen: %s", exc)
        log.error("Tipp: DATABASE_URL setzen oder 'docker compose up -d db' ausführen.")
        return stats

    try:
        for info in candidates:
            title = info["title"]
            url = info["url"]
            license_str = info["license"]

            if not url:
                log.warning("  Keine URL für %s – überspringe", title)
                stats["skipped"] += 1
                continue

            suffix = Path(url.split("?")[0]).suffix.lower() or ".jpg"
            if suffix not in ALLOWED_SUFFIXES:
                suffix = ".jpg"

            job_id = str(uuid4())
            out_filename = f"{job_id}{suffix}"
            out_path = output_dir / out_filename

            log.info("  Lade: %s [%s]", title, license_str)
            try:
                data = _download_bytes(url)
                out_path.write_bytes(data)
                log.info("    -> %s (%d kB)", out_filename, len(data) // 1024)
            except Exception as exc:
                log.warning("    Download fehlgeschlagen: %s", exc)
                stats["errors"] += 1
                continue

            original_name = title.replace("File:", "").strip()
            try:
                _insert_image_to_db(
                    conn,
                    job_id=job_id,
                    filename=original_name,
                    output_path=str(out_path),
                    title=title,
                )
                stats["downloaded"] += 1
            except Exception as exc:
                log.warning("    DB-Insert fehlgeschlagen: %s", exc)
                out_path.unlink(missing_ok=True)
                stats["errors"] += 1
                continue

            time.sleep(DOWNLOAD_DELAY_S)

    finally:
        conn.close()

    log.info(
        "Import abgeschlossen: %d geladen, %d übersprungen, %d Fehler",
        stats["downloaded"], stats["skipped"], stats["errors"],
    )
    return stats


# ── CLI ─────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wikimedia-Bilder von Islandpferden in Töltonaut importieren.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Bekannte Kategorien: {', '.join(KNOWN_CATEGORIES)}",
    )
    parser.add_argument(
        "--category",
        default=DEFAULT_CATEGORY,
        help=f"Wikimedia-Kategorie ohne 'Category:'-Präfix (default: '{DEFAULT_CATEGORY}')",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=DEFAULT_MAX_IMAGES,
        dest="max_images",
        help=f"Maximale Anzahl herunterzuladender Bilder (default: {DEFAULT_MAX_IMAGES})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        dest="dry_run",
        help="Nur Metadaten ausgeben, nichts herunterladen oder in DB schreiben",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        dest="output_dir",
        help="Zielverzeichnis für Bilder (default: OUTPUTS_DIR / /data/outputs)",
    )
    parser.add_argument(
        "--db-url",
        default=None,
        dest="db_url",
        help="PostgreSQL-DSN (default: DATABASE_URL-Umgebungsvariable)",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_dir) if args.output_dir else Path(
        os.getenv("OUTPUTS_DIR", "/data/outputs")
    )
    db_url = args.db_url or _get_db_url()

    stats = run_import(
        category=args.category,
        max_images=args.max_images,
        output_dir=output_dir,
        db_url=db_url,
        dry_run=args.dry_run,
    )
    if stats["errors"] > 0 and stats["downloaded"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
