#!/usr/bin/env python3
"""
Wikimedia Commons image downloader for Icelandic horse gait analysis dataset.
Downloads CC BY / CC BY-SA licensed images.
"""

import json
import time
import uuid
import urllib.request
import urllib.parse
import urllib.error
import os
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "images"
METADATA_FILE = OUTPUT_DIR / "metadata.jsonl"
MAX_IMAGES = 50
PAUSE_SECONDS = 0.5
ALLOWED_LICENSES = {
    "CC BY", "CC BY-SA",
    "CC BY 1.0", "CC BY 2.0", "CC BY 2.5", "CC BY 3.0", "CC BY 4.0",
    "CC BY-SA 1.0", "CC BY-SA 2.0", "CC BY-SA 2.5", "CC BY-SA 3.0", "CC BY-SA 4.0",
}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CATEGORIES = [
    "Tolting_Icelandic_horses",
    "Icelandic_horses_in_motion",
    "Icelandic_horse_racing",
    "Icelandic_horse",
    "Gaited_horses",
]

API_BASE = "https://commons.wikimedia.org/w/api.php"

# Wikimedia verlangt einen User-Agent mit Kontaktmöglichkeit
# (https://meta.wikimedia.org/wiki/User-Agent_policy). Kontakt kommt aus der
# Umgebungsvariable WIKIMEDIA_CONTACT, damit keine persönliche Adresse im Repo steht.
_CONTACT = os.getenv("WIKIMEDIA_CONTACT", "https://github.com/kuk-source/toeltonaut")
HEADERS = {
    "User-Agent": f"TöltonautDataCollector/1.0 ({_CONTACT}; ML training dataset for Icelandic horse gait analysis)"
}

def api_get(params: dict) -> dict:
    url = API_BASE + "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get_category_members(category: str, limit: int = 50) -> list[str]:
    """Return list of File: titles in a category."""
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": f"Category:{category}",
        "cmtype": "file",
        "cmlimit": limit,
        "format": "json",
    }
    data = api_get(params)
    members = data.get("query", {}).get("categorymembers", [])
    return [m["title"] for m in members]

def get_image_info(title: str) -> dict | None:
    """Fetch URL and metadata for a file title."""
    params = {
        "action": "query",
        "titles": title,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|size|mime",
        "format": "json",
    }
    data = api_get(params)
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        infos = page.get("imageinfo", [])
        if infos:
            return infos[0]
    return None

def is_allowed_license(info: dict) -> tuple[bool, str]:
    extmeta = info.get("extmetadata", {})
    license_short = extmeta.get("LicenseShortName", {}).get("value", "")
    # Check exact match or prefix match for "CC BY" variants
    for allowed in ALLOWED_LICENSES:
        if license_short == allowed:
            return True, license_short
        # Also accept e.g. "CC BY 4.0" when our set has "CC BY"
    # Broader check: starts with CC-BY or CC BY (case insensitive)
    ls_upper = license_short.upper().replace("-", " ")
    if ls_upper.startswith("CC BY"):
        return True, license_short
    return False, license_short

def get_author(info: dict) -> str:
    extmeta = info.get("extmetadata", {})
    artist = extmeta.get("Artist", {}).get("value", "")
    # Strip HTML tags
    import re
    return re.sub(r"<[^>]+>", "", artist).strip()

def download_file(url: str, dest: Path) -> bool:
    """Download a file to dest. Returns True on success."""
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        with open(dest, "wb") as f:
            f.write(data)
        return True
    except Exception as e:
        print(f"  Download-Fehler: {e}")
        return False

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    downloaded = 0
    seen_titles = set()
    stats_by_category = {}
    stats_by_license = {}

    print(f"Zielordner: {OUTPUT_DIR}")
    print(f"Maximale Bilder: {MAX_IMAGES}")
    print()

    for category in CATEGORIES:
        if downloaded >= MAX_IMAGES:
            break

        print(f"=== Kategorie: {category} ===")
        stats_by_category[category] = 0

        try:
            titles = get_category_members(category, limit=50)
        except Exception as e:
            print(f"  API-Fehler: {e}")
            continue

        print(f"  {len(titles)} Dateien gefunden")

        for title in titles:
            if downloaded >= MAX_IMAGES:
                break
            if title in seen_titles:
                continue
            seen_titles.add(title)

            # Extension check on title
            title_lower = title.lower()
            ext = None
            for allowed_ext in ALLOWED_EXTENSIONS:
                if title_lower.endswith(allowed_ext):
                    ext = allowed_ext
                    break
            if ext is None:
                print(f"  Übersprungen (kein jpg/png): {title}")
                continue

            # Normalize to .jpg for output
            out_ext = ".jpg" if ext in (".jpg", ".jpeg") else ".png"

            # Get image info
            try:
                info = get_image_info(title)
            except Exception as e:
                print(f"  Info-Fehler für {title}: {e}")
                time.sleep(PAUSE_SECONDS)
                continue

            if not info:
                print(f"  Keine Info für {title}")
                time.sleep(PAUSE_SECONDS)
                continue

            # License check
            allowed, license_name = is_allowed_license(info)
            if not allowed:
                print(f"  Lizenz abgelehnt ({license_name}): {title}")
                time.sleep(PAUSE_SECONDS)
                continue

            # Get download URL
            source_url = info.get("url", "")
            if not source_url:
                print(f"  Keine URL für {title}")
                time.sleep(PAUSE_SECONDS)
                continue

            # Get author
            author = get_author(info)

            # Generate filename
            file_uuid = str(uuid.uuid4())
            filename = file_uuid + out_ext
            dest_path = OUTPUT_DIR / filename

            print(f"  Lade: {title[:60]}... [{license_name}]")

            # Download
            success = download_file(source_url, dest_path)
            time.sleep(PAUSE_SECONDS)

            if not success:
                continue

            # Write metadata
            meta = {
                "filename": filename,
                "source_url": source_url,
                "title": title,
                "license": license_name,
                "category": category,
                "author": author,
            }
            with open(METADATA_FILE, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(meta, ensure_ascii=False) + "\n")

            # Update stats
            stats_by_category[category] = stats_by_category.get(category, 0) + 1
            stats_by_license[license_name] = stats_by_license.get(license_name, 0) + 1
            downloaded += 1
            print(f"  ✓ {filename} ({downloaded}/{MAX_IMAGES})")

        print(f"  → {stats_by_category[category]} Bilder aus dieser Kategorie")
        print()

    # Summary
    print("=" * 60)
    print("ZUSAMMENFASSUNG")
    print("=" * 60)
    print(f"\nGesamtbilder heruntergeladen: {downloaded}")

    print("\nBilder pro Kategorie:")
    for cat, count in stats_by_category.items():
        if count > 0:
            print(f"  {cat}: {count}")

    print("\nLizenzverteilung:")
    for lic, count in sorted(stats_by_license.items()):
        print(f"  {lic}: {count}")

    # Total size
    total_bytes = sum(f.stat().st_size for f in OUTPUT_DIR.glob("*") if f.is_file() and f.suffix in (".jpg", ".jpeg", ".png"))
    print(f"\nGesamtgröße: {total_bytes / 1024 / 1024:.2f} MB")

    print("\nHeruntergeladene Dateien:")
    if METADATA_FILE.exists():
        with open(METADATA_FILE, "r", encoding="utf-8") as mf:
            for line in mf:
                try:
                    entry = json.loads(line)
                    print(f"  {entry['filename']}  [{entry['license']}]  {entry['title'][:50]}")
                except Exception:
                    pass

if __name__ == "__main__":
    main()
