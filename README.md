# 🐴 Töltonaut

**KI-gestützte Bewegungsanalyse für den professionellen Islandpferdesport**

Töltonaut analysiert Videos von Islandpferden und macht Tölt-Qualität messbar. Ein vortrainiertes KI-Modell (SuperAnimal-Quadruped) erkennt die Gelenkpunkte; daraus berechnet Töltonaut regelbasiert Gangart, Takt, Fußungssequenz und Fehlertypen in Anlehnung an die FEIF-Kriterien. Trainings- und Ausbildungswerkzeug – keine offizielle Bewertung.

> Hobby-Projekt · Nicht-kommerziell · Python + React

---

## Features

- **Skelett-Overlay** – YOLOv8 erkennt das Pferd, DeepLabCut SuperAnimal-Quadruped (ONNX) liefert 39 Keypoints, abgebildet auf 22 im Horse-10-Schema
- **Gangart-Erkennung** – Tölt, Trab, Schritt, Galopp, Rennpass via LAP/DF-Biomechanik
- **Tölt-Analyse** – Rohmetriken (Beat-Abweichung, LAP, Einlagen-Anteil) mit Bootstrap-Bereich und je Durchgang, Subklassifikation (passig/korrekt/trabig), Fußfolge-Prüfung; Note nur als Richtwert (nicht an Richterurteilen kalibriert)
- **Rennpass-Scoring** – Lateral-Synchronizität, Schwebephase, Stride Count
- **Takt-Timeline** – 4-spurige Huf-Landungs-Visualisierung (VL/VR/HL/HR), sync mit Video
- **Geschwindigkeitsschätzung** – Schrittlänge × Schrittfrequenz, stockmaßnormiert (nicht validiert)
- **Keypoint-Rendering** – Lag-freie Darstellung via `requestVideoFrameCallback`
- **Annotationstool** – Keypoints manuell korrigieren mit Zoom/Pan, Undo/Redo, Tastatur-Navigation, COCO-JSON-Export
- **Huf-Validierung** – Fesselgelenke in 3 Prüfabschnitten korrigieren und mit dem Modell vergleichen (mit angehängtem Original im vollen Analyse-Raster, z. B. 60 Hz)
- **Nachvollziehbar** – Pose-Modell + SHA-256 je Video, `scorer_version` (Git-SHA) in jeder Analyse-Antwort
- **Lern-Datenbasis** – Annotationen + COCO-Export für ein späteres Fine-Tuning (die Fine-Tuning-Pipeline selbst ist seit Dez 2026 entfernt)
- **i18n** – Deutsch und Englisch (react-i18next)
- **Auth** – JWT-Login/Register, Account-Löschung (DSGVO)
- **Island-Design** – Dark Mode mit Isländischer Farbpalette, WCAG 2.1 AA

---

## Stack

| Schicht | Technologie |
|---|---|
| Backend | Python 3.12 · FastAPI · Uvicorn |
| ML | YOLOv8n (CPU-only) · DeepLabCut SuperAnimal-Quadruped HRNet-W32 via ONNX-Runtime (wählbar: HRNet-W48, RTMPose-m) |
| Datenbank | PostgreSQL 16 · SQLAlchemy async · psycopg3 |
| Video | OpenCV · imageio-ffmpeg · H.264 |
| Frontend | React 18 · TypeScript · Vite · Tailwind CSS · react-i18next |
| Auth | JWT (HS256) · bcrypt |
| Infra | Docker · Docker Compose |

---

## Voraussetzungen

- [Docker](https://docs.docker.com/get-docker/) ≥ 24
- [Docker Compose](https://docs.docker.com/compose/) ≥ 2.20

---

## Schnellstart

```bash
# Repository klonen
git clone <repo-url>
cd Töltonaut

# Umgebungsvariablen einrichten (JWT-Secret und DB-Passwort)
cp .env.example .env
# .env öffnen und SECRET_KEY setzen – Pflicht, ohne startet das Backend nicht:
#   python3 -c 'import secrets; print(secrets.token_urlsafe(48))'

# Images bauen – GIT_SHA wird als scorer_version in jeder Analyse ausgegeben
GIT_SHA=$(git rev-parse --short HEAD) docker compose build

# Alle Services starten
docker compose up
```

| Service | URL |
|---|---|
| Frontend (nginx, Produktions-Build) | http://localhost:5173 |
| Backend API | http://localhost:8000 (auch über http://localhost:5173/api) |
| Swagger UI | http://localhost:8000/api/docs |
| ReDoc | http://localhost:8000/api/redoc |
| Projekt-Doku | http://localhost:5173/docs/ |

Beim **ersten Start** werden Backend- und Frontend-Image gebaut (inkl. Modell-Export) – das dauert einige Minuten.
Alle Modelle und das fertige Frontend sind in den Images enthalten; es ist kein lokales Node/Python nötig.

**Entwicklung mit Hot-Reload** (Vite-Dev-Server statt nginx):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

---

## Weitere Start-Optionen

```bash
# Im Hintergrund starten
docker compose up -d

# Logs beobachten
docker compose logs -f backend
docker compose logs -f frontend

# Rebuild erzwingen (nach Code-Änderungen an Backend oder Frontend)
GIT_SHA=$(git rev-parse --short HEAD) docker compose up -d --build

# Einzelnen Service neu starten
docker compose restart backend

# Alle Services stoppen und Volumes behalten
docker compose down

# Alles inkl. Volumes löschen (Datenbank zurücksetzen)
docker compose down -v
```

---

## Konfiguration

### `backend/config.yaml`

```yaml
ai:
  model_path: "yolov8n.pt"     # YOLO-Pferdedetektor
  pose_model: superanimal_quadruped_hrnet_w32  # Pose-Backbone (Env POSE_MODEL hat Vorrang), kein Fallback
  pose_model_dir: /app/models  # Ordner der ONNX-Dateien im Image
  yolo_conf: 0.3
  yolo_imgsz: 640
  vid_stride: auto             # auto = pro Video ≥ analysis_target_hz analysieren; Zahl = fester Stride
  analysis_target_hz: 50       # 60 fps → jedes Bild, 120 fps → jedes 2.
  output_target_fps: 30        # Ausgabevideo (nur zum Ansehen)
  max_output_width: 1920

upload:
  ttl_hours: 0                 # Original nach Verarbeitung löschen (außer keep_original)

output:
  ttl_hours: 24                # Auto-Delete verarbeiteter Videos nach N Stunden
```

Nicht mehr gelesen (seit Dez 2026 entfernt): `ai.model_version`, `ai.pose_model_fallback`, `ai.pose_model_rider`, `ai.pose_config`, `ai.device`, `ai.rider_masking` sowie die Umgebungsvariable `RIDER_MASKING`.

### Umgebungsvariablen (.env)

Kopiere `.env.example` zu `.env` und passe die Werte an:

| Variable | Beschreibung | Docker-Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL DSN (psycopg3) | `postgresql+psycopg://toeltonaut:toeltonaut@db:5432/toeltonaut` |
| `UPLOADS_DIR` | Pfad für hochgeladene Videos | `/data/uploads` |
| `OUTPUTS_DIR` | Pfad für verarbeitete Videos | `/data/outputs` |
| `SECRET_KEY` | JWT-Signing-Key | — ⚠️ **Pflicht** (Backend startet sonst nicht) |
| `AUTH_REQUIRED` | Login-Pflicht für die API (Rollen Admin/Standard; erster Admin über die Setup-Seite, nur von diesem Rechner) | `true` (im Code: `false`) |
| `ALLOW_REGISTRATION` | Selbstregistrierung erlauben (sonst legt ein Admin Benutzer an) | `false` |
| `ADMIN_EMAILS` | Bootstrap: diese Konten (kommagetrennt) werden beim Start zum Admin befördert; Rollen sonst in der Benutzerverwaltung | leer |
| `LOCAL_ADMIN` | Notfall-Zugang (Passwort vergessen): Anfragen ohne Anmeldung von diesem Rechner (Loopback/Docker-Bridge, nicht aus dem LAN) gelten als Admin | `false` |
| `BIND_ADDR` | Adresse, auf der Ports 5173/8000 lauschen | `127.0.0.1` (nur lokal; `0.0.0.0` fürs Heimnetz) |
| `CORS_ORIGINS` | Erlaubte CORS-Origins (kommagetrennt) | `http://localhost:5173,http://localhost:3000` |
| `OUTPUT_TTL_HOURS` | Auto-Delete nach N Stunden | `24` |
| `UPLOAD_TTL_HOURS` | Upload-Datei nach Verarbeitung behalten (Videos mit `keep_original` ausgenommen) | `0` (sofort löschen) |
| `GIT_SHA` | Build-Arg → Env: Code-Stand, erscheint als `scorer_version` in `/health` und Analyse-Antworten | `dev` |
| `POSE_MODEL` | Pose-Backbone (überschreibt `ai.pose_model`): `superanimal_quadruped_hrnet_w32`, `superanimal_quadruped_hrnet_w48` oder `superanimal_quadruped_rtmpose_m` (Kurzform ohne Präfix geht auch). Fehlt das Modell → Analyse-Fehler, kein Fallback | leer → `superanimal_quadruped_hrnet_w32` |
| `POSE_MODEL_DIR` | Ordner der Pose-ONNX-Dateien (überschreibt `ai.pose_model_dir`) | `/app/models` |
| `SUPERANIMAL_ONNX_SHA256`, `SUPERANIMAL_W48_ONNX_SHA256`, `SUPERANIMAL_RTMPOSE_M_ONNX_SHA256` | Build-Args (nur Dockerfile): erwartete SHA-256 der drei SuperAnimal-ONNX, Abweichung bricht den Build ab | im Dockerfile festgelegt |
| `VID_STRIDE` | Analyse-Stride: `auto` oder feste Zahl (überschreibt `config.yaml`) | `auto` |
| `ANALYSIS_TARGET_HZ` | Mindest-Analyse-Rate bei `auto` | `50` |
| `OUTPUT_TARGET_FPS` | Bildrate des Ausgabevideos | `30` |

> **Sicherheit:** Ohne `SECRET_KEY` (oder mit dem alten Entwicklungswert) bricht der Backend-Start ab; nur Tests/lokale Entwicklung dürfen mit `ALLOW_DEV_SECRET=1` darauf zurückfallen. Admin-Endpunkte verlangen Login als Admin; Videos mit Besitzer kann nur dieser (oder ein Admin) ändern/löschen. Anonyme Uploads bleiben ohne Login nutzbar.

---

## Pose-Modell

Pose-Modell ist DeepLabCut SuperAnimal-Quadruped (39 Keypoints → Horse-10-Schema). Standard ist das
Backbone HRNet-W32; zum Vergleich auf den Huf-Validierungsframes sind zwei weitere Backbones aus demselben
Modellpaket wählbar (gleiches Keypoint-Schema, gleiche Lizenz):

| Name (`POSE_MODEL` / `videos.pose_model`) | Kopf | ONNX |
|---|---|---|
| `superanimal_quadruped_hrnet_w32` (Standard) | Heatmap, Sub-Pixel-Verfeinerung | 114 MB |
| `superanimal_quadruped_hrnet_w48` | Heatmap + Location-Refinement | 255 MB |
| `superanimal_quadruped_rtmpose_m` | SimCC (x/y-Verteilungen) | 58 MB |

Alle drei werden beim `docker compose build` in einer eigenen Build-Stufe nach ONNX exportiert, per SHA-256
geprüft und ins Backend-Image gelegt (nur ONNX, keine PyTorch-Checkpoints). Ist das gewählte Modell nicht
ladbar, endet die Analyse mit einem Fehler (`PoseModelUnavailable`, kein stiller Fallback auf W32). Der Name
des verwendeten Modells und die SHA-256 der Gewichte stehen je Analyse in `videos.pose_model`/`pose_model_sha256`.
MMPose, das Horse-10-Modell und der Reiter-Maskierer sind seit Dez 2026 entfernt.

| Config-Feld | Bedeutung |
|---|---|
| `ai.pose_model` | Name des Backbones (siehe Tabelle; Env `POSE_MODEL` hat Vorrang). Alter Pfad zur `.onnx` geht weiter |
| `ai.pose_model_dir` | Ordner der ONNX-Dateien im Container (Env `POSE_MODEL_DIR`) |

Modellvergleich auf den korrigierten Huf-Validierungsframes eines Videos (schreibt nichts in die DB):

```bash
docker compose exec backend python scripts/compare_pose_models.py <job_id>
```

> **Lizenz:** Die SuperAnimal-Gewichte stehen unter „Modified MIT“ (nur akademisch/nicht-kommerziell,
> siehe `backend/models/SUPERANIMAL_LICENSE.txt`). Das gebaute Image enthält eine konvertierte Kopie.

---

## Lokale Entwicklung ohne Docker

### Backend

```bash
cd backend
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# PyTorch CPU zuerst (wichtig – verhindert CUDA-Inkompatibilität)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt -c constraints.txt

export DATABASE_URL="postgresql+psycopg://toeltonaut:toeltonaut@localhost:5432/toeltonaut"
export SECRET_KEY="dev-key"            # oder ALLOW_DEV_SECRET=1
# oder: cp .env.example .env && source .env

uvicorn app.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev          # Dev-Server: http://localhost:5173
npm run build        # Produktions-Build → frontend/dist/
npm run preview      # Build lokal testen
```

---

## Projektstruktur

```
Töltonaut/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI-App, Startup, Router-Einbindung
│   │   ├── routers/             # Endpunkte (jobs, analysis, auth, export, training, admin, …)
│   │   ├── core.py              # Job-Verarbeitung, Warteschlange, Wiederaufnahme
│   │   ├── job_store.py         # Job-Zustand in der DB
│   │   ├── alembic/             # DB-Migrationen (laufen beim Start)
│   │   ├── video_processor.py   # ML-Pipeline
│   │   ├── gait_detector.py     # Gangart-Erkennung
│   │   ├── tolt_scorer.py       # Tölt-Scoring
│   │   ├── rennpass_scorer.py   # Rennpass-Scoring
│   │   ├── pose_factory.py      # lädt das gewählte SuperAnimal-Backbone (kein Fallback)
│   │   ├── superanimal_estimator.py  # ONNX-Inferenz, Sub-Pixel-Dekodierung
│   │   ├── timeseries.py        # gemeinsame Huf-Zeitreihe
│   │   ├── hoof_validation.py   # Huf-Validierung
│   │   ├── versioning.py        # scorer_version (GIT_SHA)
│   │   ├── db_models.py         # SQLAlchemy ORM
│   │   └── auth.py              # JWT + bcrypt
│   ├── config.yaml              # KI-Konfiguration
│   ├── requirements.txt
│   └── Dockerfile
├── frontend/
│   ├── src/
│   │   ├── App.tsx
│   │   ├── api/client.ts        # Alle API-Aufrufe
│   │   ├── components/          # React-Komponenten
│   │   └── locales/             # i18n DE/EN
│   └── package.json
├── docs/                        # Dokumentation (HTML)
│   ├── index.html
│   ├── algorithm.html
│   ├── architecture.html
│   ├── developer.html
│   ├── product.html
│   ├── user-manual.html
│   └── changelog.html
├── docker-compose.yml
└── README.md
```

---

## Dokumentation

Vollständige Dokumentation im [`docs/`](docs/) Verzeichnis:

| Dokument | Inhalt |
|---|---|
| [Architektur](docs/architecture.html) | Systemübersicht, Komponenten, DB-Schema, ML-Pipeline |
| [Entwickler](docs/developer.html) | Setup, API-Referenz, Backend/Frontend-Guide |
| [Produkt](docs/product.html) | Vision, Personas, Roadmap, FEIF-Domänenwissen |
| [Benutzerhandbuch](docs/user-manual.html) | Video hochladen, Ergebnisse verstehen, FAQ |
| [Changelog](docs/changelog.html) | Versionshistorie |

---

## API-Überblick

```
POST   /api/upload                  Video hochladen, Job starten
GET    /api/status/{job_id}         Job-Status & Fortschritt
GET    /api/videos                  Video-Bibliothek
GET    /api/download/{job_id}       Verarbeitetes Video herunterladen
DELETE /api/job/{job_id}            Job und Dateien löschen

GET    /api/takt-timeline/{job_id}  Huf-Landungs-Timeline
GET    /api/toelt-score/{job_id}    Tölt-Rohmetriken + Richtwert-Note (0–10, unkalibriert)
GET    /api/rennpass-score/{job_id} Rennpass-Score

GET    /api/frame/{id}/{nr}         Frame als JPEG
GET    /api/keypoints/{id}/{nr}     Keypoints für Frame
POST   /api/annotations/{id}/{nr}   Keypoints korrigieren

POST   /api/validation/hooves/{id}  Huf-Validierung: Prüfabschnitte anlegen
GET    /api/validation/hooves/{id}  Fortschritt + Vergleich Modell/Korrektur
POST   /api/validation/original/{id} Original anhängen (ohne Neuverarbeitung)

GET    /api/learning-status         Pose-Modell, Frames, Annotationen
GET    /api/training/export-bulk    COCO-ZIP aller freigegebenen Videos (Admin)

POST   /api/auth/register           Registrieren
POST   /api/auth/login              Login → JWT
GET    /api/auth/me                 Aktueller User
DELETE /api/auth/account            Account löschen (DSGVO)

GET    /api/stats                   Globale Statistiken
GET    /health                      Health Check
```

Vollständige interaktive Dokumentation: `http://localhost:8000/api/docs`

---

## Lizenz & Nutzungsbedingungen

> **Kurz:** Töltonaut darf in der ausgelieferten Form **nur nicht-kommerziell** genutzt werden
> (privat, Ausbildung, Forschung). Grund sind die Lizenzen der eingesetzten KI-Modellgewichte,
> nicht der Quellcode.

| Bestandteil | Lizenz | Kommerziell? |
|---|---|---|
| **Quellcode von Töltonaut** (dieses Repo) | [AGPL-3.0](LICENSE) | erlaubt nach AGPL-Bedingungen – wer die App verändert und als Webdienst anbietet, muss den Quellcode offenlegen |
| **DeepLabCut SuperAnimal-Quadruped-Gewichte** (Gelenkpunkte, im Docker-Image konvertiert enthalten) | „Modified MIT“, [`backend/models/SUPERANIMAL_LICENSE.txt`](backend/models/SUPERANIMAL_LICENSE.txt) | **nein** – nur akademisch/nicht-kommerziell |
| **Ultralytics YOLOv8** (Pferde-Erkennung, Code + Gewichte) | AGPL-3.0 | nur unter AGPL oder mit Ultralytics-Enterprise-Lizenz |
| **Pferde-Logo** `frontend/public/horse.svg` – nach „[Cheval islandais tölt silouette](https://commons.wikimedia.org/wiki/File:Cheval_islandais_tolt_silouette-0_Tete-Droite_1080x780_V1-00.svg)“ von **Rzugva**, Wikimedia Commons, eingefärbt | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) | erlaubt mit Namensnennung, Weitergabe unter gleicher Lizenz |
| **Wikimedia-Trainingsbilder** (`training_data/`, nicht im Repo; Urheber und Lizenz je Bild in `metadata.jsonl`) | CC BY / CC BY-SA | erlaubt mit Namensnennung |
| **Horse-10** (nur Keypoint-Schema übernommen) | CC BY 4.0 | erlaubt mit Namensnennung |
| **AP-10K** (nur Referenz, keine Daten im Repo) | CC BY-NC 4.0 | **nein** |

**Was heißt das praktisch?**

- Privat, im Verein ohne Entgelt, für Ausbildung und Forschung: ✔
- Als bezahlter Dienst, in einem kommerziellen Produkt oder für bezahlte Auswertungen: ✘ – solange
  die SuperAnimal-Gewichte enthalten sind. Dafür müsste das Pose-Modell durch eines mit
  kommerziell nutzbarer Lizenz (bzw. eigenes Training auf eigenen Daten) ersetzt und für YOLO
  eine passende Lizenz geklärt werden.
- Wer Töltonaut öffentlich betreibt (auch kostenlos), muss wegen AGPL den Quellcode der
  laufenden Version zugänglich machen, z. B. per Link auf dieses Repo.

Töltonaut ist ein **Trainings- und Ausbildungswerkzeug** und keine offizielle FEIF-Bewertung.
Die Notenausgabe ist ein nicht kalibrierter Richtwert. Keine Gewähr, keine tiermedizinische Diagnose.

---

## Hintergrund

Töltonaut entstand aus der Beobachtung, dass professionelle Islandpferd-Reiter keine objektiven Werkzeuge haben, um Tölt-Fehler zu analysieren. Das FEIF-Bewertungssystem ist subjektiv und von erfahrenen Richtern abhängig. Töltonaut macht Takt, Fußungssequenz und typische Fehler wie Trabeinlagen frame-genau sichtbar.

Die 5 Gangarten des Islandpferds – Schritt, Trab, **Tölt**, Galopp und Rennpass – sind einzigartig in der Pferdewelt. Der Tölt als 4-taktiger Lateralgang ohne Schwebephase ist das Herz des Islandpferdsports und der primäre Fokus dieser App.
