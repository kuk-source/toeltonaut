# 🐴 Töltonaut

**KI-gestützte Bewegungsanalyse für den professionellen Islandpferdesport**

Töltonaut analysiert Videos von Islandpferden und macht Tölt-Qualität objektiv messbar. Die KI erkennt Skelett und Gelenke, identifiziert die aktuelle Gangart und bewertet Takt, Fußungssequenz und Fehlertypen nach FEIF-Richtlinien.

> Hobby-Projekt · Nicht-kommerziell · Python + React

---

## Features

- **Skelett-Overlay** – YOLOv8 + MMPose erkennen Pferd und zeichnen 22 Keypoints ein (Horse-10 Schema)
- **Gangart-Erkennung** – Tölt, Trab, Schritt, Galopp, Rennpass via LAP/DF-Biomechanik
- **Tölt-Scoring** – FEIF-konforme Bewertung mit Subklassifikation (passig/korrekt/trabig), LAP, Duty Factor
- **Rennpass-Scoring** – Lateral-Synchronizität, Schwebephase, Stride Count
- **Takt-Timeline** – 4-spurige Huf-Landungs-Visualisierung (VL/VR/HL/HR), sync mit Video
- **Geschwindigkeitsschätzung** – Schrittlänge × Schrittfrequenz, stockmaßnormiert
- **Keypoint-Rendering** – Lag-freie Darstellung via `requestVideoFrameCallback`
- **Annotationstool** – Keypoints manuell korrigieren mit Zoom/Pan, Undo/Redo, Tastatur-Navigation, COCO-JSON-Export
- **Lernfähig** – Nutzereigene Videos verbessern das Modell (1-Klick Fine-tuning, Rollback)
- **i18n** – Deutsch und Englisch (react-i18next)
- **Auth** – JWT-Login/Register, Account-Löschung (DSGVO)
- **Island-Design** – Dark Mode mit Isländischer Farbpalette, WCAG 2.1 AA

---

## Stack

| Schicht | Technologie |
|---|---|
| Backend | Python 3.12 · FastAPI · Uvicorn |
| ML | YOLOv8n (CPU-only) · MMPose hrnet_w32_horse10 |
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
docker compose up -d --build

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
  model_version: "v0.3-superanimal"  # v0.1 | v0.2-rtmpose | v0.2-mmpose | v0.3-superanimal
  model_path: "yolov8n.pt"
  device: "cpu"                # cpu | cuda | mps
  yolo_conf: 0.3
  yolo_imgsz: 640
  vid_stride: auto             # auto = pro Video ≥ analysis_target_hz analysieren; Zahl = fester Stride
  analysis_target_hz: 50       # 60 fps → jedes Bild, 120 fps → jedes 2.
  output_target_fps: 30        # Ausgabevideo (nur zum Ansehen)
  max_output_width: 1920

output:
  ttl_hours: 24                # Auto-Delete verarbeiteter Videos nach N Stunden
```

### Umgebungsvariablen (.env)

Kopiere `.env.example` zu `.env` und passe die Werte an:

| Variable | Beschreibung | Docker-Default |
|---|---|---|
| `DATABASE_URL` | PostgreSQL DSN (psycopg3) | `postgresql+psycopg://toeltonaut:toeltonaut@db:5432/toeltonaut` |
| `UPLOADS_DIR` | Pfad für hochgeladene Videos | `/data/uploads` |
| `OUTPUTS_DIR` | Pfad für verarbeitete Videos | `/data/outputs` |
| `SECRET_KEY` | JWT-Signing-Key | — ⚠️ **Pflicht** (Backend startet sonst nicht) |
| `ADMIN_EMAILS` | Admin-Konten (kommagetrennt) für Backup, Leeren, Import, Training | leer = zuerst registriertes Konto |
| `BIND_ADDR` | Adresse, auf der Ports 5173/8000 lauschen | `127.0.0.1` (nur lokal; `0.0.0.0` fürs Heimnetz) |
| `CORS_ORIGINS` | Erlaubte CORS-Origins (kommagetrennt) | `http://localhost:5173,http://localhost:3000` |
| `OUTPUT_TTL_HOURS` | Auto-Delete nach N Stunden | `24` |
| `UPLOAD_TTL_HOURS` | Upload-Datei nach Verarbeitung behalten | `0` (sofort löschen) |
| `VID_STRIDE` | Analyse-Stride: `auto` oder feste Zahl (überschreibt `config.yaml`) | `auto` |
| `ANALYSIS_TARGET_HZ` | Mindest-Analyse-Rate bei `auto` | `50` |
| `OUTPUT_TARGET_FPS` | Bildrate des Ausgabevideos | `30` |

> **Sicherheit:** Ohne `SECRET_KEY` (oder mit dem alten Entwicklungswert) bricht der Backend-Start ab; nur Tests/lokale Entwicklung dürfen mit `ALLOW_DEV_SECRET=1` darauf zurückfallen. Admin-Endpunkte verlangen Login als Admin; Videos mit Besitzer kann nur dieser (oder ein Admin) ändern/löschen. Anonyme Uploads bleiben ohne Login nutzbar.

---

## KI-Modell wechseln

Alle Modelle werden beim `docker compose build` ins Backend-Image gelegt – kein manuelles Nachinstallieren.
Standard ist `v0.3-superanimal` (DeepLabCut SuperAnimal-Quadruped als ONNX). Umschalten in `backend/config.yaml`:

| `model_version` | Pose-Modell |
|---|---|
| `v0.3-superanimal` | SuperAnimal-Quadruped HRNet-W32 (ONNX) – Standard |
| `v0.2-rtmpose` | Horse-10 HRNet-W32 (ONNX) |
| `v0.2-mmpose` | Horse-10 HRNet-W32 (MMPose) |
| `v0.1` | proportionale Keypoints |

| Config-Feld | Bedeutung |
|---|---|
| `ai.pose_model` | Pfad zum Pose-Modell im Container |
| `ai.pose_model_fallback` | Horse-10-ONNX, falls `pose_model` nicht ladbar ist |

```bash
docker compose restart backend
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

pip install -r requirements.txt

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
│   │   ├── pose_factory.py      # v0.1/v0.2 Modell-Auswahl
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
GET    /api/toelt-score/{job_id}    Tölt-Score (0–10, FEIF)
GET    /api/rennpass-score/{job_id} Rennpass-Score

GET    /api/frame/{id}/{nr}         Frame als JPEG
GET    /api/keypoints/{id}/{nr}     Keypoints für Frame
POST   /api/annotations/{id}/{nr}   Keypoints korrigieren

POST   /api/auth/register           Registrieren
POST   /api/auth/login              Login → JWT
GET    /api/auth/me                 Aktueller User
DELETE /api/auth/account            Account löschen (DSGVO)

GET    /api/stats                   Globale Statistiken
GET    /health                      Health Check
```

Vollständige interaktive Dokumentation: `http://localhost:8000/docs`

---

## Lizenz

Dieses Projekt ist ein **nicht-kommerzielles Hobby-Projekt**.

- **YOLOv8:** AGPL-3.0 (Ultralytics)
- **Horse-10 Dataset:** CC BY 4.0
- **AP-10K Dataset:** CC BY-NC 4.0

---

## Hintergrund

Töltonaut entstand aus der Beobachtung, dass professionelle Islandpferd-Reiter keine objektiven Werkzeuge haben, um Tölt-Fehler zu analysieren. Das FEIF-Bewertungssystem ist subjektiv und von erfahrenen Richtern abhängig. Töltonaut macht Takt, Fußungssequenz und typische Fehler wie Trabeinlagen frame-genau sichtbar.

Die 5 Gangarten des Islandpferds – Schritt, Trab, **Tölt**, Galopp und Rennpass – sind einzigartig in der Pferdewelt. Der Tölt als 4-taktiger Lateralgang ohne Schwebephase ist das Herz des Islandpferdsports und der primäre Fokus dieser App.
