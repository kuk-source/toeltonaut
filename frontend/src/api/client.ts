import type { AdminUser, AppStats, AuthStatus, CurrentUser, FrameKeypoints, GaitSegment, HoofValidation, JobState, KeypointEntry, LearningStatus, RennpassScoreData, TaktTimeline, ToltScoreData, UploadResponse, VideoEntry } from '../types'
import { notifyUnauthorized } from '../auth'

const BASE = ((import.meta as unknown as { env: Record<string, string> }).env?.VITE_API_BASE) ?? '/api'

/**
 * fetch mit zentraler 401-Behandlung: Die Sitzung läuft über das httpOnly-Cookie
 * (same-origin, wird automatisch mitgeschickt). Ein 401 außerhalb von /auth/*
 * meldet „abgemeldet“ an die App, damit der Login-Bildschirm erscheint.
 */
export async function apiFetch(url: string, init?: RequestInit, silent = false): Promise<Response> {
  const res = await fetch(url, { credentials: 'same-origin', ...init })
  if (res.status === 401 && !silent && !url.startsWith(`${BASE}/auth/`)) notifyUnauthorized()
  return res
}

export interface UploadMeta {
  horse_name?: string
  gait_label?: string
  is_training_contribution?: boolean
  training_consent?: boolean
  stockmass_cm?: number
  discipline?: string
  competition_round?: string
}

export async function uploadVideo(
  blob: Blob,
  filename: string,
  onProgress?: (pct: number) => void,
  meta?: UploadMeta,
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const form = new FormData()
    form.append('file', blob, filename)
    if (meta?.horse_name) form.append('horse_name', meta.horse_name)
    if (meta?.gait_label) form.append('gait_label', meta.gait_label)
    if (meta?.is_training_contribution) form.append('is_training_contribution', 'true')
    if (meta?.training_consent) form.append('training_consent', 'true')
    if (meta?.stockmass_cm != null) form.append('stockmass_cm', String(meta.stockmass_cm))
    if (meta?.discipline) form.append('discipline', meta.discipline)
    if (meta?.competition_round) form.append('competition_round', meta.competition_round)
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${BASE}/upload`)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(Math.round((e.loaded / e.total) * 100))
      }
    }
    xhr.onload = () => {
      if (xhr.status === 401) notifyUnauthorized()
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(JSON.parse(xhr.responseText) as UploadResponse)
      } else {
        let detail = `HTTP ${xhr.status}`
        try {
          const body = JSON.parse(xhr.responseText) as { detail?: string }
          if (body.detail) detail = body.detail
        } catch { /* ignorieren */ }
        reject(new Error(detail))
      }
    }
    xhr.onerror = () => reject(new Error(
      'Netzwerkfehler – Backend nicht erreichbar. Läuft der Server? (docker compose up)'
    ))
    xhr.send(form)
  })
}

export async function getJobStatus(jobId: string): Promise<JobState> {
  const res = await apiFetch(`${BASE}/status/${jobId}`)
  if (!res.ok) throw new Error(`Status-Abfrage fehlgeschlagen: ${res.status}`)
  return res.json() as Promise<JobState>
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await apiFetch(`${BASE}/job/${jobId}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(`Löschen fehlgeschlagen: ${res.status}`)
}

export function getDownloadUrl(jobId: string): string {
  return `${BASE}/download/${jobId}`
}

export async function getVideos(): Promise<VideoEntry[]> {
  const res = await apiFetch(`${BASE}/videos`)
  if (!res.ok) throw new Error(`Video-Liste fehlgeschlagen: ${res.status}`)
  return res.json() as Promise<VideoEntry[]>
}

export async function getTaktTimeline(jobId: string): Promise<TaktTimeline> {
  const res = await apiFetch(`${BASE}/takt-timeline/${jobId}`)
  if (!res.ok) throw new Error('Timeline nicht verfügbar')
  return res.json() as Promise<TaktTimeline>
}


export async function getToltScore(jobId: string): Promise<ToltScoreData> {
  const res = await apiFetch(`${BASE}/toelt-score/${jobId}`)
  if (!res.ok) {
    const err = new Error('Tölt-Analyse nicht verfügbar') as Error & { status: number }
    err.status = res.status
    throw err
  }
  return res.json() as Promise<ToltScoreData>
}

export async function getRennpassScore(jobId: string): Promise<RennpassScoreData> {
  const res = await apiFetch(`${BASE}/rennpass-score/${jobId}`)
  if (!res.ok) {
    const err = new Error('Rennpass-Analyse nicht verfügbar') as Error & { status: number }
    err.status = res.status
    throw err
  }
  return res.json() as Promise<RennpassScoreData>
}

export function getMetricsCsvUrl(jobId: string): string {
  return `${BASE}/metrics/${jobId}`
}

export async function getStats(): Promise<AppStats> {
  const res = await apiFetch(`${BASE}/stats`)
  if (!res.ok) throw new Error(`Stats nicht abrufbar: ${res.status}`)
  return res.json() as Promise<AppStats>
}

export function getFrameUrl(jobId: string, frameNr: number): string {
  return `${BASE}/frame/${jobId}/${frameNr}`
}

export async function getFrameKeypoints(
  jobId: string, frameNr: number, ms?: number, direction?: number,
): Promise<FrameKeypoints> {
  const url = ms !== undefined
    ? `${BASE}/keypoints/${jobId}/${frameNr}?ms=${ms}`
    : direction
      ? `${BASE}/keypoints/${jobId}/${frameNr}?direction=${Math.sign(direction)}`
      : `${BASE}/keypoints/${jobId}/${frameNr}`
  const res = await apiFetch(url)
  if (!res.ok) throw new Error(`Keypoints nicht abrufbar: ${res.status}`)
  return res.json() as Promise<FrameKeypoints>
}

export async function saveAnnotation(
  jobId: string,
  frameNr: number,
  keypoints: KeypointEntry[],
): Promise<void> {
  const res = await apiFetch(`${BASE}/annotations/${jobId}/${frameNr}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ keypoints }),
  })
  if (!res.ok) throw new Error(`Annotation speichern fehlgeschlagen: ${res.status}`)
}

export async function getGaitSegments(jobId: string): Promise<GaitSegment[]> {
  const res = await apiFetch(`${BASE}/gait-segments/${jobId}`)
  if (!res.ok) throw new Error('Gangarten-Segmente nicht verfügbar')
  return res.json() as Promise<GaitSegment[]>
}

export async function getLearningStatus(): Promise<LearningStatus> {
  const res = await apiFetch(`${BASE}/learning-status`)
  if (!res.ok) throw new Error('Lernstatus nicht abrufbar')
  return res.json() as Promise<LearningStatus>
}

export async function getHoofValidation(jobId: string): Promise<HoofValidation> {
  const res = await apiFetch(`${BASE}/validation/hooves/${jobId}`)
  if (!res.ok) throw new Error(`Huf-Validierung nicht abrufbar: ${res.status}`)
  return res.json() as Promise<HoofValidation>
}

export async function createHoofValidation(jobId: string): Promise<HoofValidation> {
  const res = await apiFetch(`${BASE}/validation/hooves/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({}),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(err.detail ?? `Prüfabschnitt konnte nicht angelegt werden: ${res.status}`)
  }
  return res.json() as Promise<HoofValidation>
}

/** Original an einen fertigen Job anhängen (ohne Neuverarbeitung) → Prüfung auf dem Analyse-Raster */
export async function attachOriginalVideo(jobId: string, file: File): Promise<HoofValidation> {
  const form = new FormData()
  form.append('file', file)
  const res = await apiFetch(`${BASE}/validation/original/${jobId}`, {
    method: 'POST',
    body: form,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(err.detail ?? `Original konnte nicht angehängt werden: ${res.status}`)
  }
  return res.json() as Promise<HoofValidation>
}

export async function deleteHoofValidation(jobId: string): Promise<void> {
  const res = await apiFetch(`${BASE}/validation/hooves/${jobId}`, { method: 'DELETE' })
  if (!res.ok) throw new Error(`Prüfabschnitt konnte nicht entfernt werden: ${res.status}`)
}

export function getExportUrl(jobId: string): string {
  return `${BASE}/export/${jobId}`
}

export function getCocoZipUrl(jobId: string): string {
  return `${BASE}/export-coco/${jobId}`
}

/** Fehler mit HTTP-Status, damit das AdminPanel 401/403 verständlich übersetzen kann. */
export class HttpError extends Error {
  constructor(message: string, public status: number) {
    super(message)
  }
}

async function httpError(res: Response, fallback: string): Promise<HttpError> {
  const err = await res.json().catch(() => ({})) as { detail?: unknown }
  // 422 (FastAPI-Validierung) liefert eine Liste [{msg, ...}] statt eines Strings
  const detail = typeof err.detail === 'string'
    ? err.detail
    : Array.isArray(err.detail) && err.detail.length
      ? err.detail.map(d => (d as { msg?: string })?.msg ?? '').filter(Boolean).join('; ') || `${fallback}: ${res.status}`
      : `${fallback}: ${res.status}`
  return new HttpError(detail, res.status)
}

export interface AdminAccess {
  is_admin: boolean
  /** local = LOCAL_ADMIN + Anfrage von diesem Rechner, account = Admin-Token */
  mode: 'local' | 'account' | 'none'
  local_admin_enabled: boolean
}

/** silent: ein 401 löst keine Abmeldung aus (Probe beim App-Start). */
export async function getAdminAccess(silent = false): Promise<AdminAccess> {
  const res = await apiFetch(`${BASE}/admin/access`, undefined, silent)
  if (!res.ok) throw await httpError(res, 'Admin-Status nicht abrufbar')
  return res.json() as Promise<AdminAccess>
}

/** Admin-Downloads per fetch: ein evtl. vorhandener Token wird mitgeschickt
 *  (ohne Login-UI greift sonst LOCAL_ADMIN im Backend). */
export async function downloadWithAuth(path: string, fallbackName: string): Promise<void> {
  const res = await apiFetch(`${BASE}${path}`)
  if (!res.ok) throw await httpError(res, 'Download fehlgeschlagen')
  const disp = res.headers.get('Content-Disposition') ?? ''
  const name = /filename="?([^";]+)"?/.exec(disp)?.[1] ?? fallbackName
  const url = URL.createObjectURL(await res.blob())
  const a = document.createElement('a')
  a.href = url
  a.download = name
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export const downloadAdminBackupFull = () => downloadWithAuth('/admin/backup/full', 'toeltonaut_backup_full.zip')
export const downloadAdminBackupLearned = () => downloadWithAuth('/admin/backup/learned', 'toeltonaut_backup_learned.zip')

export async function adminResetAll(): Promise<{ deleted_videos: number; deleted_files: number }> {
  const res = await apiFetch(`${BASE}/admin/reset`, { method: 'DELETE' })
  if (!res.ok) throw await httpError(res, 'Admin-Reset fehlgeschlagen')
  return res.json() as Promise<{ deleted_videos: number; deleted_files: number }>
}

export const downloadBulkCocoExport = () => downloadWithAuth('/training/export-bulk', 'toeltonaut_coco_bulk.zip')

export async function resetAnnotations(jobId: string): Promise<{ deleted: number }> {
  const res = await apiFetch(`${BASE}/annotations/${jobId}`, { method: 'DELETE' })
  if (!res.ok) throw new Error('Annotationen konnten nicht zurückgesetzt werden')
  return res.json() as Promise<{ deleted: number }>
}

export async function updateVideoMetadata(jobId: string, data: {
  horse_name?: string
  gait_label?: string
  camera_angle?: string
  training_consent?: boolean
  discipline?: string
  competition_round?: string
}): Promise<void> {
  const res = await apiFetch(`${BASE}/job/${jobId}/metadata`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  })
  if (!res.ok) throw new Error(await res.text())
}

export async function reanalyseJob(jobId: string, mode: 'gait-only' = 'gait-only'): Promise<{
  job_id: string
  updated_frames: number
  total_frames: number
  dominant_gait: string | null
}> {
  const res = await apiFetch(`${BASE}/job/${jobId}/reanalyse`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ mode }),
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(err.detail ?? `Neuanalyse fehlgeschlagen: ${res.status}`)
  }
  return res.json()
}

/** Volle Neuanalyse: braucht das Originalvideo erneut (das Original wird nach der
 *  Verarbeitung gelöscht; das Ausgabevideo mit Skelett-Overlay taugt nicht als Eingabe). */
export async function reanalyseJobFull(jobId: string, file: File): Promise<{
  job_id: string
  mode: 'full'
  status: 'queued'
}> {
  const form = new FormData()
  form.append('file', file)
  const res = await apiFetch(`${BASE}/job/${jobId}/reanalyse-full`, {
    method: 'POST',
    body: form,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(err.detail ?? `Neuanalyse fehlgeschlagen: ${res.status}`)
  }
  return res.json()
}

export interface DatasetImportParams {
  source?: string
  category: string
  max_images: number
}

export interface DatasetImportResult {
  import_job_id: string
  status: string
  message: string
}

export async function startDatasetImport(params: DatasetImportParams): Promise<DatasetImportResult> {
  const res = await apiFetch(`${BASE}/admin/import-dataset`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source: params.source ?? 'wikimedia', ...params }),
  })
  if (!res.ok) throw await httpError(res, 'Dataset-Import fehlgeschlagen')
  return res.json() as Promise<DatasetImportResult>
}

// ── Anmeldung & Benutzer (Sitzung per httpOnly-Cookie) ───────────────────────

async function jsonOrThrow<T>(res: Response, fallback: string): Promise<T> {
  if (!res.ok) throw await httpError(res, fallback)
  return res.json() as Promise<T>
}

const JSON_HEADERS = { 'Content-Type': 'application/json' }

export async function getAuthStatus(): Promise<AuthStatus> {
  return jsonOrThrow(await apiFetch(`${BASE}/auth/status`), 'Anmeldestatus nicht abrufbar')
}

export async function setupFirstAdmin(email: string, password: string): Promise<CurrentUser> {
  return jsonOrThrow(await apiFetch(`${BASE}/auth/setup`, {
    method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ email, password }),
  }), 'Einrichtung fehlgeschlagen')
}

export async function login(email: string, password: string): Promise<CurrentUser> {
  return jsonOrThrow(await apiFetch(`${BASE}/auth/login`, {
    method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ email, password }),
  }), 'Anmeldung fehlgeschlagen')
}

export async function logout(): Promise<void> {
  const res = await apiFetch(`${BASE}/auth/logout`, { method: 'POST' })
  if (!res.ok) throw await httpError(res, 'Abmelden fehlgeschlagen')
}

export async function getMe(): Promise<CurrentUser> {
  return jsonOrThrow(await apiFetch(`${BASE}/auth/me`), 'Benutzer nicht abrufbar')
}

export async function changePassword(old_password: string, new_password: string): Promise<void> {
  const res = await apiFetch(`${BASE}/auth/password`, {
    method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ old_password, new_password }),
  })
  if (!res.ok) throw await httpError(res, 'Passwort ändern fehlgeschlagen')
}

export async function listUsers(): Promise<AdminUser[]> {
  return jsonOrThrow(await apiFetch(`${BASE}/admin/users`), 'Benutzerliste nicht abrufbar')
}

export async function createUser(data: { email: string; password: string; is_admin: boolean }): Promise<CurrentUser> {
  return jsonOrThrow(await apiFetch(`${BASE}/admin/users`, {
    method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(data),
  }), 'Benutzer anlegen fehlgeschlagen')
}

export async function updateUser(
  id: number, data: { is_admin?: boolean; is_active?: boolean; password?: string },
): Promise<CurrentUser> {
  return jsonOrThrow(await apiFetch(`${BASE}/admin/users/${id}`, {
    method: 'PATCH', headers: JSON_HEADERS, body: JSON.stringify(data),
  }), 'Benutzer ändern fehlgeschlagen')
}

export async function deleteUser(id: number): Promise<void> {
  const res = await apiFetch(`${BASE}/admin/users/${id}`, { method: 'DELETE' })
  if (!res.ok) throw await httpError(res, 'Benutzer löschen fehlgeschlagen')
}
