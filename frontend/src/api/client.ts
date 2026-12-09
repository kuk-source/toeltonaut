import type { AppStats, CurrentUser, FrameKeypoints, GaitSegment, HoofValidation, JobState, KeypointEntry, LearningStatus, RennpassScoreData, TaktTimeline, ToltScoreData, UploadResponse, VideoEntry } from '../types'
import { authHeader } from '../auth'

const BASE = ((import.meta as unknown as { env: Record<string, string> }).env?.VITE_API_BASE) ?? '/api'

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
    const auth = authHeader() as Record<string, string>
    if (auth.Authorization) xhr.setRequestHeader('Authorization', auth.Authorization)
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable && onProgress) {
        onProgress(Math.round((e.loaded / e.total) * 100))
      }
    }
    xhr.onload = () => {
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
  const res = await fetch(`${BASE}/status/${jobId}`)
  if (!res.ok) throw new Error(`Status-Abfrage fehlgeschlagen: ${res.status}`)
  return res.json() as Promise<JobState>
}

export async function deleteJob(jobId: string): Promise<void> {
  const res = await fetch(`${BASE}/job/${jobId}`, { method: 'DELETE', headers: authHeader() })
  if (!res.ok) throw new Error(`Löschen fehlgeschlagen: ${res.status}`)
}

export function getDownloadUrl(jobId: string): string {
  return `${BASE}/download/${jobId}`
}

export async function getVideos(): Promise<VideoEntry[]> {
  const res = await fetch(`${BASE}/videos`)
  if (!res.ok) throw new Error(`Video-Liste fehlgeschlagen: ${res.status}`)
  return res.json() as Promise<VideoEntry[]>
}

export async function getTaktTimeline(jobId: string): Promise<TaktTimeline> {
  const res = await fetch(`${BASE}/takt-timeline/${jobId}`)
  if (!res.ok) throw new Error('Timeline nicht verfügbar')
  return res.json() as Promise<TaktTimeline>
}


export async function getToltScore(jobId: string): Promise<ToltScoreData> {
  const res = await fetch(`${BASE}/toelt-score/${jobId}`)
  if (!res.ok) {
    const err = new Error('Tölt-Analyse nicht verfügbar') as Error & { status: number }
    err.status = res.status
    throw err
  }
  return res.json() as Promise<ToltScoreData>
}

export async function getRennpassScore(jobId: string): Promise<RennpassScoreData> {
  const res = await fetch(`${BASE}/rennpass-score/${jobId}`)
  if (!res.ok) {
    const err = new Error('Rennpass-Analyse nicht verfügbar') as Error & { status: number }
    err.status = res.status
    throw err
  }
  return res.json() as Promise<RennpassScoreData>
}

export async function getMe(): Promise<CurrentUser> {
  const res = await fetch(`${BASE}/auth/me`, { headers: authHeader() })
  if (!res.ok) throw new Error(`Benutzer nicht abrufbar: ${res.status}`)
  return res.json() as Promise<CurrentUser>
}

export function getMetricsCsvUrl(jobId: string): string {
  return `${BASE}/metrics/${jobId}`
}

export async function getStats(): Promise<AppStats> {
  const res = await fetch(`${BASE}/stats`)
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
  const res = await fetch(url)
  if (!res.ok) throw new Error(`Keypoints nicht abrufbar: ${res.status}`)
  return res.json() as Promise<FrameKeypoints>
}

export async function saveAnnotation(
  jobId: string,
  frameNr: number,
  keypoints: KeypointEntry[],
): Promise<void> {
  const res = await fetch(`${BASE}/annotations/${jobId}/${frameNr}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(authHeader() as Record<string, string>) },
    body: JSON.stringify({ keypoints }),
  })
  if (!res.ok) throw new Error(`Annotation speichern fehlgeschlagen: ${res.status}`)
}

export async function getGaitSegments(jobId: string): Promise<GaitSegment[]> {
  const res = await fetch(`${BASE}/gait-segments/${jobId}`)
  if (!res.ok) throw new Error('Gangarten-Segmente nicht verfügbar')
  return res.json() as Promise<GaitSegment[]>
}

export async function getLearningStatus(): Promise<LearningStatus> {
  const res = await fetch(`${BASE}/learning-status`)
  if (!res.ok) throw new Error('Lernstatus nicht abrufbar')
  return res.json() as Promise<LearningStatus>
}

export async function getHoofValidation(jobId: string): Promise<HoofValidation> {
  const res = await fetch(`${BASE}/validation/hooves/${jobId}`)
  if (!res.ok) throw new Error(`Huf-Validierung nicht abrufbar: ${res.status}`)
  return res.json() as Promise<HoofValidation>
}

export async function createHoofValidation(jobId: string): Promise<HoofValidation> {
  const res = await fetch(`${BASE}/validation/hooves/${jobId}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(authHeader() as Record<string, string>) },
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
  const res = await fetch(`${BASE}/validation/original/${jobId}`, {
    method: 'POST',
    headers: authHeader(),
    body: form,
  })
  if (!res.ok) {
    const err = await res.json().catch(() => ({})) as { detail?: string }
    throw new Error(err.detail ?? `Original konnte nicht angehängt werden: ${res.status}`)
  }
  return res.json() as Promise<HoofValidation>
}

export async function deleteHoofValidation(jobId: string): Promise<void> {
  const res = await fetch(`${BASE}/validation/hooves/${jobId}`, { method: 'DELETE', headers: authHeader() })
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
  const detail = typeof err.detail === 'string' ? err.detail : `${fallback}: ${res.status}`
  return new HttpError(detail, res.status)
}

export interface AdminAccess {
  is_admin: boolean
  /** local = LOCAL_ADMIN + Anfrage von diesem Rechner, account = Admin-Token */
  mode: 'local' | 'account' | 'none'
  local_admin_enabled: boolean
}

export async function getAdminAccess(): Promise<AdminAccess> {
  const res = await fetch(`${BASE}/admin/access`, { headers: authHeader() })
  if (!res.ok) throw await httpError(res, 'Admin-Status nicht abrufbar')
  return res.json() as Promise<AdminAccess>
}

/** Admin-Downloads per fetch: ein evtl. vorhandener Token wird mitgeschickt
 *  (ohne Login-UI greift sonst LOCAL_ADMIN im Backend). */
export async function downloadWithAuth(path: string, fallbackName: string): Promise<void> {
  const res = await fetch(`${BASE}${path}`, { headers: authHeader() })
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
  const res = await fetch(`${BASE}/admin/reset`, { method: 'DELETE', headers: authHeader() })
  if (!res.ok) throw await httpError(res, 'Admin-Reset fehlgeschlagen')
  return res.json() as Promise<{ deleted_videos: number; deleted_files: number }>
}

export const downloadBulkCocoExport = () => downloadWithAuth('/training/export-bulk', 'toeltonaut_coco_bulk.zip')

export async function resetAnnotations(jobId: string): Promise<{ deleted: number }> {
  const res = await fetch(`${BASE}/annotations/${jobId}`, { method: 'DELETE', headers: authHeader() })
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
  const res = await fetch(`${BASE}/job/${jobId}/metadata`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json', ...(authHeader() as Record<string, string>) },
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
  const res = await fetch(`${BASE}/job/${jobId}/reanalyse`, {
    method: 'POST',
    headers: { ...authHeader() as Record<string, string>, 'Content-Type': 'application/json' },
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
  const res = await fetch(`${BASE}/job/${jobId}/reanalyse-full`, {
    method: 'POST',
    headers: authHeader() as Record<string, string>,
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
  const res = await fetch(`${BASE}/admin/import-dataset`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...(authHeader() as Record<string, string>) },
    body: JSON.stringify({ source: params.source ?? 'wikimedia', ...params }),
  })
  if (!res.ok) throw await httpError(res, 'Dataset-Import fehlgeschlagen')
  return res.json() as Promise<DatasetImportResult>
}
