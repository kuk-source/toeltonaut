export type JobStatus = 'queued' | 'processing' | 'done' | 'error' | 'expired'

export interface JobState {
  job_id: string
  status: JobStatus
  progress: number
  message: string
  gait_detected: string | null
  gait_label: string | null
  camera_angle: string | null
  stockmass_cm?: number | null
  horse_name?: string | null
  speed_ms?: number | null
  output_fps?: number | null
  discipline?: string | null
  competition_round?: string | null
}

export interface UploadResponse {
  job_id: string
  filename: string
}

export interface TaktFrame {
  frame: number
  y_norm: number
  /** Huf am Boden laut Backend-Analyse (adaptive Bodenlinie); null/fehlend → y_norm-Fallback */
  contact?: boolean | null
  /** Zeitstempel des Samples in ms */
  t_ms?: number | null
}

export interface TaktTimeline {
  job_id: string
  fps: number
  total_frames: number
  tracks: {
    VL: TaktFrame[]
    VR: TaktFrame[]
    HL: TaktFrame[]
    HR: TaktFrame[]
  }
  non_side_view_frames?: number[]
  /** Zeitlicher Abstand der analysierten Samples in ms */
  sample_interval_ms?: number | null
}


export interface VideoEntry {
  job_id: string
  filename: string
  horse_name: string | null
  gait_label: string | null
  camera_angle: string | null
  status: 'queued' | 'processing' | 'done' | 'error' | 'expired'
  gait_detected: string | null
  progress: number
  message: string
  created_at: string
  is_training_contribution?: boolean
  training_consent?: boolean
  is_annotated?: boolean
  stockmass_cm?: number | null
  speed_ms?: number | null
  output_fps?: number | null
  discipline?: string | null
  competition_round?: string | null
}

export interface ToltError {
  type: string
  severity: 'schwer' | 'mittel' | 'leicht'
  frame_range: [number, number]
  description: string
}

export interface ToltScoreData {
  job_id: string
  score: number
  feif_grade: string
  errors: ToltError[]
  takt_regularity: number
  beat_count: number
  disclaimer: string
  /** LAP = Lateral Advanced Placement in % (0–50), optional ab v0.2 */
  lap?: number | null
  /** DF = Duty Factor in % (0–100), optional ab v0.2 */
  df?: number | null
  /** Tölt-Subklassifikation: 'correct' | 'passig' | 'trabig' | null */
  subclassification?: string | null
  /** LAP-Unsicherheit als Anteil (0.13 = ±13 Prozentpunkte) */
  lap_uncertainty?: number | null
  /** false = LAP±Unsicherheit überschreitet eine Klassengrenze (22 %/28 %) */
  subclassification_certain?: boolean | null
  /** Anzahl ausgewerteter Schrittzyklen */
  stride_count?: number
  /** Verworfene Zyklen mit unmöglicher Fußfolge (vermutlich Keypoint-Verwechslung) */
  implausible_strides?: number
  /** Zeitlicher Abstand der analysierten Samples in ms */
  sample_interval_ms?: number | null
  /** Bewerteter Bereich: nur Tölt-Abschnitte oder ganzes Video */
  analysed_scope?: 'toelt_segments' | 'user_label' | 'whole_video' | null
  /** Zeitanteil ohne Bodenkontakt aller 4 Hufe (0–1) */
  suspension_ratio?: number | null
  /** Quellenangabe der LAP-Klassengrenzen */
  lap_reference?: string | null
  /** Datenabdeckung × Zyklenzahl × Zeitauflösung (0–1) */
  confidence?: number
  discipline?: string | null
  competition_round?: string | null
  /** R4.1: ≥2 direkt aufeinanderfolgende Trab-/Pass-/Galopp-Zyklen */
  out_of_gait?: OutOfGaitEpisode[]
  /** Zyklen in Galopp-Episoden (zählen nicht zu implausible_strides) */
  galopp_strides?: number
  score_cap?: number | null
  score_cap_reason?: string | null
  /** R4.2: LAP je Zyklus über Schrittfrequenz */
  lap_tempo?: LapTempoData | null
  /** R4.3: Standphase Hinterhand vs. Vorhand (nicht validiert) */
  stance?: StanceBalance | null
}

export interface OutOfGaitEpisode {
  kind: 'trab' | 'pass' | 'galopp'
  /** Nur bei Galopp: Führbein */
  lead?: 'rechts' | 'links' | null
  frame_start: number
  frame_end: number
  t_start_ms: number
  duration_ms: number
  strides: number
}

export interface LapTempoData {
  points: { frame: number; t_ms: number; stride_ms: number; lap: number }[]
  trend: 'passiger' | 'trabiger' | 'kein_trend' | null
  reason: 'too_few_strides' | 'tempo_constant' | null
  tempo_spread?: number | null
  slope_per_hz?: number | null
  slope_ci?: number | null
  lap_slow?: number | null
  lap_fast?: number | null
  freq_slow_hz?: number | null
  freq_fast_hz?: number | null
}

export interface StanceBalance {
  hind: number
  front: number
  diff: number
  uncertainty: number
  scope: 'slow_third' | 'all'
  strides: number
  hind_longer: boolean | null
}

export interface RennpassError {
  type: string
  severity: 'schwer' | 'mittel' | 'leicht'
  frame_range: [number, number]
  description: string
}

export interface RennpassScoreData {
  job_id: string
  score: number
  feif_grade: string
  errors: RennpassError[]
  lateral_sync: number
  suspension_detected: boolean
  stride_count: number
  disclaimer: string
  /** false = Zeitauflösung gröber als Versatz-Schwelle → lateraler Versatz nicht messbar */
  offset_measurable?: boolean | null
  /** Median des lateralen Versatzes in ms */
  lateral_offset_ms_median?: number | null
  /** Zeitanteil ohne Bodenkontakt aller 4 Hufe (0–1) */
  suspension_ratio?: number | null
  /** Zeitlicher Abstand der analysierten Samples in ms */
  sample_interval_ms?: number | null
  /** false = Fußfolge ist kein Rennpass (z. B. Tölt/Trab) → keine Note */
  pass_detected?: boolean | null
  /** Anteil der Zyklen mit gemeinsam fußenden lateralen Paaren (0–1) */
  pass_share?: number | null
  /** Median-LAP (Rennpass ≈ 0, Tölt ≈ 0,25, Trab ≈ 0,5) */
  lap?: number | null
  /** Verworfene Zyklen mit unmöglicher Fußfolge */
  implausible_strides?: number
}

export interface AuthTokens {
  access_token: string
  token_type: string
}

export interface CurrentUser {
  id: number
  email: string
  created_at: string
  /** Darf Admin-Funktionen nutzen (Backup, Reset, Training) */
  is_admin?: boolean
}

export interface AppStats {
  total_videos: number
  done_videos: number
  training_contributions: number
  gait_distribution: Record<string, number>
  avg_toelt_score: number | null
}

export interface TrainingJobItem {
  id: number
  model_version: string | null
  mlflow_run_id: string | null
  metrics: Record<string, unknown> | null
  created_at: string
  status?: 'queued' | 'waiting' | 'running' | 'done' | 'error'
  epoch?: number
  total_epochs?: number
}

export interface TrainingStatusResponse {
  job_id: number
  /** waiting = wartet auf laufende Videoverarbeitung (nie beides gleichzeitig) */
  status: 'queued' | 'waiting' | 'running' | 'done' | 'error'
  epoch: number
  total_epochs: number
  loss: number
  message: string
}

export interface KeypointEntry {
  name: string
  x: number
  y: number
  confidence: number
}

export interface FrameKeypoints {
  keypoints: KeypointEntry[]
  frame_nr?: number | null
  timestamp_ms?: number | null
  gait?: string | null
  speed_ms?: number | null
}

export interface GaitSegment {
  gait: string
  start_frame: number
  end_frame: number
  start_ms: number
  end_ms: number
  frame_count: number
}

export interface LearningStatus {
  model_version: string
  total_videos: number
  training_videos: number
  total_frames: number
  annotated_frames: number
  gait_distribution: Record<string, number>
}

// ── Huf-Validierung (Sprint 5, R5.3) ─────────────────────────────────────────

export interface HoofValidationLeg {
  frames: number
  error_median: number | null
  error_p90: number | null
  lift: number | null
  error_of_lift: number | null
  foot_on_human: number
  foot_on_model: number
  foot_on_matched: number
  foot_on_offset_ms_median: number | null
  foot_on_offset_ms_max: number | null
  stance_human: number | null
  stance_model: number | null
}

export interface HoofValidationStride {
  frame_start: number
  beat_dev_human: number
  beat_dev_model: number | null
  irregular_human: boolean
  irregular_model: boolean | null
  lap_human: number | null
  lap_model: number | null
}

export interface HoofValidationResult {
  legs: Record<string, HoofValidationLeg>
  strides: HoofValidationStride[]
  strides_human: number
  strides_model: number
  stance: Record<'human' | 'model', { hind: number | null; front: number | null }>
  sample_interval_ms: number | null
  /** Deutsche Sätze (rückwärtskompatibel) – UI nutzt verdict_items */
  verdict: string[]
  verdict_items?: HoofVerdictItem[]
}

export type HoofVerdictItem =
  | { code: 'keypoint_error_high' | 'keypoint_error_ok'; params: { pct: number; leg: string; band_pct: number } }
  | { code: 'takt_agreement'; params: { model_irregular: number; human_irregular: number; agree: number; total: number } }
  | { code: 'stance_compare'; params: { model_hind: number; model_front: number; human_hind: number; human_front: number } }

export interface HoofValidation {
  segment: { start_frame: number; end_frame: number } | null
  frames?: number[]
  done?: number[]
  next_open?: number | null
  min_done_ratio?: number
  result?: HoofValidationResult | null
}
