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
  /** Herkunft der Keypoints (W5): Pose-Modell + SHA-256 der Gewichte */
  pose_model?: string | null
  pose_model_sha256?: string | null
  /** Git-SHA des Backend-Builds, der die Werte berechnet */
  scorer_version?: string
  /** Hinweis: speed_ms ist eine nicht validierte Schätzung */
  speed_note?: string | null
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
  /** Herkunft der Keypoints (W5): Pose-Modell + SHA-256 der Gewichte */
  pose_model?: string | null
  pose_model_sha256?: string | null
  /** Git-SHA des Backend-Builds, der die Werte berechnet */
  scorer_version?: string
  /** Hinweis: speed_ms ist eine nicht validierte Schätzung */
  speed_note?: string | null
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
  /** Kontaktanteil (0–1): Huf im unteren Viertel der Hubhöhe – nicht validiert, kein echter Duty Factor */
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
  /** Datenabdeckung (0–1): bekannte Samples × Zyklenzahl × Zeitauflösung × Anteil bewerteter Zyklen.
   *  Kein Maß für die Messgüte der Keypoints. */
  data_coverage?: number
  /** @deprecated gleicher Wert wie data_coverage */
  confidence?: number
  /** LAP-Klassen, die der Unsicherheitsbereich berührt */
  subclassification_candidates?: string[]
  /** Zyklen mit Diagonal-Fußfolge (mögliche Bein-Verwechslung), nicht bewertet */
  non_lateral_strides?: number
  /** Median der größten Beat-Abweichung je Tölt-Zyklus (Anteil des Zyklus) */
  beat_deviation_median?: number | null
  beat_deviation_p90?: number | null
  /** [p5, p95] aus Bootstrap über die Zyklen */
  beat_deviation_range?: [number, number] | null
  /** Anteil Zyklen mit Trab-/Pass-/Galopp-Fußfolge */
  einlage_share?: number | null
  /** [p5, p95] des Richtwerts (Bootstrap) */
  score_range?: [number, number] | null
  /** [p5, p95] der LAP (Bootstrap) */
  lap_range?: [number, number] | null
  bootstrap_samples?: number
  /** Kennzahlen je Durchgang */
  passes?: ToltPass[]
  /** Systematische L/R-Asymmetrie eines Beat-Intervalls – Hinweis, kein Notenabzug */
  takt_systematic?: ToltTaktSystematic | null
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

export interface ToltPass {
  frame_start: number
  frame_end: number
  t_start_ms: number
  duration_ms: number
  strides: number
  lap: number | null
  beat_deviation_median: number | null
  einlagen: number
  einlage_share: number | null
  non_lateral: number
}

export interface ToltTaktSystematic {
  interval: string
  median_share: number
  asymmetry: number
  consistent_strides: number
  strides: number
  removed_from_grade: boolean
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
  /** Datenabdeckung 0–1 (Anteil auswertbarer Daten – kein Maß für die Messgenauigkeit) */
  data_coverage?: number
  /** @deprecated gleicher Wert wie data_coverage */
  confidence?: number
  /** Bedingter Hinweis, z. B. keine Schwebephase bei grober Zeitauflösung */
  rider_hint?: string | null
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

export interface CurrentUser {
  id: number
  email: string
  created_at: string
  /** Darf Admin-Funktionen nutzen (Benutzer, Backup, Reset, Lern-Export) */
  is_admin: boolean
}

/** GET /api/auth/status */
export interface AuthStatus {
  /** Noch kein Benutzer → „Ersten Admin anlegen“ */
  needs_setup: boolean
  /** false = lokaler Betrieb ohne Login (abwärtskompatibel) */
  auth_required: boolean
  user: CurrentUser | null
}

/** GET /api/admin/users */
export interface AdminUser extends CurrentUser {
  is_active: boolean
  video_count: number
}

export interface AppStats {
  total_videos: number
  done_videos: number
  training_contributions: number
  gait_distribution: Record<string, number>
  avg_toelt_score: number | null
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
  foot_on_unmatched_human?: number
  foot_on_unmatched_model?: number
  /** Versatz Modell − Korrektur (ms), Median vorzeichenbehaftet */
  foot_on_offset_ms_median: number | null
  /** p90 des Betrags (ms) */
  foot_on_offset_ms_p90?: number | null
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

/** Foot-On-Versatz als Verteilung (1:1-Zuordnung innerhalb match_ms) */
export interface HoofFootOnSummary {
  match_ms: number
  human: number
  model: number
  matched: number
  unmatched_human: number
  unmatched_model: number
  offset_ms_median: number | null
  offset_ms_abs_median: number | null
  offset_ms_p90: number | null
  offset_ms_max: number | null
}

export interface HoofValidationResult {
  legs: Record<string, HoofValidationLeg>
  foot_on?: HoofFootOnSummary
  strides: HoofValidationStride[]
  strides_human: number
  strides_model: number
  stance: Record<'human' | 'model', { hind: number | null; front: number | null }>
  sample_interval_ms: number | null
  /** Abstand der korrigierten Frames (ms) – 30-Hz-Raster ohne Original */
  human_interval_ms?: number | null
  /** Deutsche Sätze (rückwärtskompatibel) – UI nutzt verdict_items */
  verdict: string[]
  verdict_items?: HoofVerdictItem[]
}

export type HoofVerdictItem =
  | { code: 'keypoint_error_high' | 'keypoint_error_ok'; params: { pct: number; leg: string; band_pct: number } }
  | { code: 'takt_agreement'; params: { model_irregular: number; human_irregular: number; agree: number; total: number } }
  | { code: 'stance_compare'; params: { model_hind: number; model_front: number; human_hind: number; human_front: number } }
  | { code: 'foot_on_offset'; params: { matched: number; human: number; model: number; unmatched_human: number; unmatched_model: number; median: number | string; p90: number | string; match_ms: number } }

export type HoofSegmentKind = 'most_errors' | 'no_errors' | 'other_pass' | 'manual'

export interface HoofValidationSegment {
  index: number
  kind: HoofSegmentKind
  start_frame: number
  end_frame: number
  frames: number[]
  done: number[]
  next_open: number | null
  /** ≥ min_done_ratio korrigiert → result vorhanden */
  complete: boolean
  result: HoofValidationResult | null
}

/** Prüf-Raster: mit angehängtem Original alle analysierten Frames, sonst Ausgabevideo */
export interface HoofValidationRaster {
  source: 'original' | 'output'
  hz: number | null
  analysis_hz: number | null
  output_hz: number | null
  output_stride: number
  original_attached: boolean
}

export interface HoofValidation {
  /** Erster Abschnitt (rückwärtskompatibel) */
  segment: { start_frame: number; end_frame: number } | null
  segments?: HoofValidationSegment[]
  raster?: HoofValidationRaster
  match_ms?: number
  /** Nur in der Antwort von POST /validation/original */
  original?: { fps: number; frame_count: number; alignment_shifts: number[]; aligned: boolean | null }
  frames?: number[]
  done?: number[]
  next_open?: number | null
  min_done_ratio?: number
  /** Gesamt über alle Abschnitte – erst wenn jeder Abschnitt fertig ist */
  result?: HoofValidationResult | null
}
