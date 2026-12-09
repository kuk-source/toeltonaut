import type { ToltScoreData } from '../types'

export type QualityLevel = 'good' | 'limited' | 'poor'

export interface RecordingQuality {
  level: QualityLevel
  /** i18n-Schlüssel unter tolt.quality.reasons */
  reasons: string[]
}

// Sample-Intervall: ≤ 21 ms ≈ ≥ 48 Hz Analyse (60-fps-Video, jedes Bild); 33 ms = 30 Hz.
const GOOD_INTERVAL_MS = 21
const POOR_INTERVAL_MS = 45
const GOOD_STRIDES = 8
const MIN_STRIDES = 4
const GOOD_CONFIDENCE = 0.7
const MIN_CONFIDENCE = 0.4

/** Ampel „Aufnahme-Qualität“ für den Tölt-Score (Sprint 2, R2.3). */
export function recordingQuality(d: ToltScoreData): RecordingQuality | null {
  if (d.feif_grade === '–' && !d.stride_count) return null
  const poor: string[] = []
  const limited: string[] = []
  const dt = d.sample_interval_ms
  if (dt != null) {
    if (dt > POOR_INTERVAL_MS) poor.push('lowRate')
    else if (dt > GOOD_INTERVAL_MS) limited.push('lowRate')
  }
  const n = d.stride_count ?? 0
  if (n < MIN_STRIDES) poor.push('fewStrides')
  else if (n < GOOD_STRIDES) limited.push('fewStrides')
  if (d.confidence != null) {
    if (d.confidence < MIN_CONFIDENCE) poor.push('lowConfidence')
    else if (d.confidence < GOOD_CONFIDENCE) limited.push('lowConfidence')
  }
  if (d.subclassification_certain === false) limited.push('lapUncertain')
  if (poor.length) return { level: 'poor', reasons: [...poor, ...limited] }
  if (limited.length) return { level: 'limited', reasons: limited }
  return { level: 'good', reasons: [] }
}
