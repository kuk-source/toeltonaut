import { useCallback, useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { createHoofValidation, deleteHoofValidation, getHoofValidation } from '../api/client'
import type { HoofValidation, HoofValidationResult } from '../types'

interface Props {
  jobId: string
  frameNr: number
  /** Wird nach jedem Speichern erhöht, damit der Fortschritt neu geladen wird. */
  refreshKey: number
  goToFrame: (nr: number) => void
}

const LEGS = ['HL', 'VL', 'HR', 'VR'] as const
const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? '–' : `${(v * 100).toFixed(digits)} %`

/** Sprint 5 (R5.3): Aufgaben-Panel „Huf-Validierung“ in der Sidebar des Annotationstools. */
export default function HoofValidationPanel({ jobId, frameNr, refreshKey, goToFrame }: Props) {
  const { t } = useTranslation()
  const [data, setData] = useState<HoofValidation | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [showResult, setShowResult] = useState(false)

  const load = useCallback(() => {
    getHoofValidation(jobId).then(setData).catch(() => setData(null))
  }, [jobId])

  useEffect(() => { load() }, [load, refreshKey])

  if (!data) return null

  const handleCreate = async () => {
    setBusy(true)
    setError(null)
    try {
      setData(await createHoofValidation(jobId))
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setBusy(false)
    }
  }

  const handleRemove = async () => {
    if (!window.confirm(t('hoofValidation.removeConfirm'))) return
    try {
      await deleteHoofValidation(jobId)
      setShowResult(false)
      load()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const header = (
    <div className="text-geysirweiss/50 text-xs font-medium uppercase tracking-wider">
      {t('hoofValidation.title')}
    </div>
  )

  if (!data.segment) {
    return (
      <div className="p-4 border-b border-geysirweiss/10 space-y-2">
        {header}
        <p className="text-geysirweiss/50 text-xs leading-relaxed">{t('hoofValidation.intro')}</p>
        <button
          onClick={() => void handleCreate()}
          disabled={busy}
          className="w-full py-1.5 rounded-xl border border-gletscherblau/40 text-gletscherblau hover:bg-islandblau/20 disabled:opacity-40 text-xs transition-colors"
        >
          {busy ? t('hoofValidation.starting') : t('hoofValidation.start')}
        </button>
        {error && <div className="text-xs text-flaggenrot-text">{error}</div>}
      </div>
    )
  }

  const frames = data.frames ?? []
  const done = new Set(data.done ?? [])
  const total = frames.length
  const ratio = total ? done.size / total : 0
  const isTask = frames.includes(frameNr)

  return (
    <div className="p-4 border-b border-geysirweiss/10 space-y-2">
      <div className="flex items-center justify-between">
        {header}
        <span className="text-geysirweiss/30 text-[10px]">
          {t('hoofValidation.segment', { start: data.segment.start_frame, end: data.segment.end_frame })}
        </span>
      </div>

      <div
        className="h-1.5 rounded-full bg-vulkan overflow-hidden"
        role="progressbar" aria-valuemin={0} aria-valuemax={total} aria-valuenow={done.size}
      >
        <div className="h-full bg-nordlicht transition-all" style={{ width: `${ratio * 100}%` }} />
      </div>
      <div className="text-geysirweiss/60 text-xs">
        {t('hoofValidation.progress', { done: done.size, total })}
      </div>

      {isTask && (
        <div className={`text-[11px] px-2 py-1 rounded-lg ${done.has(frameNr) ? 'bg-nordlicht/10 text-nordlicht' : 'bg-islandblau/20 text-gletscherblau'}`}>
          {done.has(frameNr) ? `✓ ${t('hoofValidation.currentDone')}` : `● ${t('hoofValidation.currentTask')} – ${t('hoofValidation.hint')}`}
        </div>
      )}

      {data.next_open !== null && data.next_open !== undefined ? (
        data.next_open !== frameNr && (
          <button
            onClick={() => goToFrame(data.next_open as number)}
            className="w-full py-1.5 rounded-xl border border-gletscherblau/40 text-gletscherblau hover:bg-islandblau/20 text-xs transition-colors"
          >
            {t('hoofValidation.next', { nr: data.next_open })}
          </button>
        )
      ) : (
        <div className="text-nordlicht text-xs">✓ {t('hoofValidation.allDone')}</div>
      )}

      {data.result ? (
        <button
          onClick={() => setShowResult(true)}
          className="w-full py-1.5 rounded-xl bg-nordlicht text-vulkan hover:bg-nordlicht/90 text-xs font-medium transition-colors"
        >
          {t('hoofValidation.showResult')}
        </button>
      ) : (
        <div className="text-geysirweiss/30 text-[11px]">
          {t('hoofValidation.resultPending', { pct: Math.round((data.min_done_ratio ?? 0.8) * 100) })}
        </div>
      )}

      <button onClick={() => void handleRemove()} className="text-geysirweiss/30 hover:text-flaggenrot-text text-[10px] underline">
        {t('hoofValidation.remove')}
      </button>
      {error && <div className="text-xs text-flaggenrot-text">{error}</div>}

      {showResult && data.result && (
        <HoofValidationResultModal result={data.result} onClose={() => setShowResult(false)} goToFrame={goToFrame} />
      )}
    </div>
  )
}

export function HoofValidationResultModal({ result, onClose, goToFrame }: {
  result: HoofValidationResult
  onClose: () => void
  goToFrame: (nr: number) => void
}) {
  const { t } = useTranslation()

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])

  const th = 'text-left font-medium text-geysirweiss/50 px-2 py-1.5'
  const td = 'px-2 py-1.5 tabular-nums'
  const irr = (v: boolean | null) =>
    v === null ? <span className="text-geysirweiss/30">{t('hoofValidation.noMatch')}</span>
      : v ? <span className="text-flaggenrot-text">✗ {t('hoofValidation.irregular')}</span>
        : <span className="text-nordlicht">✓ {t('hoofValidation.regular')}</span>

  return (
    <div className="fixed inset-0 z-[60] bg-black/70 flex items-center justify-center p-4" onClick={onClose}>
      <div
        role="dialog" aria-modal="true" aria-label={t('hoofValidation.resultTitle')}
        className="bg-lava rounded-2xl border border-geysirweiss/10 max-w-3xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-5 text-sm text-geysirweiss"
        onClick={e => e.stopPropagation()}
      >
        <div className="flex items-center justify-between">
          <h2 className="text-lg font-semibold">{t('hoofValidation.resultTitle')}</h2>
          <button onClick={onClose} className="text-geysirweiss/50 hover:text-geysirweiss" aria-label={t('hoofValidation.close')}>✕</button>
        </div>

        <section className="space-y-1">
          <h3 className="text-geysirweiss/50 text-xs uppercase tracking-wider">{t('hoofValidation.verdict')}</h3>
          <ul className="space-y-1">
            {result.verdict_items
              ? result.verdict_items.map((v, i) => (
                  <li key={i} className="leading-relaxed">{t(`hoofValidation.verdictItems.${v.code}`, v.params)}</li>
                ))
              : result.verdict.map((v, i) => <li key={i} className="leading-relaxed">{v}</li>)}
          </ul>
          <div className="text-geysirweiss/30 text-xs">
            {t('hoofValidation.stanceHindFront')}: {t('hoofValidation.human')} {pct(result.stance.human.hind)} / {pct(result.stance.human.front)}
            {' · '}{t('hoofValidation.model')} {pct(result.stance.model.hind)} / {pct(result.stance.model.front)}
            {result.sample_interval_ms !== null && <> · {t('hoofValidation.sampleInterval', { ms: result.sample_interval_ms })}</>}
          </div>
        </section>

        <section className="space-y-1">
          <h3 className="text-geysirweiss/50 text-xs uppercase tracking-wider">{t('hoofValidation.legs')}</h3>
          <table className="w-full text-xs">
            <thead><tr className="border-b border-geysirweiss/10">
              <th className={th}>{t('hoofValidation.leg')}</th>
              <th className={th}>{t('hoofValidation.errorOfLift')}</th>
              <th className={th}>{t('hoofValidation.footOn')}</th>
              <th className={th}>{t('hoofValidation.offset')}</th>
              <th className={th}>{t('hoofValidation.stance')}</th>
            </tr></thead>
            <tbody>
              {LEGS.map(leg => {
                const l = result.legs[leg]
                if (!l) return null
                const bad = l.error_of_lift !== null && l.error_of_lift > 0.25
                return (
                  <tr key={leg} className="border-b border-geysirweiss/5">
                    <td className={`${td} font-medium`}>{leg}</td>
                    <td className={`${td} ${bad ? 'text-flaggenrot-text' : ''}`}>{pct(l.error_of_lift)}</td>
                    <td className={td}>{l.foot_on_matched}/{l.foot_on_human}</td>
                    <td className={td}>{l.foot_on_offset_ms_median === null ? '–' : `${l.foot_on_offset_ms_median} ms`}</td>
                    <td className={td}>{pct(l.stance_human)} / {pct(l.stance_model)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </section>

        {result.strides.length > 0 && (
          <section className="space-y-1">
            <h3 className="text-geysirweiss/50 text-xs uppercase tracking-wider">{t('hoofValidation.strides')}</h3>
            <table className="w-full text-xs">
              <thead><tr className="border-b border-geysirweiss/10">
                <th className={th}>{t('hoofValidation.strideStart')}</th>
                <th className={th}>{t('hoofValidation.beatDev')}</th>
                <th className={th}>{t('hoofValidation.human')}</th>
                <th className={th}>{t('hoofValidation.model')}</th>
                <th className={th}>{t('hoofValidation.lap')}</th>
              </tr></thead>
              <tbody>
                {result.strides.map(s => (
                  <tr key={s.frame_start} className="border-b border-geysirweiss/5">
                    <td className={td}>
                      <button onClick={() => { onClose(); goToFrame(s.frame_start) }} className="text-gletscherblau hover:underline">
                        #{s.frame_start}
                      </button>
                    </td>
                    <td className={td}>{pct(s.beat_dev_human, 1)} / {pct(s.beat_dev_model, 1)}</td>
                    <td className={td}>{irr(s.irregular_human)}</td>
                    <td className={td}>{irr(s.irregular_model)}</td>
                    <td className={td}>{pct(s.lap_human, 1)} / {pct(s.lap_model, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
      </div>
    </div>
  )
}
