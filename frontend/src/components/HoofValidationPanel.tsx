import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { attachOriginalVideo, createHoofValidation, deleteHoofValidation, getHoofValidation } from '../api/client'
import type { HoofValidation, HoofValidationResult, HoofValidationSegment } from '../types'

/** Prüf-Frames und bereits gespeicherte – für „Speichern & weiter“ im Annotationstool */
export interface HoofTasks {
  frames: number[]
  done: number[]
}

interface Props {
  jobId: string
  frameNr: number
  /** Wird nach jedem Speichern erhöht, damit der Fortschritt neu geladen wird. */
  refreshKey: number
  goToFrame: (nr: number) => void
  /** Meldet die Prüf-Frames an das Annotationstool (null = keine Prüfung angelegt) */
  onTasks?: (tasks: HoofTasks | null) => void
  /** Im Annotationstool gerade gespeicherte Frames – sofort als erledigt zeigen */
  savedHere?: Set<number>
}

const LEGS = ['HL', 'VL', 'HR', 'VR'] as const
const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? '–' : `${(v * 100).toFixed(digits)} %`
const ms = (v: number | null | undefined) => (v === null || v === undefined ? '–' : `${Math.round(v)} ms`)

/** Abschnitte – ältere Antworten ohne ``segments`` als ein Abschnitt. */
function segmentsOf(data: HoofValidation): HoofValidationSegment[] {
  if (data.segments) return data.segments
  if (!data.segment) return []
  const done = data.done ?? []
  return [{
    index: 0, kind: 'manual', start_frame: data.segment.start_frame, end_frame: data.segment.end_frame,
    frames: data.frames ?? [], done, next_open: data.next_open ?? null,
    complete: !!data.result, result: data.result ?? null,
  }]
}

/** Sprint 5 (R5.3, Review W3): Aufgaben-Panel „Huf-Validierung“ in der Sidebar des Annotationstools. */
export default function HoofValidationPanel({ jobId, frameNr, refreshKey, goToFrame, onTasks, savedHere }: Props) {
  const { t } = useTranslation()
  const [data, setData] = useState<HoofValidation | null>(null)
  const [busy, setBusy] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [selected, setSelected] = useState<number | null>(null)
  const [shown, setShown] = useState<{ result: HoofValidationResult; title: string } | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  const load = useCallback(() => {
    getHoofValidation(jobId).then(setData).catch(() => setData(null))
  }, [jobId])

  useEffect(() => { load() }, [load, refreshKey])

  useEffect(() => {
    if (!onTasks || !data) return
    const segs = segmentsOf(data)
    onTasks(segs.length
      ? { frames: segs.flatMap(s => s.frames), done: segs.flatMap(s => s.done) }
      : null)
  }, [data, onTasks])

  if (!data) return null

  const handleCreate = async () => {
    if (data.segment && !window.confirm(t('hoofValidation.recreateConfirm'))) return
    setBusy(true)
    setError(null)
    try {
      setData(await createHoofValidation(jobId))
      setSelected(null)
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
      setShown(null)
      setSelected(null)
      load()
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    }
  }

  const handleAttach = async (file: File | undefined) => {
    if (!file) return
    setUploading(true)
    setError(null)
    setNotice(null)
    try {
      const res = await attachOriginalVideo(jobId, file)
      setData(res)
      if (res.original?.aligned === false) setNotice(t('hoofValidation.alignmentWarning', { shifts: res.original.alignment_shifts.join(', ') }))
      else setNotice(t('hoofValidation.originalAttached', { hz: res.raster?.hz ?? '–' }))
      // Mit dem Original kommen Zwischenbilder dazu → zum ersten offenen Frame springen
      if (res.next_open != null && res.next_open !== frameNr) goToFrame(res.next_open)
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e))
    } finally {
      setUploading(false)
      if (fileRef.current) fileRef.current.value = ''
    }
  }

  const header = (
    <div className="text-geysirweiss/70 text-xs font-medium uppercase tracking-wider">
      {t('hoofValidation.title')}
    </div>
  )

  const raster = data.raster
  const rasterBox = raster && (
    <div className="space-y-1">
      {raster.source === 'original' ? (
        <div className="text-[11px] text-nordlicht">
          {t('hoofValidation.rasterOriginal', { hz: raster.hz ?? '–' })}
        </div>
      ) : (
        <>
          <div className="text-[11px] text-geysirweiss/70 leading-relaxed">
            {t('hoofValidation.rasterOutput', { hz: raster.hz ?? '–', analysisHz: raster.analysis_hz ?? '–' })}
          </div>
          <input
            ref={fileRef} type="file" accept="video/*,.mp4,.mov,.avi,.mkv,.webm" className="hidden"
            onChange={e => void handleAttach(e.target.files?.[0])}
          />
          <button
            onClick={() => fileRef.current?.click()}
            disabled={uploading}
            className="w-full py-1.5 rounded-xl border border-geysirweiss/20 text-geysirweiss/80 hover:bg-islandblau/20 disabled:opacity-40 text-xs transition-colors"
          >
            {uploading ? t('hoofValidation.attaching') : t('hoofValidation.attachOriginal', { hz: raster.analysis_hz ?? '–' })}
          </button>
        </>
      )}
      {notice && <div className="text-[11px] text-gletscherblau">{notice}</div>}
    </div>
  )

  const segs = segmentsOf(data)

  if (!segs.length) {
    return (
      <div className="p-4 border-b border-geysirweiss/10 space-y-2">
        {header}
        <p className="text-geysirweiss/70 text-xs leading-relaxed">{t('hoofValidation.intro')}</p>
        {rasterBox}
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

  const minRatio = data.min_done_ratio ?? 0.8
  // Server-Stand + gerade gespeicherte Frames (Panel lädt nach dem Speichern asynchron nach)
  const doneOf = (s: HoofValidationSegment) => {
    const d = new Set(s.done)
    savedHere?.forEach(f => { if (s.frames.includes(f)) d.add(f) })
    return d
  }
  const openOf = (s: HoofValidationSegment) => { const d = doneOf(s); return s.frames.filter(f => !d.has(f)) }
  const totalAll = segs.reduce((n, s) => n + s.frames.length, 0)
  const doneAll = segs.reduce((n, s) => n + doneOf(s).size, 0)
  const here = segs.find(s => s.frames.includes(frameNr))
  const active = segs.find(s => s.index === selected)
    ?? here
    ?? segs.find(s => openOf(s).length > 0)
    ?? segs[0]
  const activeDone = doneOf(active)
  // Nächster offener Frame: im aktiven Abschnitt nach dem aktuellen, sonst der erste offene überhaupt
  const activeOpen = openOf(active)
  const nextOpen = activeOpen.find(f => f > frameNr) ?? activeOpen.find(f => f !== frameNr)
    ?? segs.flatMap(openOf).find(f => f !== frameNr) ?? null
  const ratio = totalAll ? doneAll / totalAll : 0
  const segLabel = (s: HoofValidationSegment) =>
    `${s.index + 1}. ${t(`hoofValidation.kinds.${s.kind}`)}`

  return (
    <div className="p-4 border-b border-geysirweiss/10 space-y-2">
      {header}

      <div
        className="h-1.5 rounded-full bg-vulkan overflow-hidden"
        role="progressbar" aria-valuemin={0} aria-valuemax={totalAll} aria-valuenow={doneAll}
      >
        <div className="h-full bg-nordlicht transition-all" style={{ width: `${ratio * 100}%` }} />
      </div>
      <div className="text-geysirweiss/80 text-xs tabular-nums">
        {t('hoofValidation.progressAll', { done: doneAll, total: totalAll, n: segs.length })}
      </div>

      <div className="space-y-1" role="list">
        {segs.map(s => {
          const isActive = s.index === active.index
          const sDone = doneOf(s).size
          const sOpen = openOf(s)
          return (
            <button
              key={s.index} role="listitem"
              onClick={() => { setSelected(s.index); const nr = sOpen[0] ?? s.frames[0]; if (nr !== undefined) goToFrame(nr) }}
              className={`w-full text-left px-2 py-1 rounded-lg text-[11px] transition-colors ${isActive ? 'bg-islandblau/30 text-geysirweiss' : 'text-geysirweiss/75 hover:bg-islandblau/10'}`}
              aria-current={isActive}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="truncate">{s.complete ? '✓ ' : ''}{segLabel(s)}</span>
                <span className="tabular-nums text-geysirweiss/70">{sDone}/{s.frames.length}</span>
              </div>
              <div className="h-1 rounded-full bg-vulkan overflow-hidden my-0.5" aria-hidden="true">
                <div className="h-full bg-nordlicht/80" style={{ width: `${s.frames.length ? (sDone / s.frames.length) * 100 : 0}%` }} />
              </div>
              <div className="text-geysirweiss/60 text-[10px]">
                {t('hoofValidation.segment', { start: s.start_frame, end: s.end_frame })}
              </div>
            </button>
          )
        })}
      </div>

      {here && (
        <div className={`text-[11px] px-2 py-1 rounded-lg ${activeDone.has(frameNr) ? 'bg-nordlicht/10 text-nordlicht' : 'bg-islandblau/20 text-gletscherblau'}`}>
          {activeDone.has(frameNr) ? `✓ ${t('hoofValidation.currentDone')}` : `● ${t('hoofValidation.currentTask')} – ${t('hoofValidation.hint')}`}
        </div>
      )}

      {nextOpen !== null ? (
        nextOpen !== frameNr && (
          <button
            onClick={() => goToFrame(nextOpen)}
            className="w-full py-1.5 rounded-xl border border-gletscherblau/40 text-gletscherblau hover:bg-islandblau/20 text-xs transition-colors"
            title="N"
          >
            {t('hoofValidation.next', { nr: nextOpen })} <span className="font-mono text-[10px] opacity-70">N</span>
          </button>
        )
      ) : (
        <div className="text-nordlicht text-xs">✓ {t('hoofValidation.allDone')}</div>
      )}

      {rasterBox}

      <div className="space-y-1">
        {data.result && (
          <button
            onClick={() => setShown({ result: data.result as HoofValidationResult, title: t('hoofValidation.resultAll', { n: segs.length }) })}
            className="w-full py-1.5 rounded-xl bg-nordlicht text-vulkan hover:bg-nordlicht/90 text-xs font-medium transition-colors"
          >
            {t('hoofValidation.showResultAll')}
          </button>
        )}
        {active.result ? (
          <button
            onClick={() => setShown({ result: active.result as HoofValidationResult, title: segLabel(active) })}
            className="w-full py-1.5 rounded-xl border border-nordlicht/50 text-nordlicht hover:bg-nordlicht/10 text-xs transition-colors"
          >
            {t('hoofValidation.showResultSegment', { nr: active.index + 1 })}
          </button>
        ) : (
          <div className="text-geysirweiss/60 text-[11px]">
            {t('hoofValidation.resultPendingSegment', { pct: Math.round(minRatio * 100) })}
          </div>
        )}
      </div>

      <div className="flex gap-3">
        <button onClick={() => void handleCreate()} disabled={busy} className="text-geysirweiss/60 hover:text-gletscherblau text-[11px] underline disabled:opacity-40">
          {t('hoofValidation.recreate')}
        </button>
        <button onClick={() => void handleRemove()} className="text-geysirweiss/60 hover:text-flaggenrot-text text-[11px] underline">
          {t('hoofValidation.remove')}
        </button>
      </div>
      {error && <div className="text-xs text-flaggenrot-text">{error}</div>}

      {shown && (
        <HoofValidationResultModal result={shown.result} title={shown.title} raster={raster}
          onClose={() => setShown(null)} goToFrame={goToFrame} />
      )}
    </div>
  )
}

export function HoofValidationResultModal({ result, title, raster, onClose, goToFrame }: {
  result: HoofValidationResult
  title?: string
  raster?: HoofValidation['raster']
  onClose: () => void
  goToFrame: (nr: number) => void
}) {
  const { t } = useTranslation()

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape') { e.stopPropagation(); onClose() } }
    window.addEventListener('keydown', onKey, true)
    return () => window.removeEventListener('keydown', onKey, true)
  }, [onClose])

  const th = 'text-left font-medium text-geysirweiss/60 px-2 py-1.5'
  const td = 'px-2 py-1.5 tabular-nums'
  const irr = (v: boolean | null) =>
    v === null ? <span className="text-geysirweiss/55">{t('hoofValidation.noMatch')}</span>
      : v ? <span className="text-flaggenrot-text">✗ {t('hoofValidation.irregular')}</span>
        : <span className="text-nordlicht">✓ {t('hoofValidation.regular')}</span>

  return (
    <div className="fixed inset-0 z-[60] bg-black/70 flex items-center justify-center p-4" onClick={onClose}>
      <div
        role="dialog" aria-modal="true" aria-label={t('hoofValidation.resultTitle')}
        className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/10 max-w-3xl w-full max-h-[90vh] overflow-y-auto p-6 space-y-5 text-sm text-geysirweiss"
        onClick={e => e.stopPropagation()}
      >
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-lg font-semibold">{t('hoofValidation.resultTitle')}</h2>
            {title && <div className="text-geysirweiss/60 text-xs">{title}</div>}
          </div>
          <button onClick={onClose} className="text-geysirweiss/60 hover:text-geysirweiss" aria-label={t('hoofValidation.close')}>✕</button>
        </div>

        <section className="space-y-1">
          <h3 className="text-geysirweiss/60 text-xs uppercase tracking-wider">{t('hoofValidation.verdict')}</h3>
          <ul className="space-y-1">
            {result.verdict_items
              ? result.verdict_items.map((v, i) => (
                  <li key={i} className="leading-relaxed">{t(`hoofValidation.verdictItems.${v.code}`, v.params)}</li>
                ))
              : result.verdict.map((v, i) => <li key={i} className="leading-relaxed">{v}</li>)}
          </ul>
          <div className="text-geysirweiss/55 text-xs">
            {t('hoofValidation.stanceHindFront')}: {t('hoofValidation.human')} {pct(result.stance.human.hind)} / {pct(result.stance.human.front)}
            {' · '}{t('hoofValidation.model')} {pct(result.stance.model.hind)} / {pct(result.stance.model.front)}
            {result.sample_interval_ms !== null && <> · {t('hoofValidation.sampleInterval', { ms: result.sample_interval_ms })}</>}
            {result.human_interval_ms != null && <> · {t('hoofValidation.humanInterval', { ms: result.human_interval_ms })}</>}
          </div>
          {raster?.source === 'output' && (
            <div className="text-[11px] text-geysirweiss/60">{t('hoofValidation.rasterOutputResult', { hz: raster.hz ?? '–', analysisHz: raster.analysis_hz ?? '–' })}</div>
          )}
          <div className="text-[11px] text-geysirweiss/60 leading-relaxed">{t('hoofValidation.heuristicNote')}</div>
        </section>

        {result.foot_on && (
          <section className="space-y-1">
            <h3 className="text-geysirweiss/60 text-xs uppercase tracking-wider">{t('hoofValidation.footOnTitle')}</h3>
            <div className="text-xs tabular-nums">
              {t('hoofValidation.footOnSummary', {
                matched: result.foot_on.matched, human: result.foot_on.human, match: Math.round(result.foot_on.match_ms),
                median: ms(result.foot_on.offset_ms_median), p90: ms(result.foot_on.offset_ms_p90),
                unH: result.foot_on.unmatched_human, unM: result.foot_on.unmatched_model,
              })}
            </div>
          </section>
        )}

        <section className="space-y-1">
          <h3 className="text-geysirweiss/60 text-xs uppercase tracking-wider">{t('hoofValidation.legs')}</h3>
          <table className="w-full text-xs">
            <thead><tr className="border-b border-geysirweiss/10">
              <th className={th}>{t('hoofValidation.leg')}</th>
              <th className={th}>{t('hoofValidation.errorOfLift')}</th>
              <th className={th}>{t('hoofValidation.footOn')}</th>
              <th className={th}>{t('hoofValidation.offset')}</th>
              <th className={th}>{t('hoofValidation.unmatched')}</th>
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
                    <td className={td}>{ms(l.foot_on_offset_ms_median)} / {ms(l.foot_on_offset_ms_p90)}</td>
                    <td className={td}>{l.foot_on_unmatched_human ?? '–'} / {l.foot_on_unmatched_model ?? '–'}</td>
                    <td className={td}>{pct(l.stance_human)} / {pct(l.stance_model)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </section>

        {result.strides.length > 0 && (
          <section className="space-y-1">
            <h3 className="text-geysirweiss/60 text-xs uppercase tracking-wider">{t('hoofValidation.strides')}</h3>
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
