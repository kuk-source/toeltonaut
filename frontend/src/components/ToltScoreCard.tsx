import { useEffect, useId, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { getToltScore } from '../api/client'
import type { ToltError, ToltScoreData } from '../types'
import { recordingQuality } from '../utils/quality'
import FeifDisclaimer from './FeifDisclaimer'
import LapTempoChart from './LapTempoChart'

interface Props {
  jobId: string
  speedMs?: number | null
  initiallyExpanded?: boolean
}

/** Prozentwert eines Anteils (0–1), ganzzahlig. */
function pct(v: number): number {
  return Math.round(v * 100)
}

function speedColor(speedMs: number): string {
  if (speedMs >= 6.5) return '#00C896'  // Nordlicht-Grün – schneller Tölt, plausibel
  if (speedMs >= 3.0) return '#F0F4F8'  // Geysir-Weiß – mittlerer Tölt
  return '#FF6B81'                       // Flaggenrot (Text-Variante, WCAG AA auf Lava) – zu langsam für Tölt
}

/** Bereichsbalken: Messbereich (Bootstrap) als Balken, Median als Strich, optional Referenzband.
 *  Rein visuell (aria-hidden) – dieselben Zahlen stehen als Text daneben. */
function RangeBar({ value, range, min, max, band }: {
  value: number
  range: [number, number] | null | undefined
  min: number
  max: number
  band?: [number, number]
}) {
  const pos = (v: number) => `${Math.max(0, Math.min(100, ((v - min) / (max - min)) * 100))}%`
  const width = (a: number, b: number) =>
    `${Math.max(0, Math.min(100, ((Math.min(b, max) - Math.max(a, min)) / (max - min)) * 100))}%`
  return (
    <div className="relative h-2 mt-1.5 mb-1 rounded-full bg-vulkan" aria-hidden="true">
      {band && (
        <div className="absolute inset-y-0 bg-nordlicht/25 border-x border-nordlicht/60" style={{ left: pos(band[0]), width: width(band[0], band[1]) }} />
      )}
      {range && (
        <div className="absolute top-0.5 bottom-0.5 rounded-full bg-gletscherblau/60" style={{ left: pos(range[0]), width: width(range[0], range[1]), minWidth: 3 }} />
      )}
      <div className="absolute -top-0.5 -bottom-0.5 w-0.5 bg-geysirweiss rounded" style={{ left: pos(value) }} />
    </div>
  )
}

const ERRORS_SHOWN = 3

function severityClass(severity: ToltError['severity']): string {
  switch (severity) {
    case 'schwer': return 'bg-flaggenrot/20 text-flaggenrot-text border border-flaggenrot/30'
    case 'mittel': return 'bg-yellow-500/20 text-yellow-300 border border-yellow-500/30'
    case 'leicht': return 'bg-geysirweiss/10 text-geysirweiss/80 border border-geysirweiss/20'
  }
}

function Skeleton() {
  return (
    <div className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/5 p-6 space-y-4 animate-pulse">
      <div className="flex items-center justify-between">
        <div className="h-5 w-32 bg-geysirweiss/10 rounded" />
        <div className="h-8 w-16 bg-geysirweiss/10 rounded" />
      </div>
      <div className="space-y-2">
        <div className="h-3 w-40 bg-geysirweiss/10 rounded" />
        <div className="h-2 w-full bg-geysirweiss/10 rounded-full" />
      </div>
      <div className="h-4 w-48 bg-geysirweiss/10 rounded" />
    </div>
  )
}

export default function ToltScoreCard({ jobId, speedMs, initiallyExpanded = false }: Props) {
  const { t, i18n } = useTranslation()
  const [data, setData] = useState<ToltScoreData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [collapsed, setCollapsed] = useState(!initiallyExpanded)
  const [showAllErrors, setShowAllErrors] = useState(false)
  const detailsId = useId()
  const subtypeHintId = useId()

  useEffect(() => {
    let cancelled = false
    getToltScore(jobId)
      .then((d) => { if (!cancelled) { setData(d); setLoading(false) } })
      .catch((err: unknown) => {
        if (cancelled) return
        setLoading(false)
        const status = (err as { status?: number }).status
        if (status === 404) {
          setError('404')
        } else {
          setError('other')
        }
      })
    return () => { cancelled = true }
  }, [jobId])

  if (loading) return <Skeleton />

  if (error === '404') {
    return (
      <div className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/5 p-6 text-geysirweiss/60 text-sm">
        {t('tolt.notAvailable404')}
      </div>
    )
  }

  if (error) {
    return (
      <div className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/5 p-6 text-flaggenrot-text text-sm">
        {t('tolt.loadError')}
      </div>
    )
  }

  if (!data) return null

  const noData = data.feif_grade === '–'
  const num = (v: number, digits = 1) =>
    v.toLocaleString(i18n.language, { minimumFractionDigits: digits, maximumFractionDigits: digits })
  // LAP±Unsicherheit überschreitet Klassengrenze → „nicht entscheidbar“ statt einer Klasse (N8)
  const subUncertain = data.subclassification_certain === false
  const subLabel = (c: string) =>
    c === 'correct' ? t('tolt.subtypeCorrect')
      : c === 'passig' ? t('tolt.subtypePassig')
      : c === 'trabig' ? t('tolt.subtypeTrabig')
      : c
  const candidates = data.subclassification_candidates?.length
    ? data.subclassification_candidates
    : data.subclassification ? [data.subclassification] : []
  const quality = recordingQuality(data)
  const qualityStyle = {
    good: 'text-nordlicht bg-nordlicht/10 border-nordlicht/30',
    limited: 'text-yellow-300 bg-yellow-500/10 border-yellow-500/25',
    poor: 'text-flaggenrot-text bg-flaggenrot/10 border-flaggenrot/30',
  }
  const strideTotal = (data.stride_count ?? 0) + (data.galopp_strides ?? 0)
  const rangeText = (r: [number, number] | null | undefined) =>
    r ? t('tolt.raw.range', { lo: pct(r[0]), hi: pct(r[1]) }) : null

  return (
    <div className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/5 p-6 space-y-5">
      <div className="flex items-center justify-between gap-4">
        <h3 className="text-geysirweiss font-semibold text-base">{t('tolt.title')}</h3>
        <div className="flex items-center gap-3">
          {noData && <span className="text-sm text-geysirweiss/60">{t('tolt.noData')}</span>}
          <button
            onClick={() => setCollapsed(c => !c)}
            aria-expanded={!collapsed}
            aria-controls={detailsId}
            className="text-geysirweiss/70 hover:text-geysirweiss transition-colors text-xs select-none px-2 py-1 rounded-lg border border-geysirweiss/15 hover:border-geysirweiss/35"
          >
            {collapsed ? t('tolt.expand') : t('tolt.collapse')} {collapsed ? '▼' : '▲'}
          </button>
        </div>
      </div>
      <FeifDisclaimer />

      {data.discipline && (
        <p className="text-geysirweiss/60 text-xs -mt-2">
          {t('competition.discipline')}: <span className="text-gletscherblau/80">{data.discipline}</span>
          {data.competition_round && <> · {t(`competition.rounds.${data.competition_round}`)}</>}
        </p>
      )}

      {noData && data.disclaimer && (
        <p className="text-geysirweiss/60 text-xs">{data.disclaimer}</p>
      )}

      {/* Rohmetriken zuerst (Review K3) – jeweils mit Bootstrap-Bereich über die Zyklen */}
      {!noData && (
        <div className="space-y-3">
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
            <div className="bg-vulkan/60 rounded-xl px-3 py-2.5">
              <div className="text-geysirweiss/60 text-xs mb-0.5">{t('tolt.raw.beatDeviation')}</div>
              <div className="text-gletscherblau font-semibold tabular-nums text-sm">
                {data.beat_deviation_median != null ? `${pct(data.beat_deviation_median)} %` : '–'}
                {data.beat_deviation_range && (
                  <span className="font-normal text-geysirweiss/70 text-xs ml-1.5">{rangeText(data.beat_deviation_range)}</span>
                )}
              </div>
              {data.beat_deviation_median != null && (
                <RangeBar value={data.beat_deviation_median} range={data.beat_deviation_range} min={0} max={0.3} />
              )}
              <div className="text-geysirweiss/60 text-xs">
                {data.beat_deviation_p90 != null
                  ? t('tolt.raw.beatDeviationHint', { p90: pct(data.beat_deviation_p90) })
                  : t('tolt.raw.beatDeviationUnit')}
              </div>
            </div>
            {data.lap != null && (
              <div className="bg-vulkan/60 rounded-xl px-3 py-2.5">
                <div className="text-geysirweiss/60 text-xs mb-0.5">LAP</div>
                <div className="text-gletscherblau font-semibold tabular-nums text-sm">
                  {pct(data.lap)} %
                  {data.lap_range && (
                    <span className="font-normal text-geysirweiss/70 text-xs ml-1.5">{rangeText(data.lap_range)}</span>
                  )}
                </div>
                <RangeBar value={data.lap} range={data.lap_range} min={0.1} max={0.4} band={[0.22, 0.28]} />
                <div className="text-geysirweiss/60 text-xs">
                  {data.lap_uncertainty != null
                    ? t('tolt.raw.lapHint', { unc: pct(data.lap_uncertainty) })
                    : t('tolt.lateralAdv')}
                </div>
              </div>
            )}
            {data.einlage_share != null && (
              <div className="bg-vulkan/60 rounded-xl px-3 py-2.5">
                <div className="text-geysirweiss/60 text-xs mb-0.5">{t('tolt.raw.einlagen')}</div>
                <div className="text-gletscherblau font-semibold tabular-nums text-sm">{pct(data.einlage_share)} %</div>
                <RangeBar value={data.einlage_share} range={null} min={0} max={1} />
                <div className="text-geysirweiss/60 text-xs">{t('tolt.raw.einlagenHint', { count: strideTotal })}</div>
              </div>
            )}
          </div>

          {(data.lap_range || data.beat_deviation_range) && (
            <p className="text-geysirweiss/60 text-xs -mt-1">{t('tolt.raw.rangeLegend')}</p>
          )}

          {candidates.length > 0 && (
            <p className="text-sm">
              <span className="text-geysirweiss/60">{t('tolt.subtype')}: </span>
              {subUncertain ? (
                <span className="text-gletscherblau" aria-describedby={subtypeHintId}>
                  {t('tolt.subtypeUndecided', { classes: candidates.map(subLabel).join(' / ') })}
                </span>
              ) : (
                <span className={data.subclassification === 'correct' ? 'text-nordlicht' : 'text-flaggenrot-text'}>
                  {subLabel(data.subclassification ?? candidates[0])}
                </span>
              )}
            </p>
          )}
          {subUncertain && (
            <p id={subtypeHintId} className="text-geysirweiss/60 text-xs -mt-2">{t('tolt.subtypeUncertainHint')}</p>
          )}

          {/* Note nur als unkalibrierter Richtwert, als Bereich, ohne FEIF-0,5-Raster und Ampelfarbe */}
          <div className="text-xs text-geysirweiss/70 border-t border-geysirweiss/10 pt-2">
            <span className="text-geysirweiss/60">{t('tolt.guideValue.label')}: </span>
            <span className="tabular-nums">
              {data.score_range
                ? t('tolt.guideValue.range', { lo: num(data.score_range[0]), hi: num(data.score_range[1]), point: num(data.score) })
                : num(data.score)}
            </span>
            <span className="block text-geysirweiss/60 mt-0.5">{t('tolt.guideValue.hint')}</span>
          </div>
        </div>
      )}

      {data.score_cap_reason && (
        <div role="alert" className="text-xs border rounded-lg px-3 py-2 bg-flaggenrot/10 border-flaggenrot/30 text-flaggenrot-text">
          ⚠ {data.score_cap_reason}
        </div>
      )}

      {!collapsed && (<div id={detailsId} className="space-y-5">
      {data.takt_systematic && (
        <p className="text-yellow-300/90 text-xs bg-yellow-500/10 border border-yellow-500/25 rounded-lg px-3 py-2">
          ℹ {t('tolt.taktSystematic', {
            interval: data.takt_systematic.interval,
            share: pct(data.takt_systematic.median_share),
            n: data.takt_systematic.consistent_strides,
            total: data.takt_systematic.strides,
          })}
        </p>
      )}

      {data.passes && data.passes.length > 0 && (
        <div className="space-y-1">
          <h4 className="text-geysirweiss/70 text-sm font-medium">{t('tolt.passes.title')}</h4>
          <table className="w-full text-xs tabular-nums">
            <thead>
              <tr className="text-geysirweiss/60 text-left">
                <th className="font-normal py-1">{t('tolt.passes.frames')}</th>
                <th className="font-normal py-1 text-right">{t('tolt.passes.strides')}</th>
                <th className="font-normal py-1 text-right">LAP</th>
                <th className="font-normal py-1 text-right">{t('tolt.passes.beatDeviation')}</th>
                <th className="font-normal py-1 text-right">{t('tolt.passes.einlagen')}</th>
              </tr>
            </thead>
            <tbody className="text-geysirweiss/80">
              {data.passes.map((p) => (
                <tr key={p.frame_start} className="border-t border-geysirweiss/10">
                  <td className="py-1 font-mono">{p.frame_start}–{p.frame_end}</td>
                  <td className="py-1 text-right">
                    {p.strides}
                    {p.non_lateral > 0 && (
                      <span className="text-yellow-300/80" title={t('tolt.passes.nonLateral', { count: p.non_lateral })}> (+{p.non_lateral})</span>
                    )}
                  </td>
                  <td className="py-1 text-right">{p.lap != null ? `${pct(p.lap)} %` : '–'}</td>
                  <td className="py-1 text-right">{p.beat_deviation_median != null ? `${pct(p.beat_deviation_median)} %` : '–'}</td>
                  <td className="py-1 text-right">{p.einlagen}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="text-geysirweiss/60 text-xs">{t('tolt.passes.hint')}</p>
        </div>
      )}

      {data.out_of_gait && data.out_of_gait.length > 0 && (
        <div className="space-y-1">
          <h4 className="text-geysirweiss/70 text-sm font-medium">{t('tolt.outOfGait.title')}</h4>
          <ul className="space-y-1 text-xs text-geysirweiss/70">
            {data.out_of_gait.map((ep, i) => (
              <li key={i} className="flex gap-2">
                <span className="font-medium text-flaggenrot-text">
                  {t(`tolt.outOfGait.kind.${ep.kind}`)}
                  {ep.kind === 'galopp' && ep.lead && <> ({t(`tolt.outOfGait.lead.${ep.lead}`)})</>}
                </span>
                <span>{t('tolt.outOfGait.episode', { count: ep.strides, seconds: (ep.duration_ms / 1000).toFixed(1) })}</span>
                <span className="ml-auto font-mono opacity-60">Fr.{ep.frame_start}–{ep.frame_end}</span>
              </li>
            ))}
          </ul>
          {data.out_of_gait.some(ep => ep.kind === 'galopp') && (
            <p className="text-geysirweiss/60 text-xs">{t('tolt.outOfGait.galoppHint')}</p>
          )}
        </div>
      )}

      {data.df != null && (
        <p className="text-xs text-geysirweiss/60">
          {t('tolt.contactShare.label')}: <span className="tabular-nums text-geysirweiss/80">{pct(data.df)} %</span>
          <span className="text-geysirweiss/60"> – {t('tolt.contactShare.hint')}</span>
        </p>
      )}

      {data.subclassification && data.lap_reference && (
        <p className="text-geysirweiss/60 text-xs">
          {t('tolt.lapReference', { ref: data.lap_reference })}
        </p>
      )}

      {quality && (
        <div
          className={`text-xs border rounded-lg px-3 py-2 ${qualityStyle[quality.level]}`}
          role="status"
        >
          <span className="font-semibold">
            {t('tolt.quality.label')}: {t(`tolt.quality.${quality.level}`)}
          </span>
          {quality.reasons.length > 0 && (
            <span className="opacity-80">
              {' – '}
              {quality.reasons.map(r => t(`tolt.quality.reasons.${r}`)).join(' · ')}
            </span>
          )}
          {data.data_coverage != null && (
            <span className="block opacity-70 mt-0.5">
              {t('tolt.dataCoverage', { pct: pct(data.data_coverage) })}
            </span>
          )}
        </div>
      )}

      {(data.analysed_scope || data.stride_count != null || data.sample_interval_ms != null) && (
        <div className="space-y-1 text-xs">
          {data.analysed_scope && (
            <p className="text-geysirweiss/60">
              {data.analysed_scope === 'toelt_segments'
                ? t('tolt.scopeToeltSegments')
                : data.analysed_scope === 'user_label'
                ? t('tolt.scopeUserLabel')
                : t('tolt.scopeWholeVideo')}
            </p>
          )}
          {(data.stride_count != null || data.sample_interval_ms != null) && (
            <p className="text-geysirweiss/60 tabular-nums">
              {[
                data.stride_count != null ? t('tolt.strideCount', { count: data.stride_count }) : null,
                data.implausible_strides ? t('tolt.implausibleStrides', { count: data.implausible_strides }) : null,
                data.non_lateral_strides ? t('tolt.nonLateralStrides', { count: data.non_lateral_strides }) : null,
                data.sample_interval_ms != null ? t('tolt.resolutionMs', { ms: Math.round(data.sample_interval_ms) }) : null,
              ].filter(Boolean).join(' · ')}
            </p>
          )}
        </div>
      )}

      {data.lap_tempo && data.lap_tempo.points.length > 0 && (
        <div className="space-y-2">
          <h4 className="text-geysirweiss/70 text-sm font-medium">{t('tolt.lapTempo.title')}</h4>
          <LapTempoChart data={data.lap_tempo} />
          <p className="text-geysirweiss/70 text-xs">
            {data.lap_tempo.trend && data.lap_tempo.lap_slow != null && data.lap_tempo.lap_fast != null
              ? t(`tolt.lapTempo.trend.${data.lap_tempo.trend}`, {
                  slow: (data.lap_tempo.lap_slow * 100).toFixed(1),
                  fast: (data.lap_tempo.lap_fast * 100).toFixed(1),
                })
              : data.lap_tempo.reason
              ? t(`tolt.lapTempo.reason.${data.lap_tempo.reason}`)
              : null}
          </p>
          <p className="text-geysirweiss/60 text-xs">{t('tolt.lapTempo.proxyHint')}</p>
        </div>
      )}

      {data.stance && (
        <div className="space-y-2">
          <h4 className="text-geysirweiss/70 text-sm font-medium">{t('tolt.stance.title')}</h4>
          {([['hind', data.stance.hind], ['front', data.stance.front]] as const).map(([key, v]) => (
            <div key={key} className="flex items-center gap-3 text-xs">
              <span className="w-20 text-geysirweiss/60">{t(`tolt.stance.${key}`)}</span>
              <div className="flex-1 bg-vulkan rounded-full h-2 overflow-hidden">
                <div className="bg-gletscherblau/70 h-2 rounded-full" style={{ width: `${Math.round(v * 100)}%` }} />
              </div>
              <span className="w-10 text-right tabular-nums text-geysirweiss/80">{Math.round(v * 100)} %</span>
            </div>
          ))}
          <p className="text-geysirweiss/70 text-xs tabular-nums">
            {data.stance.hind_longer === true
              ? t('tolt.stance.longer')
              : data.stance.hind_longer === false
              ? t('tolt.stance.shorter')
              : t('tolt.stance.unclear')}
            {` (${data.stance.diff >= 0 ? '+' : ''}${Math.round(data.stance.diff * 100)} ± ${Math.round(data.stance.uncertainty * 100)} ${t('tolt.stance.pp')}, `}
            {t(`tolt.stance.scope.${data.stance.scope}`, { n: data.stance.strides })})
          </p>
          <p className="text-geysirweiss/60 text-xs">{t('tolt.stance.explain')}</p>
          <p className="text-yellow-300/80 text-xs">ℹ {t('tolt.stance.unvalidated')}</p>
        </div>
      )}

      {speedMs != null && (
        <div className="space-y-1.5">
          <div className="flex items-center justify-between text-sm">
            <span className="text-geysirweiss/60">{t('tolt.speed')}</span>
            <span className="tabular-nums font-semibold" style={{ color: speedColor(speedMs) }}>
              {(speedMs * 3.6).toFixed(1)} km/h
            </span>
          </div>
          {speedMs < 2.0 && (
            <p className="text-yellow-300 text-xs bg-yellow-500/10 border border-yellow-500/25 rounded-lg px-3 py-1.5">
              {t('tolt.speedTooSlow')}
            </p>
          )}
          {data.errors.some(e => e.type.toLowerCase().includes('pass')) && speedMs < 5.0 && (
            <p className="text-yellow-300 text-xs bg-yellow-500/10 border border-yellow-500/25 rounded-lg px-3 py-1.5">
              {t('tolt.speedPassHint')}
            </p>
          )}
        </div>
      )}

      <div className="space-y-2">
        {data.errors.length === 0 ? (
          <p className="text-nordlicht text-sm font-medium">{t('tolt.noErrors')}</p>
        ) : (
          <>
          <h4 className="text-geysirweiss/80 text-sm font-medium">{t('tolt.errorsTitle', { count: data.errors.length })}</h4>
          <ul className="space-y-2">
            {(showAllErrors ? data.errors : data.errors.slice(0, ERRORS_SHOWN)).map((err, i) => {
              const label = t(`tolt.errorTypes.${err.type}`, {
                defaultValue: err.type.charAt(0).toUpperCase() + err.type.slice(1).replace(/_/g, ' '),
              })
              // Beschreibung wiederholt oft den Typ („Unregelmäßiger Takt: …“) – Dopplung entfernen
              // (Backend-Text ist deutsch → auch das deutsche Label prüfen)
              const labelDe = t(`tolt.errorTypes.${err.type}`, { lng: 'de', defaultValue: label })
              const prefix = [label, labelDe].find(l => err.description.startsWith(`${l}:`))
              const desc = prefix ? err.description.slice(prefix.length + 1).trim() : err.description
              return (
                <li key={i} className={`flex items-start gap-3 rounded-lg px-3 py-2 text-sm ${severityClass(err.severity)}`}>
                  <span className="shrink-0 font-semibold">{label}</span>
                  <span className="text-xs opacity-90 mt-px">{desc}</span>
                  <span className="ml-auto shrink-0 font-mono text-xs opacity-75">
                    Fr.{err.frame_range[0]}–{err.frame_range[1]}
                  </span>
                </li>
              )
            })}
          </ul>
          {data.errors.length > ERRORS_SHOWN && (
            <button
              onClick={() => setShowAllErrors(v => !v)}
              aria-expanded={showAllErrors}
              className="text-gletscherblau hover:underline text-xs"
            >
              {showAllErrors ? t('tolt.errorsLess') : t('tolt.errorsMore', { count: data.errors.length - ERRORS_SHOWN })}
            </button>
          )}
          </>
        )}
      </div>

      {data.disclaimer && (
        <p className="text-geysirweiss/60 text-xs border-t border-geysirweiss/10 pt-3">
          ℹ {data.disclaimer}
        </p>
      )}
      </div>)}

    </div>
  )
}
