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

function gradeColor(feifGrade: string, score: number): string {
  if (feifGrade === '–') return 'text-geysirweiss/40'
  if (score >= 8.0) return 'text-nordlicht'
  if (score >= 6.0) return 'text-gletscherblau'
  return 'text-flaggenrot'
}

function speedColor(speedMs: number): string {
  if (speedMs >= 6.5) return '#00C896'  // Nordlicht-Grün – schneller Tölt, plausibel
  if (speedMs >= 3.0) return '#F0F4F8'  // Geysir-Weiß – mittlerer Tölt
  return '#C8102E'                       // Flaggenrot – zu langsam für Tölt
}

function severityClass(severity: ToltError['severity']): string {
  switch (severity) {
    case 'schwer': return 'bg-flaggenrot/20 text-flaggenrot-text border border-flaggenrot/30'
    case 'mittel': return 'bg-yellow-500/20 text-yellow-300 border border-yellow-500/30'
    case 'leicht': return 'bg-geysirweiss/10 text-geysirweiss/60 border border-geysirweiss/20'
  }
}

function Skeleton() {
  return (
    <div className="bg-lava rounded-2xl p-6 space-y-4 animate-pulse">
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
  const { t } = useTranslation()
  const [data, setData] = useState<ToltScoreData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [collapsed, setCollapsed] = useState(!initiallyExpanded)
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
      <div className="bg-lava rounded-2xl p-6 text-geysirweiss/50 text-sm">
        {t('tolt.notAvailable404')}
      </div>
    )
  }

  if (error) {
    return (
      <div className="bg-lava rounded-2xl p-6 text-flaggenrot text-sm">
        {t('tolt.loadError')}
      </div>
    )
  }

  if (!data) return null

  const noData = data.feif_grade === '–'
  const scoreColor = gradeColor(data.feif_grade, data.score)
  const regularityPct = Math.round(data.takt_regularity * 100)
  // LAP±Unsicherheit überschreitet Klassengrenze → neutrale Darstellung statt grün/rot
  const subUncertain = data.subclassification_certain === false
  const quality = recordingQuality(data)
  const qualityStyle = {
    good: 'text-nordlicht bg-nordlicht/10 border-nordlicht/30',
    limited: 'text-yellow-300 bg-yellow-500/10 border-yellow-500/25',
    poor: 'text-flaggenrot-text bg-flaggenrot/10 border-flaggenrot/30',
  }

  return (
    <div className="bg-lava rounded-2xl p-6 space-y-5">
      <div className="flex items-center justify-between gap-4">
        <h3 className="text-geysirweiss font-semibold text-base">{t('tolt.title')}</h3>
        <div className="flex items-center gap-3">
          <div className={`text-right shrink-0 ${scoreColor}`}>
            {noData ? (
              <span className="text-sm">{t('tolt.noData')}</span>
            ) : (
              <span className="text-3xl font-bold tabular-nums">{data.feif_grade}</span>
            )}
          </div>
          <button
            onClick={() => setCollapsed(c => !c)}
            className="text-geysirweiss/40 hover:text-geysirweiss/80 transition-colors text-xs leading-none select-none"
            title={collapsed ? t('tolt.expand') : t('tolt.collapse')}
          >
            {collapsed ? '▼' : '▲'}
          </button>
        </div>
      </div>
      <FeifDisclaimer />

      {data.discipline && (
        <p className="text-geysirweiss/50 text-xs -mt-2">
          {t('competition.discipline')}: <span className="text-gletscherblau/80">{data.discipline}</span>
          {data.competition_round && <> · {t(`competition.rounds.${data.competition_round}`)}</>}
        </p>
      )}

      {data.score_cap_reason && (
        <div role="alert" className="text-xs border rounded-lg px-3 py-2 bg-flaggenrot/10 border-flaggenrot/30 text-flaggenrot-text">
          ⚠ {data.score_cap_reason}
        </div>
      )}

      {!collapsed && (<>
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
            <p className="text-geysirweiss/40 text-xs">{t('tolt.outOfGait.galoppHint')}</p>
          )}
        </div>
      )}

      <div className="space-y-2">
        <div className="flex items-center justify-between text-sm">
          <span className="text-geysirweiss/60">{t('tolt.taktRegularity')}</span>
          <span className="text-geysirweiss/80 tabular-nums">
            {regularityPct}%
            <span className="text-geysirweiss/40 ml-2">{t('tolt.stepsDetected', { count: data.beat_count })}</span>
          </span>
        </div>
        <div className="w-full bg-vulkan rounded-full h-2 overflow-hidden">
          <div
            className="bg-gradient-to-r from-islandblau to-nordlicht h-2 rounded-full transition-all duration-700"
            style={{ width: `${regularityPct}%` }}
          />
        </div>
      </div>

      {(data.lap != null || data.df != null || data.subclassification) && (
        <div className="space-y-2">
        <div className="grid grid-cols-3 gap-3">
          {data.lap != null && (
            <div className="bg-vulkan/60 rounded-xl px-3 py-2.5 text-center">
              <div className="text-geysirweiss/40 text-xs mb-0.5">LAP</div>
              <div className="text-gletscherblau font-semibold tabular-nums text-sm">
                {data.lap_uncertainty != null
                  ? `${Math.round(data.lap * 100)} % ± ${Math.round(data.lap_uncertainty * 100)}`
                  : `${(data.lap * 100).toFixed(1)}%`}
              </div>
              <div className="text-geysirweiss/25 text-xs">Lateral Adv.</div>
            </div>
          )}
          {data.df != null && (
            <div className="bg-vulkan/60 rounded-xl px-3 py-2.5 text-center">
              <div className="text-geysirweiss/40 text-xs mb-0.5">DF</div>
              <div className="text-gletscherblau font-semibold tabular-nums text-sm">
                {(data.df * 100).toFixed(1)}%
              </div>
              <div className="text-geysirweiss/25 text-xs">Duty Factor</div>
            </div>
          )}
          {data.subclassification && (
            <div
              className={`rounded-xl px-3 py-2.5 text-center ${
                subUncertain
                  ? 'bg-gletscherblau/10'
                  : data.subclassification === 'correct'
                  ? 'bg-nordlicht/10'
                  : 'bg-flaggenrot/10'
              }`}
              title={subUncertain ? t('tolt.subtypeUncertainHint') : undefined}
              aria-describedby={subUncertain ? subtypeHintId : undefined}
            >
              <div className="text-geysirweiss/40 text-xs mb-0.5">{t('tolt.subtype')}</div>
              <div className={`font-semibold text-sm ${
                subUncertain
                  ? 'text-gletscherblau'
                  : data.subclassification === 'correct'
                  ? 'text-nordlicht'
                  : 'text-flaggenrot'
              }`}>
                {data.subclassification === 'correct'
                  ? t('tolt.subtypeCorrect')
                  : data.subclassification === 'passig'
                  ? t('tolt.subtypePassig')
                  : data.subclassification === 'trabig'
                  ? t('tolt.subtypeTrabig')
                  : data.subclassification}
                {subUncertain && (
                  <span className="font-normal text-xs ml-1">({t('tolt.subtypeUncertain')})</span>
                )}
              </div>
              <div className="text-geysirweiss/25 text-xs">Subtyp</div>
            </div>
          )}
        </div>
        {subUncertain && (
          <p id={subtypeHintId} className="text-gletscherblau text-xs bg-gletscherblau/10 border border-gletscherblau/25 rounded-lg px-3 py-1.5">
            ℹ {t('tolt.subtypeUncertainHint')}
          </p>
        )}
        {data.subclassification && data.lap_reference && (
          <p className="text-geysirweiss/40 text-xs">
            {t('tolt.lapReference', { ref: data.lap_reference })}
          </p>
        )}
        </div>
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
            <p className="text-geysirweiss/50 tabular-nums">
              {[
                data.stride_count != null ? t('tolt.strideCount', { count: data.stride_count }) : null,
                data.implausible_strides ? t('tolt.implausibleStrides', { count: data.implausible_strides }) : null,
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
          <p className="text-geysirweiss/40 text-xs">{t('tolt.lapTempo.proxyHint')}</p>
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
            {` (${data.stance.diff >= 0 ? '+' : ''}${Math.round(data.stance.diff * 100)} ± ${Math.round(data.stance.uncertainty * 100)} Pp., `}
            {t(`tolt.stance.scope.${data.stance.scope}`, { n: data.stance.strides })})
          </p>
          <p className="text-geysirweiss/40 text-xs">{t('tolt.stance.explain')}</p>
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
          <ul className="space-y-2">
            {data.errors.map((err, i) => (
              <li key={i} className={`flex items-start gap-3 rounded-lg px-3 py-2 text-sm ${severityClass(err.severity)}`}>
                <span className="shrink-0 font-semibold">
                  {t(`tolt.errorTypes.${err.type}`, {
                    defaultValue: err.type.charAt(0).toUpperCase() + err.type.slice(1).replace(/_/g, ' '),
                  })}
                </span>
                <span className="text-xs opacity-80 mt-px">{err.description}</span>
                <span className="ml-auto shrink-0 font-mono text-xs opacity-60">
                  Fr.{err.frame_range[0]}–{err.frame_range[1]}
                </span>
              </li>
            ))}
          </ul>
        )}
      </div>

      {data.disclaimer && (
        <p className="text-geysirweiss/30 text-xs border-t border-geysirweiss/10 pt-3">
          ℹ {data.disclaimer}
        </p>
      )}
      </>)}

    </div>
  )
}
