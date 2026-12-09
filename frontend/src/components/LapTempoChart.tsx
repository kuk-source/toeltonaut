import { useState } from 'react'
import { useTranslation } from 'react-i18next'
import type { LapTempoData } from '../types'

const W = 320
const H = 150
const PAD = { l: 34, r: 8, t: 8, b: 26 }
const BAND_LO = 22
const BAND_HI = 28

/**
 * R4.2: LAP je Schrittzyklus über der Schrittfrequenz (Tempo-Näherung).
 * Eine Serie → keine Legende; Band = Literatur-Bereich „korrekter Tölt“ (22–28 %).
 */
export default function LapTempoChart({ data }: { data: LapTempoData }) {
  const { t } = useTranslation()
  const [hover, setHover] = useState<number | null>(null)
  const pts = data.points.map((p) => ({ ...p, hz: 1000 / p.stride_ms, pct: p.lap * 100 }))
  if (pts.length === 0) return null

  const hzMin = Math.min(...pts.map((p) => p.hz))
  const hzMax = Math.max(...pts.map((p) => p.hz))
  const xPad = Math.max(0.05, (hzMax - hzMin) * 0.1)
  const x0 = hzMin - xPad
  const x1 = hzMax + xPad
  const y0 = Math.min(10, Math.floor(Math.min(...pts.map((p) => p.pct)) / 5) * 5)
  const y1 = Math.max(40, Math.ceil(Math.max(...pts.map((p) => p.pct)) / 5) * 5)
  const sx = (v: number) => PAD.l + ((v - x0) / (x1 - x0)) * (W - PAD.l - PAD.r)
  const sy = (v: number) => H - PAD.b - ((v - y0) / (y1 - y0)) * (H - PAD.t - PAD.b)
  const yTicks = [y0, BAND_LO, BAND_HI, y1].filter((v, i, a) => a.indexOf(v) === i)
  const xTicks = [x0 + xPad, (x0 + x1) / 2, x1 - xPad]

  const h = hover != null ? pts[hover] : null
  const summary = t('tolt.lapTempo.ariaSummary', {
    n: pts.length,
    hzMin: hzMin.toFixed(2),
    hzMax: hzMax.toFixed(2),
  })

  return (
    <div className="space-y-1">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto"
        role="img"
        aria-label={summary}
        onMouseLeave={() => setHover(null)}
      >
        {/* Referenzband korrekter Tölt */}
        <rect
          x={PAD.l} width={W - PAD.l - PAD.r}
          y={sy(BAND_HI)} height={sy(BAND_LO) - sy(BAND_HI)}
          className="fill-nordlicht/10"
        />
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={PAD.l} x2={W - PAD.r} y1={sy(v)} y2={sy(v)} className="stroke-geysirweiss/10" strokeWidth={1} />
            <text x={PAD.l - 4} y={sy(v)} dy="0.32em" textAnchor="end" className="fill-geysirweiss/40 text-[9px] tabular-nums">
              {v}%
            </text>
          </g>
        ))}
        {xTicks.map((v) => (
          <text key={v} x={sx(v)} y={H - PAD.b + 12} textAnchor="middle" className="fill-geysirweiss/40 text-[9px] tabular-nums">
            {v.toFixed(2)}
          </text>
        ))}
        <text x={(PAD.l + W - PAD.r) / 2} y={H - 2} textAnchor="middle" className="fill-geysirweiss/40 text-[9px]">
          {t('tolt.lapTempo.xAxis')}
        </text>
        {pts.map((p, i) => (
          <g key={i} onMouseEnter={() => setHover(i)} onFocus={() => setHover(i)} tabIndex={0}>
            {/* großzügige Trefferfläche */}
            <circle cx={sx(p.hz)} cy={sy(p.pct)} r={9} fill="transparent" />
            <circle
              cx={sx(p.hz)} cy={sy(p.pct)} r={hover === i ? 5 : 4}
              className="fill-gletscherblau stroke-lava" strokeWidth={2}
            />
          </g>
        ))}
      </svg>
      <p className="text-geysirweiss/60 text-xs tabular-nums min-h-[1rem]" aria-live="polite">
        {h
          ? t('tolt.lapTempo.tooltip', { lap: h.pct.toFixed(1), hz: h.hz.toFixed(2), ms: Math.round(h.stride_ms), frame: h.frame })
          : t('tolt.lapTempo.band')}
      </p>
      <details className="text-xs text-geysirweiss/50">
        <summary className="cursor-pointer select-none">{t('tolt.lapTempo.table')}</summary>
        <table className="mt-1 w-full tabular-nums">
          <thead><tr className="text-left"><th>Frame</th><th>{t('tolt.lapTempo.strideMs')}</th><th>Hz</th><th>LAP</th></tr></thead>
          <tbody>
            {pts.map((p, i) => (
              <tr key={i}><td>{p.frame}</td><td>{Math.round(p.stride_ms)}</td><td>{p.hz.toFixed(2)}</td><td>{p.pct.toFixed(1)} %</td></tr>
            ))}
          </tbody>
        </table>
      </details>
    </div>
  )
}
