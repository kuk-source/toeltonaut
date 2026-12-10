import { useEffect, useRef, useState, useCallback } from 'react'
import { useTranslation } from 'react-i18next'
import { getFrameKeypoints } from '../api/client'
import type { KeypointEntry } from '../types'
import { gaitColor } from '../gaitColors'

interface VideoPlayerProps {
  jobId: string
  onTimeUpdate?: (currentFrame: number) => void
  seekToMs?: { ms: number; seq: number }
  fps?: number
  horseName?: string | null
  speedMs?: number | null
}

const ESTIMATED_FPS  = 25
const PREFETCH_AHEAD = 3   // Frames vorausladen
const CACHE_MAX      = 40  // Maximale Cache-Einträge

const FETLOCK_NAMES = new Set([
  'Nearfrontfetlock', 'Offfrontfetlock', 'Nearhindfetlock', 'Offhindfetlock',
  'Nearfrontfoot', 'Offfrontfoot', 'Nearhindfoot', 'Offhindfoot',
])

function kpColor(name: string) {
  return FETLOCK_NAMES.has(name) ? '#00C896' : '#A8D8EA'
}
function kpOutline(name: string) {
  return FETLOCK_NAMES.has(name) ? '#005540' : '#0a3860'
}

function getVideoRenderBounds(video: HTMLVideoElement) {
  const cw = video.clientWidth
  const ch = video.clientHeight
  const vw = video.videoWidth
  const vh = video.videoHeight
  if (!vw || !vh) return { x: 0, y: 0, w: cw, h: ch }
  const cr = cw / ch
  const vr = vw / vh
  let rw: number, rh: number
  if (vr > cr) { rw = cw; rh = cw / vr }
  else          { rh = ch; rw = ch * vr }
  return { x: (cw - rw) / 2, y: (ch - rh) / 2, w: rw, h: rh }
}

type SkeletonEdge = [string, string, string]

const SKELETON_EDGES: SkeletonEdge[] = [
  ['Nose',             'Eye',              'rgba(240,244,248,0.55)'],
  ['Wither',           'Midshoulder',      'rgba(168,216,234,0.65)'],
  ['Midshoulder',      'Shoulder',         'rgba(168,216,234,0.65)'],
  ['Shoulder',         'Elbow',            'rgba(168,216,234,0.65)'],
  ['Elbow',            'Girth',            'rgba(168,216,234,0.65)'],
  ['Wither',           'Hip',              'rgba(168,216,234,0.65)'],
  ['Hip',              'Ischium',          'rgba(168,216,234,0.65)'],
  ['Hip',              'Stifle',           'rgba(168,216,234,0.65)'],
  ['Shoulder',         'Nearknee',         'rgba(0,200,150,0.7)'],
  ['Nearknee',         'Nearfrontfetlock', 'rgba(0,200,150,0.7)'],
  ['Nearfrontfetlock', 'Nearfrontfoot',    'rgba(0,200,150,0.7)'],
  ['Shoulder',         'Offknee',          'rgba(0,180,200,0.7)'],
  ['Offknee',          'Offfrontfetlock',  'rgba(0,180,200,0.7)'],
  ['Offfrontfetlock',  'Offfrontfoot',     'rgba(0,180,200,0.7)'],
  ['Stifle',           'Nearhindhock',     'rgba(0,150,255,0.7)'],
  ['Nearhindhock',     'Nearhindfetlock',  'rgba(0,150,255,0.7)'],
  ['Nearhindfetlock',  'Nearhindfoot',     'rgba(0,150,255,0.7)'],
  ['Ischium',          'Offhindhock',      'rgba(120,100,210,0.7)'],
  ['Offhindhock',      'Offhindfetlock',   'rgba(120,100,210,0.7)'],
  ['Offhindfetlock',   'Offhindfoot',      'rgba(120,100,210,0.7)'],
]

const KP_CONF_MIN  = 0.15   // unter diesem Wert: nicht zeichnen
const KP_CONF_FULL = 0.45   // ab diesem Wert: volle Größe und Deckkraft

function drawKeypoints(ctx: CanvasRenderingContext2D, video: HTMLVideoElement, kps: KeypointEntry[]) {
  if (!kps.length) return
  const b = getVideoRenderBounds(video)
  const R = 5
  // Nur Keypoints mit ausreichender Konfidenz in die Map aufnehmen
  const kpMap = new Map<string, { px: number; py: number; conf: number }>()
  kps.forEach(kp => {
    if (kp.confidence >= KP_CONF_MIN)
      kpMap.set(kp.name, { px: b.x + kp.x * b.w, py: b.y + kp.y * b.h, conf: kp.confidence })
  })
  ctx.save()
  ctx.lineCap = 'round'
  // Skeleton-Kanten: nur wenn beide Endpunkte ausreichend konfident
  SKELETON_EDGES.forEach(([nameA, nameB, color]) => {
    const a = kpMap.get(nameA)
    const b2 = kpMap.get(nameB)
    if (!a || !b2) return
    const alpha = Math.min(a.conf, b2.conf)
    ctx.globalAlpha = Math.min(1, alpha / KP_CONF_FULL) * 0.85
    ctx.lineWidth = alpha >= KP_CONF_FULL ? 2.5 : 1.5
    ctx.strokeStyle = color
    ctx.beginPath()
    ctx.moveTo(a.px, a.py)
    ctx.lineTo(b2.px, b2.py)
    ctx.stroke()
  })
  ctx.globalAlpha = 1
  ctx.restore()
  // Keypoints: Größe + Deckkraft conf-proportional
  kps.forEach(kp => {
    if (kp.confidence < KP_CONF_MIN) return
    const px = b.x + kp.x * b.w
    const py = b.y + kp.y * b.h
    const t = Math.min(1, (kp.confidence - KP_CONF_MIN) / (KP_CONF_FULL - KP_CONF_MIN))
    const r = R * (0.6 + 0.4 * t)
    ctx.globalAlpha = 0.4 + 0.6 * t
    ctx.beginPath()
    ctx.arc(px, py, r + 2, 0, Math.PI * 2)
    ctx.fillStyle = kpOutline(kp.name)
    ctx.fill()
    ctx.beginPath()
    ctx.arc(px, py, r, 0, Math.PI * 2)
    ctx.fillStyle = kpColor(kp.name)
    ctx.fill()
  })
  ctx.globalAlpha = 1
}

function drawGaitOverlay(
  ctx: CanvasRenderingContext2D,
  video: HTMLVideoElement,
  gait: string | null,
  horseName: string | null | undefined,
  speedMs: number | null | undefined,
) {
  const b = getVideoRenderBounds(video)
  const lines: { text: string; color: string; bold: boolean }[] = []
  if (gait)            lines.push({ text: gait,                               color: gaitColor(gait).hex, bold: true })
  if (horseName)       lines.push({ text: horseName,                          color: '#F0F4F8', bold: false })
  if (speedMs != null) lines.push({ text: `≈ ${(speedMs * 3.6).toFixed(1)} km/h`, color: '#A8D8EA', bold: false })
  if (!lines.length) return
  const pad = 8, lineH = 18
  const bx = b.x + 10, by = b.y + 10
  const bh = pad * 2 + lines.length * lineH - 2
  ctx.font = '13px Inter, sans-serif'
  const bw = Math.max(...lines.map(l => {
    ctx.font = l.bold ? 'bold 14px Inter, sans-serif' : '13px Inter, sans-serif'
    return ctx.measureText(l.text).width
  })) + pad * 2
  ctx.fillStyle = 'rgba(0,0,0,0.60)'
  ctx.beginPath()
  if (ctx.roundRect) ctx.roundRect(bx, by, bw, bh, 6)
  else               ctx.rect(bx, by, bw, bh)
  ctx.fill()
  lines.forEach((l, i) => {
    ctx.font = l.bold ? 'bold 14px Inter, sans-serif' : '13px Inter, sans-serif'
    ctx.fillStyle = l.color
    ctx.fillText(l.text, bx + pad, by + pad + (i + 1) * lineH - 3)
  })
}

function formatTime(seconds: number): string {
  const m = Math.floor(seconds / 60)
  const s = Math.floor(seconds % 60)
  return `${m}:${s.toString().padStart(2, '0')}`
}

type KpCacheEntry = { keypoints: KeypointEntry[]; gait: string | null; speedMs?: number | null }

export default function VideoPlayer({ jobId, onTimeUpdate, seekToMs, fps, horseName, speedMs }: VideoPlayerProps) {
  const { t } = useTranslation()
  const videoRef     = useRef<HTMLVideoElement>(null)
  const canvasRef    = useRef<HTMLCanvasElement>(null)
  const containerRef = useRef<HTMLDivElement>(null)

  // Refs für rAF-Loop (kein React-State auf dem kritischen Pfad)
  const kpRef            = useRef<KeypointEntry[]>([])
  const gaitRef          = useRef<string | null>(null)
  const showKpRef        = useRef(false)
  const showGaitRef      = useRef(true)
  const horseNameRef     = useRef(horseName)
  const speedMsRef       = useRef(speedMs)
  const frameSpeedMsRef  = useRef<number | null | undefined>(undefined)
  const rvfcHandleRef  = useRef(0)
  const jobIdRef       = useRef(jobId)
  const fpsRef         = useRef(fps ?? ESTIMATED_FPS)

  // Vorlade-Cache: Frame-Nummer → Keypoints+Gait
  const kpCacheRef      = useRef<Map<number, KpCacheEntry>>(new Map())
  const fetchingFrames  = useRef<Set<number>>(new Set())

  const [playing,       setPlaying]       = useState(false)
  const [currentTime,   setCurrentTime]   = useState(0)
  const [duration,      setDuration]      = useState(0)
  const [showKeypoints, setShowKeypoints] = useState(false)
  const [showGaitLabel, setShowGaitLabel] = useState(true)
  const [isFullscreen,  setIsFullscreen]  = useState(false)
  const [editingFrame,  setEditingFrame]  = useState(false)
  const [frameInputVal, setFrameInputVal] = useState('')
  const [playbackRate,  setPlaybackRate]  = useState(1.0)
  const [showSpeedMenu, setShowSpeedMenu] = useState(false)
  const speedMenuRef = useRef<HTMLDivElement>(null)

  // Refs mit State/Props synchron halten
  useEffect(() => { horseNameRef.current = horseName }, [horseName])
  useEffect(() => { speedMsRef.current = speedMs }, [speedMs])
  useEffect(() => { jobIdRef.current = jobId; kpCacheRef.current.clear(); fetchingFrames.current.clear(); frameSpeedMsRef.current = undefined }, [jobId])
  useEffect(() => { fpsRef.current = fps ?? ESTIMATED_FPS }, [fps])
  useEffect(() => { showKpRef.current = showKeypoints }, [showKeypoints])
  useEffect(() => { showGaitRef.current = showGaitLabel }, [showGaitLabel])
  useEffect(() => { if (videoRef.current) videoRef.current.playbackRate = playbackRate }, [playbackRate])
  useEffect(() => {
    if (!showSpeedMenu) return
    const handler = (e: MouseEvent) => {
      if (!speedMenuRef.current?.contains(e.target as Node)) setShowSpeedMenu(false)
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [showSpeedMenu])

  // Fullscreen-Wechsel erkennen
  useEffect(() => {
    const handler = () => setIsFullscreen(!!document.fullscreenElement)
    document.addEventListener('fullscreenchange', handler)
    return () => document.removeEventListener('fullscreenchange', handler)
  }, [])

  const effectiveFps = fps ?? ESTIMATED_FPS
  const src = `/api/download/${jobId}`

  // Einen Frame in den Cache laden (dedup via fetchingFrames)
  const prefetchFrame = useCallback((frameNr: number, tMs: number) => {
    if (kpCacheRef.current.has(frameNr)) return
    if (fetchingFrames.current.has(frameNr)) return
    fetchingFrames.current.add(frameNr)
    getFrameKeypoints(jobIdRef.current, frameNr, tMs)
      .then(d => {
        const entry: KpCacheEntry = { keypoints: d.keypoints, gait: d.gait ?? null, speedMs: d.speed_ms ?? null }
        kpCacheRef.current.set(frameNr, entry)
        // Cache-Größe begrenzen: älteste Einträge löschen
        if (kpCacheRef.current.size > CACHE_MAX) {
          const oldest = kpCacheRef.current.keys().next().value
          if (oldest !== undefined) kpCacheRef.current.delete(oldest)
        }
      })
      .catch(() => {})
      .finally(() => fetchingFrames.current.delete(frameNr))
  }, [])

  // rVFC-Loop: Canvas frame-synchron zeichnen (feuert exakt wenn Browser Frame an Compositor übergibt)
  useEffect(() => {
    let active = true
    const video = videoRef.current
    if (!video) return

    type RvfcMetadata = { mediaTime: number }

    const doRedraw = () => {
      const canvas = canvasRef.current
      if (!canvas) return
      if (canvas.width !== video.clientWidth || canvas.height !== video.clientHeight) {
        canvas.width  = video.clientWidth
        canvas.height = video.clientHeight
      }
      const ctx = canvas.getContext('2d')
      if (!ctx) return
      ctx.clearRect(0, 0, canvas.width, canvas.height)
      // Per-Frame-Geschwindigkeit hat Vorrang, Fallback auf Job-Level-Prop
      const effectiveSpeedMs = frameSpeedMsRef.current !== undefined
        ? frameSpeedMsRef.current
        : speedMsRef.current
      if (showKpRef.current)   drawKeypoints(ctx, video, kpRef.current)
      if (showGaitRef.current) drawGaitOverlay(ctx, video, gaitRef.current, horseNameRef.current, effectiveSpeedMs)
    }

    const onFrame = (_now: number, metadata: RvfcMetadata) => {
      if (!active) return
      if (showKpRef.current || showGaitRef.current) {
        const frameNr = Math.round(metadata.mediaTime * fpsRef.current)
        const tMs     = metadata.mediaTime * 1000
        const cached  = kpCacheRef.current.get(frameNr)
        if (cached) {
          kpRef.current          = cached.keypoints
          gaitRef.current        = cached.gait
          frameSpeedMsRef.current = cached.speedMs
        }
        prefetchFrame(frameNr, tMs)
        for (let a = 1; a <= PREFETCH_AHEAD; a++) {
          prefetchFrame(frameNr + a, tMs + a * 1000 / fpsRef.current)
        }
      }
      doRedraw()
      rvfcHandleRef.current = (video as any).requestVideoFrameCallback(onFrame)
    }

    rvfcHandleRef.current = (video as any).requestVideoFrameCallback(onFrame)

    // Canvas-Größe bei Fenster-Resize aktualisieren (rVFC feuert nur bei neuen Frames)
    const resizeObserver = new ResizeObserver(doRedraw)
    resizeObserver.observe(video)

    return () => {
      active = false
      ;(video as any).cancelVideoFrameCallback(rvfcHandleRef.current)
      resizeObserver.disconnect()
    }
  }, [jobId, prefetchFrame])

  // Forced Redraw wenn Overlays ein-/ausgeschaltet werden (Video kann pausiert sein)
  useEffect(() => {
    const video  = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    ctx.clearRect(0, 0, canvas.width, canvas.height)
    const effectiveSpeedMs = frameSpeedMsRef.current !== undefined
      ? frameSpeedMsRef.current
      : speedMsRef.current
    if (showKeypoints) drawKeypoints(ctx, video, kpRef.current)
    if (showGaitLabel) drawGaitOverlay(ctx, video, gaitRef.current, horseNameRef.current, effectiveSpeedMs)
  }, [showKeypoints, showGaitLabel])

  // Video-Events für UI-State (Fortschrittsbalken, Zeitanzeige)
  useEffect(() => {
    const v = videoRef.current
    if (!v) return
    let lastReportedFrame = -1
    const onTimeupdate = () => {
      setCurrentTime(v.currentTime)
      const frame = Math.floor(v.currentTime * fpsRef.current)
      if (frame !== lastReportedFrame) { lastReportedFrame = frame; onTimeUpdate?.(frame) }
    }
    const onLoadedmetadata = () => { setDuration(v.duration); setCurrentTime(v.currentTime) }
    const onPlay           = () => setPlaying(true)
    const onPause          = () => setPlaying(false)
    const onEnded          = () => setPlaying(false)
    v.addEventListener('timeupdate',     onTimeupdate)
    v.addEventListener('loadedmetadata', onLoadedmetadata)
    v.addEventListener('play',           onPlay)
    v.addEventListener('pause',          onPause)
    v.addEventListener('ended',          onEnded)
    return () => {
      v.removeEventListener('timeupdate',     onTimeupdate)
      v.removeEventListener('loadedmetadata', onLoadedmetadata)
      v.removeEventListener('play',           onPlay)
      v.removeEventListener('pause',          onPause)
      v.removeEventListener('ended',          onEnded)
    }
  }, [onTimeUpdate])

  const togglePlay = useCallback(() => {
    const v = videoRef.current
    if (!v) return
    if (v.paused) void v.play()
    else v.pause()
  }, [])

  const stepFrame = useCallback((direction: number) => {
    const v = videoRef.current
    if (!v) return
    v.pause()
    v.currentTime = Math.max(0, Math.min(v.duration, v.currentTime + direction / fpsRef.current))
  }, [])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement).tagName
      if (tag === 'INPUT' || tag === 'TEXTAREA') return
      if (e.code === 'Space')           { e.preventDefault(); togglePlay() }
      else if (e.code === 'ArrowLeft')  { e.preventDefault(); stepFrame(-1) }
      else if (e.code === 'ArrowRight') { e.preventDefault(); stepFrame(1)  }
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [togglePlay, stepFrame])

  useEffect(() => {
    if (!seekToMs) return
    const v = videoRef.current
    if (!v) return
    v.currentTime = seekToMs.ms / 1000
  }, [seekToMs])

  const handleSeek = (e: React.ChangeEvent<HTMLInputElement>) => {
    const v = videoRef.current
    if (!v || duration === 0) return
    const newTime = (parseFloat(e.target.value) / 100) * duration
    v.currentTime = newTime
    setCurrentTime(newTime)
    onTimeUpdate?.(Math.floor(newTime * effectiveFps))
  }

  const toggleFullscreen = useCallback(() => {
    if (!document.fullscreenElement) {
      containerRef.current?.requestFullscreen()
    } else {
      void document.exitFullscreen()
    }
  }, [])

  const progress = duration > 0 ? (currentTime / duration) * 100 : 0

  return (
    <div ref={containerRef} className="rounded-xl overflow-hidden bg-vulkan border border-geysirweiss/10"
         style={isFullscreen ? { display: 'flex', flexDirection: 'column', width: '100vw', height: '100vh', borderRadius: 0 } : {}}>

      {/* Video + Canvas */}
      <div className="relative flex-1"
           style={{ background: '#1A1A2E', overflow: 'hidden', minHeight: 0,
                    ...(isFullscreen ? {} : { minHeight: 'min(72vh, 820px)', maxHeight: 'min(72vh, 820px)' }) }}>
        <video
          ref={videoRef}
          src={src}
          className="w-full h-full block"
          style={{ objectFit: 'contain', background: '#1A1A2E',
                   ...(isFullscreen ? {} : { minHeight: 'min(72vh, 820px)', maxHeight: 'min(72vh, 820px)' }) }}
          preload="auto"
          onMouseDown={(e) => { if (e.detail === 2) return; togglePlay() }}
        />
        <canvas
          ref={canvasRef}
          style={{ position: 'absolute', top: 0, left: 0, width: '100%', height: '100%', pointerEvents: 'none' }}
        />
      </div>

      {/* Steuerleiste */}
      <div
        className="flex flex-col"
        style={{ background: 'rgba(26,26,46,0.98)', backdropFilter: 'blur(12px)',
                 borderTop: '1px solid rgba(168,216,234,0.08)',
                 ...(isFullscreen ? { flexShrink: 0 } : {}) }}
        onMouseDown={(e) => e.stopPropagation()}
      >
        {/* Zone 1: Fortschrittsbalken */}
        <div className="group px-5 pt-4 pb-1.5">
          <div className="relative flex items-center" style={{ height: '20px' }}>
            {/* Track-Hintergrund */}
            <div className="absolute inset-0 rounded-full overflow-hidden" style={{ top: '7px', bottom: '7px' }}>
              <div className="w-full h-full rounded-full" style={{ background: 'rgba(168,216,234,0.12)' }} />
              {/* Filled portion */}
              <div
                className="absolute inset-y-0 left-0 rounded-full transition-none"
                style={{ width: `${progress}%`, background: 'linear-gradient(90deg, #00C896, #A8D8EA)' }}
              />
            </div>
            {/* Thumb-Punkt */}
            <div
              className="absolute pointer-events-none"
              style={{
                left: `${progress}%`,
                top: '50%',
                transform: 'translate(-50%, -50%)',
                width: '14px',
                height: '14px',
                borderRadius: '50%',
                background: '#A8D8EA',
                boxShadow: '0 0 0 3px rgba(168,216,234,0.25)',
                opacity: 0,
                transition: 'opacity 0.15s',
              }}
            />
            <input
              type="range" min={0} max={100} step={0.1} value={progress}
              onChange={handleSeek}
              className="absolute inset-0 w-full opacity-0 cursor-pointer"
              style={{ height: '20px', margin: 0 }}
            />
          </div>
          {/* Zeitmarker unter dem Balken */}
          <div className="flex justify-between mt-1 px-0.5">
            <span className="text-xs font-mono tabular-nums" style={{ color: 'rgba(168,216,234,0.45)', fontSize: '11px' }}>
              {formatTime(currentTime)}
            </span>
            <span className="text-xs font-mono tabular-nums" style={{ color: 'rgba(168,216,234,0.30)', fontSize: '11px' }}>
              {formatTime(duration)}
            </span>
          </div>
        </div>

        {/* Zone 2: Transport-Controls */}
        <div className="flex items-center px-5 pb-4 pt-2" style={{ minHeight: '80px', gap: '8px' }}>

          {/* ← Frame */}
          <button
            onClick={() => stepFrame(-1)}
            title={t('videoPlayer.prevFrame')}
            className="flex items-center justify-center transition-colors select-none rounded-lg hover:bg-white/5"
            style={{ width: '48px', height: '48px', color: 'rgba(240,244,248,0.55)', fontSize: '17px' }}>
            ◀◀
          </button>

          {/* Play/Pause */}
          <button
            onClick={togglePlay}
            title={playing ? t('videoPlayer.pause') : t('videoPlayer.play')}
            className="flex items-center justify-center rounded-full transition-all select-none"
            style={{
              width: '64px',
              height: '64px',
              background: playing ? 'rgba(0,200,150,0.25)' : 'rgba(0,200,150,0.18)',
              border: '2px solid rgba(0,200,150,0.5)',
              color: '#00C896',
              fontSize: '26px',
              flexShrink: 0,
            }}>
            {playing ? '⏸' : '▶'}
          </button>

          {/* Frame → */}
          <button
            onClick={() => stepFrame(1)}
            title={t('videoPlayer.nextFrame')}
            className="flex items-center justify-center transition-colors select-none rounded-lg hover:bg-white/5"
            style={{ width: '48px', height: '48px', color: 'rgba(240,244,248,0.55)', fontSize: '17px' }}>
            ▶▶
          </button>

          {/* Trennstrich */}
          <div style={{ width: '1px', height: '28px', background: 'rgba(168,216,234,0.12)', marginLeft: '4px', marginRight: '4px', flexShrink: 0 }} />

          {/* Zeit-Anzeige */}
          <div className="flex flex-col justify-center" style={{ lineHeight: 1.2 }}>
            <span className="font-mono tabular-nums" style={{ color: '#F0F4F8', fontSize: '18px', fontWeight: 600, letterSpacing: '0.02em' }}>
              {formatTime(currentTime)}&nbsp;<span style={{ color: 'rgba(240,244,248,0.30)', fontWeight: 400 }}>/</span>&nbsp;{formatTime(duration)}
            </span>
            {/* Frame-Nummer */}
            {editingFrame ? (
              <input
                type="number"
                value={frameInputVal}
                className="bg-vulkan text-gletscherblau font-mono text-center rounded outline-none border border-gletscherblau/60"
                style={{ width: '64px', fontSize: '12px', padding: '1px 4px', marginTop: '2px' }}
                onChange={e => setFrameInputVal(e.target.value)}
                onBlur={() => {
                  const f = parseInt(frameInputVal, 10)
                  const v = videoRef.current
                  if (!isNaN(f) && v) v.currentTime = Math.max(0, Math.min(v.duration || 0, f / effectiveFps))
                  setEditingFrame(false)
                }}
                onKeyDown={e => {
                  if (e.key === 'Enter') (e.target as HTMLInputElement).blur()
                  if (e.key === 'Escape') setEditingFrame(false)
                }}
                autoFocus />
            ) : (
              <span
                className="font-mono tabular-nums cursor-pointer transition-colors select-none"
                style={{ fontSize: '12px', color: 'rgba(168,216,234,0.40)' }}
                onClick={() => { setFrameInputVal(String(Math.floor(currentTime * effectiveFps))); setEditingFrame(true) }}
                title={t('videoPlayer.frameJumpHint')}>
                Fr.&nbsp;{Math.floor(currentTime * effectiveFps)}
              </span>
            )}
          </div>

          {/* Trennstrich */}
          <div style={{ width: '1px', height: '28px', background: 'rgba(168,216,234,0.12)', marginLeft: '4px', marginRight: '4px', flexShrink: 0 }} />

          {/* Slomo-Dropdown */}
          <div ref={speedMenuRef} className="relative" style={{ flexShrink: 0 }}>
            <button
              onClick={() => setShowSpeedMenu(v => !v)}
              title={t('videoPlayer.playbackRate')}
              className="flex items-center gap-2 rounded-lg font-mono tabular-nums transition-colors select-none"
              style={{
                height: '52px',
                padding: '0 18px',
                fontSize: '15px',
                border: playbackRate < 1.0
                  ? '1.5px solid rgba(168,216,234,0.6)'
                  : '1.5px solid rgba(45,45,58,1)',
                background: playbackRate < 1.0
                  ? 'rgba(168,216,234,0.08)'
                  : 'rgba(45,45,58,0.7)',
                color: playbackRate < 1.0 ? '#A8D8EA' : 'rgba(240,244,248,0.55)',
                minWidth: '84px',
              }}>
              <span>{playbackRate === 1.0 ? '1×' : playbackRate === 0.75 ? '¾×' : playbackRate === 0.5 ? '½×' : '¼×'}</span>
              <span style={{ fontSize: '10px', opacity: 0.55 }}>{showSpeedMenu ? '▲' : '▼'}</span>
            </button>
            {showSpeedMenu && (
              <div
                className="absolute bg-lava border rounded-xl overflow-hidden shadow-2xl z-50"
                style={{ bottom: 'calc(100% + 8px)', left: 0, minWidth: '148px', borderColor: 'rgba(168,216,234,0.18)' }}>
                {([1.0, 0.75, 0.5, 0.25] as const).map(rate => (
                  <button
                    key={rate}
                    onClick={() => { setPlaybackRate(rate); setShowSpeedMenu(false) }}
                    className="flex items-center gap-3 w-full text-left transition-colors font-mono"
                    style={{
                      height: '44px',
                      padding: '0 16px',
                      fontSize: '14px',
                      color: rate === playbackRate ? '#A8D8EA' : 'rgba(240,244,248,0.65)',
                      background: rate === playbackRate ? 'rgba(168,216,234,0.12)' : 'transparent',
                    }}>
                    <span className="tabular-nums" style={{ width: '28px' }}>
                      {rate === 1.0 ? '1×' : rate === 0.75 ? '¾×' : rate === 0.5 ? '½×' : '¼×'}
                    </span>
                    <span style={{ color: 'rgba(240,244,248,0.40)', fontSize: '12px' }}>
                      {rate === 1.0 ? 'Normal' : rate === 0.75 ? 'Langsam' : rate === 0.5 ? 'Zeitlupe' : 'Super-SLO'}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex-1" />

          {/* Gangart-Toggle */}
          <button
            onClick={() => setShowGaitLabel(v => !v)}
            title={showGaitLabel ? t('videoPlayer.gaitLabelHide') : t('videoPlayer.gaitLabelShow')}
            className="flex items-center justify-center rounded-lg transition-colors select-none"
            style={{
              height: '48px',
              padding: '0 18px',
              fontSize: '13px',
              fontWeight: 500,
              border: showGaitLabel
                ? '1.5px solid rgba(0,200,150,0.55)'
                : '1.5px solid rgba(45,45,58,1)',
              background: showGaitLabel ? 'rgba(0,200,150,0.10)' : 'rgba(45,45,58,0.7)',
              color: showGaitLabel ? '#00C896' : 'rgba(240,244,248,0.35)',
            }}>
            {t('videoPlayer.gaitToggle')}
          </button>

          {/* Keypoints-Toggle */}
          <button
            onClick={() => setShowKeypoints(v => !v)}
            title={showKeypoints ? t('videoPlayer.keypointsHide') : t('videoPlayer.keypointsShow')}
            className="flex items-center justify-center rounded-lg transition-colors select-none"
            style={{
              height: '48px',
              padding: '0 18px',
              fontSize: '14px',
              fontWeight: 500,
              border: showKeypoints
                ? '1.5px solid rgba(0,200,150,0.55)'
                : '1.5px solid rgba(45,45,58,1)',
              background: showKeypoints ? 'rgba(0,200,150,0.10)' : 'rgba(45,45,58,0.7)',
              color: showKeypoints ? '#00C896' : 'rgba(240,244,248,0.35)',
            }}>
            Keypoints
          </button>

          {/* Trennstrich */}
          <div style={{ width: '1px', height: '32px', background: 'rgba(168,216,234,0.12)', marginLeft: '4px', marginRight: '4px', flexShrink: 0 }} />

          {/* Download */}
          <a
            href={src}
            download={`toeltonaut_${jobId.slice(0, 8)}.mp4`}
            title={t('videoPlayer.download')}
            className="flex items-center justify-center rounded-lg transition-colors"
            style={{ width: '50px', height: '50px', color: 'rgba(168,216,234,0.45)', fontSize: '24px', textDecoration: 'none' }}>
            ⬇
          </a>

          {/* Vollbild */}
          <button
            onClick={toggleFullscreen}
            title={isFullscreen ? t('videoPlayer.exitFullscreen') : t('videoPlayer.fullscreen')}
            className="flex items-center justify-center rounded-lg transition-colors"
            style={{ width: '50px', height: '50px', color: 'rgba(168,216,234,0.45)', fontSize: '24px' }}>
            {isFullscreen ? '✕' : '⛶'}
          </button>
        </div>
      </div>
    </div>
  )
}
