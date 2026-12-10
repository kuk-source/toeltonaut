import { useCallback, useEffect, useRef, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { getFrameKeypoints, getFrameUrl, saveAnnotation } from '../api/client'
import type { KeypointEntry } from '../types'
import HoofValidationPanel, { type HoofTasks } from './HoofValidationPanel'

interface Props {
  jobId: string
  onClose: () => void
  /** Start-Frame (z. B. aktuelle Videoposition); Standard 0 */
  initialFrame?: number
}

// Huf-Modus: nur die 4 Fesselgelenke zählen für die Huf-Validierung (Backend _HOOF_MAP).
// Reihenfolge = Tasten 1–4.
const FETLOCKS = ['Nearfrontfetlock', 'Offfrontfetlock', 'Nearhindfetlock', 'Offhindfetlock'] as const
const FETLOCK_LEG: Record<string, string> = {
  Nearfrontfetlock: 'VL', Offfrontfetlock: 'VR', Nearhindfetlock: 'HL', Offhindfetlock: 'HR',
}
const FETLOCK_SET = new Set<string>(FETLOCKS)
// Bein-Keypoints für den automatischen Zoom auf die Beine
const LEG_KPS = new Set<string>([
  ...FETLOCKS, 'Nearfrontfoot', 'Offfrontfoot', 'Nearhindfoot', 'Offhindfoot',
  'Nearknee', 'Offknee', 'Nearhindhock', 'Offhindhock',
])
/** (0,0) mit Konfidenz 0 = vom Modell nicht erkannt → weder zeichnen noch anklickbar */
const isUndetected = (kp: KeypointEntry) => kp.x === 0 && kp.y === 0
const HOOF_MODE_KEY = 'annotation-hoof-mode'
const FRAME_CACHE_SIZE = 8

// Horse-10 / MMPose – 22 Keypoints (einziges aktives Schema)
const KEYPOINT_COLORS: Record<string, string> = {
  Nose: '#F0F4F8', Eye: '#F0F4F8', Poll: '#F0F4F8',
  Wither: '#A8D8EA', Shoulder: '#A8D8EA', Midshoulder: '#A8D8EA',
  Elbow: '#A8D8EA', Girth: '#A8D8EA', Hip: '#A8D8EA', Stifle: '#A8D8EA', Ischium: '#A8D8EA',
  Nearknee: '#A8D8EA', Nearfrontfetlock: '#00C896', Nearfrontfoot: '#00C896',
  Offknee: '#A8D8EA', Offfrontfetlock: '#00C896', Offfrontfoot: '#00C896',
  Nearhindhock: '#A8D8EA', Nearhindfetlock: '#00C896', Nearhindfoot: '#00C896',
  Offhindhock: '#A8D8EA', Offhindfetlock: '#00C896', Offhindfoot: '#00C896',
}

const DEFAULT_COLOR = '#A8D8EA'
const RADIUS_NORMAL = 3
const RADIUS_ACTIVE = 5

// Muss: MVP-Minimal-Set laut CLAUDE.md (Fesselgelenke ×4 + Sprunggelenke ×2 + Karpus ×2)
const KP_MUSS = new Set([
  'Nearfrontfetlock', 'Offfrontfetlock', 'Nearhindfetlock', 'Offhindfetlock',
  'Nearhindhock', 'Offhindhock',
  'Nearknee', 'Offknee',
])

// Alle 22 bekannten Keypoints (Reihenfolge der Liste); Anzeigenamen über i18n annotation.kp.<Name>
const KP_NAMES = [
  'Nose', 'Eye', 'Poll',
  'Wither', 'Shoulder', 'Midshoulder',
  'Elbow', 'Girth', 'Hip', 'Stifle', 'Ischium',
  'Nearknee', 'Nearfrontfetlock', 'Nearfrontfoot',
  'Offknee', 'Offfrontfetlock', 'Offfrontfoot',
  'Nearhindhock', 'Nearhindfetlock', 'Nearhindfoot',
  'Offhindhock', 'Offhindfetlock', 'Offhindfoot',
]

const FRAME_STEP = 30   // = VID_STRIDE(2) × 15 → landet immer auf gespeicherten Frames

type SkeletonEdge = [string, string, string]

const SKELETON_EDGES: SkeletonEdge[] = [
  ['Nose',             'Eye',              'rgba(240,244,248,0.45)'],
  ['Wither',           'Midshoulder',      'rgba(168,216,234,0.55)'],
  ['Midshoulder',      'Shoulder',         'rgba(168,216,234,0.55)'],
  ['Shoulder',         'Elbow',            'rgba(168,216,234,0.55)'],
  ['Elbow',            'Girth',            'rgba(168,216,234,0.55)'],
  ['Wither',           'Hip',              'rgba(168,216,234,0.55)'],
  ['Hip',              'Ischium',          'rgba(168,216,234,0.55)'],
  ['Hip',              'Stifle',           'rgba(168,216,234,0.55)'],
  ['Shoulder',         'Nearknee',         'rgba(0,200,150,0.6)'],
  ['Nearknee',         'Nearfrontfetlock', 'rgba(0,200,150,0.6)'],
  ['Nearfrontfetlock', 'Nearfrontfoot',    'rgba(0,200,150,0.6)'],
  ['Shoulder',         'Offknee',          'rgba(0,180,200,0.6)'],
  ['Offknee',          'Offfrontfetlock',  'rgba(0,180,200,0.6)'],
  ['Offfrontfetlock',  'Offfrontfoot',     'rgba(0,180,200,0.6)'],
  ['Stifle',           'Nearhindhock',     'rgba(0,150,255,0.6)'],
  ['Nearhindhock',     'Nearhindfetlock',  'rgba(0,150,255,0.6)'],
  ['Nearhindfetlock',  'Nearhindfoot',     'rgba(0,150,255,0.6)'],
  ['Ischium',          'Offhindhock',      'rgba(120,100,210,0.6)'],
  ['Offhindhock',      'Offhindfetlock',   'rgba(120,100,210,0.6)'],
  ['Offhindfetlock',   'Offhindfoot',      'rgba(120,100,210,0.6)'],
]

// ── Einführungs-Screen ───────────────────────────────────────────────────────

function AnnotationIntro({ onStart }: { onStart: () => void }) {
  const { t } = useTranslation()
  const steps = [
    t('annotation.steps.step1'),
    t('annotation.steps.step2'),
    t('annotation.steps.step3'),
    t('annotation.steps.step4'),
  ]
  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-4">
      <div
        className="bg-vulkan rounded-2xl w-full max-w-xl shadow-2xl border border-geysirweiss/10 overflow-hidden"
        role="dialog"
        aria-modal="true"
        aria-labelledby="annotation-intro-title"
      >
        <div className="px-6 pt-6 pb-4 space-y-5">
          <div>
            <h2 id="annotation-intro-title" className="text-geysirweiss font-semibold text-lg">{t('annotation.title')}</h2>
            <p className="text-geysirweiss/70 text-sm mt-1">
              {t('annotation.introDescription')}
            </p>
          </div>

          {/* Beispielbild */}
          <div className="bg-lava rounded-xl border border-islandblau/20 px-4 py-5">
            <p className="text-geysirweiss/60 text-xs mb-3 text-center">{t('annotation.introExampleCaption')}</p>
            <HorseKeypointSVG />
            <div className="flex items-center justify-center gap-4 mt-3 text-[11px] text-geysirweiss/70">
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-nordlicht inline-block" />{t('annotation.legendFetlock')}</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-gletscherblau inline-block" />{t('annotation.legendOtherJoints')}</span>
              <span className="flex items-center gap-1"><span className="w-2 h-2 rounded-full bg-geysirweiss/50 inline-block" />{t('annotation.legendHeadTrunk')}</span>
            </div>
          </div>

          {/* Schritte */}
          <ol className="space-y-2 text-sm text-geysirweiss/75">
            {steps.map((step, i) => (
              <li key={i} className="flex gap-3">
                <span className="shrink-0 w-5 h-5 rounded-full bg-islandblau/40 text-gletscherblau text-xs flex items-center justify-center font-semibold">
                  {i + 1}
                </span>
                <span>{step}</span>
              </li>
            ))}
          </ol>
        </div>

        <div className="px-6 pb-5 flex gap-3">
          <button
            onClick={onStart}
            className="flex-1 py-2.5 rounded-xl btn-primary font-medium text-sm transition-colors"
          >
            {t('annotation.introStart')}
          </button>
        </div>
      </div>
    </div>
  )
}

function HorseKeypointSVG() {
  const { t } = useTranslation()
  return (
    <img
      src="/horse_keypoints.png"
      alt={t('annotation.introImageAlt')}
      style={{ width: '100%', display: 'block' }}
    />
  )
}


// ── Konfidenz-Farbe ─────────────────────────────────────────────────────────

function keypointColor(conf: number, isManual: boolean): string {
  if (isManual) return '#A8D8EA'   // Gletscherblau – manuell gesetzt
  if (conf >= 0.65) return '#00C896' // Nordlicht-Grün – sicher
  if (conf >= 0.30) return '#F5A623' // Orange – mittlere Sicherheit
  return '#C8102E'                   // Flaggenrot – unsicher
}

// ── Symmetrie-Paare ─────────────────────────────────────────────────────────

const SYMMETRY_PAIRS: [string, string][] = [
  ['Nearfrontfetlock', 'Offfrontfetlock'],
  ['Nearfrontfoot',    'Offfrontfoot'],
  ['Nearknee',         'Offknee'],
  ['Nearhindfetlock',  'Offhindfetlock'],
  ['Nearhindfoot',     'Offhindfoot'],
  ['Nearhindhock',     'Offhindhock'],
]
const SYMMETRY_MAP = new Map<string, string>()
SYMMETRY_PAIRS.forEach(([l, r]) => { SYMMETRY_MAP.set(l, r); SYMMETRY_MAP.set(r, l) })

type FetlockStatus = 'missing' | 'occluded' | 'manual' | 'model'

function fetlockStatus(kp: KeypointEntry | undefined): FetlockStatus {
  if (!kp || isUndetected(kp)) return 'missing'
  if (kp.confidence === 0) return 'occluded'
  if (kp.confidence >= 2.0) return 'manual'
  return 'model'
}

function Kbd({ children }: { children: React.ReactNode }) {
  return (
    <kbd className="font-mono text-[10px] leading-none px-1 py-0.5 rounded bg-geysirweiss/10 border border-geysirweiss/15 text-geysirweiss/80">
      {children}
    </kbd>
  )
}

// ── Haupt-Komponente ─────────────────────────────────────────────────────────

const INTRO_KEY = 'annotation-intro-seen'

export default function AnnotationTool({ jobId, onClose, initialFrame = 0 }: Props) {
  const { t } = useTranslation()
  const kpLabel = useCallback((name: string) => t(`annotation.kp.${name}`, { defaultValue: name }), [t])
  const [showIntro, setShowIntro] = useState(() => !localStorage.getItem(INTRO_KEY))
  const [frameNr, setFrameNr] = useState(initialFrame)
  const [frameNrInput, setFrameNrInput] = useState(String(initialFrame))
  const [keypoints, setKeypoints] = useState<KeypointEntry[]>([])
  const [originalKeypoints, setOriginalKeypoints] = useState<KeypointEntry[]>([])
  /** Frame, zu dem ``keypoints`` gehören (Laden ist asynchron) */
  const [kpFrame, setKpFrame] = useState<number | null>(null)
  const [activeKpIndex, setActiveKpIndex] = useState<number | null>(null)
  const [hoverKpIndex, setHoverKpIndex] = useState<number | null>(null)
  const [ghostKeypoints, setGhostKeypoints] = useState<KeypointEntry[]>([])
  const [showGhost, setShowGhost] = useState(true)
  const [symmetryLock, setSymmetryLock] = useState(false)
  const isFirstFrameLoad = useRef(true)
  const [saving, setSaving] = useState(false)
  const [saveMsg, setSaveMsg] = useState<string | null>(null)
  const [savedFlash, setSavedFlash] = useState(false)
  const [saveCount, setSaveCount] = useState(0)
  const [copyMsg, setCopyMsg] = useState<string | null>(null)
  const [copyWarn, setCopyWarn] = useState<string | null>(null)
  const [occludedMsg, setOccludedMsg] = useState<string | null>(null)
  const [imgNaturalSize, setImgNaturalSize] = useState<{ w: number; h: number } | null>(null)
  const [imgDisplaySize, setImgDisplaySize] = useState<{ w: number; h: number } | null>(null)
  const [imgError, setImgError] = useState(false)
  const [imgLoading, setImgLoading] = useState(true)

  const [zoom, setZoom] = useState(1)
  const [pan,  setPan]  = useState({ x: 0, y: 0 })
  const [armedKpName, setArmedKpName] = useState<string | null>(null)
  const [draggingKp, setDraggingKp] = useState<{ name: string; x: number; y: number; screenX: number; screenY: number } | null>(null)

  // Active-Learning: verfolge den unsichersten gesehenen Frame
  const [lowestConfFrame, setLowestConfFrame] = useState<{ nr: number; avg: number } | null>(null)

  // ── Huf-Modus (Huf-Validierung: nur die 4 Fesselgelenke) ──────────────────
  const [hoofTasks, setHoofTasks] = useState<HoofTasks | null>(null)
  /** Hier gespeicherte Frames – sofort als erledigt zählen, bevor das Panel neu lädt */
  const [savedHere, setSavedHere] = useState<Set<number>>(() => new Set())
  const [hoofModePref, setHoofModePref] = useState<boolean | null>(() => {
    const v = localStorage.getItem(HOOF_MODE_KEY)
    return v === null ? null : v === '1'
  })
  // Ohne gespeicherte Vorliebe: an, sobald eine Huf-Validierung angelegt ist
  const hoofMode = hoofModePref ?? !!hoofTasks?.frames.length
  const [followLegs, setFollowLegs] = useState(true)
  const followZoomSet = useRef(false)
  const followedFrame = useRef<number | null>(null)

  const toggleHoofMode = useCallback(() => {
    const next = !hoofMode
    localStorage.setItem(HOOF_MODE_KEY, next ? '1' : '0')
    setHoofModePref(next)
    followedFrame.current = null
    setActiveKpIndex(null)
    setArmedKpName(null)
  }, [hoofMode])

  const canvasRef    = useRef<HTMLCanvasElement>(null)
  const imgRef       = useRef<HTMLImageElement>(null)
  const viewportRef  = useRef<HTMLDivElement>(null)
  const wrapperRef   = useRef<HTMLDivElement>(null)
  const draggingRef  = useRef<number | null>(null)
  const isPanning    = useRef(false)
  const panStart     = useRef({ mx: 0, my: 0, px: 0, py: 0 })

  // Undo/Redo
  const undoStackRef   = useRef<KeypointEntry[][]>([])
  const redoStackRef   = useRef<KeypointEntry[][]>([])
  const dragStartRef   = useRef<KeypointEntry[] | null>(null)

  const pushUndo = useCallback((snapshot: KeypointEntry[]) => {
    undoStackRef.current.push(snapshot)
    if (undoStackRef.current.length > 50) undoStackRef.current.shift()
    redoStackRef.current = []
  }, [])

  // Konvertiert Screen-Koordinaten → Bild-Koordinaten (Pixel des ungezoomten Bilds)
  const screenToCanvas = (clientX: number, clientY: number) => {
    const vp = viewportRef.current
    if (!vp) return { mx: 0, my: 0 }
    const rect = vp.getBoundingClientRect()
    return { mx: (clientX - rect.left - pan.x) / zoom, my: (clientY - rect.top - pan.y) / zoom }
  }

  // Overlay-Canvas liegt in Bildschirm-Auflösung über dem Viewport → scharfe Marker/Labels bei jedem Zoom
  const [vpSize, setVpSize] = useState<{ w: number; h: number }>({ w: 0, h: 0 })
  useEffect(() => {
    const vp = viewportRef.current
    if (!vp) return
    const ro = new ResizeObserver(() => setVpSize({ w: vp.clientWidth, h: vp.clientHeight }))
    ro.observe(vp)
    return () => ro.disconnect()
  }, [showIntro])

  // ── Bild-Cache: Frames als Blob vorladen, damit „Speichern & weiter“ sofort umschaltet ──
  const frameCache = useRef(new Map<number, Promise<string>>())
  const [frameSrc, setFrameSrc] = useState<string>('')
  const currentFrameRef = useRef(frameNr)
  currentFrameRef.current = frameNr

  const fetchFrame = useCallback((nr: number): Promise<string> => {
    const cache = frameCache.current
    const hit = cache.get(nr)
    if (hit) return hit
    const p = fetch(getFrameUrl(jobId, nr))
      .then(r => { if (!r.ok) throw new Error(String(r.status)); return r.blob() })
      .then(b => URL.createObjectURL(b))
    p.catch(() => cache.delete(nr))
    cache.set(nr, p)
    // Älteste Einträge (außer dem aktuellen Frame) freigeben
    while (cache.size > FRAME_CACHE_SIZE) {
      const oldest = [...cache.keys()].find(k => k !== currentFrameRef.current && k !== nr)
      if (oldest === undefined) break
      const old = cache.get(oldest)
      cache.delete(oldest)
      void old?.then(u => URL.revokeObjectURL(u)).catch(() => undefined)
    }
    return p
  }, [jobId])

  useEffect(() => {
    const cache = frameCache.current
    return () => { cache.forEach(p => void p.then(u => URL.revokeObjectURL(u)).catch(() => undefined)); cache.clear() }
  }, [])

  useEffect(() => {
    let cancelled = false
    fetchFrame(frameNr)
      .then(u => { if (!cancelled) setFrameSrc(u) })
      // Fallback: direkte URL – Fehleranzeige übernimmt <img onError>
      .catch(() => { if (!cancelled) setFrameSrc(getFrameUrl(jobId, frameNr)) })
    return () => { cancelled = true }
  }, [frameNr, fetchFrame, jobId])

  // Navigationsrichtung für den nächsten Frame-Lookup (bei vid_stride > 1 nötig)
  const navDirRef = useRef(0)

  const loadKeypoints = useCallback(async (nr: number) => {
    // Vor dem Laden neuer Keypoints: aktuelle als Ghost speichern (nicht beim ersten Frame)
    if (!isFirstFrameLoad.current) {
      setKeypoints(prev => { setGhostKeypoints(prev); return prev })
    }
    isFirstFrameLoad.current = false
    try {
      const data = await getFrameKeypoints(jobId, nr, undefined, navDirRef.current)
      navDirRef.current = 0
      const resolvedFrameNr = data.frame_nr ?? nr
      if (resolvedFrameNr !== nr) {
        setFrameNr(resolvedFrameNr)
        setFrameNrInput(String(resolvedFrameNr))
        return
      }
      setKeypoints(data.keypoints)
      setOriginalKeypoints(data.keypoints)
      setKpFrame(nr)
      // Undo gilt nur innerhalb eines Frames – sonst landen Punkte des Vorgängers im neuen Frame
      undoStackRef.current = []
      redoStackRef.current = []

      // Active-Learning: durchschnittliche Konfidenz berechnen, unsichersten Frame merken
      const real = data.keypoints.filter(kp => kp.confidence < 2.0)
      if (real.length > 0) {
        const avg = real.reduce((sum, kp) => sum + kp.confidence, 0) / real.length
        setLowestConfFrame(prev => (!prev || avg < prev.avg) ? { nr, avg } : prev)
      }
    } catch {
      setKeypoints([])
      setOriginalKeypoints([])
      setKpFrame(nr)
    }
  }, [jobId])

  useEffect(() => {
    void loadKeypoints(frameNr)
    setImgError(false)
    setImgLoading(true)
  }, [frameNr, loadKeypoints])

  const drawCanvas = useCallback(() => {
    const canvas = canvasRef.current
    const img = imgRef.current
    if (!canvas || !img || !imgNaturalSize || !imgDisplaySize) return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const dpr = window.devicePixelRatio || 1
    const VW = vpSize.w
    const VH = vpSize.h
    canvas.width = Math.round(VW * dpr)
    canvas.height = Math.round(VH * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    ctx.clearRect(0, 0, VW, VH)
    // Bild → Bildschirm: Marker/Labels in konstanter Bildschirmgröße, unabhängig vom Zoom
    const W = imgDisplaySize.w * zoom
    const H = imgDisplaySize.h * zoom
    const X = (x: number) => pan.x + x * W
    const Y = (y: number) => pan.y + y * H
    const k = 1
    const dim = (name: string) => hoofMode && !FETLOCK_SET.has(name)

    // Ghost-Rendering: vorheriges Frame als semi-transparente Überlagerung
    if (showGhost && ghostKeypoints.length > 0) {
      const ghostKpMap = new Map<string, { cx: number; cy: number }>()
      ghostKeypoints.forEach(kp => { if (!isUndetected(kp)) ghostKpMap.set(kp.name, { cx: X(kp.x), cy: Y(kp.y) }) })
      ctx.save()
      if (hoofMode) {
        // Nur die Fesselgelenke als Ring – Bewegung zum Vorbild sichtbar
        ctx.globalAlpha = 0.55
        ctx.lineWidth = 1.5 * k
        ctx.strokeStyle = '#A8D8EA'
        FETLOCKS.forEach(name => {
          const pos = ghostKpMap.get(name)
          if (!pos) return
          ctx.beginPath()
          ctx.arc(pos.cx, pos.cy, RADIUS_ACTIVE * k, 0, Math.PI * 2)
          ctx.stroke()
        })
      } else {
        ctx.globalAlpha = 0.18
        ctx.lineWidth = 1.5 * k
        ctx.lineCap = 'round'
        SKELETON_EDGES.forEach(([nameA, nameB]) => {
          const a = ghostKpMap.get(nameA)
          const b = ghostKpMap.get(nameB)
          if (!a || !b) return
          ctx.strokeStyle = '#A8D8EA'
          ctx.beginPath()
          ctx.moveTo(a.cx, a.cy)
          ctx.lineTo(b.cx, b.cy)
          ctx.stroke()
        })
        ghostKpMap.forEach(pos => {
          ctx.fillStyle = '#A8D8EA'
          ctx.beginPath()
          ctx.arc(pos.cx, pos.cy, 3 * k, 0, Math.PI * 2)
          ctx.fill()
        })
      }
      ctx.restore()
    }

    // Skelett-Linien (unter den Dots)
    const kpMap = new Map<string, { cx: number; cy: number; conf: number; isManual: boolean }>()
    keypoints.forEach(kp => {
      if (isUndetected(kp)) return
      kpMap.set(kp.name, { cx: X(kp.x), cy: Y(kp.y), conf: kp.confidence, isManual: kp.confidence >= 2.0 })
    })
    ctx.save()
    ctx.lineWidth = 2 * k
    ctx.lineCap = 'round'
    SKELETON_EDGES.forEach(([nameA, nameB]) => {
      const a = kpMap.get(nameA)
      const b = kpMap.get(nameB)
      if (!a || !b) return
      // Linienfarbe: Keypoint mit niedrigerer Konfidenz bestimmt die Farbe
      const lowerConf = Math.min(a.conf, b.conf)
      const eitherManual = a.isManual && b.isManual
      ctx.globalAlpha = hoofMode ? 0.3 : 1
      ctx.strokeStyle = keypointColor(lowerConf, eitherManual) + '99' // 60% Opazität
      ctx.beginPath()
      ctx.moveTo(a.cx, a.cy)
      ctx.lineTo(b.cx, b.cy)
      ctx.stroke()
    })
    ctx.restore()

    // Fesselgelenke zuletzt zeichnen → liegen oben (bei SuperAnimal deckungsgleich mit „Huf“)
    const order = keypoints.map((_, i) => i)
      .sort((a, b) => Number(KP_MUSS.has(keypoints[a].name)) - Number(KP_MUSS.has(keypoints[b].name)))

    order.forEach(i => {
      const kp = keypoints[i]
      if (isUndetected(kp)) return
      const cx = X(kp.x)
      const cy = Y(kp.y)
      const isDim = dim(kp.name)
      const isActive = i === activeKpIndex
      const isHover = i === hoverKpIndex && !isDim
      const isFetlockHoof = hoofMode && FETLOCK_SET.has(kp.name)
      const baseR = isDim ? RADIUS_NORMAL * 0.8 : isFetlockHoof ? RADIUS_ACTIVE : RADIUS_NORMAL
      const r = (isActive || isHover ? Math.max(baseR, RADIUS_ACTIVE) + 1 : baseR) * k
      const isManual    = kp.confidence >= 2.0
      const isOccluded  = kp.confidence === 0.0
      const isLowConf   = !isManual && !isOccluded && kp.confidence < 0.3
      const color = keypointColor(kp.confidence, isManual)

      if (isDim) {
        ctx.save()
        ctx.globalAlpha = 0.35
        ctx.beginPath()
        ctx.arc(cx, cy, r, 0, Math.PI * 2)
        ctx.fillStyle = color
        ctx.fill()
        ctx.restore()
        return
      }

      ctx.shadowColor = 'rgba(0,0,0,0.7)'
      ctx.shadowBlur = 5

      // Okkludiert: gestrichelter oranger Ring
      if (isOccluded) {
        ctx.save()
        ctx.setLineDash([3 * k, 3 * k])
        ctx.beginPath()
        ctx.arc(cx, cy, r + 3 * k, 0, Math.PI * 2)
        ctx.strokeStyle = 'rgba(255,165,0,0.85)'
        ctx.lineWidth = 1.5 * k
        ctx.stroke()
        ctx.restore()
      }

      // Niedrige Konfidenz: gestrichelter roter Ring außen
      if (isLowConf && !isActive) {
        ctx.save()
        ctx.setLineDash([3 * k, 3 * k])
        ctx.beginPath()
        ctx.arc(cx, cy, r + 3 * k, 0, Math.PI * 2)
        ctx.strokeStyle = 'rgba(200,16,46,0.75)'
        ctx.lineWidth = 1.5 * k
        ctx.stroke()
        ctx.restore()
      }

      if (isActive) {
        ctx.beginPath()
        ctx.arc(cx, cy, r + 4 * k, 0, Math.PI * 2)
        ctx.strokeStyle = '#ffffff'
        ctx.lineWidth = 2.5 * k
        ctx.stroke()
      }

      ctx.beginPath()
      ctx.arc(cx, cy, r, 0, Math.PI * 2)
      ctx.fillStyle = color
      ctx.globalAlpha = isOccluded ? 0.35 : isLowConf ? 0.70 : 1.0
      ctx.fill()
      ctx.globalAlpha = 1.0

      ctx.beginPath()
      ctx.arc(cx, cy, r, 0, Math.PI * 2)
      ctx.strokeStyle = isManual ? '#FFD700' : 'rgba(0,0,0,0.4)'
      ctx.lineWidth = (isManual ? 2.5 : 1) * k
      ctx.stroke()

      ctx.shadowBlur = 0

      // Huf-Modus: Bein-Kürzel immer am Punkt (VL/VR/HL/HR – mit Taste 1–4)
      // sonst: Name nur am aktiven Punkt
      const label = isFetlockHoof
        ? `${FETLOCKS.indexOf(kp.name as typeof FETLOCKS[number]) + 1} ${FETLOCK_LEG[kp.name]}`
        : isActive ? kpLabel(kp.name) : null
      if (label) {
        const fs = 11 * k
        ctx.font = `bold ${fs}px Inter, sans-serif`
        const tw = ctx.measureText(label).width
        // Vorderbeine links oben, Hinterbeine rechts oben beschriften → weniger Überlappung
        const right = !isFetlockHoof || kp.name.includes('hind')
        const lx = right ? cx + r + 5 * k : cx - r - 5 * k - tw - 6 * k
        const ly = cy - r - 2 * k
        ctx.fillStyle = isActive ? 'rgba(0,63,135,0.95)' : 'rgba(0,0,0,0.7)'
        ctx.fillRect(lx - 2 * k, ly - 12 * k, tw + 6 * k, 16 * k)
        ctx.fillStyle = '#ffffff'
        ctx.fillText(label, lx + 1 * k, ly)
      }
    })
  }, [keypoints, activeKpIndex, hoverKpIndex, imgNaturalSize, imgDisplaySize, ghostKeypoints, showGhost, zoom, pan, vpSize, hoofMode, kpLabel])

  useEffect(() => { drawCanvas() }, [drawCanvas])

  const applySymmetry = useCallback((movedKpName: string, movedX: number, movedY: number) => {
    const mirrorName = SYMMETRY_MAP.get(movedKpName)
    if (!mirrorName) return
    const mirroredX = 1.0 - movedX
    const mirrorKp: KeypointEntry = { name: mirrorName, x: mirroredX, y: movedY, confidence: 2.0 }
    setKeypoints(prev => {
      const existing = prev.findIndex(k => k.name === mirrorName)
      if (existing >= 0) {
        return prev.map((k, i) => i === existing ? mirrorKp : k)
      } else {
        return [...prev, mirrorKp]
      }
    })
  }, [])

  /** Nächster Keypoint unter dem Mauszeiger. Huf-Modus: nur Fesselgelenke.
   *  Bei Überlappung (SuperAnimal: Fesselgelenk = Huf) gewinnt der Muss-Punkt –
   *  sonst würde unbemerkt der Huf statt des Fesselgelenks verschoben. */
  const getCanvasKpIndex = (clientX: number, clientY: number): number => {
    if (!imgDisplaySize) return -1
    const { mx, my } = screenToCanvas(clientX, clientY)
    const hitR = (RADIUS_ACTIVE + 6) / Math.max(zoom, 0.05)
    let best = -1
    let bestD = Infinity
    keypoints.forEach((kp, i) => {
      if (isUndetected(kp)) return
      if (hoofMode && !FETLOCK_SET.has(kp.name)) return
      const d = Math.hypot(mx - kp.x * imgDisplaySize.w, my - kp.y * imgDisplaySize.h)
      if (d > hitR) return
      const score = d - (KP_MUSS.has(kp.name) ? hitR : 0)
      if (score < bestD) { bestD = score; best = i }
    })
    return best
  }

  const toImageCoords = (clientX: number, clientY: number) => {
    const { mx, my } = screenToCanvas(clientX, clientY)
    const W = imgDisplaySize?.w ?? 1
    const H = imgDisplaySize?.h ?? 1
    return { x: Math.max(0, Math.min(1, mx / W)), y: Math.max(0, Math.min(1, my / H)) }
  }

  const startPan = (e: React.MouseEvent<HTMLCanvasElement>) => {
    isPanning.current = true
    panStart.current = { mx: e.clientX, my: e.clientY, px: pan.x, py: pan.y }
    if (canvasRef.current) canvasRef.current.style.cursor = 'grabbing'
  }

  const handleMouseDown = (e: React.MouseEvent<HTMLCanvasElement>) => {
    // Mittlere/rechte Maustaste: immer verschieben
    if (e.button !== 0) { e.preventDefault(); startPan(e); return }
    // Bewaffneter Modus: Klick platziert den Keypoint
    if (armedKpName && imgDisplaySize) {
      const { x, y } = toImageCoords(e.clientX, e.clientY)
      const newKp: KeypointEntry = { name: armedKpName, x, y, confidence: 2.0 }
      // Snapshot vor Placement
      pushUndo([...keypoints])
      // Bestehenden Punkt gleichen Namens ersetzen (kein Duplikat)
      setKeypoints(prev => [...prev.filter(k => k.name !== armedKpName), newKp])
      if (symmetryLock && !hoofMode) applySymmetry(newKp.name, newKp.x, newKp.y)
      setArmedKpName(null)
      return
    }
    const idx = getCanvasKpIndex(e.clientX, e.clientY)
    if (idx >= 0) {
      dragStartRef.current = [...keypoints]
      draggingRef.current = idx
      setActiveKpIndex(idx)
      return
    }
    // Huf-Modus: gewähltes Fesselgelenk (Taste 1–4) per Klick an die Stelle setzen
    const active = activeKpIndex !== null ? keypoints[activeKpIndex] : null
    if (hoofMode && active && FETLOCK_SET.has(active.name) && imgDisplaySize) {
      const { x, y } = toImageCoords(e.clientX, e.clientY)
      pushUndo([...keypoints])
      setKeypoints(prev => prev.map((kp, i) => i === activeKpIndex ? { ...kp, x, y, confidence: 2.0 } : kp))
      setActiveKpIndex(null)
      return
    }
    // Kein Keypoint getroffen → pannen
    startPan(e)
  }

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current
    if (!canvas || !imgNaturalSize || !imgDisplaySize) return

    if (isPanning.current) {
      setPan({
        x: panStart.current.px + e.clientX - panStart.current.mx,
        y: panStart.current.py + e.clientY - panStart.current.my,
      })
      return
    }

    if (draggingRef.current !== null) {
      const idx = draggingRef.current
      const { x: newX, y: newY } = toImageCoords(e.clientX, e.clientY)
      setKeypoints(prev =>
        prev.map((kp, i) => i === idx ? { ...kp, x: newX, y: newY, confidence: 2.0 } : kp)
      )
      const draggedName = keypoints[idx]?.name ?? ''
      setDraggingKp({ name: draggedName, x: newX, y: newY, screenX: e.clientX, screenY: e.clientY })
    } else {
      const hoverIdx = getCanvasKpIndex(e.clientX, e.clientY)
      setHoverKpIndex(hoverIdx >= 0 ? hoverIdx : null)
      const active = activeKpIndex !== null ? keypoints[activeKpIndex] : null
      const placing = armedKpName || (hoofMode && active && FETLOCK_SET.has(active.name))
      canvas.style.cursor = hoverIdx >= 0 ? 'grab' : placing ? 'crosshair' : 'move'
    }
  }

  const handleMouseUp = () => {
    if (draggingRef.current !== null && dragStartRef.current !== null) {
      pushUndo(dragStartRef.current)
      if (symmetryLock && !hoofMode) {
        const draggedKp = keypoints[draggingRef.current]
        if (draggedKp) applySymmetry(draggedKp.name, draggedKp.x, draggedKp.y)
      }
    }
    dragStartRef.current = null
    draggingRef.current = null
    isPanning.current = false
    setDraggingKp(null)
    if (canvasRef.current) canvasRef.current.style.cursor = 'move'
  }

  const handleWheel = (e: React.WheelEvent<HTMLDivElement>) => {
    e.preventDefault()
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15
    const newZoom = Math.min(8, Math.max(0.2, zoom * factor))
    const vp = viewportRef.current
    if (!vp) return
    const rect = vp.getBoundingClientRect()
    const mx = e.clientX - rect.left
    const my = e.clientY - rect.top
    const imgX = (mx - pan.x) / zoom
    const imgY = (my - pan.y) / zoom
    setPan({ x: mx - imgX * newZoom, y: my - imgY * newZoom })
    setZoom(newZoom)
  }

  const resetZoom = () => {
    const vp = viewportRef.current
    const img = imgRef.current
    if (!vp || !img) return
    const vpW = vp.clientWidth
    const vpH = vp.clientHeight
    const fitZoom = Math.min(vpW / img.offsetWidth, vpH / img.offsetHeight, 1)
    setZoom(fitZoom)
    setPan({ x: (vpW - img.offsetWidth * fitZoom) / 2, y: (vpH - img.offsetHeight * fitZoom) / 2 })
  }

  /** Ausschnitt auf die Beine legen. ``refit``: Zoom neu bestimmen, sonst nur zentrieren
   *  (Zoomstufe des Nutzers bleibt beim Frame-Wechsel erhalten). */
  const fitLegs = useCallback((refit: boolean): boolean => {
    const vp = viewportRef.current
    if (!vp || !imgDisplaySize) return false
    const pts = keypoints.filter(kp => LEG_KPS.has(kp.name) && !isUndetected(kp))
    if (pts.length < 2) return false
    const xs = pts.map(p => p.x * imgDisplaySize.w)
    const ys = pts.map(p => p.y * imgDisplaySize.h)
    const minX = Math.min(...xs), maxX = Math.max(...xs)
    const minY = Math.min(...ys), maxY = Math.max(...ys)
    const pad = Math.max(maxX - minX, maxY - minY, 40) * 0.35
    const vpW = vp.clientWidth
    const vpH = vp.clientHeight
    const z = refit
      ? Math.min(8, Math.max(0.2, Math.min(vpW / (maxX - minX + 2 * pad), vpH / (maxY - minY + 2 * pad))))
      : zoom
    setZoom(z)
    setPan({ x: vpW / 2 - ((minX + maxX) / 2) * z, y: vpH / 2 - ((minY + maxY) / 2) * z })
    return true
  }, [keypoints, imgDisplaySize, zoom])

  // Huf-Modus: Ausschnitt folgt den Beinen von Frame zu Frame (einmal je Frame)
  useEffect(() => {
    if (!hoofMode || !followLegs || kpFrame !== frameNr || followedFrame.current === frameNr) return
    if (fitLegs(!followZoomSet.current)) {
      followedFrame.current = frameNr
      followZoomSet.current = true
    }
  }, [hoofMode, followLegs, kpFrame, frameNr, fitLegs])

  const handleImgLoad = () => {
    const img = imgRef.current
    if (!img) return
    setImgError(false)
    setImgLoading(false)
    const sizeChanged = !imgNaturalSize || imgNaturalSize.w !== img.naturalWidth || imgNaturalSize.h !== img.naturalHeight
    if (!sizeChanged) return  // Zoom/Ausschnitt beim Frame-Wechsel beibehalten
    setImgNaturalSize({ w: img.naturalWidth, h: img.naturalHeight })
    setImgDisplaySize({ w: img.offsetWidth, h: img.offsetHeight })
    const vp = viewportRef.current
    if (!vp) return
    const vpW = vp.clientWidth
    const vpH = vp.clientHeight
    const fitZoom = Math.min(vpW / img.offsetWidth, vpH / img.offsetHeight, 1)
    setZoom(fitZoom)
    setPan({ x: (vpW - img.offsetWidth * fitZoom) / 2, y: (vpH - img.offsetHeight * fitZoom) / 2 })
    followedFrame.current = null
    followZoomSet.current = false
  }

  const goToFrame = useCallback((nr: number, force = false) => {
    const hasUnsaved = JSON.stringify(keypoints) !== JSON.stringify(originalKeypoints)
    if (!force && hasUnsaved && !window.confirm(t('annotation.discardConfirm'))) return
    const n = Math.max(0, nr)
    navDirRef.current = Math.sign(n - frameNr)
    setFrameNr(n)
    setFrameNrInput(String(n))
    setActiveKpIndex(null)
    setArmedKpName(null)
  }, [keypoints, originalKeypoints, frameNr, t])

  // Prüf-Frames der Huf-Validierung
  const doneSet = new Set([...(hoofTasks?.done ?? []), ...savedHere])
  const taskFrames = hoofTasks?.frames ?? []
  const isTaskFrame = taskFrames.includes(frameNr)
  const nextOpenAfter = useCallback((from: number, alsoDone?: number): number | null => {
    if (!hoofTasks) return null
    const done = new Set([...hoofTasks.done, ...savedHere])
    if (alsoDone !== undefined) done.add(alsoDone)
    const open = hoofTasks.frames.filter(f => !done.has(f))
    return open.find(f => f > from) ?? open.find(f => f !== from) ?? null
  }, [hoofTasks, savedHere])
  const nextOpen = nextOpenAfter(frameNr)

  // Beim Öffnen im Huf-Modus direkt zum ersten offenen Prüf-Frame springen
  const autoJumped = useRef(false)
  useEffect(() => {
    if (autoJumped.current || !hoofTasks || !hoofMode) return
    autoJumped.current = true
    if (hoofTasks.frames.includes(frameNr) && !hoofTasks.done.includes(frameNr)) return
    const first = nextOpenAfter(-1)
    if (first !== null) goToFrame(first, true)
  }, [hoofTasks, hoofMode, frameNr, nextOpenAfter, goToFrame])

  // Nächste Bilder vorladen (nächster offener Prüf-Frame + Folgebild)
  useEffect(() => {
    const timer = window.setTimeout(() => {
      const nxt = nextOpenAfter(frameNr, frameNr)
      const cands = [nxt, frameNr + 1].filter((n): n is number => n !== null && n !== frameNr)
      cands.forEach(n => void fetchFrame(n).catch(() => undefined))
    }, 150)
    return () => window.clearTimeout(timer)
  }, [frameNr, nextOpenAfter, fetchFrame])

  const handleUndo = useCallback(() => {
    const prev = undoStackRef.current.pop()
    if (!prev) return
    redoStackRef.current.push([...keypoints])
    setKeypoints(prev)
    setActiveKpIndex(null)
  }, [keypoints])

  const handleRedo = useCallback(() => {
    const next = redoStackRef.current.pop()
    if (!next) return
    undoStackRef.current.push([...keypoints])
    setKeypoints(next)
    setActiveKpIndex(null)
  }, [keypoints])

  const handleSave = useCallback(async (): Promise<boolean> => {
    setSaving(true)
    setSaveMsg(null)
    try {
      await saveAnnotation(jobId, frameNr, keypoints)
      setOriginalKeypoints(keypoints)
      setSavedHere(prev => new Set(prev).add(frameNr))
      setSaveCount(c => c + 1)
      setSavedFlash(true)
      setTimeout(() => setSavedFlash(false), 1500)
      return true
    } catch {
      setSaveMsg(t('annotation.saveError'))
      setTimeout(() => setSaveMsg(null), 3000)
      return false
    } finally {
      setSaving(false)
    }
  }, [jobId, frameNr, keypoints, t])

  /** Speichern; in einem Prüf-Frame anschließend zum nächsten offenen Prüf-Frame. */
  const saveAndNext = useCallback(async () => {
    if (saving || keypoints.length === 0) return
    const ok = await handleSave()
    if (!ok || !isTaskFrame) return
    const nxt = nextOpenAfter(frameNr, frameNr)
    if (nxt !== null) goToFrame(nxt, true)
  }, [saving, keypoints.length, handleSave, isTaskFrame, nextOpenAfter, frameNr, goToFrame])

  /** Fesselgelenk n (0–3) wählen; fehlt es, wird es zum Platzieren „bewaffnet“. */
  const selectFetlock = useCallback((n: number) => {
    const name = FETLOCKS[n]
    if (!name) return
    const i = keypoints.findIndex(kp => kp.name === name && !isUndetected(kp))
    if (i >= 0) { setArmedKpName(null); setActiveKpIndex(prev => (prev === i ? null : i)) }
    else { setActiveKpIndex(null); setArmedKpName(name) }
  }, [keypoints])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const el = document.activeElement
      const tag = (el?.tagName ?? '').toUpperCase()
      const inputFocused = tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT'
      const onControl = tag === 'BUTTON' || tag === 'A' || tag === 'SUMMARY'

      if (e.key === 'Escape') {
        if (armedKpName) setArmedKpName(null)
        else setActiveKpIndex(null)
        return
      }

      // Strg-Kombinationen (auch bei fokussiertem Eingabefeld)
      if (e.ctrlKey || e.metaKey) {
        const key = e.key.toLowerCase()
        if (key === 'z' && !e.shiftKey) { e.preventDefault(); handleUndo(); return }
        if (key === 'y' || (key === 'z' && e.shiftKey)) { e.preventDefault(); handleRedo(); return }
        if (key === 's') { e.preventDefault(); void saveAndNext(); return }
        return
      }
      if (e.altKey || inputFocused) return

      // Enter = Speichern (& weiter) – nicht, wenn gerade ein Button den Fokus hat
      if (e.key === 'Enter') {
        if (onControl) return
        e.preventDefault()
        void saveAndNext()
        return
      }

      // 1–4: Fesselgelenk VL/VR/HL/HR wählen
      if (['1', '2', '3', '4'].includes(e.key)) {
        e.preventDefault()
        selectFetlock(Number(e.key) - 1)
        return
      }

      // Delete aktiven Keypoint
      if ((e.key === 'Delete' || e.key === 'Backspace') && activeKpIndex !== null) {
        e.preventDefault()
        pushUndo([...keypoints])
        setKeypoints(prev => prev.filter((_, j) => j !== activeKpIndex))
        setActiveKpIndex(null)
        return
      }

      // Tab → Punkte durchgehen (nur wenn kein Bedienelement fokussiert ist – sonst normale Tab-Navigation)
      if (e.key === 'Tab' && (!el || el === document.body)) {
        e.preventDefault()
        const withIndex = keypoints.map((kp, i) => ({ kp, i })).filter(({ kp }) => !isUndetected(kp))
        const order = hoofMode ? [...FETLOCKS] : [
          'Nearfrontfetlock', 'Offfrontfetlock', 'Nearhindfetlock', 'Offhindfetlock',
          'Nearhindhock', 'Offhindhock', 'Nearknee', 'Offknee',
        ]
        const mussEntries = order
          .map(name => withIndex.find(({ kp }) => kp.name === name))
          .filter((entry): entry is { kp: KeypointEntry; i: number } => entry !== undefined)
        const otherEntries = hoofMode ? [] : withIndex
          .filter(({ kp }) => !KP_MUSS.has(kp.name) && kp.confidence < 2.0)
          .sort((a, b) => a.kp.confidence - b.kp.confidence)
        const tabOrder = [...mussEntries, ...otherEntries]
        if (!tabOrder.length) return
        const currentPos = tabOrder.findIndex(({ i }) => i === activeKpIndex)
        const step = e.shiftKey ? -1 : 1
        const next = tabOrder[(currentPos + step + tabOrder.length) % tabOrder.length]
        setActiveKpIndex(next.i)
        return
      }

      const key = e.key.toLowerCase()
      if (key === 'a' || e.key === 'ArrowLeft') {
        e.preventDefault()
        goToFrame(frameNr - (e.shiftKey ? FRAME_STEP : 1))
        return
      }
      if (key === 'd' || e.key === 'ArrowRight') {
        e.preventDefault()
        goToFrame(frameNr + (e.shiftKey ? FRAME_STEP : 1))
        return
      }
      if (key === 'n') {
        e.preventDefault()
        if (nextOpen !== null) goToFrame(nextOpen)
        return
      }
      if (key === 'f') { e.preventDefault(); toggleHoofMode(); return }
      if (key === 'z') {
        e.preventDefault()
        if (fitLegs(true)) { followZoomSet.current = true; followedFrame.current = frameNr }
        return
      }
      if (key === 'g') { e.preventDefault(); setShowGhost(v => !v); return }
      if (key === 's') {
        // Symmetrie spiegelt x – in der Seitenansicht für die Huf-Validierung nicht sinnvoll
        e.preventDefault()
        if (!hoofMode) setSymmetryLock(v => !v)
        return
      }
      // C – Keypoints vom Vorgänger-Frame kopieren
      if (key === 'c') {
        e.preventDefault()
        void (async () => {
          if (frameNr <= 0) return
          try {
            const data = await getFrameKeypoints(jobId, frameNr - 1, undefined, -1)
            if (!data.keypoints || data.keypoints.length === 0) return
            // Warnung wenn Vorgänger-Frame niedrige Konfidenz hat
            const realKps = data.keypoints.filter(kp => kp.confidence < 2.0)
            if (realKps.length > 0) {
              const avgConf = realKps.reduce((s, kp) => s + kp.confidence, 0) / realKps.length
              if (avgConf < 0.5) {
                setCopyWarn(t('annotation.copyLowConfWarn'))
                setTimeout(() => setCopyWarn(null), 3000)
              }
            }
            const copied = data.keypoints.map(kp => ({ ...kp, confidence: 0.7 }))
            pushUndo([...keypoints])
            setKeypoints(copied)
            setCopyMsg(t('annotation.copyToast', { frame: data.frame_nr ?? frameNr - 1 }))
            setTimeout(() => setCopyMsg(null), 1500)
          } catch {
            // stilles Fail – kein Frame vorhanden
          }
        })()
        return
      }
      if (key === 'q') {
        e.preventDefault()
        // ⇧+Q – alle unsicheren KPs (conf < 0.3) als verdeckt markieren
        // (früher Strg+Q – das beendet in Firefox/Chrome unter Linux den Browser)
        if (e.shiftKey) {
          const uncertainCount = keypoints.filter(kp => kp.confidence < 0.3 && kp.confidence > 0.0).length
          if (uncertainCount === 0) return
          pushUndo([...keypoints])
          setKeypoints(prev => prev.map(kp => (kp.confidence < 0.3 && kp.confidence > 0.0 ? { ...kp, confidence: 0.0 } : kp)))
          setOccludedMsg(t('annotation.ctrlQToast', { count: uncertainCount }))
          setTimeout(() => setOccludedMsg(null), 3000)
          return
        }
        // Q – aktiven Keypoint als verdeckt markieren / zurücksetzen
        if (activeKpIndex === null) return
        pushUndo([...keypoints])
        setKeypoints(prev =>
          prev.map((kp, i) => {
            if (i !== activeKpIndex) return kp
            return { ...kp, confidence: kp.confidence === 0.0 ? 0.5 : 0.0 }
          })
        )
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [activeKpIndex, armedKpName, handleUndo, handleRedo, pushUndo, keypoints, frameNr, jobId, goToFrame, t,
      saveAndNext, selectFetlock, hoofMode, nextOpen, toggleHoofMode, fitLegs])

  const handleReset = () => {
    pushUndo([...keypoints])
    setKeypoints(originalKeypoints)
    setActiveKpIndex(null)
  }

  const hasChanges = JSON.stringify(keypoints) !== JSON.stringify(originalKeypoints)

  const handleClose = () => {
    if (hasChanges && !window.confirm(t('annotation.discardConfirm'))) return
    onClose()
  }

  const activeKp = activeKpIndex !== null ? keypoints[activeKpIndex] : null
  const placingFetlock = hoofMode && activeKp && FETLOCK_SET.has(activeKp.name)

  if (showIntro) {
    return <AnnotationIntro onStart={() => {
      localStorage.setItem(INTRO_KEY, '1')
      setShowIntro(false)
    }} />
  }

  const statusStyle: Record<FetlockStatus, string> = {
    manual: 'text-gletscherblau',
    model: 'text-geysirweiss/70',
    occluded: 'text-orange-300',
    missing: 'text-flaggenrot-text',
  }

  const hoofPanel = (
    <HoofValidationPanel
      jobId={jobId} frameNr={frameNr} refreshKey={saveCount}
      goToFrame={goToFrame} onTasks={setHoofTasks} savedHere={savedHere}
    />
  )

  const shortcuts: [string, string][] = [
    ['1 – 4', t('annotation.keys.fetlock')],
    ['Enter', t('annotation.keys.saveNext')],
    ['N', t('annotation.keys.nextOpen')],
    ['A / D  ← / →', t('annotation.keys.frame')],
    [`⇧ A / ⇧ D`, t('annotation.keys.frameStep', { step: FRAME_STEP })],
    ['Q', t('annotation.keys.occluded')],
    ['F', t('annotation.keys.hoofMode')],
    ['Z', t('annotation.keys.zoomLegs')],
    ['Tab', t('annotation.keys.tab')],
    ['Ctrl+Z / Y', t('annotation.keys.undo')],
    ['Ctrl+S', t('annotation.keys.save')],
    ['Del', t('annotation.keys.delete')],
    ['G', t('annotation.keys.ghost')],
    ['S', t('annotation.keys.symmetry')],
    ['C', t('annotation.keys.copy')],
    ['⇧ Q', t('annotation.keys.allOccluded')],
    ['Esc', t('annotation.keys.cancel')],
    [t('annotation.keys.rightDrag'), t('annotation.keys.pan')],
  ]

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 backdrop-blur-sm p-2 sm:p-4">
      <div
        className="bg-vulkan rounded-2xl w-full max-w-[1600px] h-[96vh] flex flex-col overflow-hidden shadow-2xl border border-geysirweiss/10"
        role="dialog"
        aria-modal="true"
        aria-labelledby="annotation-tool-title"
      >

        {/* Kopfzeile */}
        <div className="island-header flex items-center justify-between gap-3 px-5 py-3 shrink-0">
          <div className="flex items-center gap-4 min-w-0">
            <div className="shrink-0">
              <h2 id="annotation-tool-title" className="text-geysirweiss font-semibold text-base">{t('annotation.title')}</h2>
              <p className="text-geysirweiss/75 text-xs font-mono">{jobId.slice(0, 8)}</p>
            </div>
            {/* Anleitung inline – im Huf-Modus der Huf-Ablauf */}
            <div className="hidden lg:flex items-center gap-1.5 bg-vulkan/30 rounded-lg px-3 py-1.5 text-xs text-gletscherblau min-w-0">
              {hoofMode ? (
                <>
                  <Kbd>1–4</Kbd><span>{t('annotation.hoof.step1')}</span>
                  <span className="text-gletscherblau/70 mx-1">·</span>
                  <span>{t('annotation.hoof.step2')}</span>
                  <span className="text-gletscherblau/70 mx-1">·</span>
                  <Kbd>Enter</Kbd><span>{t('annotation.hoof.step3')}</span>
                </>
              ) : (
                <>
                  <span>①</span><span>{t('annotation.headerInstruction1')}</span>
                  <span className="text-gletscherblau/70 mx-1">·</span>
                  <span>②</span><span>{t('annotation.headerInstruction2')}</span>
                  <span className="text-gletscherblau/70 mx-1">·</span>
                  <span>③</span><span>{t('annotation.headerInstruction3')}</span>
                </>
              )}
            </div>
            {/* Zoom-Steuerung */}
            <div className="flex items-center gap-1 shrink-0">
              <button
                onClick={() => setZoom(z => Math.min(8, z * 1.25))}
                className="w-7 h-7 flex items-center justify-center rounded-lg bg-geysirweiss/10 hover:bg-geysirweiss/20 text-geysirweiss/85 hover:text-geysirweiss text-sm transition-colors"
                title={t('annotation.zoomIn')}
                aria-label={t('annotation.zoomIn')}
              >+</button>
              <button
                onClick={resetZoom}
                className="px-2 h-7 flex items-center justify-center rounded-lg bg-geysirweiss/10 hover:bg-geysirweiss/20 text-geysirweiss/85 hover:text-geysirweiss text-xs font-mono transition-colors min-w-[3rem]"
                title={t('annotation.zoomReset')}
                aria-label={t('annotation.zoomReset')}
              >{Math.round(zoom * 100)}%</button>
              <button
                onClick={() => setZoom(z => Math.max(0.2, z / 1.25))}
                className="w-7 h-7 flex items-center justify-center rounded-lg bg-geysirweiss/10 hover:bg-geysirweiss/20 text-geysirweiss/85 hover:text-geysirweiss text-sm transition-colors"
                title={t('annotation.zoomOut')}
                aria-label={t('annotation.zoomOut')}
              >−</button>
              <button
                onClick={() => { if (fitLegs(true)) { followZoomSet.current = true; followedFrame.current = frameNr } }}
                className="px-2 h-7 flex items-center justify-center rounded-lg bg-geysirweiss/10 hover:bg-geysirweiss/20 text-geysirweiss/85 hover:text-geysirweiss text-xs transition-colors"
                title={`${t('annotation.zoomLegs')} (Z)`}
              >{t('annotation.zoomLegs')}</button>
            </div>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <button
              onClick={toggleHoofMode}
              aria-pressed={hoofMode}
              title={`${t('annotation.hoof.toggleTitle')} (F)`}
              className={[
                'px-3 h-8 rounded-lg border text-xs font-medium transition-colors',
                hoofMode
                  ? 'border-nordlicht/70 bg-vulkan/50 text-nordlicht'
                  : 'border-geysirweiss/30 text-geysirweiss/85 hover:border-geysirweiss/50',
              ].join(' ')}
            >
              {hoofMode ? '● ' : '○ '}{t('annotation.hoof.toggle')}
            </button>
            <button
              onClick={() => setShowIntro(true)}
              className="w-8 h-8 flex items-center justify-center rounded-lg bg-geysirweiss/10 hover:bg-geysirweiss/20 text-geysirweiss/85 hover:text-geysirweiss transition-colors text-sm font-semibold"
              title={t('annotation.showHelp')}
              aria-label={t('annotation.showHelp')}
            >?</button>
            <button
              onClick={handleClose}
              className="text-geysirweiss/85 hover:text-geysirweiss transition-colors text-xl leading-none w-8 h-8 flex items-center justify-center rounded-lg hover:bg-geysirweiss/10"
              aria-label={t('annotation.close')}
            >×</button>
          </div>
        </div>
        <div className="island-kreuzarm shrink-0" aria-hidden="true" />

        {/* Hauptbereich */}
        <div className="flex flex-1 overflow-hidden min-h-0">

          {/* Canvas */}
          <div
            ref={viewportRef}
            className="flex-1 bg-black/40 relative overflow-hidden min-w-0"
            onWheel={handleWheel}
          >
            {/* Bewaffneter-Modus-Banner */}
            {(armedKpName || placingFetlock) && (
              <div className="absolute top-2 left-1/2 -translate-x-1/2 z-20 bg-islandblau/90 border border-gletscherblau/60 rounded-xl px-4 py-2 text-sm text-geysirweiss shadow-lg pointer-events-none">
                {armedKpName
                  ? t('annotation.armedHint', { name: kpLabel(armedKpName) })
                  : t('annotation.hoof.placeHint', { name: kpLabel(activeKp!.name) })}
              </div>
            )}

            {imgLoading && !imgError && (
              <div className="absolute top-2 left-3 z-10 bg-lava/90 rounded-lg px-3 py-1 text-geysirweiss/70 text-xs pointer-events-none">
                {t('annotation.frameLoading', { frame: frameNr })}
              </div>
            )}

            {imgError ? (
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="text-center space-y-2 p-8">
                  <p className="text-geysirweiss/70 text-sm">
                    {t('annotation.frameLoadError', { frame: frameNr })}
                  </p>
                  <p className="text-geysirweiss/55 text-xs">
                    {t('annotation.frameLoadHint')}
                  </p>
                </div>
              </div>
            ) : (
              <div
                ref={wrapperRef}
                style={{
                  position: 'absolute',
                  transformOrigin: '0 0',
                  transform: `translate(${pan.x}px,${pan.y}px) scale(${zoom})`,
                }}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  ref={imgRef}
                  src={frameSrc || undefined}
                  alt={`Frame ${frameNr}`}
                  className="block select-none"
                  onLoad={handleImgLoad}
                  onError={() => { setImgError(true); setImgLoading(false) }}
                  draggable={false}
                />
              </div>
            )}
            {!imgError && imgDisplaySize && (
              <canvas
                ref={canvasRef}
                className="absolute inset-0 w-full h-full"
                onMouseDown={handleMouseDown}
                onMouseMove={handleMouseMove}
                onMouseUp={handleMouseUp}
                onContextMenu={e => e.preventDefault()}
                onMouseLeave={() => {
                  handleMouseUp()
                  setHoverKpIndex(null)
                }}
              />
            )}

            {/* Frame-/Fortschritts-Badge unten links */}
            {hoofMode && hoofTasks && hoofTasks.frames.length > 0 && (
              <div className="absolute bottom-3 left-3 z-10 bg-lava/95 border border-geysirweiss/15 rounded-lg px-3 py-1.5 text-xs text-geysirweiss/80 pointer-events-none tabular-nums">
                #{frameNr}
                {' · '}
                {isTaskFrame
                  ? (doneSet.has(frameNr)
                      ? <span className="text-nordlicht">✓ {t('annotation.hoof.badgeDone')}</span>
                      : <span className="text-gletscherblau">● {t('annotation.hoof.badgeOpen')}</span>)
                  : <span className="text-geysirweiss/70">{t('annotation.hoof.badgeNoTask')}</span>}
                {' · '}
                {t('annotation.hoof.badgeProgress', {
                  done: hoofTasks.frames.filter(f => doneSet.has(f)).length, total: hoofTasks.frames.length,
                })}
              </div>
            )}

            {/* Copy-Toast */}
            {copyMsg && (
              <div className="absolute top-2 right-3 z-20 bg-islandblau/90 border border-gletscherblau/60 rounded-xl px-4 py-2 text-sm text-geysirweiss shadow-lg pointer-events-none">
                {copyMsg}
              </div>
            )}

            {/* Copy-Warnung: niedriger Konfidenz-Durchschnitt im kopierten Frame */}
            {copyWarn && (
              <div className="absolute top-12 right-3 z-20 bg-flaggenrot/90 border border-flaggenrot/60 rounded-xl px-4 py-2 text-sm text-geysirweiss shadow-lg pointer-events-none">
                {copyWarn}
              </div>
            )}

            {/* ⇧+Q Toast: unsichere KPs als verdeckt markiert */}
            {occludedMsg && (
              <div className="absolute top-2 left-1/2 -translate-x-1/2 z-20 bg-lava/95 border border-geysirweiss/20 rounded-xl px-4 py-2 text-sm text-geysirweiss/80 shadow-lg pointer-events-none">
                {occludedMsg}
              </div>
            )}

            {/* Gespeichert-Toast (kurz, beim Auto-Weiter) */}
            {savedFlash && (
              <div className="absolute top-2 right-3 z-20 bg-nordlicht/90 rounded-xl px-3 py-1.5 text-xs font-medium text-vulkan shadow-lg pointer-events-none" role="status">
                ✓ {t('annotation.saveSaved')}
              </div>
            )}

            {/* Live-Koordinaten beim Drag */}
            {draggingKp !== null && (
              <div
                className="fixed z-30 bg-vulkan/95 border border-gletscherblau/50 rounded-lg px-2.5 py-1.5 text-xs text-gletscherblau shadow-lg pointer-events-none font-mono"
                style={{ left: draggingKp.screenX + 16, top: draggingKp.screenY - 40 }}
              >
                <div className="text-geysirweiss/80 font-sans font-semibold text-[11px] mb-0.5">
                  {kpLabel(draggingKp.name)}
                </div>
                <div>x: {draggingKp.x.toFixed(3)}</div>
                <div>y: {draggingKp.y.toFixed(3)}</div>
              </div>
            )}

            {/* Hinweis wenn Punkt aktiv */}
            {activeKp && !placingFetlock && (
              <div className="absolute bottom-3 left-1/2 -translate-x-1/2 bg-lava/90 rounded-lg px-3 py-1.5 text-xs text-gletscherblau pointer-events-none whitespace-nowrap z-10">
                {t('annotation.dragHint', { name: kpLabel(activeKp.name) })}
              </div>
            )}

            {/* Hinweis wenn keine Keypoints */}
            {!imgLoading && !imgError && imgDisplaySize && keypoints.length === 0 && (
              <div className="absolute inset-x-0 bottom-12 flex justify-center pointer-events-none z-10">
                <div className="bg-lava/90 rounded-lg px-4 py-2 text-xs text-geysirweiss/70 text-center max-w-xs whitespace-pre-line">
                  {t('annotation.noKeypointsMsg', { frame: frameNr })}
                </div>
              </div>
            )}
          </div>

          {/* Sidebar – scrollt als Ganzes, Aktionen bleiben unten sichtbar */}
          <div className="shrink-0 flex flex-col border-l border-geysirweiss/10 bg-lava overflow-hidden" style={{ width: 300 }}>
            <div className="flex-1 overflow-y-auto min-h-0">

            {/* Frame-Navigation */}
            <div className="p-4 border-b border-geysirweiss/10 space-y-2">
              <label htmlFor="annotation-frame-input" className="block text-geysirweiss/70 text-xs font-medium uppercase tracking-wider">
                {t('annotation.frameLabel')}
              </label>
              <div className="flex items-center gap-2">
                <button
                  onClick={() => goToFrame(frameNr - FRAME_STEP)}
                  disabled={frameNr === 0}
                  className="px-3 py-1.5 rounded-lg bg-vulkan text-geysirweiss/70 hover:text-geysirweiss hover:bg-geysirweiss/10 disabled:opacity-30 disabled:cursor-not-allowed text-sm transition-colors shrink-0"
                  title={t('annotation.stepBack', { step: FRAME_STEP })}
                  aria-label={t('annotation.stepBack', { step: FRAME_STEP })}
                >
                  ←
                </button>
                <input
                  id="annotation-frame-input"
                  type="number"
                  min={0}
                  value={frameNrInput}
                  onChange={e => setFrameNrInput(e.target.value)}
                  onBlur={() => {
                    const nr = parseInt(frameNrInput, 10)
                    if (!isNaN(nr) && nr >= 0 && nr !== frameNr) goToFrame(nr)
                    else setFrameNrInput(String(frameNr))
                  }}
                  onKeyDown={e => {
                    if (e.key === 'Enter') {
                      const nr = parseInt(frameNrInput, 10)
                      if (!isNaN(nr) && nr >= 0) goToFrame(nr)
                      ;(e.target as HTMLInputElement).blur()
                    }
                  }}
                  className="min-w-0 w-full flex-1 bg-vulkan text-geysirweiss text-sm rounded-lg px-3 py-1.5 border border-geysirweiss/20 focus:outline-none focus:border-gletscherblau text-center tabular-nums"
                />
                <button
                  onClick={() => goToFrame(frameNr + FRAME_STEP)}
                  className="px-3 py-1.5 rounded-lg bg-vulkan text-geysirweiss/70 hover:text-geysirweiss hover:bg-geysirweiss/10 text-sm transition-colors shrink-0"
                  title={t('annotation.stepForward', { step: FRAME_STEP })}
                  aria-label={t('annotation.stepForward', { step: FRAME_STEP })}
                >
                  →
                </button>
              </div>
              <div className="text-geysirweiss/60 text-xs text-center">{t('annotation.frameStepHint', { step: FRAME_STEP })}</div>
            </div>


            {/* Huf-Modus: Fesselgelenk-Liste oben (Arbeitsbereich), Prüf-Panel darunter */}
            {hoofMode && (
            <div className="p-3 border-b border-geysirweiss/10">
                <div>
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-nordlicht px-1 mb-1.5">
                    {t('annotation.hoof.listTitle')}
                  </div>
                  <div className="space-y-1">
                    {FETLOCKS.map((name, n) => {
                      const i = keypoints.findIndex(kp => kp.name === name)
                      const kp = i >= 0 ? keypoints[i] : undefined
                      const st = fetlockStatus(kp)
                      const isActive = i >= 0 && i === activeKpIndex
                      const isArmed = armedKpName === name
                      return (
                        <button
                          key={name}
                          onClick={() => selectFetlock(n)}
                          aria-pressed={isActive || isArmed}
                          className={[
                            'w-full flex items-center gap-2 px-2 py-1.5 rounded-lg text-left text-xs border transition-colors',
                            isActive || isArmed
                              ? 'bg-islandblau/40 border-gletscherblau/60'
                              : 'border-geysirweiss/10 hover:bg-geysirweiss/5',
                          ].join(' ')}
                        >
                          <Kbd>{n + 1}</Kbd>
                          <span className="font-semibold text-geysirweiss w-6">{FETLOCK_LEG[name]}</span>
                          <span className="flex-1 truncate text-geysirweiss/70">{t(`annotation.hoof.legs.${FETLOCK_LEG[name]}`)}</span>
                          <span className={`shrink-0 text-[11px] ${statusStyle[st]}`}>
                            {t(`annotation.hoof.status.${st}`)}
                            {st === 'model' && kp ? ` · ${Math.round(kp.confidence * 100)} %` : ''}
                          </span>
                        </button>
                      )
                    })}
                  </div>
                  <p className="text-geysirweiss/60 text-[11px] leading-relaxed mt-2 px-1">
                    {t('annotation.hoof.saveMeaning')}
                  </p>
                </div>
            </div>
            )}

            {hoofPanel}

            {/* Keypoint-Liste (alle Punkte) */}
            {!hoofMode && (
            <div className="p-3">
              {(() => {
                const placedNames = new Set(keypoints.filter(kp => !isUndetected(kp)).map(kp => kp.name))
                const unplacedNames = KP_NAMES.filter(name => !placedNames.has(name))
                const placed = keypoints.filter(kp => !isUndetected(kp))
                const allMussPlaced  = placed.filter(kp => KP_MUSS.has(kp.name))
                const allSollPlaced  = placed.filter(kp => !KP_MUSS.has(kp.name))
                const unplacedMuss   = unplacedNames.filter(name => KP_MUSS.has(name))
                const unplacedSoll   = unplacedNames.filter(name => !KP_MUSS.has(name))

                const renderPlaced = (kp: KeypointEntry) => {
                  const i = keypoints.indexOf(kp)
                  const isManual  = kp.confidence >= 2.0
                  const isLowConf = !isManual && kp.confidence < 0.5
                  const isActive  = i === activeKpIndex
                  const color = KEYPOINT_COLORS[kp.name] ?? DEFAULT_COLOR
                  const isMuss = KP_MUSS.has(kp.name)
                  const deleteKp = (e: React.MouseEvent) => {
                    e.stopPropagation()
                    pushUndo([...keypoints])
                    setKeypoints(prev => prev.filter((_, j) => j !== i))
                    if (activeKpIndex === i) setActiveKpIndex(null)
                  }
                  return (
                    <div key={kp.name} className="flex items-center gap-0.5">
                      <button
                        onClick={() => setActiveKpIndex(i === activeKpIndex ? null : i)}
                        aria-pressed={isActive}
                        className={[
                          'flex-1 flex items-center gap-2 px-2 py-1 rounded-lg text-left transition-colors text-xs',
                          isActive
                            ? 'bg-islandblau/40 border border-gletscherblau/50'
                            : isLowConf
                            ? 'hover:bg-flaggenrot/5 border border-flaggenrot/30'
                            : 'hover:bg-geysirweiss/5 border border-transparent',
                        ].join(' ')}
                      >
                        <span className="w-2 h-2 rounded-full shrink-0" style={{ backgroundColor: color, opacity: isLowConf ? 0.5 : 1 }} />
                        <span className={`flex-1 truncate ${isMuss ? 'text-geysirweiss/90' : 'text-geysirweiss/70'}`}>
                          {kpLabel(kp.name)}
                        </span>
                        {isManual && <span className="text-[#FFD700] text-[11px] shrink-0" title={t('annotation.legendManual')}>★</span>}
                        {isLowConf && (
                          <span className="text-flaggenrot-text text-[11px] shrink-0 font-mono" title={t('annotation.confTitle', { pct: Math.round(kp.confidence * 100) })}>
                            {Math.round(kp.confidence * 100)}%
                          </span>
                        )}
                      </button>
                      <button
                        onClick={deleteKp}
                        title={t('annotation.removeKp', { name: kpLabel(kp.name) })}
                        aria-label={t('annotation.removeKp', { name: kpLabel(kp.name) })}
                        className="shrink-0 w-5 h-5 flex items-center justify-center rounded text-flaggenrot-text hover:text-flaggenrot-text hover:bg-flaggenrot/10 transition-colors text-[11px]"
                      >×</button>
                    </div>
                  )
                }

                const renderUnplaced = (name: string) => {
                  const isArmed = armedKpName === name
                  const color = KEYPOINT_COLORS[name] ?? DEFAULT_COLOR
                  return (
                    <button
                      key={name}
                      onClick={() => setArmedKpName(isArmed ? null : name)}
                      title={isArmed ? t('annotation.armedTitle') : t('annotation.addTitle')}
                      className={[
                        'w-full flex items-center gap-2 px-2 py-1 rounded-lg text-left transition-all text-xs border',
                        isArmed
                          ? 'border-gletscherblau/70 bg-islandblau/30 text-gletscherblau animate-pulse'
                          : 'border-dashed border-geysirweiss/20 text-geysirweiss/60 hover:border-geysirweiss/40 hover:text-geysirweiss/80',
                      ].join(' ')}
                    >
                      <span className="w-2 h-2 rounded-full shrink-0 border border-current opacity-50" style={{ borderColor: color }} />
                      <span className="flex-1 truncate">{kpLabel(name)}</span>
                      <span className="text-[11px] shrink-0">{isArmed ? '✕ Esc' : '+'}</span>
                    </button>
                  )
                }

                return (
                  <>
                    <div className="mb-2">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-nordlicht px-1 mb-1">
                        {t('annotation.groupMuss')} · {allMussPlaced.length}/{allMussPlaced.length + unplacedMuss.length}
                      </div>
                      <div className="space-y-0.5">
                        {allMussPlaced.map(renderPlaced)}
                        {unplacedMuss.map(renderUnplaced)}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-geysirweiss/60 px-1 mb-1 mt-1">
                        {t('annotation.groupSoll')} · {allSollPlaced.length}/{allSollPlaced.length + unplacedSoll.length}
                      </div>
                      <div className="space-y-0.5">
                        {allSollPlaced.map(renderPlaced)}
                        {unplacedSoll.map(renderUnplaced)}
                      </div>
                    </div>
                  </>
                )
              })()}
            </div>
            )}

            {/* Legende & Tastenkürzel – einklappbar */}
            <details className="px-4 py-2 border-t border-geysirweiss/10 group">
              <summary className="cursor-pointer text-[11px] font-semibold uppercase tracking-wider text-geysirweiss/70 hover:text-geysirweiss py-1">
                {t('annotation.legendAndKeys')}
              </summary>
              <div className="space-y-1 mt-1">
                <div className="text-[10px] font-semibold uppercase tracking-wider text-geysirweiss/60 mb-1">{t('annotation.legendConfidence')}</div>
                {[
                  ['#00C896', t('annotation.confHigh'), false],
                  ['#F5A623', t('annotation.confCheckHint'), false],
                  ['#C8102E', t('annotation.confLow'), false],
                  ['#A8D8EA', t('annotation.legendManualSet'), false],
                  ['rgba(255,165,0,0.85)', t('annotation.legendOccluded'), true],
                ].map(([c, label, dashed]) => (
                  <div key={String(label)} className="flex items-center gap-1.5 text-[11px] text-geysirweiss/70">
                    <span
                      className={`w-2 h-2 rounded-full inline-block shrink-0 ${dashed ? 'border border-dashed' : ''}`}
                      style={dashed ? { borderColor: String(c) } : { backgroundColor: String(c) }}
                    />
                    <span>{label}</span>
                  </div>
                ))}
                <div className="mt-2 pt-2 border-t border-geysirweiss/10 space-y-1">
                  <div className="text-[10px] font-semibold uppercase tracking-wider text-geysirweiss/60 mb-1">{t('annotation.legendKeyboard')}</div>
                  {shortcuts.map(([key, desc]) => (
                    <div key={key} className="flex items-center justify-between gap-2 text-[11px] text-geysirweiss/70">
                      <Kbd>{key}</Kbd>
                      <span className="text-right">{desc}</span>
                    </div>
                  ))}
                </div>
              </div>
            </details>
            </div>

            {/* Aktionen */}
            <div className="p-4 border-t border-geysirweiss/10 space-y-2 shrink-0">
              {/* Active-Learning: Unsichersten Frame anspringen (nicht im Huf-Modus) */}
              {!hoofMode && lowestConfFrame !== null && lowestConfFrame.nr !== frameNr && (
                <button
                  onClick={() => goToFrame(lowestConfFrame.nr)}
                  className="w-full py-1.5 rounded-xl border border-flaggenrot/40 text-flaggenrot-text hover:border-flaggenrot hover:bg-flaggenrot/10 text-xs transition-colors flex items-center justify-center gap-1.5"
                >
                  <span className="w-2 h-2 rounded-full inline-block shrink-0" style={{ backgroundColor: '#C8102E' }} />
                  {t('annotation.lowestConfFrame', { frame: lowestConfFrame.nr, pct: Math.round(lowestConfFrame.avg * 100) })}
                </button>
              )}
              {/* Ghost + Symmetrie / Mitführen */}
              <div className="flex gap-2">
                <button
                  onClick={() => setShowGhost(v => !v)}
                  aria-pressed={showGhost}
                  title={`${t('annotation.ghostTitle')} (G)`}
                  className={[
                    'flex-1 py-1.5 rounded-xl border text-xs transition-colors',
                    showGhost
                      ? 'border-gletscherblau/50 text-gletscherblau bg-islandblau/20'
                      : 'border-geysirweiss/20 text-geysirweiss/70 hover:border-geysirweiss/40',
                  ].join(' ')}
                >
                  {t('annotation.ghost')} {showGhost ? t('annotation.on') : t('annotation.off')}
                </button>
                {hoofMode ? (
                  <button
                    onClick={() => { setFollowLegs(v => !v); followedFrame.current = null }}
                    aria-pressed={followLegs}
                    title={t('annotation.hoof.followTitle')}
                    className={[
                      'flex-1 py-1.5 rounded-xl border text-xs transition-colors',
                      followLegs
                        ? 'border-gletscherblau/50 text-gletscherblau bg-islandblau/20'
                        : 'border-geysirweiss/20 text-geysirweiss/70 hover:border-geysirweiss/40',
                    ].join(' ')}
                  >
                    {t('annotation.hoof.follow')} {followLegs ? t('annotation.on') : t('annotation.off')}
                  </button>
                ) : (
                  <button
                    onClick={() => setSymmetryLock(v => !v)}
                    aria-pressed={symmetryLock}
                    title={`${t('annotation.symmetryTitle')} (S)`}
                    className={[
                      'flex-1 py-1.5 rounded-xl border text-xs transition-colors',
                      symmetryLock
                        ? 'border-islandblau/60 text-gletscherblau bg-islandblau/20'
                        : 'border-geysirweiss/20 text-geysirweiss/70 hover:border-geysirweiss/40',
                    ].join(' ')}
                  >
                    &#8644; {t('annotation.symmetry')} {symmetryLock ? t('annotation.on') : t('annotation.off')}
                  </button>
                )}
              </div>
              <button
                onClick={() => void saveAndNext()}
                disabled={saving || keypoints.length === 0}
                className={[
                  'w-full py-2.5 rounded-xl text-sm font-medium transition-all flex items-center justify-center gap-2',
                  savedFlash
                    ? 'bg-nordlicht/60 text-vulkan'
                    : keypoints.length > 0 && !saving
                    ? 'bg-nordlicht text-vulkan hover:bg-nordlicht/90'
                    : 'bg-geysirweiss/10 text-geysirweiss/60',
                  saving || keypoints.length === 0 ? 'opacity-50 cursor-not-allowed' : '',
                ].join(' ')}
              >
                {saving
                  ? t('annotation.saving')
                  : isTaskFrame && nextOpenAfter(frameNr, frameNr) !== null
                  ? t('annotation.saveNext')
                  : t('annotation.save')}
                {!saving && <kbd className="font-mono text-[10px] px-1 py-0.5 rounded bg-vulkan/20">Enter</kbd>}
              </button>
              {saveMsg && (
                <div role="alert" className="text-xs text-center px-3 py-1.5 rounded-lg bg-flaggenrot/20 text-flaggenrot-text">
                  {saveMsg}
                </div>
              )}
              <div className="flex gap-2">
                <button
                  onClick={handleReset}
                  disabled={!hasChanges}
                  className="flex-1 py-1.5 rounded-xl border border-geysirweiss/20 text-geysirweiss/70 hover:border-gletscherblau hover:text-gletscherblau disabled:opacity-30 disabled:cursor-not-allowed text-xs transition-colors"
                >
                  {t('annotation.reset')}
                </button>
                {!hoofMode && (
                  <button
                    onClick={() => {
                      if (keypoints.length === 0) return
                      if (window.confirm(t('annotation.clearAllConfirm'))) {
                        pushUndo([...keypoints])
                        setKeypoints([])
                        setActiveKpIndex(null)
                      }
                    }}
                    disabled={keypoints.length === 0}
                    className="flex-1 py-1.5 rounded-xl border border-flaggenrot/40 text-flaggenrot-text hover:border-flaggenrot/70 hover:text-flaggenrot-text disabled:opacity-30 disabled:cursor-not-allowed text-xs transition-colors"
                  >
                    {t('annotation.clearAll')}
                  </button>
                )}
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
