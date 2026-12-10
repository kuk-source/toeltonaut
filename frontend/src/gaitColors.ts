/**
 * Eine Farbe je Gangart – gilt für Gangartbalken, Fortschrittsanzeige und die
 * Gangart-Einblendung im Video. Werte = Tailwind-Tokens aus tailwind.config.js.
 *
 * Flaggenrot ist bewusst keine Gangartfarbe: Rot bedeutet überall „Fehler“
 * (Takt-Timeline, Score-Karten). Flächen ≥ 3:1, Schrift (`text`/`hex`) ≥ 4,5:1 gegen Lavagestein.
 */
export interface GaitColor {
  /** Hex-Wert (Canvas-Overlay) */
  hex: string
  /** Hintergrund-Klasse (Balken, Legende) */
  bg: string
  /** Textfarbe auf `bg` (≥ 4,5:1) */
  onBg: string
  /** Textklasse für die Gangart als Schrift auf dunklem Grund */
  text: string
}

export const GAIT_COLORS: Record<string, GaitColor> = {
  'Tölt':     { hex: '#00C896', bg: 'bg-nordlicht',     onBg: 'text-vulkan', text: 'text-nordlicht' },
  'Trab':     { hex: '#A8D8EA', bg: 'bg-gletscherblau', onBg: 'text-vulkan', text: 'text-gletscherblau' },
  'Schritt':  { hex: '#6FA8E8', bg: 'bg-fjordblau',     onBg: 'text-vulkan', text: 'text-fjordblau-hell' },
  'Galopp':   { hex: '#D9A55B', bg: 'bg-sander',        onBg: 'text-vulkan', text: 'text-sander' },
  'Rennpass': { hex: '#B48EE0', bg: 'bg-lupine',        onBg: 'text-vulkan', text: 'text-lupine' },
}

const FALLBACK: GaitColor = {
  hex: '#F0F4F8', bg: 'bg-geysirweiss/40', onBg: 'text-vulkan', text: 'text-geysirweiss/70',
}

/** Farbe zu einer Gangart; erkennt auch Zusätze wie „Tölt (passig)“. */
export function gaitColor(gait: string | null | undefined): GaitColor {
  if (!gait) return FALLBACK
  if (GAIT_COLORS[gait]) return GAIT_COLORS[gait]
  const g = gait.trim().toLowerCase().replace('toelt', 'tölt')
  const key = Object.keys(GAIT_COLORS).find(k => g.startsWith(k.toLowerCase()))
  return key ? GAIT_COLORS[key] : FALLBACK
}
