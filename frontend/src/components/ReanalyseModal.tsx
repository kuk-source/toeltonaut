import { useState, useEffect, useRef } from 'react'
import { useTranslation } from 'react-i18next'

type Mode = 'gait-only' | 'full'

const ALLOWED_EXT = ['.mp4', '.mov', '.avi', '.mkv', '.webm']

interface Props {
  onClose: () => void
  /** mode 'full' liefert immer das erneut ausgewählte Originalvideo mit */
  onConfirm: (mode: Mode, file?: File) => void
  /** Nur volle Neuanalyse anbieten (z. B. Ausgabe abgelaufen oder Fehler) */
  fullOnly?: boolean
}

const MODE_DEFS: {
  id: Mode
  titleKey: string
  descKey: string
  durationKey: string
  durationColor: string
  detailKey: string
}[] = [
  {
    id: 'gait-only',
    titleKey: 'reanalyse.modeQuickTitle',
    descKey: 'reanalyse.modeQuickDesc',
    durationKey: 'reanalyse.modeQuickDuration',
    durationColor: 'text-nordlicht bg-nordlicht/15',
    detailKey: 'reanalyse.modeQuickDetail',
  },
  {
    id: 'full',
    titleKey: 'reanalyse.modeFullTitle',
    descKey: 'reanalyse.modeFullDesc',
    durationKey: 'reanalyse.modeFullDuration',
    durationColor: 'text-gletscherblau bg-islandblau/30',
    detailKey: 'reanalyse.modeFullDetail',
  },
]

export default function ReanalyseModal({ onClose, onConfirm, fullOnly = false }: Props) {
  const { t } = useTranslation()
  const [selected, setSelected] = useState<Mode>(fullOnly ? 'full' : 'gait-only')
  const [file, setFile] = useState<File | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const modes = fullOnly ? MODE_DEFS.filter(m => m.id === 'full') : MODE_DEFS
  const canStart = selected === 'gait-only' || file !== null

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose])

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-vulkan/75 backdrop-blur-sm
                 animate-[fadeIn_150ms_ease-out]"
      onClick={(e) => { if (e.target === e.currentTarget) onClose() }}
      role="dialog"
      aria-modal="true"
      aria-labelledby="reanalyse-title"
    >
      <div className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/10 shadow-2xl shadow-black/40 w-full max-w-sm mx-4 overflow-hidden">

        {/* Header */}
        <div className="flex items-center justify-between px-6 py-4 border-b border-white/10">
          <h2 id="reanalyse-title" className="text-geysirweiss font-semibold text-sm">
            {t('reanalyse.title')}
          </h2>
          <button
            onClick={onClose}
            className="text-geysirweiss/60 hover:text-geysirweiss/80 transition-colors text-lg leading-none"
            aria-label={t('common.close')}
          >
            ×
          </button>
        </div>

        {/* Mode Cards */}
        <div className="p-4 space-y-3">
          {modes.map((m) => {
            const isActive = selected === m.id
            return (
              <button
                key={m.id}
                onClick={() => setSelected(m.id)}
                className={[
                  'w-full text-left rounded-xl border px-4 py-3.5 transition-all',
                  isActive
                    ? 'border-gletscherblau bg-islandblau/20 shadow-[0_0_0_1px_#A8D8EA33]'
                    : 'border-white/10 hover:border-white/20 bg-vulkan/40',
                ].join(' ')}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className={`font-semibold text-sm ${isActive ? 'text-gletscherblau' : 'text-geysirweiss'}`}>
                    {t(m.titleKey)}
                  </span>
                  <span className={`text-xs font-medium px-2 py-0.5 rounded-full ${m.durationColor}`}>
                    {t(m.durationKey)}
                  </span>
                </div>
                <p className="text-geysirweiss/70 text-xs leading-relaxed">{t(m.descKey)}</p>
                <p className="text-geysirweiss/55 text-xs mt-1">{t(m.detailKey)}</p>
              </button>
            )
          })}

          {/* Volle Neuanalyse braucht das Originalvideo erneut */}
          {selected === 'full' && (
            <div className="rounded-xl border border-white/10 bg-vulkan/40 px-4 py-3 space-y-2">
              <p className="text-geysirweiss/60 text-xs leading-relaxed">{t('reanalyse.fullNeedsOriginal')}</p>
              <input
                ref={fileInput}
                type="file"
                accept={ALLOWED_EXT.join(',')}
                className="hidden"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
              <button
                type="button"
                onClick={() => fileInput.current?.click()}
                className="w-full text-xs px-3 py-2 rounded-lg border border-gletscherblau/40 text-gletscherblau hover:bg-islandblau/20 transition-colors truncate"
              >
                {file ? file.name : t('reanalyse.chooseOriginal')}
              </button>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex gap-3 px-4 pb-4">
          <button
            onClick={() => { if (canStart) onConfirm(selected, selected === 'full' ? file ?? undefined : undefined) }}
            disabled={!canStart}
            className="flex-1 bg-nordlicht hover:bg-nordlicht/80 disabled:opacity-40 disabled:cursor-not-allowed text-vulkan font-semibold py-2.5 rounded-lg text-sm transition-colors"
          >
            {t('reanalyse.start')}
          </button>
          <button
            onClick={onClose}
            className="flex-1 border border-white/10 text-geysirweiss/60 hover:text-geysirweiss/80 hover:border-white/20 py-2.5 rounded-lg text-sm transition-colors"
          >
            {t('common.cancel')}
          </button>
        </div>

      </div>
    </div>
  )
}
