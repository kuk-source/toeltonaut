import { useEffect, useId, useRef } from 'react'
import type { ReactNode } from 'react'
import { useTranslation } from 'react-i18next'

interface Props {
  title: string
  onClose: () => void
  /** Während einer laufenden Aktion nicht per Esc/Klick daneben schließen */
  busy?: boolean
  children: ReactNode
}

/** Schlichter modaler Dialog im Stil von MetadataEditModal: Esc schließt,
 *  Fokus geht beim Öffnen ins erste Feld und beim Schließen zurück zum Auslöser. */
export default function Dialog({ title, onClose, busy, children }: Props) {
  const { t } = useTranslation()
  const titleId = useId()
  const boxRef = useRef<HTMLDivElement>(null)
  // Beim ersten Rendern merken (vor autoFocus der Kinder), wohin der Fokus zurück soll
  const previousRef = useRef(document.activeElement as HTMLElement | null)

  useEffect(() => {
    const previous = previousRef.current
    const first = boxRef.current?.querySelector<HTMLElement>('input:not([hidden]), select, textarea, button[type="submit"], [autofocus]')
    if (first && !boxRef.current?.contains(document.activeElement)) first.focus()
    return () => { previous?.focus?.() }
  }, [])

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if (e.key === 'Escape' && !busy) onClose() }
    document.addEventListener('keydown', onKey)
    return () => document.removeEventListener('keydown', onKey)
  }, [onClose, busy])

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-vulkan/70 backdrop-blur-sm"
      onClick={(e) => { if (e.target === e.currentTarget && !busy) onClose() }}
    >
      <div
        ref={boxRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/10 shadow-2xl shadow-black/40 w-full max-w-sm mx-4 overflow-hidden"
      >
        <div className="flex items-center justify-between px-6 py-4 border-b border-white/10">
          <h2 id={titleId} className="text-geysirweiss font-semibold text-sm">{title}</h2>
          <button
            type="button"
            onClick={onClose}
            disabled={busy}
            className="text-geysirweiss/60 hover:text-geysirweiss/80 transition-colors text-lg leading-none"
            aria-label={t('common.close')}
          >
            ×
          </button>
        </div>
        <div className="p-6">{children}</div>
      </div>
    </div>
  )
}
