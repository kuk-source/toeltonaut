import { useCallback, useEffect, useId, useRef, useState } from 'react'
import type { KeyboardEvent as ReactKeyboardEvent } from 'react'

export interface ActionMenuItem {
  key: string
  label: string
  /** Aktion beim Auswählen (Button-Eintrag) */
  onSelect?: () => void
  /** Link-Eintrag (z. B. Download) statt Button */
  href?: string
  download?: string | boolean
  title?: string
  /** Destruktive Aktion: wird unten, abgesetzt und in Flaggenrot dargestellt */
  destructive?: boolean
  /** Nicht verfügbar: bleibt fokussierbar (aria-disabled), löst aber nichts aus */
  disabled?: boolean
}

interface Props {
  /** Sichtbarer Text des Auslöse-Buttons (z. B. „Mehr“) */
  label: string
  /** Zugänglicher Name des Auslöse-Buttons (z. B. „Weitere Aktionen für Kappi“) */
  ariaLabel?: string
  items: ActionMenuItem[]
  /** DOM-ID des Auslöse-Buttons – erlaubt, den Fokus später gezielt zurückzugeben */
  buttonId?: string
  /** Zusätzliche Klassen für den Text des Auslöse-Buttons (z. B. Kürzen auf schmalen Bildschirmen) */
  labelClassName?: string
}

/**
 * Aufklappmenü nach WAI-ARIA „Menu Button“-Muster:
 * Enter/Space/Pfeil öffnet, Pfeiltasten/Home/End navigieren, Esc schließt und gibt
 * den Fokus an den Button zurück, Tab oder Klick außerhalb schließt.
 */
export default function ActionMenu({ label, ariaLabel, items, buttonId, labelClassName }: Props) {
  const [open, setOpen] = useState(false)
  const rootRef = useRef<HTMLDivElement>(null)
  const buttonRef = useRef<HTMLButtonElement>(null)
  const itemRefs = useRef<(HTMLElement | null)[]>([])
  const menuId = useId()
  const autoId = useId()
  const triggerId = buttonId ?? autoId

  // Nicht-destruktive zuerst, destruktive unten (abgesetzt)
  const normal = items.filter(i => !i.destructive)
  const destructive = items.filter(i => i.destructive)
  const ordered = [...normal, ...destructive]

  const focusItem = useCallback((idx: number) => {
    const n = itemRefs.current.length
    if (n === 0) return
    itemRefs.current[((idx % n) + n) % n]?.focus()
  }, [])

  const openMenu = (focusIdx: number) => {
    setOpen(true)
    // Nach dem Rendern fokussieren
    requestAnimationFrame(() => focusItem(focusIdx))
  }

  const close = useCallback((returnFocus: boolean) => {
    setOpen(false)
    if (returnFocus) buttonRef.current?.focus()
  }, [])

  // Klick außerhalb schließt
  useEffect(() => {
    if (!open) return
    const onDown = (e: MouseEvent | TouchEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) close(false)
    }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('touchstart', onDown)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('touchstart', onDown)
    }
  }, [open, close])

  const onButtonKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === 'ArrowDown') { e.preventDefault(); openMenu(0) }
    else if (e.key === 'ArrowUp') { e.preventDefault(); openMenu(ordered.length - 1) }
    else if (e.key === 'Escape' && open) { e.preventDefault(); close(true) }
  }

  const onMenuKeyDown = (e: ReactKeyboardEvent<HTMLDivElement>) => {
    const current = itemRefs.current.findIndex(el => el === document.activeElement)
    switch (e.key) {
      case 'ArrowDown': e.preventDefault(); focusItem(current + 1); break
      case 'ArrowUp':   e.preventDefault(); focusItem(current - 1); break
      case 'Home':      e.preventDefault(); focusItem(0); break
      case 'End':       e.preventDefault(); focusItem(ordered.length - 1); break
      case 'Escape':    e.preventDefault(); e.stopPropagation(); close(true); break
      case 'Tab':       close(false); break
      case ' ':
        // Space aktiviert auch Link-Einträge (Buttons machen das nativ)
        if (document.activeElement instanceof HTMLAnchorElement) {
          e.preventDefault(); document.activeElement.click()
        }
        break
    }
  }

  const itemClass = (destructiveItem: boolean, disabledItem: boolean) => [
    'block w-full text-left text-sm px-3 py-2 rounded-md transition-colors focus:outline-none focus-visible:ring-1',
    disabledItem
      ? 'text-geysirweiss/50 cursor-not-allowed focus:bg-geysirweiss/5 focus-visible:ring-geysirweiss/30'
      : destructiveItem
      ? 'text-flaggenrot-text hover:bg-flaggenrot/15 focus:bg-flaggenrot/15 focus-visible:ring-flaggenrot-text/60'
      : 'text-geysirweiss/80 hover:bg-geysirweiss/10 hover:text-geysirweiss focus:bg-geysirweiss/10 focus:text-geysirweiss focus-visible:ring-gletscherblau/60',
  ].join(' ')

  itemRefs.current = []
  const renderItem = (item: ActionMenuItem, idx: number) => {
    const common = {
      role: 'menuitem' as const,
      tabIndex: -1,
      title: item.title,
      className: itemClass(!!item.destructive, !!item.disabled),
      'aria-disabled': item.disabled || undefined,
    }
    const setRef = (el: HTMLElement | null) => { itemRefs.current[idx] = el }
    if (item.href) {
      return (
        <a
          key={item.key}
          ref={setRef}
          href={item.href}
          download={item.download}
          onClick={() => { item.onSelect?.(); close(true) }}
          {...common}
        >
          {item.label}
        </a>
      )
    }
    return (
      <button
        key={item.key}
        ref={setRef}
        type="button"
        onClick={() => { if (item.disabled) return; close(true); item.onSelect?.() }}
        {...common}
      >
        {item.label}
      </button>
    )
  }

  return (
    <div ref={rootRef} className="relative">
      <button
        ref={buttonRef}
        id={triggerId}
        type="button"
        aria-haspopup="menu"
        aria-expanded={open}
        aria-controls={open ? menuId : undefined}
        aria-label={ariaLabel}
        onClick={() => (open ? close(false) : openMenu(0))}
        onKeyDown={onButtonKeyDown}
        className={[
          'text-xs px-3 py-1.5 rounded-lg border transition-colors flex items-center gap-1',
          open
            ? 'border-gletscherblau/60 text-gletscherblau'
            : 'border-geysirweiss/20 text-geysirweiss/70 hover:border-gletscherblau/50 hover:text-gletscherblau',
        ].join(' ')}
      >
        <span className={labelClassName}>{label}</span>
        <span aria-hidden="true" className="text-[10px] leading-none">▾</span>
      </button>

      {open && (
        <div
          id={menuId}
          role="menu"
          aria-labelledby={triggerId}
          onKeyDown={onMenuKeyDown}
          className="absolute right-0 top-full mt-1 z-30 w-max min-w-[12rem] max-w-[calc(100vw-2rem)] bg-vulkan border border-geysirweiss/15 rounded-lg shadow-xl shadow-black/40 p-1 animate-fadeIn"
        >
          {normal.map((item, i) => renderItem(item, i))}
          {normal.length > 0 && destructive.length > 0 && (
            <div role="separator" className="my-1 border-t border-geysirweiss/15" />
          )}
          {destructive.map((item, i) => renderItem(item, normal.length + i))}
        </div>
      )}
    </div>
  )
}
