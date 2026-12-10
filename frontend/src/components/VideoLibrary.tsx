import { useState, useEffect, useCallback, useMemo } from 'react'
import { useTranslation } from 'react-i18next'
import { getVideos, deleteJob, getDownloadUrl, getExportUrl, getCocoZipUrl, resetAnnotations, reanalyseJob, reanalyseJobFull } from '../api/client'
import type { VideoEntry } from '../types'
import StatsDashboard from './StatsDashboard'
import AnnotationTool from './AnnotationTool'
import MetadataEditModal from './MetadataEditModal'
import ReanalyseModal from './ReanalyseModal'
import ActionMenu from './ActionMenu'
import type { ActionMenuItem } from './ActionMenu'
import { gaitTranslationKey } from '../utils/gait'

const POLL_INTERVAL = 30_000

// Status labels are now translated at render time via useTranslation
const STATUS_LABEL_KEY: Record<VideoEntry['status'], string> = {
  queued:     'library.statusQueued',
  processing: 'library.statusProcessing',
  done:       'library.statusDone',
  error:      'library.statusError',
  expired:    'library.statusExpired',
}

const STATUS_COLOR: Record<VideoEntry['status'], string> = {
  queued:     'text-geysirweiss/60 bg-lava/60',
  processing: 'text-gletscherblau bg-islandblau/30',
  done:       'text-nordlicht bg-nordlicht/15',
  error:      'text-flaggenrot-text bg-flaggenrot/15',
  expired:    'text-geysirweiss/55 bg-lava/40',
}

const GAIT_OPTIONS = ['Alle', 'Tölt', 'Trab', 'Schritt', 'Galopp', 'Rennpass', 'Gemischt'] as const
type GaitFilter = typeof GAIT_OPTIONS[number]

const STATUS_OPTIONS = ['Alle', 'Fertig', 'Läuft', 'Fehler'] as const
type StatusFilter = typeof STATUS_OPTIONS[number]

const SORT_OPTIONS = [
  { value: 'newest', labelKey: 'library.sortNewest' },
  { value: 'oldest', labelKey: 'library.sortOldest' },
  { value: 'name',   labelKey: 'library.sortName' },
] as const
type SortOption = typeof SORT_OPTIONS[number]['value']

const STATUS_MAP: Record<StatusFilter, VideoEntry['status'] | null> = {
  Alle:   null,
  Fertig: 'done',
  Läuft:  'processing',
  Fehler: 'error',
}

const STATUS_OPTION_LABEL_KEY: Record<StatusFilter, string> = {
  Alle:   'library.filterAll',
  Fertig: 'library.filterDone',
  Läuft:  'library.filterRunning',
  Fehler: 'library.filterError',
}

const GAIT_OPTION_LABEL_KEY: Record<GaitFilter, string | null> = {
  Alle:     'library.filterAll',
  Tölt:     null,
  Trab:     null,
  Schritt:  null,
  Galopp:   null,
  Rennpass: null,
  Gemischt: null,
}

function gaitMatchesFilter(entry: VideoEntry, filter: GaitFilter): boolean {
  if (filter === 'Alle') return true
  // "Gemischt" ist ein Nutzer-Label, nicht vom KI erkannt → immer gait_label prüfen
  if (filter === 'Gemischt') return (entry.gait_label ?? '').toLowerCase() === 'gemischt'
  const gait = (entry.gait_detected ?? entry.gait_label ?? '').toLowerCase()
  return gait.startsWith(filter.toLowerCase()) || (
    filter === 'Tölt' && (gait === 'toelt' || gait === 'tölt')
  )
}

function formatDate(iso: string): string {
  const d = new Date(iso)
  return d.toLocaleDateString('de-DE', { day: '2-digit', month: '2-digit', year: 'numeric' })
    + ' ' + d.toLocaleTimeString('de-DE', { hour: '2-digit', minute: '2-digit' })
}

const CHIP_ACTIVE   = 'bg-islandblau text-geysirweiss'
const CHIP_INACTIVE = 'border border-geysirweiss/15 text-geysirweiss/60 hover:border-gletscherblau/40 hover:text-geysirweiss/70'
const CHIP_BASE     = 'text-xs px-3 py-1 rounded-full font-medium transition-colors cursor-pointer select-none'

const BTN_BASE      = 'text-xs px-3 py-1.5 rounded-lg transition-colors whitespace-nowrap'
const BTN_PRIMARY   = BTN_BASE + ' btn-primary text-geysirweiss'
const BTN_SECONDARY = BTN_BASE + ' border border-geysirweiss/20 text-geysirweiss/70 hover:border-gletscherblau/50 hover:text-gletscherblau'
const BTN_DANGER    = 'text-xs px-2.5 py-1.5 rounded-lg bg-flaggenrot/20 text-flaggenrot-text hover:bg-flaggenrot/35 transition-colors'
const BTN_CANCEL    = 'text-xs px-2.5 py-1.5 rounded-lg bg-geysirweiss/10 text-geysirweiss/70 hover:bg-geysirweiss/20 transition-colors'

interface Props {
  onSelect?: (entry: VideoEntry) => void
}

export default function VideoLibrary({ onSelect }: Props) {
  const { t } = useTranslation()
  const [videos, setVideos]           = useState<VideoEntry[]>([])
  const [loading, setLoading]         = useState(true)
  const [deletingId, setDeletingId]   = useState<string | null>(null)
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null)
  const [deleteErrorId, setDeleteErrorId]     = useState<string | null>(null)
  const [annotatingId, setAnnotatingId]       = useState<string | null>(null)
  const [editingId, setEditingId]             = useState<string | null>(null)
  const [confirmResetId, setConfirmResetId]   = useState<string | null>(null)
  const [resettingId, setResettingId]         = useState<string | null>(null)
  const [resetErrorId, setResetErrorId]       = useState<string | null>(null)
  const [reanalysingId, setReanalysingId]     = useState<string | null>(null)
  const [reanalyseOkId, setReanalyseOkId]     = useState<string | null>(null)
  const [reanalyseModalId, setReanalyseModalId] = useState<string | null>(null)
  const [reanalyseError, setReanalyseError]   = useState<{ jobId: string; message: string } | null>(null)

  const [gaitFilter,   setGaitFilter]   = useState<GaitFilter>('Alle')
  const [statusFilter, setStatusFilter] = useState<StatusFilter>('Alle')
  const [visibleCount, setVisibleCount] = useState(12)
  const [sortBy,       setSortBy]       = useState<SortOption>('newest')
  const [search,       setSearch]       = useState('')

  const fetchVideos = useCallback(async () => {
    try {
      const data = await getVideos()
      setVideos(data)
    } catch {
      // stale data bleibt sichtbar
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    void fetchVideos()
    const id = setInterval(() => void fetchVideos(), POLL_INTERVAL)
    return () => clearInterval(id)
  }, [fetchVideos])

  const handleDelete = async (jobId: string) => {
    setConfirmDeleteId(null)
    setDeleteErrorId(null)
    setDeletingId(jobId)
    try {
      await deleteJob(jobId)
      setVideos(v => v.filter(e => e.job_id !== jobId))
    } catch {
      setDeleteErrorId(jobId)
    } finally {
      setDeletingId(null)
    }
  }

  const handleMetadataSave = (jobId: string, updated: Partial<VideoEntry>) => {
    setVideos(v => v.map(e => e.job_id === jobId ? { ...e, ...updated } : e))
  }

  const handleResetAnnotations = async (jobId: string) => {
    setConfirmResetId(null)
    setResetErrorId(null)
    setResettingId(jobId)
    try {
      await resetAnnotations(jobId)
      setVideos(v => v.map(e => e.job_id === jobId ? { ...e, is_annotated: false } : e))
    } catch {
      setResetErrorId(jobId)
    } finally {
      setResettingId(null)
    }
  }

  const handleReanalyse = async (jobId: string, mode: 'gait-only' | 'full', file?: File) => {
    setReanalyseModalId(null)
    setReanalyseError(null)
    setReanalysingId(jobId)
    try {
      if (mode === 'full') {
        if (!file) return
        await reanalyseJobFull(jobId, file)
        void fetchVideos()   // Status „Warteschlange“ sofort zeigen
      } else {
        await reanalyseJob(jobId, mode)
      }
      setReanalyseOkId(jobId)
      setTimeout(() => { setReanalyseOkId(null); void fetchVideos() }, 3000)
    } catch (e) {
      // Volle Neuanalyse: Meldung zeigen (z. B. „Video passt nicht zum ursprünglichen Upload“)
      if (mode === 'full') setReanalyseError({ jobId, message: e instanceof Error ? e.message : String(e) })
    }
    finally { setReanalysingId(null) }
  }

  const reanalyseBusy = (entry: VideoEntry) =>
    reanalysingId === entry.job_id || reanalyseOkId === entry.job_id

  const openReanalyse = (jobId: string) => {
    setReanalyseError(null)
    setReanalyseModalId(jobId)
  }

  const moreButtonId = (jobId: string) => `library-more-${jobId}`
  /** Nach Abbruch einer Bestätigung den Fokus an den „Mehr“-Button zurückgeben */
  const refocusMore = (jobId: string) => {
    requestAnimationFrame(() => document.getElementById(moreButtonId(jobId))?.focus())
  }

  /** Nebenaktionen im „Mehr“-Menü – destruktive landen automatisch unten (abgesetzt) */
  const menuItems = (entry: VideoEntry): ActionMenuItem[] => {
    const id = entry.job_id
    const items: ActionMenuItem[] = []
    if (entry.status === 'done') {
      if (!reanalyseBusy(entry)) {
        items.push({ key: 'reanalyse', label: t('library.reanalyse'), onSelect: () => openReanalyse(id) })
      }
      items.push(
        { key: 'edit', label: t('metadata.title'), onSelect: () => setEditingId(id) },
        {
          key: 'export', label: t('library.exportJson'), title: t('library.exportTitle'),
          href: getExportUrl(id), download: `toeltonaut_export_${id.slice(0, 8)}.json`,
        },
        {
          key: 'coco', label: t('library.cocoZip'), title: t('library.cocoTitle'),
          href: getCocoZipUrl(id), download: `toeltonaut_coco_${id.slice(0, 8)}.zip`,
        },
        {
          key: 'reset', label: t('library.annotResetTitle'), destructive: true,
          onSelect: () => { setResetErrorId(null); setConfirmResetId(id) },
        },
      )
    }
    if (entry.status === 'processing' || entry.status === 'queued') {
      items.push({ key: 'edit', label: t('metadata.title'), onSelect: () => setEditingId(id) })
    }
    items.push({
      key: 'delete', label: t('library.delete'), destructive: true,
      onSelect: () => { setDeleteErrorId(null); setConfirmDeleteId(id) },
    })
    return items
  }

  const filtered = useMemo(() => {
    setVisibleCount(12)
    let list = videos.slice()

    if (gaitFilter !== 'Alle') {
      list = list.filter(e => gaitMatchesFilter(e, gaitFilter))
    }

    const statusTarget = STATUS_MAP[statusFilter]
    if (statusTarget !== null) {
      list = list.filter(e => e.status === statusTarget)
    }

    if (search.trim() !== '') {
      const q = search.trim().toLowerCase()
      list = list.filter(e =>
        e.filename.toLowerCase().includes(q) ||
        (e.horse_name ?? '').toLowerCase().includes(q)
      )
    }

    list.sort((a, b) => {
      if (sortBy === 'newest') return new Date(b.created_at).getTime() - new Date(a.created_at).getTime()
      if (sortBy === 'oldest') return new Date(a.created_at).getTime() - new Date(b.created_at).getTime()
      const nameA = (a.horse_name ?? a.filename).toLowerCase()
      const nameB = (b.horse_name ?? b.filename).toLowerCase()
      return nameA.localeCompare(nameB, 'de')
    })

    return list
  }, [videos, gaitFilter, statusFilter, sortBy, search])

  const filtersActive =
    gaitFilter !== 'Alle' || statusFilter !== 'Alle' || search.trim() !== ''

  if (loading) {
    return (
      <div className="w-full max-w-4xl mx-auto mt-2">
        <div className="text-geysirweiss/55 text-sm text-center py-8">{t('library.loading')}</div>
      </div>
    )
  }

  return (
    <>
    <section className="w-full max-w-4xl mx-auto mt-2">
      <h3 className="island-kicker text-geysirweiss/70 text-xs uppercase tracking-widest font-semibold mb-4 px-1">
        {t('library.title')}
      </h3>

      {videos.length > 0 && <StatsDashboard videos={videos} />}

      {/* Filter-Leiste */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 mb-4 mt-5 px-1">
        {/* Gangart-Filter */}
        <div className="flex flex-wrap gap-1.5">
          {GAIT_OPTIONS.map(g => (
            <button
              key={g}
              onClick={() => setGaitFilter(g)}
              className={[CHIP_BASE, gaitFilter === g ? CHIP_ACTIVE : CHIP_INACTIVE].join(' ')}
            >
              {GAIT_OPTION_LABEL_KEY[g] ? t(GAIT_OPTION_LABEL_KEY[g]!) : g}
            </button>
          ))}
        </div>

        <div className="w-px h-4 bg-lava/60 hidden sm:block" />

        {/* Status-Filter */}
        <div className="flex flex-wrap gap-1.5">
          {STATUS_OPTIONS.map(s => (
            <button
              key={s}
              onClick={() => setStatusFilter(s)}
              className={[CHIP_BASE, statusFilter === s ? CHIP_ACTIVE : CHIP_INACTIVE].join(' ')}
            >
              {t(STATUS_OPTION_LABEL_KEY[s])}
            </button>
          ))}
        </div>

        <div className="w-px h-4 bg-lava/60 hidden sm:block" />

        {/* Sortierung */}
        <select
          value={sortBy}
          onChange={e => setSortBy(e.target.value as SortOption)}
          className="text-xs bg-lava border border-feldrand text-geysirweiss/70 rounded-lg px-2 py-1 focus:outline-none focus:border-gletscherblau/40 cursor-pointer"
        >
          {SORT_OPTIONS.map(o => (
            <option key={o.value} value={o.value}>{t(o.labelKey)}</option>
          ))}
        </select>

        {/* Such-Input */}
        <div className="relative">
          <input
            type="text"
            value={search}
            onChange={e => setSearch(e.target.value)}
            placeholder={t('library.searchPlaceholder')}
            className="text-xs bg-lava border border-feldrand text-geysirweiss/80 placeholder-geysirweiss/50 rounded-lg pl-2.5 pr-6 py-1 w-36 focus:outline-none focus:border-gletscherblau/40 focus:w-44 transition-all"
          />
          {search !== '' && (
            <button
              onClick={() => setSearch('')}
              className="absolute right-1.5 top-1/2 -translate-y-1/2 text-geysirweiss/55 hover:text-geysirweiss/70 transition-colors leading-none"
              aria-label={t('library.searchReset')}
            >
              ×
            </button>
          )}
        </div>
      </div>

      {/* Ergebnis-Zähler */}
      <div className="text-geysirweiss/55 text-xs px-1 mb-3">
        {filtersActive
          ? t('library.videosFiltered', { shown: filtered.length, total: videos.length })
          : t('library.videos', { count: videos.length })}
      </div>

      {videos.length === 0 ? (
        <div className="flex flex-col items-center gap-3 py-14 text-center bg-lava/40 rounded-2xl border border-lava">
          <div className="text-4xl select-none opacity-40">📂</div>
          <p className="text-geysirweiss/60 text-sm">{t('library.empty')}</p>
        </div>
      ) : filtered.length === 0 ? (
        <div className="flex flex-col items-center gap-3 py-10 text-center bg-lava/40 rounded-2xl border border-lava">
          <p className="text-geysirweiss/60 text-sm">{t('library.noMatch')}</p>
          <button
            onClick={() => { setGaitFilter('Alle'); setStatusFilter('Alle'); setSearch('') }}
            className="text-xs text-gletscherblau/70 hover:text-gletscherblau transition-colors underline underline-offset-2"
          >
            {t('library.resetFilter')}
          </button>
        </div>
      ) : (
        <ul className="space-y-3">
          {filtered.slice(0, visibleCount).map(entry => (
            <li
              key={entry.job_id}
              className={[
                'bg-lava rounded-xl border border-geysirweiss/5 border-l-[3px] px-4 sm:px-5 py-4 flex flex-col sm:flex-row sm:items-center gap-3 sm:gap-4 transition-colors',
                entry.status === 'done' ? 'border-l-islandblau-hell'
                  : entry.status === 'error' ? 'border-l-flaggenrot'
                  : entry.status === 'processing' || entry.status === 'queued' ? 'border-l-gletscherblau/50'
                  : 'border-l-geysirweiss/15',
                entry.status === 'done' && onSelect
                  ? 'cursor-pointer hover:border-gletscherblau/40 hover:border-l-gletscherblau hover:bg-[#33334a]'
                  : '',
              ].join(' ')}
              onClick={() => {
                if (entry.status === 'done' && onSelect) onSelect(entry)
              }}
            >
              <div className="flex-1 min-w-0 w-full space-y-1">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="text-geysirweiss font-medium text-sm truncate max-w-[60vw] sm:max-w-xs">
                    {entry.horse_name ?? entry.filename}
                  </span>
                  {entry.horse_name && (
                    <span className="text-geysirweiss/60 text-xs truncate">{entry.filename}</span>
                  )}
                  {/* Kurz-ID: gleichnamige Videos (z. B. Neuanalysen) unterscheidbar machen */}
                  <span className="text-geysirweiss/55 text-[11px] font-mono" title={entry.job_id}>#{entry.job_id.slice(0, 8)}</span>
                  {entry.is_training_contribution && (
                    <span className="text-nordlicht text-xs px-1.5 py-0.5 rounded bg-nordlicht/15 font-medium leading-none">
                      {t('library.trainingBadge')}
                    </span>
                  )}
                  {entry.training_consent && (
                    <span title={t('upload.trainingConsent')} className="text-nordlicht text-xs px-1.5 py-0.5 rounded border border-nordlicht/30 font-medium leading-none">
                      {t('library.trainingConsentBadge')}
                    </span>
                  )}
                  {entry.is_annotated && (
                    <span className="text-gletscherblau text-xs px-1.5 py-0.5 rounded bg-islandblau/20 font-medium leading-none">
                      {t('library.annotatedBadge')}
                    </span>
                  )}
                </div>

                <div className="flex items-center gap-3 flex-wrap">
                  <span className={[
                    'text-xs px-2 py-0.5 rounded-full font-medium',
                    STATUS_COLOR[entry.status],
                  ].join(' ')}>
                    {t(STATUS_LABEL_KEY[entry.status])}
                  </span>

                  {/* Nutzer-Label: primäre Gangart-Anzeige */}
                  {entry.gait_label
                    ? entry.gait_label.split(',').map(g => g.trim()).filter(Boolean).map(g => (
                        <span key={g} className={[
                          'text-xs px-1.5 py-0.5 rounded font-medium',
                          g.toLowerCase() === 'tölt' || g.toLowerCase() === 'toelt'
                            ? 'text-nordlicht bg-nordlicht/10'
                            : 'text-gletscherblau bg-islandblau/15',
                        ].join(' ')}>
                          {gaitTranslationKey(g) ? t(gaitTranslationKey(g)!) : g}
                        </span>
                      ))
                    : entry.gait_detected && entry.gait_detected !== 'Unbekannt' && (
                        <span className="text-xs text-gletscherblau/70">
                          {gaitTranslationKey(entry.gait_detected) ? t(gaitTranslationKey(entry.gait_detected)!) : entry.gait_detected}
                        </span>
                      )
                  }

                  {/* KI-Abweichung: nur wenn KI zu anderem Ergebnis kam */}
                  {(() => {
                    const label = entry.gait_label
                    const det = entry.gait_detected
                    if (!label || label.includes(',') || !det || det === 'Unbekannt') return null
                    if (label.trim().toLowerCase() === det.toLowerCase()) return null
                    return (
                      <span
                        title={t('job.aiMismatchTooltip')}
                        className="text-xs px-1.5 py-0.5 rounded border border-amber-500/40 text-amber-400/80 cursor-help"
                      >
                        ⚠ {t('job.aiMismatch', { gait: det })}
                      </span>
                    )
                  })()}


                  {entry.status === 'processing' && (
                    <span className="text-geysirweiss/60 text-xs">{entry.progress}%</span>
                  )}

                  <span className="text-geysirweiss/55 text-xs">{formatDate(entry.created_at)}</span>
                </div>
              </div>

              <div
                className="flex flex-wrap items-center justify-end gap-2 sm:shrink-0"
                onClick={(e) => e.stopPropagation()}
              >
                {reanalyseError?.jobId === entry.job_id && (
                  <span className="text-xs text-flaggenrot-text max-w-[16rem] truncate" title={reanalyseError.message}>
                    {reanalyseError.message}
                  </span>
                )}
                {reanalysingId === entry.job_id && (
                  <span className="text-xs text-gletscherblau/70 px-1">{t('library.reanalysing')}</span>
                )}
                {reanalyseOkId === entry.job_id && (
                  <span className="text-xs text-nordlicht px-1">{t('library.reanalyseOk')}</span>
                )}

                {/* Hauptaktionen (max. 3 sichtbar) */}
                {entry.status === 'done' && (<>
                  {onSelect && (
                    <button
                      type="button"
                      onClick={() => onSelect(entry)}
                      className={BTN_PRIMARY}
                    >
                      {t('library.open')}
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => setAnnotatingId(entry.job_id)}
                    className={BTN_SECONDARY}
                  >
                    {t('library.annotate')}
                  </button>
                  <a
                    href={getDownloadUrl(entry.job_id)}
                    download
                    className={BTN_SECONDARY}
                  >
                    {t('library.download')}
                  </a>
                </>)}
                {/* Ausgabe abgelaufen / Fehler: nur volle Neuanalyse mit Originalvideo */}
                {(entry.status === 'expired' || entry.status === 'error') && !reanalyseBusy(entry) && (
                  <button
                    type="button"
                    onClick={() => openReanalyse(entry.job_id)}
                    className={BTN_PRIMARY}
                    title={reanalyseError?.jobId === entry.job_id ? reanalyseError.message : undefined}
                  >
                    {t('library.reanalyse')}
                  </button>
                )}

                {/* Status/Bestätigung destruktiver Aktionen – ersetzt das Menü, solange aktiv */}
                {deletingId === entry.job_id || resettingId === entry.job_id ? (
                  <span className="text-xs text-geysirweiss/55 px-2">…</span>
                ) : deleteErrorId === entry.job_id ? (
                  <div className="flex items-center gap-1.5">
                    <span className="text-xs text-flaggenrot-text">{t('library.deleteError')}</span>
                    <button
                      type="button"
                      autoFocus
                      onClick={() => { setDeleteErrorId(null); setConfirmDeleteId(entry.job_id) }}
                      className={BTN_DANGER}
                    >
                      {t('library.deleteRetry')}
                    </button>
                    <button
                      type="button"
                      onClick={() => { setDeleteErrorId(null); refocusMore(entry.job_id) }}
                      className={BTN_CANCEL}
                    >
                      {t('common.cancel')}
                    </button>
                  </div>
                ) : confirmDeleteId === entry.job_id ? (
                  <div className="flex items-center gap-1.5" role="group" aria-label={t('library.delete')}>
                    <span className="text-xs text-flaggenrot-text">{t('library.deleteConfirm')}</span>
                    <button
                      type="button"
                      onClick={() => void handleDelete(entry.job_id)}
                      className={BTN_DANGER + ' font-medium'}
                    >
                      {t('library.deleteYes')}
                    </button>
                    <button
                      type="button"
                      autoFocus
                      onClick={() => { setConfirmDeleteId(null); refocusMore(entry.job_id) }}
                      className={BTN_CANCEL}
                    >
                      {t('library.deleteNo')}
                    </button>
                  </div>
                ) : resetErrorId === entry.job_id ? (
                  <div className="flex items-center gap-1.5">
                    <span className="text-xs text-flaggenrot-text">{t('library.annotResetError')}</span>
                    <button
                      type="button"
                      autoFocus
                      onClick={() => { setResetErrorId(null); setConfirmResetId(entry.job_id) }}
                      className={BTN_DANGER}
                    >
                      {t('library.annotResetRetry')}
                    </button>
                    <button
                      type="button"
                      onClick={() => { setResetErrorId(null); refocusMore(entry.job_id) }}
                      className={BTN_CANCEL}
                    >
                      {t('common.cancel')}
                    </button>
                  </div>
                ) : confirmResetId === entry.job_id ? (
                  <div className="flex items-center gap-1.5" role="group" aria-label={t('library.annotResetTitle')}>
                    <span className="text-xs text-flaggenrot-text">{t('library.annotResetConfirm')}</span>
                    <button
                      type="button"
                      onClick={() => void handleResetAnnotations(entry.job_id)}
                      className={BTN_DANGER + ' font-medium'}
                    >
                      {t('library.annotResetYes')}
                    </button>
                    <button
                      type="button"
                      autoFocus
                      onClick={() => { setConfirmResetId(null); refocusMore(entry.job_id) }}
                      className={BTN_CANCEL}
                    >
                      {t('library.annotResetNo')}
                    </button>
                  </div>
                ) : (
                  <ActionMenu
                    buttonId={moreButtonId(entry.job_id)}
                    label={t('library.more')}
                    ariaLabel={t('library.moreActions', { name: entry.horse_name ?? entry.filename })}
                    items={menuItems(entry)}
                  />
                )}
              </div>
            </li>
          ))}
        </ul>
      )}

      {visibleCount < filtered.length && (
        <div className="flex justify-center mt-4">
          <button
            onClick={() => setVisibleCount(n => n + 12)}
            className="text-xs px-4 py-2 rounded-lg border border-lava/60 text-geysirweiss/60 hover:border-gletscherblau/40 hover:text-geysirweiss/70 transition-colors"
          >
            {t('library.loadMore', { count: filtered.length - visibleCount })}
          </button>
        </div>
      )}
    </section>

    {annotatingId && (
      <AnnotationTool jobId={annotatingId} onClose={() => setAnnotatingId(null)} />
    )}
    {reanalyseModalId && (
      <ReanalyseModal
        onClose={() => setReanalyseModalId(null)}
        onConfirm={(mode, file) => void handleReanalyse(reanalyseModalId, mode, file)}
        fullOnly={videos.find(e => e.job_id === reanalyseModalId)?.status !== 'done'}
      />
    )}
    {editingId && (() => {
      const entry = videos.find(e => e.job_id === editingId)
      return entry ? (
        <MetadataEditModal
          entry={entry}
          onSave={(updated) => handleMetadataSave(editingId, updated)}
          onClose={() => setEditingId(null)}
        />
      ) : null
    })()}
    </>
  )
}
