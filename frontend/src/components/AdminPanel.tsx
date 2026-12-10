import { useEffect, useState } from 'react'
import { useTranslation } from 'react-i18next'
import { adminResetAll, downloadAdminBackupFull, downloadAdminBackupLearned, downloadBulkCocoExport, getAdminAccess, HttpError, startDatasetImport } from '../api/client'
import type { AdminAccess } from '../api/client'
import LernStatus from './LernStatus'
import UserAdmin from './UserAdmin'

const WIKIMEDIA_CATEGORIES = [
  'Tolting Icelandic horses',
  'Icelandic horse',
  'Icelandic horses in motion',
]

interface Props {
  onReset: () => void
  /** ID des angemeldeten Benutzers (null = lokaler Admin ohne Konto) */
  currentUserId?: number | null
}

export default function AdminPanel({ onReset, currentUserId = null }: Props) {
  const { t } = useTranslation()
  const [showConfirm, setShowConfirm] = useState(false)
  const [loading, setLoading] = useState(false)
  const [result, setResult] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  // null = unbekannt/lädt. Admin = angemeldetes Admin-Konto oder lokaler Notfall-Admin (LOCAL_ADMIN).
  const [access, setAccess] = useState<AdminAccess | null>(null)
  const [accessError, setAccessError] = useState(false)
  useEffect(() => {
    getAdminAccess().then(setAccess).catch(() => setAccessError(true))
  }, [])

  /** 401/403 in verständliche Hinweise übersetzen, sonst Backend-Meldung zeigen. */
  const describe = (e: unknown, fallback: string): string => {
    if (e instanceof HttpError && (e.status === 401 || e.status === 403)) {
      return access?.local_admin_enabled ? t('admin.errorNotLocal') : t('admin.errorNoAdmin')
    }
    if (e instanceof TypeError) return t('admin.errorNetwork')
    return e instanceof Error ? e.message : fallback
  }

  const download = async (fn: () => Promise<void>) => {
    setError(null)
    try {
      await fn()
    } catch (e) {
      setError(describe(e, t('admin.resultError')))
    }
  }

  // Dataset-Import-State
  const [importCategory, setImportCategory] = useState(WIKIMEDIA_CATEGORIES[0])
  const [importMaxImages, setImportMaxImages] = useState(20)
  const [importLoading, setImportLoading] = useState(false)
  const [importResult, setImportResult] = useState<string | null>(null)
  const [importError, setImportError] = useState<string | null>(null)

  const handleReset = async () => {
    setLoading(true)
    setError(null)
    try {
      const r = await adminResetAll()
      setShowConfirm(false)
      setResult(t('admin.resultOk', { videos: r.deleted_videos, files: r.deleted_files }))
      onReset()
    } catch (e) {
      setShowConfirm(false)
      setError(describe(e, t('admin.resultError')))
    } finally {
      setLoading(false)
    }
  }

  const handleDatasetImport = async () => {
    setImportLoading(true)
    setImportResult(null)
    setImportError(null)
    try {
      const res = await startDatasetImport({
        category: importCategory,
        max_images: importMaxImages,
      })
      setImportResult(t('admin.datasetImportStarted', { message: res.message }))
    } catch (e) {
      setImportError(describe(e, t('admin.datasetImportError')))
    } finally {
      setImportLoading(false)
    }
  }

  return (
    <>
      {(accessError || (access && !access.is_admin)) && (
        <div className="text-xs border rounded-lg px-3 py-2 text-yellow-300 bg-yellow-500/10 border-yellow-500/25" role="status">
          {accessError
            ? t('admin.errorNetwork')
            : access?.local_admin_enabled ? t('admin.errorNotLocal') : t('admin.loginRequired')}
        </div>
      )}
      {access?.is_admin && (
        <>
          <UserAdmin currentUserId={currentUserId} />
          <hr className="border-lava/40 my-2" />
        </>
      )}
      <LernStatus />

      <hr className="border-lava/40 my-2" />

      {/* Dataset-Import */}
      <div className="space-y-3">
        <h3 className="island-kicker text-geysirweiss/70 text-xs uppercase tracking-widest font-semibold">
          {t('admin.datasetImportTitle')}
        </h3>
        <p className="text-geysirweiss/60 text-xs leading-relaxed">
          {t('admin.datasetImportDesc')}
        </p>

        <div className="island-card-blau rounded-xl border border-geysirweiss/10 bg-lava/60 px-4 py-4 space-y-3">
          {/* Kategorie */}
          <div className="flex flex-col gap-1">
            <label className="text-geysirweiss/60 text-xs">{t('admin.datasetCategory')}</label>
            <select
              value={importCategory}
              onChange={(e) => setImportCategory(e.target.value)}
              disabled={importLoading}
              className="bg-vulkan border border-feldrand text-geysirweiss text-sm rounded-lg px-3 py-2 focus:outline-none focus:border-gletscherblau/60 disabled:opacity-50"
            >
              {WIKIMEDIA_CATEGORIES.map((cat) => (
                <option key={cat} value={cat}>{cat}</option>
              ))}
            </select>
          </div>

          {/* Max. Bilder */}
          <div className="flex flex-col gap-1">
            <label className="text-geysirweiss/60 text-xs">{t('admin.datasetMaxImages')}</label>
            <input
              type="number"
              min={1}
              max={200}
              value={importMaxImages}
              onChange={(e) => setImportMaxImages(Math.max(1, Math.min(200, Number(e.target.value))))}
              disabled={importLoading}
              className="bg-vulkan border border-feldrand text-geysirweiss text-sm rounded-lg px-3 py-2 w-28 focus:outline-none focus:border-gletscherblau/60 disabled:opacity-50"
            />
          </div>

          <button
            onClick={() => void handleDatasetImport()}
            disabled={importLoading}
            className="text-xs px-4 py-2 rounded-lg btn-primary disabled:opacity-50 disabled:cursor-not-allowed text-geysirweiss font-medium transition-colors"
          >
            {importLoading ? t('admin.datasetImportRunning') : t('admin.datasetImportStart')}
          </button>

          {importResult && (
            <p className="text-nordlicht text-xs leading-relaxed">{importResult}</p>
          )}
          {importError && (
            <p className="text-flaggenrot-text text-xs leading-relaxed">{importError}</p>
          )}
        </div>
      </div>

      <hr className="border-lava/40 my-2" />

      <div className="space-y-4">
        <h3 className="island-kicker text-geysirweiss/70 text-xs uppercase tracking-widest font-semibold">{t('admin.dbTitle')}</h3>

        <div className="island-card-blau rounded-xl border border-geysirweiss/10 bg-lava/60 divide-y divide-lava">

          {/* Vollständiges Backup */}
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <p className="text-geysirweiss text-sm">{t('admin.backupFull')}</p>
              <p className="text-geysirweiss/60 text-xs mt-0.5">
                {t('admin.backupFullDesc')}
              </p>
            </div>
            <button
              type="button"
              onClick={() => download(downloadAdminBackupFull)}
              className="ml-4 shrink-0 text-xs px-3 py-1.5 rounded-lg border border-gletscherblau/40 text-gletscherblau/80 hover:bg-gletscherblau/10 hover:border-gletscherblau transition-colors"
            >
              {t('admin.download')}
            </button>
          </div>

          {/* Gelerntes Backup */}
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <p className="text-geysirweiss text-sm">{t('admin.backupLearned')}</p>
              <p className="text-geysirweiss/60 text-xs mt-0.5">
                {t('admin.backupLearnedDesc')}
              </p>
            </div>
            <button
              type="button"
              onClick={() => download(downloadAdminBackupLearned)}
              className="ml-4 shrink-0 text-xs px-3 py-1.5 rounded-lg border border-nordlicht/40 text-nordlicht hover:bg-nordlicht/10 hover:border-nordlicht transition-colors"
            >
              {t('admin.download')}
            </button>
          </div>

          {/* Lern-Datensatz (COCO, alle Videos mit Lernfreigabe) */}
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <p className="text-geysirweiss text-sm">{t('admin.cocoBulk')}</p>
              <p className="text-geysirweiss/60 text-xs mt-0.5">
                {t('admin.cocoBulkDesc')}
              </p>
            </div>
            <button
              type="button"
              onClick={() => download(downloadBulkCocoExport)}
              className="ml-4 shrink-0 text-xs px-3 py-1.5 rounded-lg border border-gletscherblau/40 text-gletscherblau/80 hover:bg-gletscherblau/10 hover:border-gletscherblau transition-colors"
            >
              {t('admin.download')}
            </button>
          </div>

          {/* DB leeren */}
          <div className="flex items-center justify-between px-4 py-3">
            <div>
              <p className="text-geysirweiss text-sm">{t('admin.resetAll')}</p>
              <p className="text-geysirweiss/60 text-xs mt-0.5">
                {t('admin.resetAllDesc')}
              </p>
            </div>
            <button
              onClick={() => { setResult(null); setError(null); setShowConfirm(true) }}
              className="ml-4 shrink-0 text-xs px-3 py-1.5 rounded-lg border border-flaggenrot/50 text-flaggenrot-text hover:bg-flaggenrot/10 hover:border-flaggenrot transition-colors"
            >
              {t('admin.clearDb')}
            </button>
          </div>

        </div>

        {result && <p className="text-nordlicht text-sm px-1">{result}</p>}
        {error  && <p className="text-flaggenrot-text  text-sm px-1">{error}</p>}
      </div>

      {/* Bestätigungs-Modal */}
      {showConfirm && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-vulkan/80 backdrop-blur-sm"
          onClick={(e) => { if (e.target === e.currentTarget && !loading) setShowConfirm(false) }}
        >
          <div className="island-card-blau bg-lava rounded-2xl border border-geysirweiss/10 shadow-2xl shadow-black/40 w-full max-w-sm mx-4">
            <div className="px-6 py-5 space-y-4">
              <div className="flex items-start gap-3">
                <span className="text-flaggenrot-text text-2xl leading-none mt-0.5">⚠</span>
                <div>
                  <h2 className="text-geysirweiss font-semibold text-base">{t('admin.confirmTitle')}</h2>
                  <p className="text-geysirweiss/55 text-sm mt-1 leading-relaxed">
                    {t('admin.confirmText')}
                  </p>
                </div>
              </div>
              <div className="flex gap-3 pt-1">
                <button
                  onClick={() => void handleReset()}
                  disabled={loading}
                  className="flex-1 py-2.5 rounded-lg bg-flaggenrot hover:bg-flaggenrot/80 disabled:opacity-50 disabled:cursor-not-allowed text-geysirweiss font-medium text-sm transition-colors"
                >
                  {loading ? t('admin.deleting') : t('admin.confirmYes')}
                </button>
                <button
                  onClick={() => setShowConfirm(false)}
                  disabled={loading}
                  className="flex-1 py-2.5 rounded-lg border border-lava/80 text-geysirweiss/60 hover:text-geysirweiss/80 hover:border-geysirweiss/20 disabled:opacity-50 text-sm transition-colors"
                >
                  {t('admin.cancel')}
                </button>
              </div>
            </div>
          </div>
        </div>
      )}
    </>
  )
}
