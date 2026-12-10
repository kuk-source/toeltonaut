import { useState, useCallback, useEffect, Component } from 'react'
import type { ReactNode, ErrorInfo } from 'react'
import { useTranslation } from 'react-i18next'
import UploadZone from './components/UploadZone'
import LanguageSwitcher from './components/LanguageSwitcher'
import JobProgress from './components/JobProgress'
import VideoLibrary from './components/VideoLibrary'
import VideoPlayer from './components/VideoPlayer'
import ToltScoreCard from './components/ToltScoreCard'
import RennpassScoreCard from './components/RennpassScoreCard'
import TaktTimeline from './components/TaktTimeline'
import GaitSegmentBar from './components/GaitSegmentBar'
import RecordingGuide from './components/RecordingGuide'
import AdminPanel from './components/AdminPanel'
import VideoActions from './components/VideoActions'
import AuthScreen from './components/AuthScreen'
import UserMenu from './components/UserMenu'
import { IslandLandscape, NordicCross } from './components/IslandMotifs'
import { getAdminAccess, getAuthStatus } from './api/client'
import { onUnauthorized } from './auth'
import type { AuthStatus, CurrentUser, UploadResponse, VideoEntry } from './types'

class DetailErrorBoundary extends Component<
  { children: ReactNode },
  { error: Error | null }
> {
  constructor(props: { children: ReactNode }) {
    super(props)
    this.state = { error: null }
  }
  static getDerivedStateFromError(error: Error) { return { error } }
  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('[DetailErrorBoundary]', error, info.componentStack)
  }
  render() {
    if (this.state.error) {
      return (
        <div role="alert" className="w-full max-w-2xl mx-auto p-6 bg-flaggenrot/20 border border-flaggenrot/40 rounded-xl text-flaggenrot-text text-sm space-y-2">
          <strong>Render error:</strong>
          <pre className="text-xs text-flaggenrot-text whitespace-pre-wrap">{this.state.error.message}</pre>
          <button
            onClick={() => this.setState({ error: null })}
            className="text-xs text-geysirweiss/60 underline"
          >Reset</button>
        </div>
      )
    }
    return this.props.children
  }
}

interface ActiveJob {
  jobId: string
  filename: string
}

type Screen = 'home' | 'video-detail' | 'admin'

const HORSE_SVG = '/horse.svg'

export default function App() {
  const { t } = useTranslation()
  const [activeJob, setActiveJob]         = useState<ActiveJob | null>(null)
  const [screen, setScreen]               = useState<Screen>('home')
  const [selectedVideo, setSelectedVideo] = useState<VideoEntry | null>(null)
  const [detailFrame, setDetailFrame]     = useState(0)
  const [seekTarget, setSeekTarget]       = useState<{ ms: number; seq: number } | undefined>()
  const [detailFps, setDetailFps]         = useState<number | undefined>()

  // Anmeldung: null = Status lädt noch
  const [auth, setAuth]                   = useState<AuthStatus | null>(null)
  const [authError, setAuthError]         = useState(false)

  const loadAuth = useCallback(() => {
    setAuthError(false)
    getAuthStatus()
      .then(async (s) => {
        // Notfall-Zugang (LOCAL_ADMIN=true, Anfrage von diesem Rechner): ohne Login
        // wie im lokalen Betrieb weiterarbeiten, damit ein Admin Passwörter zurücksetzen kann.
        if (s.auth_required && !s.user && !s.needs_setup) {
          const access = await getAdminAccess(true).catch(() => null)
          if (access?.is_admin && access.mode === 'local') return { ...s, auth_required: false }
        }
        return s
      })
      .then(setAuth)
      .catch(() => setAuthError(true))
  }, [])

  useEffect(() => { loadAuth() }, [loadAuth])

  const resetView = useCallback(() => {
    setScreen('home'); setSelectedVideo(null); setActiveJob(null)
  }, [])

  // Zentrale 401-Behandlung: Sitzung abgelaufen o. ä. → Status neu laden (zeigt ggf. den Login)
  useEffect(() => onUnauthorized(loadAuth), [loadAuth])

  const handleSignedIn = (user: CurrentUser) => {
    resetView()
    setAuth(a => ({ needs_setup: false, auth_required: a?.auth_required ?? true, user }))
  }

  const handleLoggedOut = () => {
    resetView()
    loadAuth()
  }

  const user = auth?.user ?? null
  // Ohne Anmeldepflicht (lokaler Betrieb) bleibt der Admin-Bereich wie bisher erreichbar;
  // das AdminPanel prüft die Berechtigung selbst.
  const showAdminNav = !!user?.is_admin || (auth !== null && !auth.auth_required && !user)
  const gate: 'loading' | 'error' | 'setup' | 'login' | 'app' =
    authError ? 'error'
      : auth === null ? 'loading'
      : auth.needs_setup ? 'setup'
      : auth.auth_required && !user ? 'login'
      : 'app'

  const doSeek = useCallback((ms: number) => {
    setSeekTarget(prev => ({ ms, seq: (prev?.seq ?? 0) + 1 }))
  }, [])

  const handleJobStarted = (r: UploadResponse) => {
    setActiveJob({ jobId: r.job_id, filename: r.filename })
    setScreen('home')
  }

  const handleReset = () => setActiveJob(null)

  const handleSelectVideo = (entry: VideoEntry) => {
    setSelectedVideo(entry)
    setDetailFrame(0)
    setScreen('video-detail')
    window.scrollTo({ top: 0, behavior: 'instant' })
  }

  const handleBackToLibrary = () => {
    setSelectedVideo(null)
    setScreen('home')
    window.scrollTo({ top: 0, behavior: 'instant' })
  }

  return (
    <div className="min-h-screen flex flex-col">
      <a href="#main-content" className="skip-link">Zum Hauptinhalt springen</a>

      {/* ── Header ── */}
      <header className="island-header sticky top-0 z-10 shadow-lg shadow-black/30">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 py-3 sm:py-3.5 flex items-center gap-3 sm:gap-4">
          <button
            onClick={() => { setScreen('home'); setSelectedVideo(null); setActiveJob(null); window.scrollTo({ top: 0, behavior: 'instant' }) }}
            className="flex items-center gap-3 sm:gap-4 group shrink-0"
          >
            <img src={HORSE_SVG} alt={t('app_screen.logoAlt')} className="h-8 sm:h-10 w-auto drop-shadow-[0_1px_2px_rgba(0,0,0,0.35)] group-hover:brightness-110 transition" />
            <div className="text-left">
              <h1 className="text-geysirweiss font-semibold text-xl leading-tight tracking-tight">
                Töltonaut
              </h1>
              <p className="hidden sm:block text-gletscherblau text-xs group-hover:text-geysirweiss transition-colors">{t('app_screen.logoSubtitle')}</p>
            </div>
          </button>
          <div className="ml-auto flex items-center gap-2 sm:gap-3 flex-wrap justify-end min-w-0">
            <a
              href="/docs/"
              target="_blank"
              rel="noopener noreferrer"
              className="text-xs px-3 py-1.5 rounded-lg text-geysirweiss/80 hover:text-geysirweiss hover:bg-geysirweiss/10 transition-colors"
              title="Dokumentation öffnen"
            >
              Docs
            </a>
            {gate === 'app' && showAdminNav && <button
              onClick={() => setScreen(s => s === 'admin' ? 'home' : 'admin')}
              className={[
                'text-xs px-3 py-1.5 rounded-lg transition-colors',
                screen === 'admin'
                  ? 'bg-geysirweiss/15 text-geysirweiss ring-1 ring-inset ring-geysirweiss/30'
                  : 'text-geysirweiss/80 hover:text-geysirweiss hover:bg-geysirweiss/10',
              ].join(' ')}
            >
              {t('app_screen.navAdmin')}
            </button>}
            {gate === 'app' && user && <UserMenu user={user} onLoggedOut={handleLoggedOut} />}
            <LanguageSwitcher />
            <span className="hidden sm:inline text-geysirweiss/75 text-xs font-mono">v1.1</span>
          </div>
        </div>
        {/* Waagerechter Kreuzarm der Flagge als Abschluss der blauen Kopfzeile */}
        <div className="island-kreuzarm" aria-hidden="true" />
      </header>

      {/* ── Hauptinhalt ── */}
      <main id="main-content" className="flex-1 flex flex-col items-center px-6 pt-8 pb-16 gap-8">

        {/* Anmeldung: Status lädt / Fehler / Ersteinrichtung / Login */}
        {gate === 'loading' && (
          <p role="status" className="text-geysirweiss/60 text-sm mt-16">{t('common.loading')}</p>
        )}
        {gate === 'error' && (
          <div role="alert" className="mt-16 text-center space-y-3">
            <p className="text-flaggenrot-text text-sm">{t('admin.errorNetwork')}</p>
            <button onClick={loadAuth} className="text-xs px-3 py-1.5 rounded-lg border border-gletscherblau/40 text-gletscherblau hover:bg-gletscherblau/10 transition-colors">
              {t('auth.retry')}
            </button>
          </div>
        )}
        {(gate === 'setup' || gate === 'login') && (
          <div className="w-full mt-8">
            <AuthScreen mode={gate} onDone={handleSignedIn} />
          </div>
        )}

        {/* Video-Detail-Screen */}
        {gate === 'app' && screen === 'video-detail' && selectedVideo && (
          <DetailErrorBoundary>
          <div className="w-full max-w-4xl mx-auto">
            {/* Breadcrumb + Meta: kompakt über dem Player */}
            <div className="space-y-2 mb-3">
              <div className="flex items-center gap-3">
                <button
                  onClick={handleBackToLibrary}
                  className="text-gletscherblau/70 hover:text-gletscherblau text-sm transition-colors flex items-center gap-1"
                >
                  {t('app_screen.backToLibrary')}
                </button>
                <span className="text-geysirweiss/55 text-sm">/</span>
                <span className="text-geysirweiss/60 text-sm truncate max-w-xs">
                  {selectedVideo.horse_name ?? selectedVideo.filename}
                </span>
              </div>

              {(selectedVideo.gait_label || selectedVideo.gait_detected || selectedVideo.horse_name) && (
                <div className="flex flex-wrap items-center gap-2 text-xs text-geysirweiss/60">
                  {selectedVideo.horse_name && (
                    <span className="bg-lava px-2 py-0.5 rounded">{selectedVideo.horse_name}</span>
                  )}
                  {selectedVideo.gait_label
                    ? selectedVideo.gait_label.split(',').map(g => g.trim()).filter(Boolean).map(g => (
                        <span key={g} className={[
                          'px-2 py-0.5 rounded',
                          g.toLowerCase() === 'tölt' || g.toLowerCase() === 'toelt'
                            ? 'text-nordlicht bg-nordlicht/10'
                            : 'bg-lava text-gletscherblau/80',
                        ].join(' ')}>
                          {g}
                        </span>
                      ))
                    : selectedVideo.gait_detected && (
                        <span className="bg-lava px-2 py-0.5 rounded text-gletscherblau/80">
                          {selectedVideo.gait_detected}
                        </span>
                      )
                  }
                  {(() => {
                    const label = selectedVideo.gait_label
                    const det = selectedVideo.gait_detected
                    if (!label || label.includes(',') || !det || det === 'Unbekannt') return null
                    if (label.trim().toLowerCase() === det.toLowerCase()) return null
                    return (
                      <span
                        title={t('job.aiMismatchTooltip')}
                        className="px-2 py-0.5 rounded border border-amber-500/40 text-amber-400/80 text-xs cursor-help"
                      >
                        ⚠ {t('job.aiMismatch', { gait: det })}
                      </span>
                    )
                  })()}
                  {selectedVideo.training_consent && (
                    <span className="text-nordlicht border border-nordlicht/30 px-2 py-0.5 rounded">✓ Training</span>
                  )}
                  <VideoActions jobId={selectedVideo.job_id} />
                </div>
              )}
            </div>

            {/* Player: Hauptfokus */}
            <VideoPlayer
              jobId={selectedVideo.job_id}
              onTimeUpdate={setDetailFrame}
              seekToMs={seekTarget}
              fps={selectedVideo.output_fps ?? detailFps}
              horseName={selectedVideo.horse_name}
              speedMs={selectedVideo.speed_ms}
            />

            {/* Gangartbalken: direkt am Player, visuell verbunden */}
            <div className="mt-2">
              <GaitSegmentBar jobId={selectedVideo.job_id} onSeek={doSeek} />
            </div>

            {/* Takt-Timeline: mittlere Priorität */}
            <div className="mt-4">
              <TaktTimeline
                jobId={selectedVideo.job_id}
                currentFrame={detailFrame}
                onSeek={doSeek}
                onFpsDetected={setDetailFps}
              />
            </div>

            {/* Score-Karte: Zusammenfassung am Ende */}
            <div className="mt-6">
              {(selectedVideo.gait_detected?.toLowerCase() === 'rennpass') ? (
                <RennpassScoreCard jobId={selectedVideo.job_id} speedMs={selectedVideo.speed_ms ?? null} />
              ) : (
                <ToltScoreCard jobId={selectedVideo.job_id} speedMs={selectedVideo.speed_ms ?? null} />
              )}
            </div>
          </div>
          </DetailErrorBoundary>
        )}

        {/* Hauptseite: Upload + aktiver Job + Bibliothek */}
        {gate === 'app' && screen === 'home' && (
          <>
            {!activeJob && (
              <>
                <div className="text-center max-w-xl space-y-4">
                  <div className="relative mx-auto w-72 h-32 mb-1 flex items-center justify-center">
                    <NordicCross className="absolute inset-0 w-full h-full opacity-40" />
                    <img src={HORSE_SVG} alt={t('app_screen.logoAlt')} className="relative h-20 drop-shadow-[0_4px_12px_rgba(0,0,0,0.5)]" />
                  </div>
                  <p className="text-gletscherblau text-xs uppercase tracking-[0.2em] font-semibold">
                    {t('app_screen.heroKicker')}
                  </p>
                  <h2 className="text-geysirweiss text-3xl font-bold tracking-tight">
                    {t('app_screen.videoAnalyse')}
                  </h2>
                  <p className="text-geysirweiss/55 text-base leading-relaxed">
                    {t('app_screen.videoAnalyseDesc')}
                  </p>
                </div>

                <UploadZone onJobStarted={handleJobStarted} />
                <RecordingGuide />
              </>
            )}

            {activeJob && (
              <div className="w-full max-w-4xl mx-auto space-y-3">
                <JobProgress
                  jobId={activeJob.jobId}
                  filename={activeJob.filename}
                  onReset={handleReset}
                />
                <div className="flex justify-end">
                  <button
                    onClick={handleReset}
                    className="text-geysirweiss/60 hover:text-geysirweiss text-sm transition-colors"
                  >
                    {t('job.newVideo')}
                  </button>
                </div>
              </div>
            )}

            <div className={activeJob ? 'w-full mt-4 border-t border-lava/40 pt-8' : 'w-full'}>
              <VideoLibrary
                onSelect={handleSelectVideo}
              />
            </div>
          </>
        )}

        {/* Admin-Screen */}
        {gate === 'app' && screen === 'admin' && showAdminNav && (
          <div className="w-full max-w-2xl mx-auto space-y-4">
            <div className="flex items-center gap-3">
              <button
                onClick={() => { setScreen('home'); window.scrollTo({ top: 0, behavior: 'instant' }) }}
                className="text-gletscherblau/70 hover:text-gletscherblau text-sm transition-colors flex items-center gap-1"
              >
                {t('app_screen.backToHome')}
              </button>
              <h2 className="island-kicker text-geysirweiss/70 text-xs uppercase tracking-widest font-semibold">
                {t('app_screen.navAdmin')}
              </h2>
            </div>
            <AdminPanel currentUserId={user?.id ?? null} onReset={resetView} />
          </div>
        )}

      </main>

      <footer className="mt-auto">
        <IslandLandscape className="block w-full h-16 sm:h-20" />
        <div className="island-kreuzarm opacity-80" aria-hidden="true" />
        <div className="bg-islandblau-tief py-4 text-center text-geysirweiss/75 text-xs">
          {t('app_screen.footer')}
        </div>
      </footer>

    </div>
  )
}
