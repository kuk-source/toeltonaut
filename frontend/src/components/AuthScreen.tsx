import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { login, setupFirstAdmin } from '../api/client'
import type { CurrentUser } from '../types'

export const MIN_PASSWORD_LENGTH = 8

export const inputClass =
  'w-full bg-vulkan border border-lava rounded-lg px-3 py-2 text-geysirweiss text-sm placeholder-geysirweiss/50 focus:outline-none focus:border-gletscherblau transition-colors'
export const labelClass = 'block text-geysirweiss/70 text-xs mb-1'
export const primaryButtonClass =
  'w-full bg-islandblau hover:bg-islandblau/80 disabled:opacity-50 disabled:cursor-not-allowed text-geysirweiss font-medium py-2.5 rounded-lg text-sm transition-colors'

/** Netzwerkfehler (TypeError aus fetch) verständlich machen, sonst Backend-`detail`. */
export function errorText(e: unknown, fallback: string, networkText: string): string {
  if (e instanceof TypeError) return networkText
  return e instanceof Error && e.message ? e.message : fallback
}

interface Props {
  /** setup = „Ersten Admin anlegen“, login = Anmeldung */
  mode: 'setup' | 'login'
  onDone: (user: CurrentUser) => void
}

export default function AuthScreen({ mode, onDone }: Props) {
  const { t } = useTranslation()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [password2, setPassword2] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const emailRef = useRef<HTMLInputElement>(null)

  useEffect(() => { emailRef.current?.focus() }, [mode])

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    if (mode === 'setup') {
      if (password.length < MIN_PASSWORD_LENGTH) { setError(t('auth.passwordTooShort', { n: MIN_PASSWORD_LENGTH })); return }
      if (password !== password2) { setError(t('auth.passwordMismatch')); return }
    }
    setBusy(true)
    try {
      const user = mode === 'setup'
        ? await setupFirstAdmin(email.trim(), password)
        : await login(email.trim(), password)
      onDone(user)
    } catch (err) {
      setError(errorText(err, mode === 'setup' ? t('auth.setupError') : t('auth.loginError'), t('admin.errorNetwork')))
      setPassword('')
      setPassword2('')
    } finally {
      setBusy(false)
    }
  }

  const isSetup = mode === 'setup'

  return (
    <div className="w-full max-w-sm mx-auto">
      <div className="text-center mb-6 space-y-2">
        <img src="/horse.svg" alt="" className="h-16 mx-auto opacity-80" />
        <h2 className="text-geysirweiss text-2xl font-bold tracking-tight">
          {isSetup ? t('auth.setupTitle') : t('auth.loginTitle')}
        </h2>
        <p className="text-geysirweiss/70 text-sm leading-relaxed">
          {isSetup ? t('auth.setupDesc') : t('auth.loginDesc')}
        </p>
      </div>

      <form onSubmit={(e) => void submit(e)} className="bg-lava rounded-2xl shadow-2xl p-6 space-y-4" noValidate>
        <div>
          <label htmlFor="auth-email" className={labelClass}>{t('auth.email')}</label>
          <input
            ref={emailRef}
            id="auth-email"
            type="email"
            autoComplete="username"
            required
            value={email}
            onChange={(e) => setEmail(e.target.value)}
            className={inputClass}
          />
        </div>
        <div>
          <label htmlFor="auth-password" className={labelClass}>{t('auth.password')}</label>
          <input
            id="auth-password"
            type="password"
            autoComplete={isSetup ? 'new-password' : 'current-password'}
            required
            minLength={isSetup ? MIN_PASSWORD_LENGTH : undefined}
            aria-describedby={isSetup ? 'auth-password-hint' : undefined}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
            className={inputClass}
          />
          {isSetup && (
            <p id="auth-password-hint" className="text-geysirweiss/60 text-xs mt-1">
              {t('auth.passwordHint', { n: MIN_PASSWORD_LENGTH })}
            </p>
          )}
        </div>
        {isSetup && (
          <div>
            <label htmlFor="auth-password2" className={labelClass}>{t('auth.passwordRepeat')}</label>
            <input
              id="auth-password2"
              type="password"
              autoComplete="new-password"
              required
              value={password2}
              onChange={(e) => setPassword2(e.target.value)}
              className={inputClass}
            />
          </div>
        )}

        {error && <p role="alert" className="text-flaggenrot-text text-sm">{error}</p>}

        <button type="submit" disabled={busy || !email.trim() || !password} className={primaryButtonClass}>
          {busy
            ? t('auth.working')
            : isSetup ? t('auth.setupSubmit') : t('auth.loginSubmit')}
        </button>
      </form>

      {!isSetup && (
        <p className="text-geysirweiss/60 text-xs text-center mt-4 leading-relaxed">{t('auth.forgotHint')}</p>
      )}
    </div>
  )
}
