import { useState } from 'react'
import type { FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { changePassword, logout } from '../api/client'
import type { CurrentUser } from '../types'
import ActionMenu from './ActionMenu'
import Dialog from './Dialog'
import { MIN_PASSWORD_LENGTH, errorText, inputClass, labelClass, primaryButtonClass } from './AuthScreen'

interface Props {
  user: CurrentUser
  onLoggedOut: () => void
}

/** Kopfzeilen-Menü: E-Mail, Admin-Badge, „Passwort ändern“, „Abmelden“. */
export default function UserMenu({ user, onLoggedOut }: Props) {
  const { t } = useTranslation()
  const [showPassword, setShowPassword] = useState(false)

  const doLogout = async () => {
    // Auch bei Fehlschlag lokal abmelden – das Cookie läuft serverseitig ohnehin ab.
    try { await logout() } catch { /* ignorieren */ }
    onLoggedOut()
  }

  return (
    <div className="flex items-center gap-2">
      {user.is_admin && (
        <span className="hidden sm:inline text-[11px] px-1.5 py-0.5 rounded border border-gletscherblau/40 text-gletscherblau">
          {t('auth.adminBadge')}
        </span>
      )}
      <ActionMenu
        label={user.email}
        labelClassName="block truncate max-w-[7.5rem] sm:max-w-[14rem]"
        ariaLabel={t('auth.userMenuLabel', { email: user.email })}
        items={[
          { key: 'pw', label: t('auth.changePassword'), onSelect: () => setShowPassword(true) },
          { key: 'logout', label: t('auth.logout'), onSelect: () => void doLogout() },
        ]}
      />
      {showPassword && <ChangePasswordDialog email={user.email} onClose={() => setShowPassword(false)} />}
    </div>
  )
}

function ChangePasswordDialog({ email, onClose }: { email: string; onClose: () => void }) {
  const { t } = useTranslation()
  const [oldPw, setOldPw] = useState('')
  const [newPw, setNewPw] = useState('')
  const [newPw2, setNewPw2] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [done, setDone] = useState(false)

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    if (newPw.length < MIN_PASSWORD_LENGTH) { setError(t('auth.passwordTooShort', { n: MIN_PASSWORD_LENGTH })); return }
    if (newPw !== newPw2) { setError(t('auth.passwordMismatch')); return }
    setBusy(true)
    try {
      await changePassword(oldPw, newPw)
      setDone(true)
    } catch (err) {
      setError(errorText(err, t('auth.changePasswordError'), t('admin.errorNetwork')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('auth.changePassword')} onClose={onClose} busy={busy}>
      {done ? (
        <div className="space-y-4">
          <p role="status" className="text-nordlicht text-sm">{t('auth.changePasswordDone')}</p>
          <button type="button" onClick={onClose} className={primaryButtonClass} autoFocus>
            {t('common.close')}
          </button>
        </div>
      ) : (
        <form onSubmit={(e) => void submit(e)} className="space-y-3" noValidate>
          {/* Verstecktes Benutzerfeld hilft Passwort-Managern bei der Zuordnung */}
          <input type="text" name="username" autoComplete="username" value={email} readOnly hidden />
          <div>
            <label htmlFor="pw-old" className={labelClass}>{t('auth.oldPassword')}</label>
            <input id="pw-old" type="password" autoComplete="current-password" required
              value={oldPw} onChange={(e) => setOldPw(e.target.value)} className={inputClass} />
          </div>
          <div>
            <label htmlFor="pw-new" className={labelClass}>{t('auth.newPassword')}</label>
            <input id="pw-new" type="password" autoComplete="new-password" required
              aria-describedby="pw-new-hint"
              value={newPw} onChange={(e) => setNewPw(e.target.value)} className={inputClass} />
            <p id="pw-new-hint" className="text-geysirweiss/60 text-xs mt-1">
              {t('auth.passwordHint', { n: MIN_PASSWORD_LENGTH })}
            </p>
          </div>
          <div>
            <label htmlFor="pw-new2" className={labelClass}>{t('auth.passwordRepeat')}</label>
            <input id="pw-new2" type="password" autoComplete="new-password" required
              value={newPw2} onChange={(e) => setNewPw2(e.target.value)} className={inputClass} />
          </div>
          {error && <p role="alert" className="text-flaggenrot-text text-xs">{error}</p>}
          <button type="submit" disabled={busy || !oldPw || !newPw} className={primaryButtonClass}>
            {busy ? t('auth.working') : t('common.save')}
          </button>
        </form>
      )}
    </Dialog>
  )
}
