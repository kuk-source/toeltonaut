import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { useTranslation } from 'react-i18next'
import { createUser, deleteUser, listUsers, updateUser } from '../api/client'
import type { AdminUser } from '../types'
import ActionMenu from './ActionMenu'
import Dialog from './Dialog'
import { MIN_PASSWORD_LENGTH, errorText, inputClass, labelClass, primaryButtonClass } from './AuthScreen'

interface Props {
  /** ID des angemeldeten Admins (null = lokaler Admin ohne Konto) */
  currentUserId: number | null
}

/** AdminPanel-Abschnitt „Benutzer“: anlegen, Rolle, aktiv, Passwort zurücksetzen, löschen. */
export default function UserAdmin({ currentUserId }: Props) {
  const { t, i18n } = useTranslation()
  const [users, setUsers] = useState<AdminUser[] | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [notice, setNotice] = useState<string | null>(null)
  const [resetFor, setResetFor] = useState<AdminUser | null>(null)
  const [deleteFor, setDeleteFor] = useState<AdminUser | null>(null)

  const describe = useCallback(
    (e: unknown, fallback: string) => errorText(e, fallback, t('admin.errorNetwork')),
    [t],
  )

  const reload = useCallback(async () => {
    try {
      setUsers(await listUsers())
    } catch (e) {
      setError(describe(e, t('users.loadError')))
    }
  }, [describe, t])

  useEffect(() => { void reload() }, [reload])

  const patch = async (u: AdminUser, data: { is_admin?: boolean; is_active?: boolean }, msg: string) => {
    setError(null); setNotice(null)
    try {
      await updateUser(u.id, data)
      setNotice(msg)
      await reload()
    } catch (e) {
      setError(describe(e, t('users.updateError')))
    }
  }

  const fmtDate = (iso: string) => {
    const d = new Date(iso)
    return Number.isNaN(d.getTime()) ? iso : d.toLocaleDateString(i18n.language)
  }

  return (
    <div className="space-y-3">
      <h3 className="island-kicker text-geysirweiss/70 text-xs uppercase tracking-widest font-semibold">{t('users.title')}</h3>
      <p className="text-geysirweiss/60 text-xs leading-relaxed">{t('users.desc')}</p>

      <div className="island-card-blau rounded-xl border border-geysirweiss/10 bg-lava/60">
        {users === null && !error && <p className="px-4 py-3 text-geysirweiss/60 text-sm">{t('common.loading')}</p>}
        {users && (
          <table className="w-full text-sm">
            <thead>
              <tr className="text-left text-geysirweiss/70 text-xs border-b border-lava">
                <th scope="col" className="px-4 py-2 font-medium">{t('users.colEmail')}</th>
                <th scope="col" className="px-2 py-2 font-medium">{t('users.colRole')}</th>
                <th scope="col" className="px-2 py-2 font-medium">{t('users.colActive')}</th>
                <th scope="col" className="hidden sm:table-cell px-2 py-2 font-medium text-right">{t('users.colVideos')}</th>
                <th scope="col" className="hidden sm:table-cell px-2 py-2 font-medium">{t('users.colCreated')}</th>
                <th scope="col" className="px-4 py-2 font-medium w-px"><span className="sr-only">{t('users.colActions')}</span></th>
              </tr>
            </thead>
            <tbody className="divide-y divide-lava">
              {users.map(u => {
                const self = u.id === currentUserId
                return (
                  <tr key={u.id}>
                    <td className="px-4 py-2 text-geysirweiss [overflow-wrap:anywhere]">
                      {u.email}
                      {self && <span className="text-geysirweiss/60 text-xs"> ({t('users.you')})</span>}
                    </td>
                    <td className="px-2 py-2">
                      {u.is_admin
                        ? <span className="text-gletscherblau">{t('users.roleAdmin')}</span>
                        : <span className="text-geysirweiss/80">{t('users.roleStandard')}</span>}
                    </td>
                    <td className="px-2 py-2">
                      {u.is_active
                        ? <span className="text-nordlicht">{t('users.active')}</span>
                        : <span className="text-flaggenrot-text">{t('users.inactive')}</span>}
                    </td>
                    <td className="hidden sm:table-cell px-2 py-2 text-right text-geysirweiss/80 tabular-nums">{u.video_count}</td>
                    <td className="hidden sm:table-cell px-2 py-2 text-geysirweiss/70 whitespace-nowrap">{fmtDate(u.created_at)}</td>
                    <td className="px-4 py-2 text-right">
                      <ActionMenu
                        label={t('users.actions')}
                        ariaLabel={t('users.actionsFor', { email: u.email })}
                        items={[
                          {
                            key: 'role',
                            label: u.is_admin ? t('users.makeStandard') : t('users.makeAdmin'),
                            disabled: self,
                            title: self ? t('users.selfHint') : undefined,
                            onSelect: () => void patch(u, { is_admin: !u.is_admin },
                              t('users.roleChanged', { email: u.email })),
                          },
                          {
                            key: 'active',
                            label: u.is_active ? t('users.deactivate') : t('users.activate'),
                            disabled: self,
                            title: self ? t('users.selfHint') : undefined,
                            onSelect: () => void patch(u, { is_active: !u.is_active },
                              u.is_active ? t('users.deactivated', { email: u.email }) : t('users.activated', { email: u.email })),
                          },
                          {
                            key: 'pw',
                            label: t('users.resetPassword'),
                            onSelect: () => { setError(null); setNotice(null); setResetFor(u) },
                          },
                          {
                            key: 'delete',
                            label: t('users.delete'),
                            destructive: true,
                            disabled: self,
                            title: self ? t('users.selfHint') : undefined,
                            onSelect: () => { setError(null); setNotice(null); setDeleteFor(u) },
                          },
                        ]}
                      />
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        )}
      </div>

      {notice && <p role="status" className="text-nordlicht text-sm px-1">{notice}</p>}
      {error && <p role="alert" className="text-flaggenrot-text text-sm px-1">{error}</p>}

      <CreateUserForm onCreated={(email) => { setError(null); setNotice(t('users.created', { email })); void reload() }} />

      {resetFor && (
        <ResetPasswordDialog
          user={resetFor}
          onClose={() => setResetFor(null)}
          onDone={() => { setNotice(t('users.passwordReset', { email: resetFor.email })); setResetFor(null) }}
        />
      )}
      {deleteFor && (
        <DeleteUserDialog
          user={deleteFor}
          onClose={() => setDeleteFor(null)}
          onDone={() => {
            setNotice(t('users.deleted', { email: deleteFor.email }))
            setDeleteFor(null)
            void reload()
          }}
        />
      )}
    </div>
  )
}

function CreateUserForm({ onCreated }: { onCreated: (email: string) => void }) {
  const { t } = useTranslation()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [isAdmin, setIsAdmin] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    if (password.length < MIN_PASSWORD_LENGTH) { setError(t('auth.passwordTooShort', { n: MIN_PASSWORD_LENGTH })); return }
    setBusy(true)
    try {
      const u = await createUser({ email: email.trim(), password, is_admin: isAdmin })
      setEmail(''); setPassword(''); setIsAdmin(false)
      onCreated(u.email)
    } catch (err) {
      setError(errorText(err, t('users.createError'), t('admin.errorNetwork')))
    } finally {
      setBusy(false)
    }
  }

  return (
    <form
      onSubmit={(e) => void submit(e)}
      className="island-card-blau rounded-xl border border-geysirweiss/10 bg-lava/60 px-4 py-4 space-y-3"
      aria-labelledby="user-create-title"
      noValidate
    >
      <h4 id="user-create-title" className="text-geysirweiss text-sm">{t('users.createTitle')}</h4>
      <div className="grid gap-3 sm:grid-cols-2">
        <div>
          <label htmlFor="user-new-email" className={labelClass}>{t('auth.email')}</label>
          <input id="user-new-email" type="email" autoComplete="off" required
            value={email} onChange={(e) => setEmail(e.target.value)} className={inputClass} />
        </div>
        <div>
          <label htmlFor="user-new-password" className={labelClass}>{t('users.initialPassword')}</label>
          <input id="user-new-password" type="password" autoComplete="new-password" required
            aria-describedby="user-new-password-hint"
            value={password} onChange={(e) => setPassword(e.target.value)} className={inputClass} />
          <p id="user-new-password-hint" className="text-geysirweiss/60 text-xs mt-1">
            {t('auth.passwordHint', { n: MIN_PASSWORD_LENGTH })}
          </p>
        </div>
      </div>
      <label className="flex items-center gap-2 text-geysirweiss/80 text-sm cursor-pointer">
        <input type="checkbox" checked={isAdmin} onChange={(e) => setIsAdmin(e.target.checked)} className="accent-gletscherblau" />
        {t('users.isAdmin')}
      </label>
      {error && <p role="alert" className="text-flaggenrot-text text-xs">{error}</p>}
      <button
        type="submit"
        disabled={busy || !email.trim() || !password}
        className="text-xs px-4 py-2 rounded-lg btn-primary disabled:opacity-50 disabled:cursor-not-allowed text-geysirweiss font-medium transition-colors"
      >
        {busy ? t('auth.working') : t('users.createSubmit')}
      </button>
    </form>
  )
}

function ResetPasswordDialog({ user, onClose, onDone }: { user: AdminUser; onClose: () => void; onDone: () => void }) {
  const { t } = useTranslation()
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const submit = async (e: FormEvent) => {
    e.preventDefault()
    setError(null)
    if (password.length < MIN_PASSWORD_LENGTH) { setError(t('auth.passwordTooShort', { n: MIN_PASSWORD_LENGTH })); return }
    setBusy(true)
    try {
      await updateUser(user.id, { password })
      onDone()
    } catch (err) {
      setError(errorText(err, t('users.updateError'), t('admin.errorNetwork')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('users.resetPasswordTitle', { email: user.email })} onClose={onClose} busy={busy}>
      <form onSubmit={(e) => void submit(e)} className="space-y-3" noValidate>
        <div>
          <label htmlFor="user-reset-password" className={labelClass}>{t('auth.newPassword')}</label>
          <input id="user-reset-password" type="password" autoComplete="new-password" required
            aria-describedby="user-reset-hint"
            value={password} onChange={(e) => setPassword(e.target.value)} className={inputClass} />
          <p id="user-reset-hint" className="text-geysirweiss/60 text-xs mt-1">{t('users.resetPasswordHint')}</p>
        </div>
        {error && <p role="alert" className="text-flaggenrot-text text-xs">{error}</p>}
        <button type="submit" disabled={busy || !password} className={primaryButtonClass}>
          {busy ? t('auth.working') : t('common.save')}
        </button>
      </form>
    </Dialog>
  )
}

function DeleteUserDialog({ user, onClose, onDone }: { user: AdminUser; onClose: () => void; onDone: () => void }) {
  const { t } = useTranslation()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  const confirm = async () => {
    setBusy(true); setError(null)
    try {
      await deleteUser(user.id)
      onDone()
    } catch (err) {
      setError(errorText(err, t('users.deleteError'), t('admin.errorNetwork')))
      setBusy(false)
    }
  }

  return (
    <Dialog title={t('users.deleteTitle')} onClose={onClose} busy={busy}>
      <div className="space-y-4">
        <p className="text-geysirweiss/80 text-sm leading-relaxed">
          {t('users.deleteText', { email: user.email, count: user.video_count })}
        </p>
        {error && <p role="alert" className="text-flaggenrot-text text-xs">{error}</p>}
        <div className="flex gap-3">
          <button
            type="button"
            onClick={() => void confirm()}
            disabled={busy}
            className="flex-1 py-2.5 rounded-lg bg-flaggenrot hover:bg-flaggenrot/80 disabled:opacity-50 disabled:cursor-not-allowed text-geysirweiss font-medium text-sm transition-colors"
          >
            {busy ? t('admin.deleting') : t('users.deleteConfirm')}
          </button>
          <button
            type="button"
            onClick={onClose}
            disabled={busy}
            autoFocus
            className="flex-1 py-2.5 rounded-lg border border-geysirweiss/20 text-geysirweiss/80 hover:text-geysirweiss disabled:opacity-50 text-sm transition-colors"
          >
            {t('common.cancel')}
          </button>
        </div>
      </div>
    </Dialog>
  )
}
