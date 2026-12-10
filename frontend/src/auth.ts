/**
 * Minimale Anmeldung: Die Sitzung steckt im httpOnly-Cookie `toeltonaut_session`
 * (same-origin → fetch/<img>/<video> schicken es automatisch). Hier liegt nur das
 * Signal „Sitzung ungültig“, damit App.tsx bei einem 401 den Login zeigt.
 */
const UNAUTHORIZED_EVENT = 'toeltonaut:unauthorized'

/** Von api/client.ts aufgerufen, wenn eine /api-Anfrage (außer /api/auth/*) 401 liefert. */
export function notifyUnauthorized(): void {
  window.dispatchEvent(new Event(UNAUTHORIZED_EVENT))
}

/** Abonniert das 401-Signal; gibt die Abmelde-Funktion zurück. */
export function onUnauthorized(handler: () => void): () => void {
  window.addEventListener(UNAUTHORIZED_EVENT, handler)
  return () => window.removeEventListener(UNAUTHORIZED_EVENT, handler)
}
