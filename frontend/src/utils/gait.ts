/** Maps a backend gait string (German, from API) to its i18n translation key. */
export function gaitTranslationKey(gait: string): string | null {
  switch (gait.toLowerCase().trim()) {
    case 'tölt':
    case 'toelt':        return 'gait.toelt'
    case 'trab':         return 'gait.trab'
    case 'schritt':      return 'gait.schritt'
    case 'galopp':       return 'gait.galopp'
    case 'rennpass':     return 'gait.rennpass'
    case 'gemischt':     return 'gait.gemischt'
    case 'nicht erkannt':return 'gait.nichtErkannt'
    case 'unbekannt':    return 'gait.unbekannt'
    default:             return null
  }
}
