import { useTranslation } from 'react-i18next'

/**
 * Pflicht-Hinweis in jeder Score-Karte (R4.5): Töltonaut ist ein Trainings- und
 * Ausbildungswerkzeug. Video-/KI-Auswertung ist im FEIF-Regelwerk 2026 nicht
 * geregelt – die Note ist keine offizielle Bewertung. Immer sichtbar, auch eingeklappt.
 */
export default function FeifDisclaimer() {
  const { t } = useTranslation()
  return (
    <p role="note" className="text-geysirweiss/60 text-xs -mt-2">
      {t('common.feifDisclaimer')}
    </p>
  )
}
