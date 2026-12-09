import { useId } from 'react'
import { useTranslation } from 'react-i18next'

/** FEIF-Disziplinen (Kürzel) nach Gruppe – muss zu backend/app/disciplines.py passen (R4.4). */
export const DISCIPLINE_GROUPS: { group: 'toelt' | 'viergang' | 'fuenfgang' | 'pass'; codes: string[] }[] = [
  { group: 'toelt', codes: ['T1', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'T8'] },
  { group: 'viergang', codes: ['V1', 'V2', 'V3', 'V5'] },
  { group: 'fuenfgang', codes: ['F1', 'F2', 'F3'] },
  { group: 'pass', codes: ['PP1', 'P1', 'P2', 'P3'] },
]
export const ROUNDS = ['vorlauf', 'finale'] as const

interface Props {
  discipline: string
  round: string
  onDiscipline: (v: string) => void
  onRound: (v: string) => void
  inputClass: string
  labelClass?: string
}

/** Wettkampf-Kontext (Disziplin + Runde) für Upload und Metadaten-Dialog. */
export default function CompetitionFields({ discipline, round, onDiscipline, onRound, inputClass, labelClass }: Props) {
  const { t } = useTranslation()
  const dId = useId()
  const rId = useId()
  const lbl = labelClass ?? 'block text-geysirweiss/60 text-xs mb-1'
  return (
    <div className="grid grid-cols-2 gap-3">
      <div>
        <label htmlFor={dId} className={lbl}>{t('competition.discipline')}</label>
        <select id={dId} value={discipline} onChange={(e) => onDiscipline(e.target.value)} className={inputClass}>
          <option value="">{t('competition.none')}</option>
          {DISCIPLINE_GROUPS.map(({ group, codes }) => (
            <optgroup key={group} label={t(`competition.groups.${group}`)}>
              {codes.map((c) => <option key={c} value={c}>{c}</option>)}
            </optgroup>
          ))}
        </select>
      </div>
      <div>
        <label htmlFor={rId} className={lbl}>{t('competition.round')}</label>
        <select id={rId} value={round} onChange={(e) => onRound(e.target.value)} className={inputClass}>
          <option value="">{t('competition.none')}</option>
          {ROUNDS.map((r) => <option key={r} value={r}>{t(`competition.rounds.${r}`)}</option>)}
        </select>
      </div>
    </div>
  )
}
