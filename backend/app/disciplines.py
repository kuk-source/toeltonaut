"""Wettkampf-Kontext eines Videos (Sprint 4, R4.4).

Disziplin-Kürzel nach FEIF-Regelwerk (Sport Rules & Regulations). Töltonaut nutzt sie
nur als Kontext für die Auswertung – nicht für eine offizielle Bewertung.
"""

# Kürzel → Gruppe. Die Liste ist bewusst nur die Kürzel; Beschreibungen kommen aus den
# Locales des Frontends.
DISCIPLINES: dict[str, str] = {
    **{f"T{i}": "toelt" for i in range(1, 9)},       # Tölt-Prüfungen
    **{c: "viergang" for c in ("V1", "V2", "V3", "V5")},
    **{c: "fuenfgang" for c in ("F1", "F2", "F3")},
    **{c: "pass" for c in ("PP1", "P1", "P2", "P3")},
}

# Vorlauf oder Finale (A-/B-Finale) – bestimmt die Notenobergrenze beim
# Herausfallen aus der Gangart.
ROUNDS = ("vorlauf", "finale")

# FEIF 2026 (Sportjahrgang): Aus der Gangart fallen → 1–3 Punkte Abzug,
# Note höchstens 6,5 im Vorlauf bzw. 7,5 im Finale.
OUT_OF_GAIT_CAP = {"vorlauf": 6.5, "finale": 7.5}


def normalize_discipline(value: str | None) -> str | None:
    if value is None:
        return None
    v = value.strip().upper()
    return v or None


def normalize_round(value: str | None) -> str | None:
    if value is None:
        return None
    v = value.strip().lower()
    return v or None
