"""Horse-10-Keypoint-Schema (22 KP) – gemeinsames Ausgabeformat der Pose-Schätzung.

SuperAnimal-Quadruped (39 KP) wird darauf abgebildet (superanimal_estimator.py), damit
Scorer, Takt-Timeline, Annotationstool und COCO-Export unverändert bleiben.
Horse-10 „Near“ = linke Körperseite des Pferdes, „Off“ = rechte.
"""
from __future__ import annotations

HORSE10_KEYPOINTS: list[str] = [
    "Nose",              # 0
    "Eye",               # 1
    "Nearknee",          # 2  Karpus VL
    "Nearfrontfetlock",  # 3  ← VL
    "Nearfrontfoot",     # 4
    "Offknee",           # 5  Karpus VR
    "Offfrontfetlock",   # 6  ← VR
    "Offfrontfoot",      # 7
    "Shoulder",          # 8
    "Midshoulder",       # 9
    "Elbow",             # 10
    "Girth",             # 11
    "Wither",            # 12
    "Nearhindhock",      # 13
    "Nearhindfetlock",   # 14 ← HL
    "Nearhindfoot",      # 15
    "Hip",               # 16
    "Stifle",            # 17
    "Offhindhock",       # 18
    "Offhindfetlock",    # 19 ← HR
    "Offhindfoot",       # 20
    "Ischium",           # 21
]

# Indizes für GaitDetector (Huf-Zeitreihe, Anatomie-Prior, Geschwindigkeit)
FETLOCK_INDICES: dict[str, int] = {
    "withers": 12,
    "l_front": 3,
    "r_front": 6,
    "l_hind": 14,
    "r_hind": 19,
    "l_hock": 13,
    "r_hock": 18,
    "stifle": 17,
    "l_carpus": 2,
    "r_carpus": 5,
    "elbow": 10,
}
