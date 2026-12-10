/**
 * Island-Motive als leichtgewichtige Inline-SVGs (keine Bilder, keine Downloads).
 * Rein dekorativ → immer aria-hidden. Farben aus der Island-CI (CLAUDE.md).
 * Flaggenrot nur als schmaler Innenstreifen, nie als Fläche.
 */

interface MotifProps {
  className?: string
}

/**
 * Stilisiertes nordisches Kreuz: nur die Kreuzarme (Weiß mit rotem Innenstreifen),
 * kein blaues Flaggenfeld. Über eine radiale Maske ausgeblendet → Wasserzeichen.
 * Proportionen der Islandflagge (25 : 18, Kreuz bei 7/25 von links).
 */
export function NordicCross({ className = '' }: MotifProps) {
  // Umriss des Kreuzes (äußere Kante der weißen Arme) als eine Linie
  const outline = 'M70 0V70H0M110 0V70H250M70 180V110H0M110 180V110H250'
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 250 180"
      fill="none"
      className={className}
      style={{
        WebkitMaskImage: 'radial-gradient(ellipse 58% 62% at 36% 50%, #000 25%, transparent 78%)',
        maskImage: 'radial-gradient(ellipse 58% 62% at 36% 50%, #000 25%, transparent 78%)',
      }}
    >
      {/* weiße Kreuzarme als feine Doppelkontur */}
      <path d={outline} stroke="#F0F4F8" strokeWidth="1.5" />
      {/* roter Innenstreifen als schmale Linie */}
      <path d="M90 0V180M0 90H250" stroke="#C8102E" strokeWidth="5" />
    </svg>
  )
}

/**
 * Landschafts-Silhouette: Bergkette mit Gletscherkappen über einer Wasserlinie.
 * Für Footer und Anmeldung; skaliert mit der Breite, schneidet seitlich ab.
 */
export function IslandLandscape({ className = '' }: MotifProps) {
  return (
    <svg
      aria-hidden="true"
      focusable="false"
      viewBox="0 0 1200 140"
      preserveAspectRatio="xMidYMax slice"
      className={className}
    >
      {/* ferne Kette: Gletscherdunst */}
      <path
        d="M0 112 L80 90 L150 98 L230 64 L290 78 L360 46 L420 70 L480 60 L560 84 L640 50 L690 34 L745 58 L820 72 L890 52 L960 80 L1030 64 L1100 88 L1160 74 L1200 84 V140 H0 Z"
        fill="#A8D8EA"
        fillOpacity="0.07"
      />
      {/* Gletscherkappen */}
      <path d="M360 46 L382 56 L371 58 L358 53 L345 57 L339 55 Z" fill="#F0F4F8" fillOpacity="0.16" />
      <path d="M690 34 L716 46 L702 48 L688 43 L674 47 L666 45 Z" fill="#F0F4F8" fillOpacity="0.2" />
      <path d="M890 52 L912 62 L899 63 L886 59 L874 61 Z" fill="#F0F4F8" fillOpacity="0.14" />
      {/* mittlere Kette: Flaggenblau */}
      <path
        d="M0 122 L60 104 L140 112 L220 88 L290 102 L380 80 L450 96 L530 86 L610 104 L690 84 L770 98 L850 82 L930 100 L1010 90 L1090 106 L1200 94 V140 H0 Z"
        fill="#003F87"
        fillOpacity="0.4"
      />
      {/* vordere Kette: Lavagestein */}
      <path
        d="M0 130 L90 118 L170 124 L250 110 L320 120 L410 106 L470 116 L560 110 L640 122 L720 112 L800 120 L880 108 L960 120 L1040 112 L1120 122 L1200 116 V140 H0 Z"
        fill="#2D2D3A"
      />
      {/* Wasserlinien */}
      <path d="M0 133 H1200" stroke="#A8D8EA" strokeOpacity="0.18" strokeWidth="1" />
      <path d="M120 137 H520 M640 137 H1080" stroke="#A8D8EA" strokeOpacity="0.1" strokeWidth="1" />
    </svg>
  )
}
