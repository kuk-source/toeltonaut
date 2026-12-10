/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        vulkan:        '#1A1A2E',
        lava:          '#2D2D3A',
        gletscherblau: '#A8D8EA',
        islandblau:    '#003F87',
        // Abstufungen Flaggenblau: hell = Hover/aktive Flächen (Geysir-Weiß darauf 7,2:1),
        // tief = Verlaufsende im Header (Geysir-Weiß darauf 12,6:1)
        'islandblau-hell': '#0B4FA0',
        'islandblau-tief': '#002B5E',
        nordlicht:     '#00C896',
        geysirweiss:   '#F0F4F8',
        flaggenrot:    '#C8102E',
        'flaggenrot-text': '#FF6B81',
        // Sander (Schwemmsand-Ebene): neutrale Datenfarbe, z. B. Galopp im Gangartbalken –
        // damit Flaggenrot ausschließlich „Fehler“ bedeutet
        sander:        '#D9A55B',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
      },
      keyframes: {
        fadeIn: {
          from: { opacity: '0', transform: 'scale(0.97)' },
          to:   { opacity: '1', transform: 'scale(1)' },
        },
      },
      animation: {
        fadeIn: 'fadeIn 150ms ease-out',
      },
    },
  },
  plugins: [],
}
