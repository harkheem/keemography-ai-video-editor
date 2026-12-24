/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,jsx,ts,tsx}'],
  theme: {
    extend: {
      colors: {
        // Layered near-black surfaces: each step up is a little lighter,
        // which reads as "raised" on a dark screen without heavy shadows.
        ink: {
          950: '#08080a',
          900: '#0e0e11',
          850: '#131317',
          800: '#18181d',
          700: '#212127',
          600: '#2c2c34',
          500: '#3a3a44',
        },
        fg: {
          DEFAULT: '#f4f4f5',
          muted: '#a1a1aa',
          subtle: '#71717a',
          faint: '#52525b',
        },
        // Keemography red, used only for the main action and active states.
        brand: {
          DEFAULT: '#e63939',
          hover: '#f04a4a',
          deep: '#b52828',
          soft: '#ff7b7b',
          tint: 'rgba(230,57,57,0.12)',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
      },
      boxShadow: {
        brand: '0 8px 28px -8px rgba(230,57,57,0.55)',
        card: '0 1px 0 0 rgba(255,255,255,0.04) inset',
      },
    },
  },
  plugins: [],
}
