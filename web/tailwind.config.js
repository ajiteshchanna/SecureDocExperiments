/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        bg: {
          primary:   '#030305',
          secondary: '#08080B',
          card:      '#0C0D12',
          elevated:  '#111318',
        },
        accent: {
          sky:    '#D99F24',
          yellow: '#FFC107',
          red:    '#FF0A26',
          green:  '#22C55E',
          blue:   '#3B82F6',
          indigo: '#6366F1',
          cyan:   '#06B6D4',
        },
        border: {
          subtle: 'rgba(255,255,255,0.06)',
          glow:   'rgba(255,10,38,0.35)',
        },
        codex: {
          bg:       '#030305',
          card:     '#0C0D12',
          red:      '#FF0A26',
          darkRed:  '#7A000E',
          gold:     '#D99F24',
          goldLight:'#FFC107',
          border:   'rgba(255,10,38,0.35)',
        },
        divine: {
          bg:     '#030305',
          panel:  '#08080B',
          card:   '#0C0D12',
          blue:   '#3B82F6',
          indigo: '#6366F1',
          gold:   '#D99F24',
        },
      },
      fontFamily: {
        sans:  ['Space Grotesk', 'Inter', 'system-ui', 'sans-serif'],
        mono:  ['JetBrains Mono', 'Fira Code', 'monospace'],
        wakanda: ['Wakanda', 'Cinzel', 'Georgia', 'serif'],
      },
      animation: {
        'pulse-slow':   'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow':         'glow 2s ease-in-out infinite alternate',
        'flow':         'flow 3s linear infinite',
        'float':        'float 6s ease-in-out infinite',
        'slide-up':     'slideUp 0.5s ease-out',
        'fade-in':      'fadeIn 0.4s ease-out',
        'spin-slow':    'spin 8s linear infinite',
        'red-pulse':    'redPulse 2s ease-in-out infinite alternate',
      },
      keyframes: {
        glow: {
          '0%':   { boxShadow: '0 0 5px #D99F2420, 0 0 10px #D99F2410' },
          '100%': { boxShadow: '0 0 20px #D99F2440, 0 0 40px #D99F2420' },
        },
        redPulse: {
          '0%':   { boxShadow: '0 0 8px rgba(255,10,38,0.3)' },
          '100%': { boxShadow: '0 0 25px rgba(255,10,38,0.6)' },
        },
        flow: {
          '0%':   { strokeDashoffset: '100' },
          '100%': { strokeDashoffset: '0' },
        },
        float: {
          '0%, 100%': { transform: 'translateY(0px)' },
          '50%':      { transform: 'translateY(-10px)' },
        },
        slideUp: {
          '0%':   { opacity: '0', transform: 'translateY(20px)' },
          '100%': { opacity: '1', transform: 'translateY(0)' },
        },
        fadeIn: {
          '0%':   { opacity: '0' },
          '100%': { opacity: '1' },
        },
      },
      backgroundImage: {
        'gradient-radial': 'radial-gradient(var(--tw-gradient-stops))',
        'gradient-mesh':   'radial-gradient(at 40% 20%, rgba(255,10,38,0.06) 0px, transparent 50%), radial-gradient(at 80% 0%, rgba(217,159,36,0.04) 0px, transparent 50%), radial-gradient(at 0% 50%, rgba(255,10,38,0.04) 0px, transparent 50%)',
      },
      boxShadow: {
        'red-glow':    '0 0 20px -2px rgba(255,10,38,0.4)',
        'red-glow-lg': '0 0 40px 0px rgba(255,10,38,0.3)',
        'gold-glow':   '0 0 15px -2px rgba(217,159,36,0.4)',
        'glow-sky':    '0 0 20px rgba(217,159,36,0.3)',
        'glow-yellow': '0 0 20px rgba(255,193,7,0.3)',
        'glow-red':    '0 0 20px rgba(255,10,38,0.4)',
        'glow-blue':   '0 0 30px rgba(59,130,246,0.3)',
        'glow-indigo': '0 0 30px rgba(99,102,241,0.3)',
        'card':        '0 4px 24px rgba(0,0,0,0.6)',
        'card-hover':  '0 8px 40px rgba(0,0,0,0.8), 0 0 0 1px rgba(255,10,38,0.2)',
        'divine-glow': '0 0 50px -10px rgba(255,10,38,0.2)',
        'divine-card': '0 25px 50px -12px rgba(0,0,0,0.7)',
      },
      borderRadius: {
        'xl2': '1rem',
        'xl3': '1.5rem',
      }
    },
  },
  plugins: [],
}
