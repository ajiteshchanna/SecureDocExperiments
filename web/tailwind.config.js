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
          primary:   '#0B0B0B',
          secondary: '#171717',
          card:      '#1C1C1C',
          elevated:  '#222222',
        },
        accent: {
          sky:    '#D99F24',
          yellow: '#F5C451',
          red:    '#EF4444',
          green:  '#22C55E',
        },
        border: {
          subtle: '#2A2A2A',
          glow:   '#D99F2440',
        }
      },
      fontFamily: {
        sans:  ['Space Grotesk', 'Inter', 'system-ui', 'sans-serif'],
        mono:  ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      animation: {
        'pulse-slow':   'pulse 3s cubic-bezier(0.4, 0, 0.6, 1) infinite',
        'glow':         'glow 2s ease-in-out infinite alternate',
        'flow':         'flow 3s linear infinite',
        'float':        'float 6s ease-in-out infinite',
        'slide-up':     'slideUp 0.5s ease-out',
        'fade-in':      'fadeIn 0.4s ease-out',
        'spin-slow':    'spin 8s linear infinite',
      },
      keyframes: {
        glow: {
          '0%':   { boxShadow: '0 0 5px #D99F2420, 0 0 10px #D99F2410' },
          '100%': { boxShadow: '0 0 20px #D99F2440, 0 0 40px #D99F2420' },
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
        'gradient-mesh':   'radial-gradient(at 40% 20%, #D99F2410 0px, transparent 50%), radial-gradient(at 80% 0%, #F5C45108 0px, transparent 50%), radial-gradient(at 0% 50%, #D99F2408 0px, transparent 50%)',
      },
      boxShadow: {
        'glow-sky':    '0 0 20px #D99F2430',
        'glow-yellow': '0 0 20px #F5C45130',
        'glow-red':    '0 0 20px #EF444430',
        'card':        '0 4px 24px rgba(0,0,0,0.4)',
        'card-hover':  '0 8px 32px rgba(0,0,0,0.6), 0 0 0 1px #D99F2430',
      },
      borderRadius: {
        'xl2': '1rem',
        'xl3': '1.5rem',
      }
    },
  },
  plugins: [],
}
