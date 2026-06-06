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
          sky:    '#38BDF8',
          yellow: '#FACC15',
          red:    '#EF4444',
          green:  '#22C55E',
        },
        border: {
          subtle: '#2A2A2A',
          glow:   '#38BDF840',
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
          '0%':   { boxShadow: '0 0 5px #38BDF820, 0 0 10px #38BDF810' },
          '100%': { boxShadow: '0 0 20px #38BDF840, 0 0 40px #38BDF820' },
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
        'gradient-mesh':   'radial-gradient(at 40% 20%, #38BDF810 0px, transparent 50%), radial-gradient(at 80% 0%, #FACC1508 0px, transparent 50%), radial-gradient(at 0% 50%, #38BDF808 0px, transparent 50%)',
      },
      boxShadow: {
        'glow-sky':    '0 0 20px #38BDF830',
        'glow-yellow': '0 0 20px #FACC1530',
        'glow-red':    '0 0 20px #EF444430',
        'card':        '0 4px 24px rgba(0,0,0,0.4)',
        'card-hover':  '0 8px 32px rgba(0,0,0,0.6), 0 0 0 1px #38BDF820',
      },
      borderRadius: {
        'xl2': '1rem',
        'xl3': '1.5rem',
      }
    },
  },
  plugins: [],
}
