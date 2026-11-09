import React, { useEffect, useState } from 'react'
import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  FileText, MessageSquare, FlaskConical,
  Settings, Wifi, WifiOff, RefreshCw, ShieldCheck
} from 'lucide-react'

// ─── Nav Items ────────────────────────────────────────────────────────────────
const NAV = [
  { to: '/chat',        icon: MessageSquare,    label: 'AI Chat'     },
  { to: '/documents',   icon: FileText,         label: 'Documents'   },
  { to: '/experiments', icon: FlaskConical,     label: 'Experiments' },
  { to: '/settings',    icon: Settings,         label: 'Settings'    },
]

// ─── Backend health hook ──────────────────────────────────────────────────────
function useBackendStatus() {
  const [online, setOnline] = useState<boolean | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const checkStatus = async () => {
    setRefreshing(true)
    try {
      const r = await fetch('http://127.0.0.1:8000/api/status', {
        signal: AbortSignal.timeout(2500),
      })
      setOnline(r.ok)
    } catch {
      setOnline(false)
    } finally {
      setTimeout(() => setRefreshing(false), 400)
    }
  }

  useEffect(() => {
    void checkStatus()
    const iv = window.setInterval(() => void checkStatus(), 20_000)
    return () => clearInterval(iv)
  }, [])

  return { online, checkStatus, refreshing }
}

// ─── Iron Man Shield Logo SVG ─────────────────────────────────────────────────
const IronManLogo: React.FC = () => (
  <svg width="32" height="32" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
    <path d="M16 2L4 8V18C4 23.5 9.5 28.5 16 30C22.5 28.5 28 23.5 28 18V8L16 2Z"
      fill="url(#ironGrad)" stroke="rgba(255,10,38,0.6)" strokeWidth="1"/>
    <path d="M16 6L7 11V18C7 22 11 25.5 16 27C21 25.5 25 22 25 18V11L16 6Z"
      fill="#0C0D12" stroke="rgba(255,10,38,0.4)" strokeWidth="0.5"/>
    <path d="M13 14H10L12 19H14L13 14Z" fill="#D99F24"/>
    <path d="M19 14H22L20 19H18L19 14Z" fill="#D99F24"/>
    <path d="M13 14L14 19H18L19 14H16H13Z" fill="rgba(217,159,36,0.3)"/>
    <path d="M12 20H20L18 23H14L12 20Z" fill="#D99F24"/>
    <defs>
      <linearGradient id="ironGrad" x1="4" y1="2" x2="28" y2="30">
        <stop offset="0%" stopColor="#7A000E"/>
        <stop offset="50%" stopColor="#FF0A26"/>
        <stop offset="100%" stopColor="#4A0008"/>
      </linearGradient>
    </defs>
  </svg>
)

// ─── Unified Top Navbar Component ─────────────────────────────────────────────
export const Navbar: React.FC = () => {
  const { online, checkStatus, refreshing } = useBackendStatus()

  return (
    <header className="sticky top-0 z-50 w-full h-16 bg-[#050507]/95 backdrop-blur-2xl border-b border-[#D99F24]/20 px-6 flex items-center justify-between">

      {/* ── Left Section (Brand Identity) ─────────────────────────────────── */}
      <div className="flex items-center gap-3 flex-shrink-0">
        <div className="h-8 w-8 rounded-lg border border-[#D99F24]/50 flex items-center justify-center text-[#D99F24] font-wakanda text-lg">S</div>
        <div className="flex items-center gap-2.5">
          <div className="flex items-baseline gap-0.5">
            <span className="text-base font-wakanda text-white tracking-widest">SECUREDOC AI</span>
          </div>
          <span className="hidden sm:inline-flex text-[10px] font-mono bg-red-950/40 px-2 py-0.5 rounded-full text-red-300/70 border border-red-600/30">
            v2.0 • Air-Gapped
          </span>
        </div>
      </div>

      {/* ── Center Section (Horizontal Navigation Links) ──────────────────── */}
      <nav className="flex items-center gap-1.5 md:gap-2">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              isActive
                ? 'bg-gradient-to-r from-[#D99F24]/20 via-[#D99F24]/10 to-transparent text-[#D99F24] border-b-2 border-[#D99F24] px-4 py-1.5 font-semibold shadow-[0_0_10px_rgba(217,159,36,0.15)] font-wakanda text-sm uppercase tracking-wider flex items-center gap-2 transition-all'
                : 'text-slate-400 hover:text-white hover:bg-white/5 px-3 py-1.5 font-wakanda text-sm uppercase tracking-wider transition-all flex items-center gap-2'
            }
          >
            <Icon className="w-4 h-4 flex-shrink-0" />
            <span className="hidden md:inline">{label}</span>
          </NavLink>
        ))}
      </nav>

      {/* ── Right Section (System Health & Vitals) ───────────────────────── */}
      <div className="flex items-center gap-2.5 flex-shrink-0">

        {/* Air-Gapped pill */}
        <div className="hidden lg:flex items-center gap-1.5 px-3 py-1.5 rounded-full bg-[#D99F24]/10 border border-[#D99F24]/30 text-xs text-[#D99F24] font-mono">
          <ShieldCheck className="w-3 h-3" />
          <span>Air-Gapped</span>
        </div>

        {/* Live Backend Status Pill */}
        <div className="flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white/[0.04] border border-white/10 text-xs whitespace-nowrap">
          {online === null ? (
            <span className="w-2 h-2 rounded-full bg-slate-500 animate-pulse" />
          ) : online ? (
            <motion.span
              className="w-2 h-2 rounded-full bg-emerald-400 shadow-sm shadow-emerald-400/50"
              animate={{ opacity: [1, 0.4, 1] }}
              transition={{ duration: 1.5, repeat: Infinity }}
            />
          ) : (
            <span className="w-2 h-2 rounded-full bg-red-500" />
          )}

          {online === null && <span className="text-slate-400">Connecting…</span>}
          {online === true && (
            <>
              <span className="text-emerald-400 font-medium">127.0.0.1:8000</span>
              <Wifi className="w-3 h-3 text-emerald-400/70" />
            </>
          )}
          {online === false && (
            <>
              <span className="text-red-400 font-medium">Backend Offline</span>
              <WifiOff className="w-3 h-3 text-red-400/70" />
            </>
          )}
        </div>

        {/* Refresh Trigger */}
        <button
          type="button"
          onClick={() => void checkStatus()}
          title="Refresh connection status"
          className="p-2 rounded-xl bg-white/5 border border-white/10 text-slate-400 hover:text-white hover:border-[#D99F24]/40 transition-all"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${refreshing ? 'animate-spin text-red-400' : ''}`} />
        </button>
      </div>
    </header>
  )
}

export default Navbar;
