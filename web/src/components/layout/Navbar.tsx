import React, { useEffect, useState } from 'react'
import { NavLink } from 'react-router-dom'
import {
  FileText, MessageSquare, FlaskConical,
  Settings, Wifi, WifiOff, RefreshCw, ShieldCheck
} from 'lucide-react'

// ─── Nav Items ────────────────────────────────────────────────────────────────
const NAV = [
  { to: '/chat',        icon: MessageSquare, label: 'Chat'        },
  { to: '/documents',   icon: FileText,      label: 'Documents'   },
  { to: '/experiments', icon: FlaskConical,  label: 'Labs'        },
  { to: '/settings',    icon: Settings,      label: 'Preferences' },
]

// ─── Backend health hook ──────────────────────────────────────────────────────
function useBackendStatus() {
  const [online, setOnline] = useState<boolean | null>(null)
  const [refreshing, setRefreshing] = useState(false)

  const checkStatus = async () => {
    if (refreshing) return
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

// ─── Bottom Navigation Component ─────────────────────────────────────────────
export const Navbar: React.FC = () => {
  const { online, checkStatus, refreshing } = useBackendStatus()

  return (
    <header className="navbar-shell fixed bottom-0 left-0 z-50 w-full px-3 pb-3 sm:px-5 lg:px-8">
      <div className="navbar-surface mx-auto flex min-h-16 w-full max-w-[1480px] items-center justify-between gap-4 px-4 py-2.5 sm:px-6 lg:px-8">

      {/* ── Left Section (Brand Identity) ─────────────────────────────────── */}
      <div className="flex min-w-0 flex-shrink-0 items-center gap-3">
        <div className="flex items-center gap-2.5">
          <div className="whitespace-nowrap font-wakanda text-lg uppercase tracking-[0.16em] sm:text-xl">
            <span className="text-[#F2F0EA]">SECUREDOC </span><span className="text-[#D4AF37]">AI</span>
          </div>
          <span className="hidden whitespace-nowrap rounded-full border border-[#D4AF37]/30 bg-black/30 px-2 py-0.5 font-mono text-[10px] text-[#C9A842] md:inline-flex">
            v2.0.0 • Air-Gapped
          </span>
        </div>
      </div>

      {/* ── Center Section (Horizontal Navigation Links) ──────────────────── */}
      <nav className="flex min-w-0 items-center gap-0.5 rounded-xl border border-white/[0.06] bg-black/20 p-1 sm:gap-1" aria-label="Primary navigation">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              isActive
                ? 'navbar-link-active flex items-center gap-1.5 rounded-lg px-3 py-2 font-medium text-[#F5D76E] transition-all duration-200 sm:px-4'
                : 'navbar-link flex items-center gap-1.5 rounded-lg px-2.5 py-2 text-[#A0A0A0] transition-all duration-200 hover:bg-white/[0.04] hover:text-[#F2F0EA] sm:px-3'
            }
            aria-label={label}
          >
            <Icon className="h-4 w-4 flex-shrink-0 sm:h-[17px] sm:w-[17px]" strokeWidth={1.7} />
            <span className="font-sans text-[11px] font-medium tracking-wide sm:text-xs">{label}</span>
          </NavLink>
        ))}
      </nav>

      {/* ── Right Section (System Health & Vitals) ───────────────────────── */}
      <div className="flex flex-shrink-0 items-center gap-1.5 sm:gap-2">

        {/* Air-Gapped pill */}
        <div className="hidden items-center gap-1.5 rounded-full border border-[#D4AF37]/25 bg-black/25 px-2.5 py-1 font-mono text-[10px] text-[#C9A842] xl:flex">
          <ShieldCheck className="h-3.5 w-3.5" strokeWidth={1.7} />
          <span>Air-Gapped</span>
        </div>

        {/* Live Backend Status Pill */}
        <div className="flex items-center gap-1.5 whitespace-nowrap rounded-full border border-[#D4AF37]/25 bg-black/25 px-2.5 py-1 font-mono text-[10px] text-[#C9A842] sm:gap-2 sm:text-[11px]">
          {online === null ? (
            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#666]" />
          ) : online ? (
            <span className="h-1.5 w-1.5 rounded-full bg-emerald-400 shadow-[0_0_8px_rgba(74,222,128,0.6)]" />
          ) : (
            <span className="h-1.5 w-1.5 rounded-full bg-[#C0393B]" />
          )}

          {online === null && <span className="text-[#A0A0A0]">Connecting…</span>}
          {online === true && (
            <>
              <span className="text-[#C9A842]">Backend Online</span>
              <Wifi className="h-3 w-3 text-emerald-400/80" strokeWidth={1.7} />
            </>
          )}
          {online === false && (
            <>
              <span className="text-[#C0393B]">Backend Offline</span>
              <WifiOff className="h-3 w-3 text-[#C0393B]/80" strokeWidth={1.7} />
            </>
          )}
        </div>

        {/* Refresh Trigger */}
        <button
          type="button"
          onClick={() => void checkStatus()}
          title="Refresh connection status"
          aria-label="Refresh backend status"
          disabled={refreshing}
          className="rounded-lg border border-white/[0.10] bg-black/25 p-2 text-[#A0A0A0] transition-all duration-200 hover:border-[#D4AF37]/50 hover:bg-[#D4AF37]/[0.06] hover:text-[#F5D76E] disabled:cursor-wait disabled:opacity-70"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? 'animate-spin text-[#D4AF37]' : ''}`} />
        </button>
      </div>
      </div>
    </header>
  )
}

export default Navbar;
