import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { motion } from 'framer-motion'
import { Wifi, WifiOff, Shield } from 'lucide-react'

const ROUTE_LABELS: Record<string, string> = {
  '/dashboard':   'Dashboard',
  '/documents':   'Documents',
  '/query':       'AI Chat',
  '/experiments': 'Experiments',
}

function useDateLabel() {
  const [label, setLabel] = useState('')
  useEffect(() => {
    const fmt = new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric' })
    setLabel(fmt.format(new Date()))
  }, [])
  return label
}

export default function Header() {
  const { pathname } = useLocation()
  const dateLabel   = useDateLabel()
  const pageLabel   = ROUTE_LABELS[pathname] ?? 'App'
  const [online, setOnline] = useState<boolean | null>(null)

  // Lightweight health probe
  useEffect(() => {
    let cancelled = false
    const probe = async () => {
      try {
        const r = await fetch('http://127.0.0.1:8000/api/status', { signal: AbortSignal.timeout(2500) })
        if (!cancelled) setOnline(r.ok)
      } catch {
        if (!cancelled) setOnline(false)
      }
    }
    void probe()
    const iv = window.setInterval(() => void probe(), 20000)
    return () => { cancelled = true; clearInterval(iv) }
  }, [])

  return (
    <motion.header
      initial={{ opacity: 0, y: -8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4 }}
      className="sticky top-0 z-30 flex items-center justify-between
                 px-6 py-3
                 bg-[#0E1322]/80 backdrop-blur-xl
                 border-b border-white/5"
    >
      {/* Left — breadcrumbs */}
      <div className="flex items-center gap-1.5 text-xs font-mono text-slate-500">
        <span className="text-slate-600">Home</span>
        <span className="text-slate-700">/</span>
        <span className="text-slate-500">{pageLabel}</span>
        <span className="text-slate-700">/</span>
        <span className="text-slate-600">{dateLabel}</span>
      </div>

      {/* Right — vitals pill + avatar */}
      <div className="flex items-center gap-3">
        {/* Backend status pill */}
        <div className="flex items-center gap-2 px-4 py-1.5 rounded-full
                        bg-white/[0.04] border border-white/10 text-xs text-slate-300">
          {online === null ? (
            <span className="w-1.5 h-1.5 rounded-full bg-slate-500 animate-pulse" />
          ) : online ? (
            <motion.span
              className="w-1.5 h-1.5 rounded-full bg-emerald-400"
              animate={{ opacity: [1, 0.4, 1] }}
              transition={{ duration: 1.4, repeat: Infinity }}
            />
          ) : (
            <span className="w-1.5 h-1.5 rounded-full bg-red-500" />
          )}

          {online === null ? (
            <span className="text-slate-500">Connecting…</span>
          ) : online ? (
            <span className="text-emerald-400 font-medium">127.0.0.1:8000</span>
          ) : (
            <span className="text-red-400">Backend Offline</span>
          )}

          {online !== null && (
            online
              ? <Wifi className="w-3 h-3 text-emerald-500/60" />
              : <WifiOff className="w-3 h-3 text-red-500/60" />
          )}
        </div>

        {/* Avatar / system icon */}
        <div className="w-8 h-8 rounded-full bg-gradient-to-br from-blue-600/40 to-indigo-600/40
                        border border-white/10 flex items-center justify-center">
          <Shield className="w-4 h-4 text-blue-400" />
        </div>
      </div>
    </motion.header>
  )
}

