import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  LayoutDashboard, FileText, MessageSquare, FlaskConical, Settings, Cpu,
} from 'lucide-react'

const NAV = [
  { to: '/dashboard',   icon: LayoutDashboard, label: 'Dashboard'   },
  { to: '/documents',   icon: FileText,         label: 'Documents'   },
  { to: '/query',       icon: MessageSquare,    label: 'AI Chat'     },
  { to: '/experiments', icon: FlaskConical,     label: 'Experiments' },
]

export default function Sidebar() {
  return (
    <aside
      className="fixed left-0 top-0 h-screen w-64 z-40 flex flex-col
                 bg-[#0E1322]/80 backdrop-blur-xl
                 border-r border-white/5"
    >
      {/* ── Brand logo ───────────────────────────────────────── */}
      <div className="flex items-center gap-3 px-6 py-5 border-b border-white/5">
        <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-blue-600/30 to-indigo-600/30
                        border border-blue-500/20 flex items-center justify-center flex-shrink-0">
          <Cpu className="w-5 h-5 text-blue-400" />
        </div>
        <div>
          <p className="text-sm font-bold leading-tight">
            <span className="text-white">SecureDoc</span>
            <span style={{ color: '#D99F24' }}>AI</span>
          </p>
          <p className="text-[10px] text-white/30 font-mono mt-0.5">v2.0 · Air-Gapped</p>
        </div>
      </div>

      {/* ── Nav links ────────────────────────────────────────── */}
      <nav className="flex-1 py-5 px-3 flex flex-col gap-1 overflow-y-auto">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              isActive
                ? 'relative flex items-center gap-3 px-4 py-3 rounded-r-2xl rounded-l-lg\
                   bg-gradient-to-r from-blue-600/25 to-indigo-600/10\
                   text-white border-l-4 border-blue-500 font-semibold\
                   shadow-lg shadow-blue-500/10 transition-all duration-200'
                : 'flex items-center gap-3 px-4 py-3 rounded-2xl\
                   text-slate-400 hover:text-white hover:bg-white/5\
                   transition-all duration-200 font-medium border-l-4 border-transparent'
            }
          >
            {({ isActive }) => (
              <>
                <Icon
                  style={{ width: 18, height: 18 }}
                  className={`flex-shrink-0 ${isActive ? 'text-blue-400' : 'text-slate-500'}`}
                />
                <span className="text-sm">{label}</span>

                {/* Active glow dot */}
                {isActive && (
                  <motion.div
                    layoutId="sidebar-active-dot"
                    className="ml-auto w-1.5 h-1.5 rounded-full bg-blue-400"
                    transition={{ type: 'spring', stiffness: 500, damping: 30 }}
                  />
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* ── Bottom: system info + settings ──────────────────── */}
      <div className="px-3 pb-5 border-t border-white/5 pt-4 space-y-1">
        <button
          type="button"
          className="w-full flex items-center gap-3 px-4 py-3 rounded-2xl
                     text-slate-500 hover:text-white hover:bg-white/5
                     transition-all duration-200 font-medium"
        >
          <Settings style={{ width: 18, height: 18 }} className="flex-shrink-0" />
          <span className="text-sm">Settings</span>
        </button>

        {/* System vitals chip */}
        <div className="mt-3 mx-1 px-3 py-2.5 rounded-2xl bg-white/[0.03] border border-white/5">
          <p className="text-[10px] text-slate-600 font-mono uppercase tracking-widest mb-1.5">System</p>
          <div className="space-y-1">
            {[
              { label: 'Mode',    value: 'Offline' },
              { label: 'Encr',    value: 'AES-256' },
              { label: 'Network', value: 'Air-Gapped' },
            ].map(({ label, value }) => (
              <div key={label} className="flex justify-between text-[10px]">
                <span className="text-slate-600">{label}</span>
                <span className="text-slate-400 font-mono">{value}</span>
              </div>
            ))}
          </div>
        </div>
      </div>
    </aside>
  )
}
