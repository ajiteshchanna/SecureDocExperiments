import { useState } from 'react'
import { NavLink } from 'react-router-dom'
import { motion, AnimatePresence } from 'framer-motion'
import {
  LayoutDashboard, FileText, Search, FlaskConical,
  BarChart2, History, Settings, Cpu, ChevronRight
} from 'lucide-react'
import { clsx } from 'clsx'

const NAV = [
  { to: '/dashboard',   icon: LayoutDashboard, label: 'Dashboard'   },
  { to: '/documents',   icon: FileText,         label: 'Documents'   },
  { to: '/query',       icon: Search,           label: 'Query'       },
  { to: '/experiments', icon: FlaskConical,     label: 'Experiments' },
  { to: '/comparison',  icon: BarChart2,        label: 'Comparison'  },
  { to: '/history',     icon: History,          label: 'History'     },
]

export default function Sidebar() {
  const [expanded, setExpanded] = useState(false)

  return (
    <motion.aside
      initial={false}
      animate={{ width: expanded ? 220 : 64 }}
      transition={{ duration: 0.3, ease: [0.4, 0, 0.2, 1] }}
      className="fixed left-0 top-0 h-screen bg-bg-secondary border-r border-border-subtle
                 flex flex-col z-50 overflow-hidden"
      onMouseEnter={() => setExpanded(true)}
      onMouseLeave={() => setExpanded(false)}
    >
      {/* Logo */}
      <div className="flex items-center gap-3 px-4 py-5 border-b border-border-subtle min-h-[72px]">
        <div className="w-8 h-8 flex-shrink-0 rounded-lg bg-accent-sky/10 border border-accent-sky/20
                        flex items-center justify-center">
          <Cpu className="w-4 h-4 text-accent-sky" />
        </div>
        <AnimatePresence>
          {expanded && (
            <motion.div
              initial={{ opacity: 0, x: -10 }}
              animate={{ opacity: 1, x: 0 }}
              exit={{ opacity: 0, x: -10 }}
              transition={{ duration: 0.2 }}
              className="overflow-hidden whitespace-nowrap"
            >
              <p className="text-sm font-semibold text-white leading-tight">SecureDocAI</p>
              <p className="text-[10px] text-white/30 font-mono">v2.0 · Offline</p>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Nav */}
      <nav className="flex-1 py-4 flex flex-col gap-1 px-2">
        {NAV.map(({ to, icon: Icon, label }) => (
          <NavLink
            key={to}
            to={to}
            className={({ isActive }) =>
              clsx(
                'group relative flex items-center gap-3 px-3 py-2.5 rounded-xl transition-all duration-200',
                isActive
                  ? 'bg-accent-sky/10 text-accent-sky border border-accent-sky/20'
                  : 'text-white/40 hover:text-white hover:bg-bg-elevated'
              )
            }
          >
            {({ isActive }) => (
              <>
                {/* Active glow */}
                {isActive && (
                  <motion.div
                    layoutId="nav-glow"
                    className="absolute inset-0 rounded-xl bg-accent-sky/5"
                    transition={{ duration: 0.2 }}
                  />
                )}

                <Icon className={clsx(
                  'w-4.5 h-4.5 flex-shrink-0 relative z-10 transition-all duration-200',
                  isActive ? 'text-accent-sky drop-shadow-[0_0_6px_#38BDF8]' : 'group-hover:text-white'
                )} style={{ width: 18, height: 18 }} />

                <AnimatePresence>
                  {expanded && (
                    <motion.span
                      initial={{ opacity: 0, x: -8 }}
                      animate={{ opacity: 1, x: 0 }}
                      exit={{ opacity: 0, x: -8 }}
                      transition={{ duration: 0.15 }}
                      className="text-sm font-medium whitespace-nowrap relative z-10"
                    >
                      {label}
                    </motion.span>
                  )}
                </AnimatePresence>

                {/* Tooltip for collapsed */}
                {!expanded && (
                  <div className="absolute left-14 bg-bg-card border border-border-subtle text-white
                                  text-xs px-2.5 py-1.5 rounded-lg shadow-card whitespace-nowrap
                                  opacity-0 group-hover:opacity-100 pointer-events-none
                                  transition-opacity duration-150 z-50">
                    {label}
                  </div>
                )}
              </>
            )}
          </NavLink>
        ))}
      </nav>

      {/* Bottom */}
      <div className="px-2 py-4 border-t border-border-subtle">
        <button className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl
                           text-white/30 hover:text-white hover:bg-bg-elevated
                           transition-all duration-200 group">
          <Settings style={{ width: 18, height: 18 }} className="flex-shrink-0" />
          <AnimatePresence>
            {expanded && (
              <motion.span
                initial={{ opacity: 0, x: -8 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -8 }}
                transition={{ duration: 0.15 }}
                className="text-sm font-medium whitespace-nowrap"
              >
                Settings
              </motion.span>
            )}
          </AnimatePresence>
        </button>

        {/* Expand hint */}
        <AnimatePresence>
          {!expanded && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex justify-center mt-2"
            >
              <ChevronRight className="w-3 h-3 text-white/20" />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </motion.aside>
  )
}
