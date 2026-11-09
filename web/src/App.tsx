import { useState } from 'react'
import { BrowserRouter, Routes, Route, Navigate, useLocation } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import { AnimatePresence, motion } from 'framer-motion'
import AppLayout from './layouts/AppLayout'
import Landing from './pages/Landing'
import Documents from './pages/Documents'
import Chat from './pages/Chat'
import Experiments from './pages/Experiments'
import Settings from './pages/Settings'
import RouteErrorBoundary from './components/RouteErrorBoundary'

export type Page = 'landing' | 'chat' | 'documents' | 'experiments' | 'settings'

export default function App() {
  const [started, setStarted] = useState(false)

  return (
    <BrowserRouter>
      <AppContent started={started} onStart={() => setStarted(true)} />
    </BrowserRouter>
  )
}

function AppContent({ started, onStart }: { started: boolean; onStart: () => void }) {
  const { pathname } = useLocation()
  const showLanding = !started && pathname === '/'

  return (
      <div className="relative min-h-screen overflow-hidden bg-[#050507]">
        <Toaster
          position="top-right"
          toastOptions={{
            style: {
              background: '#121829',
              color: '#fff',
              border: '1px solid rgba(255,255,255,0.1)',
              borderRadius: '16px',
              fontFamily: 'Space Grotesk, sans-serif',
              fontSize: '14px',
              backdropFilter: 'blur(20px)',
            },
            success: { iconTheme: { primary: '#3B82F6', secondary: '#0B0E17' } },
            error:   { iconTheme: { primary: '#EF4444', secondary: '#0B0E17' } },
          }}
        />

        <AnimatePresence mode="wait">
          {showLanding ? (
            /* ── Landing screen ── */
            <motion.div
              key="landing"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: 0.4 }}
              className="relative z-10"
            >
              <Landing onStart={onStart} />
            </motion.div>
          ) : (
            /* ── Main App Shell with Top Navigation ── */
            <motion.div
              key="app"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.5 }}
              className="relative z-10 flex min-h-screen flex-col"
            >
              <RouteErrorBoundary>
                <Routes>
                  <Route element={<AppLayout />}>
                    <Route index element={<Navigate to="/chat" replace />} />
                    <Route path="chat" element={<Chat />} />
                    <Route path="/documents" element={<Documents />} />
                    <Route path="/experiments" element={<Experiments />} />
                    <Route path="/settings" element={<Settings />} />
                  </Route>
                </Routes>
              </RouteErrorBoundary>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
  )
}
