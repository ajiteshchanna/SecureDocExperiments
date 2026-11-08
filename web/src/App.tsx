import { useState } from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import { AnimatePresence, motion } from 'framer-motion'
import AppLayout from './layouts/AppLayout'
import Landing from './pages/Landing'
import Dashboard from './pages/Dashboard'
import Documents from './pages/Documents'
import Query from './pages/Query'
import Experiments from './pages/Experiments'
import Settings from './pages/Settings'
import RouteErrorBoundary from './components/RouteErrorBoundary'

export type Page = 'landing' | 'dashboard' | 'documents' | 'query' | 'experiments' | 'settings'

export default function App() {
  const [started, setStarted] = useState(false)

  return (
    <BrowserRouter>
      <div className="relative min-h-screen overflow-hidden bg-[#0B0E17]">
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
          {!started ? (
            /* ── Landing screen ── */
            <motion.div
              key="landing"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              transition={{ duration: 0.4 }}
              className="relative z-10"
            >
              <Landing onStart={() => setStarted(true)} />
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
                    <Route path="/" element={<Navigate to="/dashboard" replace />} />
                    <Route path="/dashboard" element={<Dashboard />} />
                    <Route path="/documents" element={<Documents />} />
                    <Route path="/query" element={<Query />} />
                    <Route path="/experiments" element={<Experiments />} />
                    <Route path="/settings" element={<Settings />} />
                  </Route>
                </Routes>
              </RouteErrorBoundary>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </BrowserRouter>
  )
}
