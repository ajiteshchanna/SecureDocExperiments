import { useState } from 'react'
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Toaster } from 'react-hot-toast'
import { AnimatePresence, motion } from 'framer-motion'
import Sidebar from './components/Sidebar'
import ParticleBackground from './components/ParticleBackground'
import Landing from './pages/Landing'
import Dashboard from './pages/Dashboard'
import Documents from './pages/Documents'
import Query from './pages/Query'
import Experiments from './pages/Experiments'
import RouteErrorBoundary from './components/RouteErrorBoundary'

export type Page = 'landing' | 'dashboard' | 'documents' | 'query' | 'experiments'

export default function App() {
  const [started, setStarted] = useState(false)

  return (
    <BrowserRouter>
      <div className="relative min-h-screen bg-bg-primary overflow-hidden">
        <ParticleBackground />

        <Toaster
          position="top-right"
          toastOptions={{
            style: {
              background: '#171717',
              color: '#fff',
              border: '1px solid #D99F2440',
              borderRadius: '12px',
              fontFamily: 'Space Grotesk, sans-serif',
              fontSize: '14px',
            },
            success: { iconTheme: { primary: '#D99F24', secondary: '#0B0B0B' } },
            error:   { iconTheme: { primary: '#EF4444', secondary: '#0B0B0B' } },
          }}
        />

        <AnimatePresence mode="wait">
          {!started ? (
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
            <motion.div
              key="app"
              initial={{ opacity: 0, scale: 0.99 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={{ duration: 0.5 }}
              className="relative z-10 flex min-h-screen"
            >
              <Sidebar />
              <main className="flex-1 ml-16 min-h-screen overflow-y-auto">
                <RouteErrorBoundary>
                  <Routes>
                    <Route path="/" element={<Navigate to="/dashboard" replace />} />
                    <Route path="/dashboard" element={<Dashboard />} />
                    <Route path="/documents" element={<Documents />} />
                    <Route path="/query" element={<Query />} />
                    <Route path="/experiments" element={<Experiments />} />
                  </Routes>
                </RouteErrorBoundary>
              </main>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </BrowserRouter>
  )
}
