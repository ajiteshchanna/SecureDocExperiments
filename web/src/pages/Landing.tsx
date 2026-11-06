import { motion } from 'framer-motion'
import { ArrowRight, Lock, Cpu, Database, Zap } from 'lucide-react'

interface LandingProps {
  onStart: () => void
}

const FEATURES = [
  { icon: Lock,     text: '100% Offline & Private' },
  { icon: Cpu,      text: 'Hybrid RAG + SLM'       },
  { icon: Database, text: 'FAISS · BM25 · Qdrant'  },
  { icon: Zap,      text: 'E1–E7 Experiments'       },
]

export default function Landing({ onStart }: LandingProps) {
  return (
    <div className="relative min-h-screen flex flex-col items-center justify-center px-6 overflow-hidden">

      {/* Background glow blobs */}
      <div className="absolute inset-0 pointer-events-none">
        <motion.div
          animate={{ scale: [1, 1.1, 1], opacity: [0.15, 0.25, 0.15] }}
          transition={{ duration: 8, repeat: Infinity, ease: 'easeInOut' }}
          className="absolute top-1/4 left-1/4 w-96 h-96 rounded-full bg-accent-sky/10 blur-3xl"
        />
        <motion.div
          animate={{ scale: [1, 1.15, 1], opacity: [0.08, 0.15, 0.08] }}
          transition={{ duration: 10, repeat: Infinity, ease: 'easeInOut', delay: 2 }}
          className="absolute bottom-1/3 right-1/4 w-80 h-80 rounded-full bg-accent-yellow/8 blur-3xl"
        />
        <motion.div
          animate={{ scale: [1, 1.2, 1], opacity: [0.05, 0.1, 0.05] }}
          transition={{ duration: 12, repeat: Infinity, ease: 'easeInOut', delay: 4 }}
          className="absolute top-1/2 right-1/3 w-64 h-64 rounded-full bg-accent-sky/5 blur-3xl"
        />
      </div>

      {/* Top badge */}
      <motion.div
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6 }}
        className="badge-sky mb-8"
      >
        <span className="w-1.5 h-1.5 rounded-full bg-accent-sky animate-pulse-slow" />
        Research Lab Edition · v2.0
      </motion.div>

      {/* Main Title */}
      <motion.div
        initial={{ opacity: 0, y: 30 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.8, delay: 0.1 }}
        className="text-center mb-6"
      >
        <h1 className="text-6xl md:text-8xl font-bold tracking-tight leading-none mb-3">
          <span className="shimmer-text">SecureDoc</span>
          <span className="text-accent-sky drop-shadow-[0_0_30px_#D99F2440]">AI</span>
        </h1>
        <div className="h-px w-48 mx-auto bg-gradient-to-r from-transparent via-accent-sky/40 to-transparent my-6" />
        <p className="text-lg md:text-xl text-white/50 font-light tracking-wide max-w-md mx-auto leading-relaxed">
          Offline Document Intelligence
        </p>
        <p className="text-sm text-white/30 mt-2 font-mono tracking-widest">
          Hybrid RAG · SLM · Confidence Scoring
        </p>
      </motion.div>

      {/* Feature pills */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ duration: 0.6, delay: 0.35 }}
        className="flex flex-wrap justify-center gap-3 mb-12"
      >
        {FEATURES.map(({ icon: Icon, text }, i) => (
          <motion.div
            key={text}
            initial={{ opacity: 0, scale: 0.9 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ delay: 0.4 + i * 0.08 }}
            className="flex items-center gap-2 px-3 py-1.5 rounded-full border border-border-subtle
                       bg-bg-secondary/60 text-white/50 text-xs backdrop-blur-sm"
          >
            <Icon className="w-3 h-3 text-accent-sky" />
            {text}
          </motion.div>
        ))}
      </motion.div>

      {/* CTA Button */}
      <motion.div
        initial={{ opacity: 0, scale: 0.9 }}
        animate={{ opacity: 1, scale: 1 }}
        transition={{ duration: 0.5, delay: 0.6 }}
      >
        <motion.button
          id="start-session-btn"
          onClick={onStart}
          whileHover={{ scale: 1.04 }}
          whileTap={{ scale: 0.97 }}
          className="relative group btn-primary text-base px-8 py-4 flex items-center gap-3"
        >
          {/* Button glow */}
          <motion.div
            animate={{ opacity: [0.3, 0.6, 0.3] }}
            transition={{ duration: 2, repeat: Infinity }}
            className="absolute inset-0 rounded-xl bg-accent-sky/20 blur-xl"
          />
          <span className="relative z-10">Start Session</span>
          <ArrowRight className="relative z-10 w-4 h-4 group-hover:translate-x-1 transition-transform" />
        </motion.button>
      </motion.div>

      {/* Bottom hint */}
      <motion.p
        initial={{ opacity: 0 }}
        animate={{ opacity: 1 }}
        transition={{ delay: 1.2 }}
        className="absolute bottom-8 text-xs text-white/20 font-mono tracking-widest"
      >
        localhost · no cloud · no auth · 100% private
      </motion.p>

      {/* Decorative corners */}
      <div className="absolute top-8 left-8 w-8 h-8 border-l-2 border-t-2 border-accent-sky/20 rounded-tl-lg" />
      <div className="absolute top-8 right-8 w-8 h-8 border-r-2 border-t-2 border-accent-sky/20 rounded-tr-lg" />
      <div className="absolute bottom-8 left-8 w-8 h-8 border-l-2 border-b-2 border-accent-sky/20 rounded-bl-lg" />
      <div className="absolute bottom-8 right-8 w-8 h-8 border-r-2 border-b-2 border-accent-sky/20 rounded-br-lg" />
    </div>
  )
}
