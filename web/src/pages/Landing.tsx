import { useEffect, useState, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useNavigate } from 'react-router-dom'

// ─── Types ───────────────────────────────────────────────────────────────────
interface LandingProps {
  onStart: () => void
}

// ─── Utility helpers ─────────────────────────────────────────────────────────
function rand(min: number, max: number) {
  return Math.floor(Math.random() * (max - min + 1)) + min
}
function randHex() {
  return Math.floor(Math.random() * 0xffff).toString(16).toUpperCase().padStart(4, '0')
}

// ─── Sub-components ──────────────────────────────────────────────────────────

/** Top-Left sonar / dual-ring targeter */
function SonarTargeter() {
  return (
    <div className="relative w-36 h-36 flex items-center justify-center">
      {/* Outer calibration ring – slow spin */}
      <svg
        className="absolute inset-0 w-full h-full"
        style={{ animation: 'spin 18s linear infinite' }}
        viewBox="0 0 144 144"
      >
        <circle cx="72" cy="72" r="68" fill="none" stroke="#D99F24" strokeWidth="0.5" strokeOpacity="0.4" strokeDasharray="4 6" />
        {Array.from({ length: 24 }).map((_, i) => {
          const angle = (i / 24) * Math.PI * 2
          const x1 = 72 + 68 * Math.cos(angle)
          const y1 = 72 + 68 * Math.sin(angle)
          const x2 = 72 + 62 * Math.cos(angle)
          const y2 = 72 + 62 * Math.sin(angle)
          return <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.5" />
        })}
        <text x="72" y="6" textAnchor="middle" fill="#D99F24" fontSize="4" fontFamily="monospace" opacity="0.7">HUD:SONAR/SCAN</text>
        <text x="140" y="74" textAnchor="middle" fill="#D99F24" fontSize="4" fontFamily="monospace" opacity="0.5" transform="rotate(90,140,74)">CALIB</text>
      </svg>

      {/* Inner sweep ring */}
      <svg
        className="absolute inset-0 w-full h-full"
        style={{ animation: 'spin 4s linear infinite' }}
        viewBox="0 0 144 144"
      >
        <defs>
          <radialGradient id="sweepGrad" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor="#D99F24" stopOpacity="0" />
            <stop offset="100%" stopColor="#D99F24" stopOpacity="0.3" />
          </radialGradient>
          <clipPath id="sweepClip">
            <path d="M72,72 L72,8 A64,64 0 0,1 136,72 Z" />
          </clipPath>
        </defs>
        <circle cx="72" cy="72" r="52" fill="none" stroke="#D99F24" strokeWidth="0.6" strokeOpacity="0.3" strokeDasharray="2 4" />
        <circle cx="72" cy="72" r="36" fill="none" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.5" />
        <path d="M72,72 L72,8 A64,64 0 0,1 136,72 Z" fill="url(#sweepGrad)" opacity="0.5" />
        <line x1="72" y1="72" x2="72" y2="8" stroke="#D99F24" strokeWidth="1" strokeOpacity="0.9" />
      </svg>

      {/* Center crosshair */}
      <svg className="absolute w-16 h-16" viewBox="0 0 64 64">
        <circle cx="32" cy="32" r="4" fill="none" stroke="#D99F24" strokeWidth="1.5" />
        <line x1="32" y1="2" x2="32" y2="22" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.8" />
        <line x1="32" y1="42" x2="32" y2="62" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.8" />
        <line x1="2" y1="32" x2="22" y2="32" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.8" />
        <line x1="42" y1="32" x2="62" y2="32" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.8" />
      </svg>

      {/* Ping dot */}
      <motion.div
        className="absolute w-2 h-2 rounded-full bg-[#D99F24]"
        animate={{ opacity: [1, 0, 1], scale: [1, 2.5, 1] }}
        transition={{ duration: 2.5, repeat: Infinity, ease: 'easeOut', repeatDelay: 1 }}
        style={{ top: '28%', left: '62%' }}
      />
    </div>
  )
}

/** Bottom-Left calibration ring */
function CalibrationRing() {
  return (
    <div className="relative w-32 h-32 flex items-center justify-center">
      <svg
        className="absolute inset-0 w-full h-full"
        style={{ animation: 'spin 30s linear infinite reverse' }}
        viewBox="0 0 128 128"
      >
        <circle cx="64" cy="64" r="60" fill="none" stroke="#D99F24" strokeWidth="0.4" strokeOpacity="0.3" strokeDasharray="1 5" />
        {Array.from({ length: 36 }).map((_, i) => {
          const angle = (i / 36) * Math.PI * 2
          const isLong = i % 6 === 0
          const r1 = 56, r2 = isLong ? 48 : 52
          return (
            <line key={i}
              x1={64 + r1 * Math.cos(angle)} y1={64 + r1 * Math.sin(angle)}
              x2={64 + r2 * Math.cos(angle)} y2={64 + r2 * Math.sin(angle)}
              stroke="#D99F24" strokeWidth={isLong ? 1 : 0.5} strokeOpacity={isLong ? 0.8 : 0.4}
            />
          )
        })}
        <circle cx="64" cy="64" r="40" fill="none" stroke="#D99F24" strokeWidth="0.6" strokeOpacity="0.5" strokeDasharray="6 2" />
        <text x="64" y="6" textAnchor="middle" fill="#D99F24" fontSize="5" fontFamily="monospace" opacity="0.6">SCALES</text>
      </svg>
      <svg className="absolute inset-0 w-full h-full" style={{ animation: 'spin 12s linear infinite' }} viewBox="0 0 128 128">
        <circle cx="64" cy="64" r="24" fill="none" stroke="#D99F24" strokeWidth="1" strokeOpacity="0.4" strokeDasharray="3 9" />
      </svg>
      <div className="text-center">
        <div className="text-[#D99F24] font-mono text-[8px] opacity-70">TECH</div>
        <div className="text-[#D99F24] font-mono text-[7px] opacity-50">BATANA</div>
      </div>
    </div>
  )
}

/** Orbital rings around the brand center */
function OrbitalRings() {
  return (
    <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
      {/* Outer orbit */}
      <svg
        className="absolute"
        style={{ width: '420px', height: '220px', animation: 'spin 24s linear infinite' }}
        viewBox="0 0 420 220"
      >
        <ellipse cx="210" cy="110" rx="206" ry="100" fill="none" stroke="#D99F24" strokeWidth="0.5" strokeOpacity="0.2" strokeDasharray="4 8" />
        <text x="10" y="80" fill="#D99F24" fontSize="6" fontFamily="monospace" opacity="0.5">TECH DIAGNOSTICS</text>
        <circle cx="210" cy="10" r="3" fill="#D99F24" opacity="0.6" />
        <circle cx="416" cy="110" r="2" fill="#D99F24" opacity="0.4" />
      </svg>
      {/* Inner orbit reverse */}
      <svg
        className="absolute"
        style={{ width: '340px', height: '160px', animation: 'spin 16s linear infinite reverse' }}
        viewBox="0 0 340 160"
      >
        <ellipse cx="170" cy="80" rx="166" ry="74" fill="none" stroke="#D99F24" strokeWidth="0.4" strokeOpacity="0.15" strokeDasharray="2 10" />
        <text x="300" y="60" fill="#D99F24" fontSize="5" fontFamily="monospace" opacity="0.4">ORBITAL DATA</text>
        <circle cx="170" cy="6" r="2" fill="#D99F24" opacity="0.5" />
      </svg>
    </div>
  )
}

/** Right-side scrolling data matrix */
function DataMatrix() {
  const [rows, setRows] = useState(() =>
    Array.from({ length: 8 }, (_, i) => ({
      id: `DATA ${String(i + 1).padStart(2, '0')}`,
      val: randHex(),
      sub: randHex(),
    }))
  )

  useEffect(() => {
    const iv = setInterval(() => {
      setRows(prev =>
        prev.map(r =>
          Math.random() > 0.6 ? { ...r, val: randHex(), sub: randHex() } : r
        )
      )
    }, 800)
    return () => clearInterval(iv)
  }, [])

  return (
    <div className="font-mono text-[9px] space-y-0.5">
      {rows.map((r, i) => (
        <div key={i} className="flex gap-2 items-center">
          <span className="text-[#D99F24]/60 w-12">{r.id}</span>
          <span className="text-white/50">{r.val}</span>
          <span className="text-[#D99F24]/30">{r.sub}</span>
        </div>
      ))}
    </div>
  )
}

/** Rotational orbital gauge (mid-right) */
function OrbitalGauge() {
  return (
    <div className="relative w-20 h-20">
      <svg className="absolute inset-0 w-full h-full" style={{ animation: 'spin 8s linear infinite' }} viewBox="0 0 80 80">
        <circle cx="40" cy="40" r="36" fill="none" stroke="#D99F24" strokeWidth="1" strokeOpacity="0.3" strokeDasharray="6 4" />
        <circle cx="40" cy="4" r="2.5" fill="#D99F24" opacity="0.7" />
      </svg>
      <svg className="absolute inset-0 w-full h-full" style={{ animation: 'spin 5s linear infinite reverse' }} viewBox="0 0 80 80">
        <circle cx="40" cy="40" r="26" fill="none" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.4" strokeDasharray="3 6" />
        <rect x="38" y="14" width="4" height="8" fill="#D99F24" opacity="0.6" rx="1" />
      </svg>
      <svg className="absolute inset-0 w-full h-full" viewBox="0 0 80 80">
        <circle cx="40" cy="40" r="14" fill="none" stroke="#D99F24" strokeWidth="1" strokeOpacity="0.6" />
        <circle cx="40" cy="40" r="4" fill="#D99F24" opacity="0.5" />
        <text x="40" y="68" textAnchor="middle" fill="#D99F24" fontSize="5" fontFamily="monospace" opacity="0.7">DIAL</text>
      </svg>
    </div>
  )
}

/** Signal telemetry wave (bottom-right) */
function SignalWave() {
  const [phase, setPhase] = useState(0)
  useEffect(() => {
    const iv = setInterval(() => setPhase(p => p + 0.3), 50)
    return () => clearInterval(iv)
  }, [])

  const points = Array.from({ length: 60 }, (_, i) => {
    const x = (i / 59) * 160
    const y = 20 + Math.sin((i / 8) + phase) * 8 + Math.sin((i / 4) + phase * 1.3) * 4
    return `${x},${y}`
  }).join(' ')

  return (
    <div>
      <div className="text-[#D99F24]/50 font-mono text-[8px] mb-1 tracking-wider">SIGNAL TELEMETRY</div>
      <svg viewBox="0 0 160 40" width="160" height="40">
        <rect width="160" height="40" fill="none" stroke="#D99F24" strokeWidth="0.3" strokeOpacity="0.3" />
        <polyline points={points} fill="none" stroke="#D99F24" strokeWidth="1" strokeOpacity="0.7" />
        {[-30, -20, -10].map((v, i) => (
          <text key={i} x={2} y={10 + i * 10} fill="#D99F24" fontSize="4" fontFamily="monospace" opacity="0.4">{v}</text>
        ))}
      </svg>
    </div>
  )
}

/** Coordinate grid (bottom-right) */
function CoordinateGrid() {
  const [coords, setCoords] = useState([45, 12, 90])
  useEffect(() => {
    const iv = setInterval(() => {
      setCoords(prev => prev.map(c => c + rand(-2, 2)))
    }, 600)
    return () => clearInterval(iv)
  }, [])

  return (
    <div>
      <div className="text-[#D99F24]/50 font-mono text-[8px] mb-1 tracking-wider">[ COORDINATE: SCOORDINETS ]</div>
      <svg viewBox="0 0 120 80" width="120" height="80">
        <rect width="120" height="80" fill="none" stroke="#D99F24" strokeWidth="0.3" strokeOpacity="0.3" />
        {/* grid dots */}
        {Array.from({ length: 6 }).map((_, xi) =>
          Array.from({ length: 4 }).map((_, yi) => (
            <circle key={`${xi}-${yi}`} cx={10 + xi * 20} cy={10 + yi * 20} r="1" fill="#D99F24" opacity="0.3" />
          ))
        )}
        {/* crosshair */}
        <line x1="60" y1="0" x2="60" y2="80" stroke="#D99F24" strokeWidth="0.3" strokeOpacity="0.4" />
        <line x1="0" y1="40" x2="120" y2="40" stroke="#D99F24" strokeWidth="0.3" strokeOpacity="0.4" />
        <circle cx="60" cy="40" r="6" fill="none" stroke="#D99F24" strokeWidth="0.8" strokeOpacity="0.6" />
        <circle cx="60" cy="40" r="2" fill="#D99F24" opacity="0.5" />
        {/* axes labels */}
        {[-22, -11, 0, 11, 22].map((v, i) => (
          <text key={i} x={20 + i * 20} y={78} fill="#D99F24" fontSize="4" fontFamily="monospace" opacity="0.4" textAnchor="middle">{v}</text>
        ))}
      </svg>
      <div className="font-mono text-[8px] text-[#D99F24]/60 mt-1">
        [ {coords[0]}, {coords[1]}, {coords[2]} ]
      </div>
    </div>
  )
}

/** Top-right digital/tracking scanner panel */
function DigitalScanner() {
  const [lines, setLines] = useState(() =>
    Array.from({ length: 6 }, () => ({ a: rand(0, 999), b: rand(0, 99) }))
  )
  useEffect(() => {
    const iv = setInterval(() => {
      setLines(prev => prev.map(l => Math.random() > 0.5 ? { a: rand(0, 999), b: rand(0, 99) } : l))
    }, 400)
    return () => clearInterval(iv)
  }, [])

  return (
    <div className="font-mono text-[8px] space-y-0.5">
      <div className="text-[#D99F24]/50 tracking-widest mb-1">DIGITAL/TRACKING SCANNER</div>
      {lines.map((l, i) => (
        <div key={i} className="flex gap-1 text-[#D99F24]/40">
          <span>DATA</span>
          <span className="text-white/50">{String(l.a).padStart(3, '0')}</span>
          <span className="text-[#D99F24]/30">DS</span>
          <span>{String(l.b).padStart(2, '0')}</span>
        </div>
      ))}
    </div>
  )
}

/** Scale ruler (left) */
function ScaleRuler({ values, label }: { values: number[]; label: string }) {
  return (
    <div className="flex flex-col items-end gap-0">
      <div className="text-[#D99F24]/40 font-mono text-[7px] tracking-widest mb-1">{label}</div>
      {values.map(v => (
        <div key={v} className="flex items-center gap-1">
          <span className="text-[#D99F24]/40 font-mono text-[7px] w-4 text-right">{v}</span>
          <div className="w-3 h-px bg-[#D99F24]/30" />
        </div>
      ))}
    </div>
  )
}

/** Horizontal scale ruler (bottom) */
function HorizRuler() {
  const vals = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10]
  return (
    <div className="flex items-end gap-0 absolute bottom-6 left-1/2 -translate-x-1/2">
      {vals.map(v => (
        <div key={v} className="flex flex-col items-center">
          <div className="h-2 w-px bg-[#D99F24]/30" />
          <span className="text-[#D99F24]/30 font-mono text-[6px]">{v}</span>
        </div>
      ))}
    </div>
  )
}

/** Boot flash overlay */
function BootFlash({ onDone }: { onDone: () => void }) {
  useEffect(() => {
    const t = setTimeout(onDone, 900)
    return () => clearTimeout(t)
  }, [onDone])
  return (
    <motion.div
      className="fixed inset-0 z-[200] flex items-center justify-center"
      initial={{ opacity: 0 }}
      animate={{ opacity: [0, 1, 1, 0.8, 1, 0] }}
      transition={{ duration: 0.9, times: [0, 0.15, 0.4, 0.55, 0.7, 1] }}
      style={{ background: '#D99F24' }}
    >
      <motion.div
        className="text-black font-mono text-2xl font-bold tracking-widest"
        animate={{ opacity: [0, 1, 0, 1, 0] }}
        transition={{ duration: 0.9, times: [0, 0.2, 0.45, 0.65, 1] }}
      >
        SYSTEM BOOT — INITIALIZING…
      </motion.div>
    </motion.div>
  )
}

// ─── Main Landing ─────────────────────────────────────────────────────────────
export default function Landing({ onStart }: LandingProps) {
  const navigate = useNavigate()
  const [booting, setBooting] = useState(false)
  const [phase, setPhase] = useState(0) // 0=hidden,1=grid,2=corners,3=brand,4=telemetry

  // Sequential boot phases
  useEffect(() => {
    const timers = [
      setTimeout(() => setPhase(1), 100),   // grid
      setTimeout(() => setPhase(2), 500),   // corners / radars
      setTimeout(() => setPhase(3), 900),   // brand
      setTimeout(() => setPhase(4), 1400),  // telemetry
    ]
    return () => timers.forEach(clearTimeout)
  }, [])

  const handleStart = useCallback(() => {
    setBooting(true)
  }, [])

  const handleBootDone = useCallback(() => {
    onStart()
    navigate('/chat')
  }, [navigate, onStart])

  return (
    <div
      className="relative min-h-screen w-full overflow-hidden select-none"
      style={{ background: '#06080C' }}
    >
      {/* ── Boot Flash ─────────────────────────────────────────────── */}
      <AnimatePresence>
        {booting && <BootFlash onDone={handleBootDone} />}
      </AnimatePresence>

      {/* ── Phase 1: HUD Grid overlay ──────────────────────────────── */}
      <motion.div
        className="absolute inset-0 pointer-events-none"
        initial={{ opacity: 0 }}
        animate={{ opacity: phase >= 1 ? 1 : 0 }}
        transition={{ duration: 0.3 }}
        style={{
          backgroundImage:
            'linear-gradient(rgba(217,159,36,0.025) 1px,transparent 1px),linear-gradient(90deg,rgba(217,159,36,0.025) 1px,transparent 1px)',
          backgroundSize: '32px 32px',
        }}
      />

      {/* ── Faint vignette ─────────────────────────────────────────── */}
      <div
        className="absolute inset-0 pointer-events-none"
        style={{
          background: 'radial-gradient(ellipse 90% 70% at 50% 50%, transparent 50%, rgba(0,0,0,0.7) 100%)',
        }}
      />

      {/* ══════════════════════════════════════════════════════════════
          PHASE 2 — CORNERS / PERIPHERAL HARDWARE / RADARS
      ══════════════════════════════════════════════════════════════ */}

      {/* ── Top-Left Corner metrics ───────────────────────────────── */}
      <motion.div
        className="absolute top-5 left-5 z-10"
        initial={{ opacity: 0, scale: 0.85 }}
        animate={{ opacity: phase >= 2 ? 1 : 0, scale: phase >= 2 ? 1 : 0.85 }}
        transition={{ duration: 0.5 }}
      >
        {/* Corner bracket */}
        <div className="absolute -top-1 -left-1 w-5 h-5 border-t border-l border-[#D99F24]/50" />
        <div className="font-mono text-[8px] text-[#D99F24]/70 space-y-0.5 ml-3 mt-2">
          <div>[ HOST: 127.0.0.1:8000 ]</div>
          <motion.div animate={{ opacity: [1, 0.4, 1] }} transition={{ duration: 1.4, repeat: Infinity }}>
            CALIB_STATUS: ACTIVE
          </motion.div>
          <div>LATENCY: &lt;1ms</div>
          <div>AIR-GAPPED ENVIRONMENT</div>
        </div>
        {/* Scan bar */}
        <motion.div
          className="mt-1 h-px bg-[#D99F24]/40 ml-3"
          animate={{ width: ['0%', '90%', '60%', '90%'] }}
          transition={{ duration: 2.5, repeat: Infinity, ease: 'easeInOut' }}
        />
      </motion.div>

      {/* ── Top-Left sonar ────────────────────────────────────────── */}
      <motion.div
        className="absolute top-12 left-16 z-10"
        initial={{ opacity: 0, scale: 0.7 }}
        animate={{ opacity: phase >= 2 ? 1 : 0, scale: phase >= 2 ? 1 : 0.7 }}
        transition={{ duration: 0.6, delay: 0.1 }}
      >
        <SonarTargeter />
      </motion.div>

      {/* ── Bottom-Left calibration ring ───────────────────────────── */}
      <motion.div
        className="absolute bottom-10 left-12 z-10"
        initial={{ opacity: 0, scale: 0.7 }}
        animate={{ opacity: phase >= 2 ? 1 : 0, scale: phase >= 2 ? 1 : 0.7 }}
        transition={{ duration: 0.6, delay: 0.2 }}
      >
        <CalibrationRing />
      </motion.div>

      {/* ── Bottom-Left corner metrics ─────────────────────────────── */}
      <motion.div
        className="absolute bottom-5 left-5 z-10"
        initial={{ opacity: 0 }}
        animate={{ opacity: phase >= 2 ? 1 : 0 }}
        transition={{ duration: 0.5, delay: 0.3 }}
      >
        <div className="font-mono text-[8px] text-[#D99F24]/60 space-y-0.5">
          <div>HOST: 127.0.0.0:1:8000</div>
          <motion.div animate={{ opacity: [1, 0.3, 1] }} transition={{ duration: 1.8, repeat: Infinity }}>
            CALIB_STATUS: ACTIVE
          </motion.div>
          <div>LATENCY: &lt;1ms</div>
          <div>AIR-GAPPED ENVIRONMENT</div>
        </div>
        <div className="absolute -bottom-1 -left-1 w-5 h-5 border-b border-l border-[#D99F24]/50" />
      </motion.div>

      {/* ── Left scale ruler ──────────────────────────────────────── */}
      <motion.div
        className="absolute left-4 top-1/4 z-10"
        initial={{ opacity: 0 }}
        animate={{ opacity: phase >= 2 ? 0.7 : 0 }}
        transition={{ duration: 0.5, delay: 0.2 }}
      >
        <ScaleRuler values={[30, 20, 10, 0, -10, -20, -30]} label="SSCALES" />
      </motion.div>

      {/* ── Top-Center bezeled banner ──────────────────────────────── */}
      <motion.div
        className="absolute top-4 left-1/2 -translate-x-1/2 z-10"
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: phase >= 2 ? 1 : 0, y: phase >= 2 ? 0 : -10 }}
        transition={{ duration: 0.5, delay: 0.15 }}
      >
        <div className="relative px-5 py-1.5 border border-[#D99F24]/50 font-mono text-[9px] text-[#D99F24] tracking-widest"
          style={{ boxShadow: '0 0 12px rgba(217,159,36,0.2), inset 0 0 12px rgba(217,159,36,0.05)' }}
        >
          {/* Corner ticks */}
          <div className="absolute -top-px -left-px w-2 h-2 border-t-2 border-l-2 border-[#D99F24]" />
          <div className="absolute -top-px -right-px w-2 h-2 border-t-2 border-r-2 border-[#D99F24]" />
          <div className="absolute -bottom-px -left-px w-2 h-2 border-b-2 border-l-2 border-[#D99F24]" />
          <div className="absolute -bottom-px -right-px w-2 h-2 border-b-2 border-r-2 border-[#D99F24]" />
          <motion.span
            animate={{ opacity: [1, 0.6, 1] }}
            transition={{ duration: 2.5, repeat: Infinity }}
          >
            OFFLINE SECURE CORE // v2.0
          </motion.span>
        </div>
      </motion.div>

      {/* ── Top-Right: digital scanner ────────────────────────────── */}
      <motion.div
        className="absolute top-10 right-6 z-10"
        initial={{ opacity: 0, x: 20 }}
        animate={{ opacity: phase >= 4 ? 1 : 0, x: phase >= 4 ? 0 : 20 }}
        transition={{ duration: 0.5 }}
      >
        <div className="absolute -top-1 -right-1 w-5 h-5 border-t border-r border-[#D99F24]/50" />
        <DigitalScanner />
      </motion.div>

      {/* ── Right: data matrix rows ───────────────────────────────── */}
      <motion.div
        className="absolute top-32 right-6 z-10"
        initial={{ opacity: 0, x: 20 }}
        animate={{ opacity: phase >= 4 ? 1 : 0, x: phase >= 4 ? 0 : 20 }}
        transition={{ duration: 0.5, delay: 0.1 }}
      >
        <DataMatrix />
      </motion.div>

      {/* ── Mid-Right orbital gauge ───────────────────────────────── */}
      <motion.div
        className="absolute right-10 z-10"
        style={{ top: '45%' }}
        initial={{ opacity: 0, scale: 0.7 }}
        animate={{ opacity: phase >= 4 ? 1 : 0, scale: phase >= 4 ? 1 : 0.7 }}
        transition={{ duration: 0.5, delay: 0.15 }}
      >
        <div className="font-mono text-[8px] text-[#D99F24]/50 mb-1 tracking-widest">NCLOLBITAL DATA</div>
        <OrbitalGauge />
        <div className="font-mono text-[8px] text-[#D99F24]/40 mt-1">NCLO RLBITAL</div>
        <div className="font-mono text-[7px] text-[#D99F24]/30">DATA</div>
      </motion.div>

      {/* ── Bottom-Right: signal wave ─────────────────────────────── */}
      <motion.div
        className="absolute bottom-20 right-6 z-10"
        initial={{ opacity: 0, x: 20 }}
        animate={{ opacity: phase >= 4 ? 1 : 0, x: phase >= 4 ? 0 : 20 }}
        transition={{ duration: 0.5, delay: 0.2 }}
      >
        <SignalWave />
      </motion.div>

      {/* ── Bottom-Right: coordinate grid ────────────────────────── */}
      <motion.div
        className="absolute bottom-4 right-6 z-10"
        initial={{ opacity: 0, x: 20 }}
        animate={{ opacity: phase >= 4 ? 1 : 0, x: phase >= 4 ? 0 : 20 }}
        transition={{ duration: 0.5, delay: 0.25 }}
      >
        <CoordinateGrid />
        <div className="absolute -bottom-1 -right-1 w-5 h-5 border-b border-r border-[#D99F24]/50" />
      </motion.div>

      {/* ── Bottom-Right corner label ─────────────────────────────── */}
      <motion.div
        className="absolute bottom-5 right-5 z-10 font-mono text-[8px] text-[#D99F24]/50 space-y-0.5"
        initial={{ opacity: 0 }}
        animate={{ opacity: phase >= 2 ? 1 : 0 }}
        transition={{ duration: 0.4, delay: 0.3 }}
        style={{ bottom: '130px', right: '20px' }}
      >
        <div>LATENCY: &lt;1ms</div>
        <div>AIR-GAPPED ENVIRONMENT</div>
      </motion.div>

      {/* ── Horizontal scale ruler bottom ─────────────────────────── */}
      <motion.div
        className="absolute bottom-0 left-0 right-0 flex justify-center z-10"
        initial={{ opacity: 0 }}
        animate={{ opacity: phase >= 2 ? 0.7 : 0 }}
        transition={{ duration: 0.5, delay: 0.2 }}
      >
        <div className="flex items-end gap-0">
          {[100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0].map(v => (
            <div key={v} className="flex flex-col items-center w-8">
              <div className="h-2 w-px bg-[#D99F24]/30" />
              <span className="text-[#D99F24]/30 font-mono text-[6px]">{v}</span>
            </div>
          ))}
        </div>
      </motion.div>

      {/* ══════════════════════════════════════════════════════════════
          PHASE 3 — BRAND CENTER
      ══════════════════════════════════════════════════════════════ */}

      {/* ── Orbital rings (always render, control opacity) ─────────── */}
      <div className="absolute inset-0 flex items-center justify-center pointer-events-none z-5" style={{ top: '-60px' }}>
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: phase >= 3 ? 1 : 0 }}
          transition={{ duration: 0.6 }}
        >
          <OrbitalRings />
        </motion.div>
      </div>

      {/* ── Center column ─────────────────────────────────────────── */}
      <div className="absolute inset-0 flex flex-col items-center justify-center z-20">

        {/* Brand logo */}
        <motion.div
          className="text-center mb-2 relative"
          initial={{ opacity: 0, scale: 0.9 }}
          animate={{ opacity: phase >= 3 ? 1 : 0, scale: phase >= 3 ? 1 : 0.9 }}
          transition={{ duration: 0.5 }}
        >
          <h1 className="text-7xl md:text-8xl font-bold tracking-tight leading-none">
            <span className="text-white drop-shadow-[0_0_30px_rgba(255,255,255,0.3)]">SecureDoc</span>
            <span
              className="font-bold"
              style={{
                background: 'linear-gradient(to right, #D99F24, #F5D061, #9E6E10)',
                WebkitBackgroundClip: 'text',
                WebkitTextFillColor: 'transparent',
                filter: 'drop-shadow(0 0 20px rgba(217,159,36,0.5))',
              }}
            >AI</span>
          </h1>

          {/* Sub-labels */}
          <div className="mt-3 flex flex-col items-center gap-1">
            <div className="flex items-center gap-2">
              <motion.div
                className="w-6 h-px bg-[#D99F24]/60"
                animate={{ scaleX: [1, 0.6, 1] }}
                transition={{ duration: 2, repeat: Infinity }}
              />
              <span className="font-mono text-[10px] tracking-[0.25em] text-white/60 uppercase">
                OFFLINE DOCUMENT INTELLIGENCE
              </span>
              <motion.div
                className="w-6 h-px bg-[#D99F24]/60"
                animate={{ scaleX: [1, 0.6, 1] }}
                transition={{ duration: 2, repeat: Infinity, delay: 0.5 }}
              />
            </div>
            <div className="flex items-center gap-2">
              <motion.div
                className="w-1.5 h-1.5 rounded-full bg-[#D99F24]"
                animate={{ opacity: [1, 0, 1] }}
                transition={{ duration: 0.8, repeat: Infinity }}
              />
              <span className="font-mono text-[9px] tracking-[0.2em] text-[#D99F24]/60 uppercase">
                LOCAL RAG &amp; RERANK LABS
              </span>
              <motion.div
                className="w-1.5 h-1.5 rounded-full bg-[#D99F24]"
                animate={{ opacity: [1, 0, 1] }}
                transition={{ duration: 0.8, repeat: Infinity, delay: 0.4 }}
              />
            </div>
          </div>
        </motion.div>

        {/* Telemetry tick strip (small data line under brand) */}
        <motion.div
          className="flex items-center gap-4 my-3"
          initial={{ opacity: 0 }}
          animate={{ opacity: phase >= 4 ? 1 : 0 }}
          transition={{ duration: 0.4 }}
        >
          <TelemetryTick label="STAT0" />
          <TelemetryTick label="SCC34" />
          <TelemetryTick label="UMOD" />
          <TelemetryTick label="SL3M" />
        </motion.div>

        {/* ════════════════════════════════════════════════════════════
            THE HUD BEZEL CTA BUTTON
        ════════════════════════════════════════════════════════════ */}
        <motion.div
          className="relative mt-6"
          initial={{ opacity: 0, scale: 0.85 }}
          animate={{ opacity: phase >= 3 ? 1 : 0, scale: phase >= 3 ? 1 : 0.85 }}
          transition={{ duration: 0.5, delay: 0.2 }}
        >
          {/* Outer pulse ring */}
          <motion.div
            className="absolute inset-0 rounded-sm border border-[#D99F24]/30"
            animate={{ boxShadow: ['0 0 0px rgba(217,159,36,0)', '0 0 20px rgba(217,159,36,0.3)', '0 0 0px rgba(217,159,36,0)'] }}
            transition={{ duration: 2, repeat: Infinity, ease: 'easeInOut' }}
            style={{ margin: '-12px' }}
          />

          {/* Above label */}
          <div className="absolute -top-5 left-0 right-0 flex items-center justify-center gap-2">
            <div className="h-px flex-1 bg-[#D99F24]/20" />
            <span className="font-mono text-[8px] text-[#D99F24]/60 tracking-widest">INITIALIZE SYSTEM COGNITION</span>
            <div className="h-px flex-1 bg-[#D99F24]/20" />
          </div>

          {/* The bezel frame */}
          <div
            className="relative p-[2px]"
            style={{ background: 'linear-gradient(to bottom, #D99F2440, #D99F2410, #D99F2440)' }}
          >
            <div
              className="relative px-1 py-1"
              style={{ background: '#06080C', border: '1px solid rgba(217,159,36,0.2)' }}
            >
              {/* Corner accent brackets */}
              <div className="absolute -top-px -left-px w-3 h-3 border-t-2 border-l-2 border-[#D99F24]" />
              <div className="absolute -top-px -right-px w-3 h-3 border-t-2 border-r-2 border-[#D99F24]" />
              <div className="absolute -bottom-px -left-px w-3 h-3 border-b-2 border-l-2 border-[#D99F24]" />
              <div className="absolute -bottom-px -right-px w-3 h-3 border-b-2 border-r-2 border-[#D99F24]" />

              {/* Side scale indicators */}
              <div className="absolute left-1 top-1/2 -translate-y-1/2 flex flex-col gap-0.5">
                {[0, 1, 2].map(i => (
                  <motion.div key={i}
                    className="w-1.5 h-px bg-[#D99F24]"
                    animate={{ opacity: [0.3, 1, 0.3] }}
                    transition={{ duration: 1.2, repeat: Infinity, delay: i * 0.3 }}
                  />
                ))}
              </div>
              <div className="absolute right-1 top-1/2 -translate-y-1/2 flex flex-col gap-0.5">
                {[0, 1, 2].map(i => (
                  <motion.div key={i}
                    className="w-1.5 h-px bg-[#D99F24]"
                    animate={{ opacity: [0.3, 1, 0.3] }}
                    transition={{ duration: 1.2, repeat: Infinity, delay: i * 0.3 + 0.6 }}
                  />
                ))}
              </div>

              {/* Tracking boxes (top corners inside bezel) */}
              <div className="absolute top-2 left-6 w-3 h-3 border border-[#D99F24]/50" />
              <div className="absolute top-2 right-6 w-3 h-3 border border-[#D99F24]/50" />

              {/* The button */}
              <motion.button
                onClick={handleStart}
                className="relative group overflow-hidden font-mono font-bold tracking-[0.15em] uppercase"
                whileHover={{ scale: 1.03 }}
                whileTap={{ scale: 0.97 }}
                style={{
                  padding: '14px 48px',
                  background: '#D99F24',
                  color: '#06080C',
                  fontSize: '15px',
                  letterSpacing: '0.15em',
                  border: 'none',
                  cursor: 'pointer',
                  display: 'block',
                }}
              >
                {/* Idle glow */}
                <motion.div
                  className="absolute inset-0"
                  animate={{ opacity: [0.2, 0.5, 0.2] }}
                  transition={{ duration: 2, repeat: Infinity }}
                  style={{ background: 'radial-gradient(ellipse at 50% 50%, rgba(255,255,255,0.2), transparent)' }}
                />
                {/* Hover scan shine */}
                <div
                  className="absolute inset-0 opacity-0 group-hover:opacity-100 transition-opacity duration-300"
                  style={{
                    background: 'linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.3) 50%, transparent 100%)',
                    animation: 'btnScan 0.6s linear infinite',
                  }}
                />
                {/* Hover glow shadow */}
                <motion.div
                  className="absolute inset-0 opacity-0 group-hover:opacity-100"
                  style={{ boxShadow: '0 0 30px rgba(217,159,36,0.8)', transition: 'opacity 0.2s' }}
                />
                <span className="relative z-10">[ START SESSION →&nbsp;]</span>
              </motion.button>
            </div>
          </div>

          {/* Below label */}
          <div className="absolute -bottom-5 left-0 right-0 flex items-center justify-center gap-2">
            <div className="h-px flex-1 bg-[#D99F24]/20" />
            <motion.span
              className="font-mono text-[8px] text-[#D99F24]/60 tracking-widest"
              animate={{ opacity: [1, 0.5, 1] }}
              transition={{ duration: 2, repeat: Infinity }}
            >
              SECURE ACCESS [ READY ]
            </motion.span>
            <div className="h-px flex-1 bg-[#D99F24]/20" />
          </div>
        </motion.div>
      </div>

      {/* ── Inline keyframe for btn scan ─────────────────────────── */}
      <style>{`
        @keyframes btnScan {
          0%   { transform: translateX(-100%); }
          100% { transform: translateX(200%); }
        }
        @keyframes spin {
          from { transform: rotate(0deg); }
          to   { transform: rotate(360deg); }
        }
      `}</style>
    </div>
  )
}

// ─── Tiny telemetry tick component ───────────────────────────────────────────
function TelemetryTick({ label }: { label: string }) {
  const [val, setVal] = useState(() => rand(100, 999))
  useEffect(() => {
    const iv = setInterval(() => setVal(rand(100, 999)), 700 + rand(0, 500))
    return () => clearInterval(iv)
  }, [])
  return (
    <div className="flex items-center gap-1">
      <motion.div
        className="w-1 h-1 rounded-full bg-[#D99F24]"
        animate={{ opacity: [1, 0.2, 1] }}
        transition={{ duration: 0.9, repeat: Infinity }}
      />
      <span className="font-mono text-[8px] text-[#D99F24]/50">{label}</span>
      <span className="font-mono text-[8px] text-white/30">{val}</span>
    </div>
  )
}
