import { useEffect, useState } from 'react'
import { motion, useMotionValue, useTransform, animate } from 'framer-motion'
import { useNavigate } from 'react-router-dom'
import {
  FileText, Layers, Cpu, FlaskConical, ShieldCheck, Database,
  RefreshCw, Zap, Upload, Search, Terminal, TrendingUp,
  CheckCircle2, Clock, Play,
} from 'lucide-react'
import ExperimentBadge from '../components/ExperimentBadge'
import PipelineViz from '../components/PipelineViz'
import { ApiError, api } from '../api/client'
import { ApiErrorState, LoadingState } from '../components/ApiState'
import { useApiResource } from '../hooks/useApiResource'

// ─── Types ───────────────────────────────────────────────────────────────────
type FilterKey = 'all' | 'pending' | 'indexed'

// ─── Animated counter ────────────────────────────────────────────────────────
function CountUp({ value, className }: { value: number; className?: string }) {
  const mv      = useMotionValue(0)
  const rounded = useTransform(mv, v => Math.round(v))
  useEffect(() => {
    const c = animate(mv, value, { duration: 1.4, ease: [0.16, 1, 0.3, 1] })
    return c.stop
  }, [value, mv])
  return <motion.span className={className}>{rounded}</motion.span>
}

// ─── Stat card ───────────────────────────────────────────────────────────────
interface StatCardProps {
  title:     string
  value:     number | string
  icon:      React.ReactNode
  iconBg:    string
  iconColor: string
  sub?:      string
  doAnim?:   boolean
  delay?:    number
}
function StatCard({ title, value, icon, iconBg, iconColor, sub, doAnim = false, delay = 0 }: StatCardProps) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.4, delay }}
      whileHover={{ y: -2, transition: { duration: 0.15 } }}
      className="card p-5 cursor-default group"
    >
      <div className="flex items-start justify-between mb-4">
        <p className="text-xs font-medium text-white/40 uppercase tracking-widest">{title}</p>
        <div className={`w-9 h-9 rounded-xl bg-gradient-to-br ${iconBg} border border-white/5 flex items-center justify-center`}>
          <span className={iconColor}>{icon}</span>
        </div>
      </div>
      <div className="flex items-end gap-1.5">
        {doAnim && typeof value === 'number' ? (
          <CountUp value={value} className="text-3xl font-bold text-white" />
        ) : (
          <span className="text-2xl font-bold text-white">{value}</span>
        )}
      </div>
      {sub && <p className="mt-1.5 text-xs text-white/30 truncate">{sub}</p>}
      <div className="mt-4 h-px w-0 group-hover:w-full transition-all duration-500 rounded-full bg-gradient-to-r from-red-500/50 to-amber-500/50 opacity-0 group-hover:opacity-100" />
    </motion.div>
  )
}

// ─── Metric row ──────────────────────────────────────────────────────────────
function MetricRow({ label, value, pct, color }: { label: string; value: string; pct: number; color: string }) {
  return (
    <div className="space-y-1.5">
      <div className="flex justify-between text-xs">
        <span className="text-white/50">{label}</span>
        <span className="text-white/80 font-mono">{value}</span>
      </div>
      <div className="h-1.5 rounded-full bg-white/5 overflow-hidden">
        <motion.div
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 1, delay: 0.3, ease: 'easeOut' }}
          className={`h-full rounded-full ${color}`}
        />
      </div>
    </div>
  )
}

// ─── Main Dashboard ───────────────────────────────────────────────────────────
export default function Dashboard() {
  const [filter, setFilter] = useState<FilterKey>('all')
  const navigate = useNavigate()

  const { data: status, loading, error, reload: fetchStatus } =
    useApiResource(api.getStatus)

  useEffect(() => {
    const iv = window.setInterval(() => void fetchStatus(), 15000)
    return () => window.clearInterval(iv)
  }, [fetchStatus])

  if (loading) return <LoadingState label="Loading system status…" />
  if (error || !status) {
    return <ApiErrorState error={error || new ApiError('Status unavailable.', 0)} onRetry={fetchStatus} />
  }

  const flags = [
    { label: 'BM25',     active: status.use_bm25 },
    { label: 'Reranker', active: status.use_reranker },
    { label: 'EBCS',     active: status.use_confidence },
    { label: 'Mistral',  active: status.use_mistral },
  ]

  const filters: { key: FilterKey; label: string }[] = [
    { key: 'all',     label: 'All Documents' },
    { key: 'pending', label: 'Pending' },
    { key: 'indexed', label: 'Indexed' },
  ]

  const quickActions = [
    { icon: Upload,   label: 'Upload File',     color: 'text-[#D99F24]', onClick: () => navigate('/documents') },
    { icon: Play,     label: 'Process Corpus',  color: 'text-[#D99F24]', onClick: () => navigate('/documents') },
    { icon: Search,   label: 'AI Query',        color: 'text-[#D99F24]', onClick: () => navigate('/query') },
    { icon: Terminal, label: 'Experiments',     color: 'text-[#D99F24]', onClick: () => navigate('/experiments') },
  ]

  return (
    <div className="w-full space-y-6">

      {/* ── Page Header ── */}
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="flex items-center gap-4">
        <div className="w-1 h-8 rounded-full bg-gradient-to-b from-red-500 to-red-700 shadow-red-glow flex-shrink-0" />
        <div>
          <h1 className="text-2xl font-extrabold text-white tracking-tight">Dashboard</h1>
          <div className="h-px w-32 bg-gradient-to-r from-[#D99F24]/50 to-transparent mt-1" />
        </div>
        <div className="ml-auto">
          <motion.button
            whileTap={{ scale: 0.93 }}
            onClick={() => void fetchStatus()}
            className="p-2 rounded-xl bg-white/5 border border-white/10 text-white/40 hover:text-white hover:border-red-500/30 transition-all"
          >
            <RefreshCw className="w-4 h-4" />
          </motion.button>
        </div>
      </motion.div>

      {/* ── Quick Options Bar ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.08 }}
        className="bg-[#0C0D12] border border-red-600/30 rounded-2xl p-4 shadow-red-glow"
      >
        <p className="text-xs font-bold text-[#D99F24] uppercase tracking-widest mb-3">Quick Actions</p>
        <div className="flex items-center gap-2 flex-wrap">
          {quickActions.map(({ icon: Icon, label, color, onClick }) => (
            <button
              key={label}
              onClick={onClick}
              className="flex items-center gap-2 px-4 py-2.5 rounded-xl bg-white/[0.03] border border-red-600/20 hover:border-red-500/40 hover:bg-red-950/20 transition-all text-sm font-medium text-white/70 hover:text-white group"
            >
              <Icon className={`w-4 h-4 ${color} group-hover:scale-110 transition-transform`} />
              {label}
            </button>
          ))}
        </div>
      </motion.div>

      {/* ── Two-column layout ── */}
      <div className="flex gap-6 items-start">

        {/* ══ LEFT MAIN COLUMN ══ */}
        <div className="flex-1 min-w-0 space-y-6">

          {/* ── Filter chips ── */}
          <div className="flex items-center gap-2 flex-wrap">
            {filters.map(({ key, label }) => (
              <button
                key={key}
                onClick={() => setFilter(key)}
                className={`px-4 py-1.5 rounded-full text-xs font-medium transition-all duration-200 ${
                  filter === key
                    ? 'bg-red-700/30 text-red-300 border border-red-500/40 shadow-red-glow'
                    : 'bg-white/5 text-slate-500 border border-white/5 hover:border-red-600/20 hover:text-slate-300'
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* ── Stat Cards Grid ── */}
          <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
            <StatCard
              title="Documents" value={status.documents_indexed}
              icon={<FileText className="w-4 h-4" />}
              iconBg="from-red-900/50 to-red-800/30" iconColor="text-red-400"
              doAnim delay={0.05}
            />
            <StatCard
              title="Chunks" value={status.chunks}
              icon={<Layers className="w-4 h-4" />}
              iconBg="from-amber-900/50 to-amber-800/30" iconColor="text-amber-400"
              doAnim delay={0.1}
            />
            <StatCard
              title="Active Model" value={status.active_model}
              icon={<Cpu className="w-4 h-4" />}
              iconBg="from-red-900/40 to-rose-800/20" iconColor="text-rose-400"
              delay={0.15}
            />
            <StatCard
              title="Experiment" value={status.experiment_mode}
              icon={<FlaskConical className="w-4 h-4" />}
              iconBg="from-amber-900/40 to-yellow-800/20" iconColor="text-yellow-400"
              sub={status.experiment_name} delay={0.2}
            />
            <StatCard
              title="Vector DB" value={status.vector_db.toUpperCase()}
              icon={<Database className="w-4 h-4" />}
              iconBg="from-red-950/60 to-red-900/30" iconColor="text-red-300"
              delay={0.25}
            />
            <StatCard
              title="Index Status" value={status.index_ready ? 'Ready' : 'Pending'}
              icon={<ShieldCheck className="w-4 h-4" />}
              iconBg={status.index_ready ? 'from-emerald-900/50 to-emerald-800/30' : 'from-red-900/50 to-red-800/30'}
              iconColor={status.index_ready ? 'text-emerald-400' : 'text-red-400'}
              delay={0.3}
            />
          </div>

          {/* ── Pipeline Visualization ── */}
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.35 }}
            className="card p-6"
          >
            <div className="flex items-center justify-between mb-6">
              <div>
                <p className="section-title">Active Pipeline</p>
                <h3 className="text-base font-semibold text-white">
                  Experiment {status.experiment_mode}
                </h3>
              </div>
              <ExperimentBadge exp={status.experiment_mode} active />
            </div>
            <PipelineViz experiment={status.experiment_mode} status="idle" />
          </motion.div>

          {/* ── Feature Flags ── */}
          <motion.div
            initial={{ opacity: 0, y: 16 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: 0.42 }}
            className="card p-6"
          >
            <p className="section-title">Pipeline Flags</p>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {flags.map(({ label, active }) => (
                <div
                  key={label}
                  className={`flex items-center gap-2.5 px-4 py-3 rounded-xl border transition-all duration-300 ${
                    active
                      ? 'border-red-500/30 bg-red-500/5 text-red-300'
                      : 'border-white/5 bg-white/[0.02] text-white/20'
                  }`}
                >
                  <div className={`w-2 h-2 rounded-full ${active ? 'bg-red-400 shadow-red-glow' : 'bg-white/10'}`} />
                  <span className="text-sm font-medium">{label}</span>
                  <span className={`ml-auto text-[10px] font-mono ${active ? 'text-[#D99F24]' : 'text-white/15'}`}>
                    {active ? 'ON' : 'OFF'}
                  </span>
                </div>
              ))}
            </div>
            {status.use_reranker && (
              <div className="mt-3 px-4 py-2 rounded-xl bg-white/[0.03] border border-red-600/10">
                <span className="text-xs text-white/30">Reranker type: </span>
                <span className="text-xs font-mono text-[#D99F24]">{status.reranker_type}</span>
              </div>
            )}
          </motion.div>
        </div>

        {/* ══ RIGHT UTILITY PANEL ══ */}
        <div className="hidden xl:flex flex-col gap-5 w-72 flex-shrink-0">

          {/* ── System Vitals ── */}
          <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.2 }}
            className="card p-5"
          >
            <div className="flex items-center justify-between mb-4">
              <p className="section-title mb-0">System Vitals</p>
              <Zap className="w-3.5 h-3.5 text-[#D99F24]/60" />
            </div>
            <div className="space-y-4">
              <MetricRow
                label="Vector Index Coverage"
                value={status.index_ready ? '100%' : '0%'}
                pct={status.index_ready ? 100 : 0}
                color="bg-gradient-to-r from-red-600 to-red-400"
              />
              <MetricRow
                label="RAG Retrieval"
                value="< 50ms"
                pct={82}
                color="bg-gradient-to-r from-amber-600 to-amber-400"
              />
              <MetricRow
                label="RAM Usage"
                value="4.2 / 16 GB"
                pct={26}
                color="bg-gradient-to-r from-red-700 to-rose-500"
              />
              <MetricRow
                label="CPU Load"
                value="12%"
                pct={12}
                color="bg-gradient-to-r from-emerald-600 to-emerald-400"
              />
            </div>
          </motion.div>

          {/* ── Recent Activity ── */}
          <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.3 }}
            className="card p-5"
          >
            <div className="flex items-center justify-between mb-4">
              <p className="section-title mb-0">Activity</p>
              <TrendingUp className="w-3.5 h-3.5 text-[#D99F24]/60" />
            </div>
            <div className="space-y-3">
              {[
                { icon: CheckCircle2, color: 'text-emerald-400', bg: 'bg-emerald-500/10',
                  label: 'Index ready', time: 'Just now' },
                { icon: Database,     color: 'text-[#D99F24]',   bg: 'bg-[#D99F24]/10',
                  label: `${status.chunks} chunks stored`, time: '2m ago' },
                { icon: Clock,        color: 'text-red-400',     bg: 'bg-red-500/10',
                  label: `${status.documents_indexed} docs indexed`, time: '5m ago' },
              ].map(({ icon: Icon, color, bg, label, time }) => (
                <div key={label} className="flex items-start gap-3">
                  <div className={`w-7 h-7 rounded-lg ${bg} flex items-center justify-center flex-shrink-0`}>
                    <Icon className={`w-3.5 h-3.5 ${color}`} />
                  </div>
                  <div>
                    <p className="text-xs text-white/70 font-medium leading-tight">{label}</p>
                    <p className="text-[10px] text-white/30 mt-0.5 font-mono">{time}</p>
                  </div>
                </div>
              ))}
            </div>
          </motion.div>

          {/* ── File Types widget ── */}
          <motion.div
            initial={{ opacity: 0, x: 20 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: 0.38 }}
            className="card p-5"
          >
            <p className="section-title">Supported Formats</p>
            <div className="grid grid-cols-5 gap-2">
              {[
                { type: 'PDF',  color: 'text-red-400',     bg: 'bg-red-500/10 border-red-500/20' },
                { type: 'DOCX', color: 'text-blue-400',    bg: 'bg-blue-500/10 border-blue-500/20' },
                { type: 'TXT',  color: 'text-slate-400',   bg: 'bg-white/5 border-white/10' },
                { type: 'PNG',  color: 'text-emerald-400', bg: 'bg-emerald-500/10 border-emerald-500/20' },
                { type: 'JPG',  color: 'text-[#D99F24]',  bg: 'bg-[#D99F24]/10 border-[#D99F24]/20' },
              ].map(({ type, color, bg }) => (
                <div key={type} className={`flex flex-col items-center gap-1 p-2 rounded-xl border ${bg} cursor-default`}>
                  <FileText className={`w-4 h-4 ${color}`} />
                  <span className={`text-[9px] font-mono font-bold ${color}`}>{type}</span>
                </div>
              ))}
            </div>
          </motion.div>
        </div>
      </div>
    </div>
  )
}
