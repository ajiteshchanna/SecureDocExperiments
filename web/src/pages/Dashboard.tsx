import { useEffect, useState } from 'react'
import { motion } from 'framer-motion'
import { FileText, Layers, Cpu, FlaskConical, ShieldCheck, Database,
         RefreshCw, Wifi, WifiOff } from 'lucide-react'
import StatCard from '../components/StatCard'
import PipelineViz from '../components/PipelineViz'
import ExperimentBadge from '../components/ExperimentBadge'

interface StatusData {
  documents_indexed:  number
  chunks:             number
  index_ready:        boolean
  slm_ready:          boolean
  ollama_online:      boolean
  experiment_mode:    string
  experiment_name:    string
  active_model:       string
  use_bm25:           boolean
  use_reranker:       boolean
  use_confidence:     boolean
  use_mistral:        boolean
  reranker_type:      string
  vector_db:          string
  version:            string
}

export default function Dashboard() {
  const [status, setStatus] = useState<StatusData | null>(null)
  const [loading, setLoading] = useState(true)
  const [refreshing, setRefreshing] = useState(false)

  const fetchStatus = async () => {
    setRefreshing(true)
    try {
      const res = await fetch('/api/status')
      const data = await res.json()
      setStatus(data)
    } catch {
      setStatus(null)
    } finally {
      setLoading(false)
      setRefreshing(false)
    }
  }

  useEffect(() => {
    fetchStatus()
    const id = setInterval(fetchStatus, 15000)
    return () => clearInterval(id)
  }, [])

  if (loading) {
    return (
      <div className="p-8">
        <div className="grid grid-cols-2 md:grid-cols-3 gap-4 mb-8">
          {[...Array(6)].map((_, i) => (
            <div key={i} className="skeleton h-28 rounded-xl" />
          ))}
        </div>
        <div className="skeleton h-32 rounded-xl" />
      </div>
    )
  }

  const flags = [
    { label: 'BM25',       active: status?.use_bm25      },
    { label: 'Reranker',   active: status?.use_reranker   },
    { label: 'EBCS',       active: status?.use_confidence },
    { label: 'Mistral',    active: status?.use_mistral    },
  ]

  return (
    <div className="p-6 md:p-8 min-h-screen">
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex items-center justify-between mb-8"
      >
        <div>
          <p className="section-title">Overview</p>
          <h2 className="text-2xl font-bold text-white">Dashboard</h2>
        </div>
        <div className="flex items-center gap-3">
          {/* Connection status */}
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-full border border-border-subtle bg-bg-secondary text-xs">
            {status?.ollama_online
              ? <><Wifi className="w-3 h-3 text-accent-sky" /><span className="text-accent-sky">Ollama Online</span></>
              : <><WifiOff className="w-3 h-3 text-accent-red" /><span className="text-accent-red">Ollama Offline</span></>
            }
          </div>

          <motion.button
            whileTap={{ scale: 0.95 }}
            onClick={fetchStatus}
            disabled={refreshing}
            className="p-2 rounded-xl border border-border-subtle bg-bg-secondary
                       text-white/40 hover:text-white hover:border-accent-sky/30
                       transition-all duration-200"
          >
            <RefreshCw className={`w-4 h-4 ${refreshing ? 'animate-spin' : ''}`} />
          </motion.button>
        </div>
      </motion.div>

      {/* Stat Cards */}
      <div className="grid grid-cols-2 md:grid-cols-3 gap-4 mb-8">
        <StatCard
          title="Documents"
          value={status?.documents_indexed ?? 0}
          icon={<FileText className="w-4 h-4" />}
          accent="sky"
          delay={0}
        />
        <StatCard
          title="Chunks"
          value={status?.chunks ?? 0}
          icon={<Layers className="w-4 h-4" />}
          accent="sky"
          delay={0.1}
        />
        <StatCard
          title="Active Model"
          value={status?.active_model ?? '—'}
          icon={<Cpu className="w-4 h-4" />}
          accent="yellow"
          animate={false}
          delay={0.2}
        />
        <StatCard
          title="Experiment"
          value={status?.experiment_mode ?? '—'}
          icon={<FlaskConical className="w-4 h-4" />}
          accent="yellow"
          animate={false}
          sub={status?.experiment_name}
          delay={0.3}
        />
        <StatCard
          title="Vector DB"
          value={status?.vector_db?.toUpperCase() ?? 'FAISS'}
          icon={<Database className="w-4 h-4" />}
          accent="sky"
          animate={false}
          delay={0.4}
        />
        <StatCard
          title="Index Status"
          value={status?.index_ready ? 'Ready' : 'Pending'}
          icon={<ShieldCheck className="w-4 h-4" />}
          accent={status?.index_ready ? 'green' : 'red'}
          animate={false}
          delay={0.5}
        />
      </div>

      {/* Pipeline Visualization */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.4 }}
        className="card p-6 mb-6"
      >
        <div className="flex items-center justify-between mb-6">
          <div>
            <p className="section-title">Active Pipeline</p>
            <h3 className="text-base font-semibold text-white">
              Experiment {status?.experiment_mode ?? 'E1'}
            </h3>
          </div>
          <ExperimentBadge exp={status?.experiment_mode ?? 'E1'} active />
        </div>
        <PipelineViz experiment={status?.experiment_mode ?? 'E1'} status="idle" />
      </motion.div>

      {/* Feature Flags */}
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.5 }}
        className="card p-6"
      >
        <p className="section-title mb-4">Pipeline Flags</p>
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
          {flags.map(({ label, active }) => (
            <div
              key={label}
              className={`flex items-center gap-2.5 px-4 py-3 rounded-xl border transition-all duration-300 ${
                active
                  ? 'border-accent-sky/30 bg-accent-sky/5 text-accent-sky'
                  : 'border-border-subtle bg-bg-elevated text-white/25'
              }`}
            >
              <div className={`w-2 h-2 rounded-full ${active ? 'bg-accent-sky' : 'bg-white/15'}`} />
              <span className="text-sm font-medium">{label}</span>
              <span className={`ml-auto text-[10px] font-mono ${active ? 'text-accent-sky/70' : 'text-white/20'}`}>
                {active ? 'ON' : 'OFF'}
              </span>
            </div>
          ))}
        </div>

        {/* Reranker type */}
        {status?.use_reranker && (
          <div className="mt-3 px-4 py-2 rounded-lg bg-bg-elevated border border-border-subtle">
            <span className="text-xs text-white/30">Reranker: </span>
            <span className="text-xs font-mono text-accent-sky">{status.reranker_type}</span>
          </div>
        )}
      </motion.div>
    </div>
  )
}
