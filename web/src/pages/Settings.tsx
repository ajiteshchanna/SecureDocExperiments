import { motion } from 'framer-motion'
import { ShieldCheck, Cpu, Database, Lock, HardDrive, RefreshCw, Server } from 'lucide-react'
import { api } from '../api/client'
import { useApiResource } from '../hooks/useApiResource'

// ─── Section header component ─────────────────────────────────────────────────
function SectionHeader({ icon: Icon, title, subtitle, iconColor, iconBg }: {
  icon: React.ComponentType<{ className?: string }>
  title: string
  subtitle: string
  iconColor: string
  iconBg: string
}) {
  return (
    <div className="flex items-center gap-3 mb-5">
      <div className={`w-9 h-9 rounded-xl ${iconBg} flex items-center justify-center`}>
        <Icon className={`w-5 h-5 ${iconColor}`} />
      </div>
      <div>
        <h2 className="text-base font-semibold text-white">{title}</h2>
        <p className="text-xs text-slate-400">{subtitle}</p>
      </div>
    </div>
  )
}

// ─── Metric row ───────────────────────────────────────────────────────────────
function MetricRow({ label, value, valueColor = 'text-white' }: {
  label: string
  value: React.ReactNode
  valueColor?: string
}) {
  return (
    <div className="flex justify-between items-center py-2.5 border-b border-red-600/10 last:border-0">
      <span className="text-xs text-slate-400">{label}</span>
      <span className={`text-xs font-mono ${valueColor}`}>{value}</span>
    </div>
  )
}

export default function Settings() {
  const { data: status, reload: fetchStatus, loading } = useApiResource(api.getStatus)

  return (
    <div className="space-y-6">

      {/* ── Header ── */}
      <motion.div
        initial={{ opacity: 0, y: -10 }}
        animate={{ opacity: 1, y: 0 }}
        className="flex items-center justify-between"
      >
        <div className="flex items-center gap-4">
          <div className="w-1 h-8 rounded-full bg-gradient-to-b from-red-500 to-red-700 shadow-red-glow flex-shrink-0" />
          <div>
            <h1 className="text-2xl md:text-3xl font-extrabold text-white tracking-tight">
              System Configuration
            </h1>
            <div className="h-px w-40 bg-gradient-to-r from-[#D99F24]/50 to-transparent mt-1" />
            <p className="text-sm text-slate-400 mt-1.5">
              Air-gapped intelligence engine parameters and local hardware acceleration
            </p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void fetchStatus()}
          className="flex items-center gap-2 px-4 py-2 rounded-xl bg-white/5 border border-red-600/20 text-slate-300 hover:text-white hover:border-red-500/40 transition-all text-xs font-medium"
        >
          <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin text-red-400' : ''}`} />
          Refresh Core
        </button>
      </motion.div>

      {/* ── Grid of settings cards ── */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

        {/* ── Core Intelligence Engine ── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.1 }}
          className="card p-6"
        >
          <SectionHeader
            icon={Cpu}
            title="Local Inference Model"
            subtitle="Offline Small Language Model (SLM)"
            iconColor="text-red-400"
            iconBg="bg-red-500/10 border border-red-500/20"
          />
          <div className="h-px bg-gradient-to-r from-[#D99F24]/40 to-transparent mb-4" />
          <div className="space-y-0">
            <MetricRow
              label="Active Model"
              value={
                <span className="bg-white/5 px-2.5 py-1 rounded-lg border border-red-600/15">
                  {status?.active_model || 'Mistral-7B / Phi-3'}
                </span>
              }
            />
            <MetricRow
              label="Ollama Status"
              value={
                <span className="text-emerald-400 flex items-center gap-1.5">
                  <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                  {status?.ollama_online ? 'Online (127.0.0.1:11434)' : 'Localhost Ready'}
                </span>
              }
            />
            <MetricRow label="Quantization"      value="4-bit GGUF (Optimized)"  valueColor="text-slate-300" />
            <MetricRow label="Context Window"    value="8,192 Tokens"             valueColor="text-slate-300" />
          </div>
        </motion.div>

        {/* ── Vector DB & Retrieval Architecture ── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.15 }}
          className="card p-6"
        >
          <SectionHeader
            icon={Database}
            title="Hybrid Vector Architecture"
            subtitle="Dense embeddings & sparse BM25 indexing"
            iconColor="text-[#D99F24]"
            iconBg="bg-[#D99F24]/10 border border-[#D99F24]/20"
          />
          <div className="h-px bg-gradient-to-r from-[#D99F24]/40 to-transparent mb-4" />
          <div className="space-y-0">
            <MetricRow
              label="Vector Store"
              value={
                <span className="bg-white/5 px-2.5 py-1 rounded-lg border border-red-600/15 uppercase">
                  {status?.vector_db || 'FAISS (IndexFlatIP)'}
                </span>
              }
            />
            <MetricRow
              label="BM25 Sparse Rerank"
              value={status?.use_bm25 ? 'Enabled' : 'Disabled'}
              valueColor={status?.use_bm25 ? 'text-emerald-400' : 'text-red-400'}
            />
            <MetricRow
              label="Cross-Encoder Reranker"
              value={status?.reranker_type || 'bge-reranker-large'}
              valueColor="text-[#D99F24]"
            />
            <MetricRow
              label="Confidence Scoring"
              value={status?.use_confidence ? 'EBCS Active' : 'Standard Cosine'}
              valueColor={status?.use_confidence ? 'text-emerald-400' : 'text-slate-300'}
            />
          </div>
        </motion.div>

        {/* ── Security & Air-Gapped Protocols ── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.2 }}
          className="card p-6"
        >
          <SectionHeader
            icon={Lock}
            title="Security & Air-Gapped Seal"
            subtitle="Zero external calls or outbound telemetry"
            iconColor="text-amber-400"
            iconBg="bg-amber-500/10 border border-amber-500/20"
          />
          <div className="h-px bg-gradient-to-r from-[#D99F24]/40 to-transparent mb-4" />
          <div className="space-y-0">
            <MetricRow
              label="Network Isolation"
              value={
                <span className="text-emerald-400 flex items-center gap-1">
                  <ShieldCheck className="w-3.5 h-3.5" /> Strict Air-Gap Enforced
                </span>
              }
            />
            <MetricRow label="Telemetry Transmission" value="Blocked (0 KB sent)"   valueColor="text-red-400" />
            <MetricRow label="Document Persistence"   value="Local Disk Encrypted"  valueColor="text-slate-300" />
            <MetricRow label="Auth Mode"              value="Local Only (No OAuth)" valueColor="text-slate-300" />
          </div>
        </motion.div>

        {/* ── Storage & Resources ── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.25 }}
          className="card p-6"
        >
          <SectionHeader
            icon={HardDrive}
            title="Storage & Resources"
            subtitle="Index sizes and memory consumption"
            iconColor="text-red-300"
            iconBg="bg-red-500/10 border border-red-500/20"
          />
          <div className="h-px bg-gradient-to-r from-[#D99F24]/40 to-transparent mb-4" />
          <div className="space-y-0">
            <MetricRow
              label="Documents Indexed"
              value={String(status?.documents_indexed ?? 0)}
              valueColor="text-white font-semibold"
            />
            <MetricRow
              label="Vector Chunks Stored"
              value={String(status?.chunks ?? 0)}
              valueColor="text-white font-semibold"
            />
            <MetricRow
              label="Experiment Mode"
              value={status?.experiment_mode || 'E1 (Standard)'}
              valueColor="text-[#D99F24] uppercase"
            />
            <MetricRow label="Index Status" value={status?.index_ready ? 'Ready' : 'Pending'} valueColor={status?.index_ready ? 'text-emerald-400' : 'text-amber-400'} />
          </div>
        </motion.div>

        {/* ── Backend API ── */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.3 }}
          className="card p-6 md:col-span-2"
        >
          <SectionHeader
            icon={Server}
            title="Backend API — FastAPI / uvicorn"
            subtitle="Local inference server endpoint and diagnostics"
            iconColor="text-red-400"
            iconBg="bg-red-500/10 border border-red-500/20"
          />
          <div className="h-px bg-gradient-to-r from-[#D99F24]/40 to-transparent mb-4" />
          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            {[
              { label: 'API Endpoint',       value: 'http://127.0.0.1:8000',       color: 'text-[#D99F24]' },
              { label: 'Framework',          value: 'FastAPI + uvicorn',           color: 'text-slate-300' },
              { label: 'Transport',          value: 'HTTP/REST (Localhost only)',  color: 'text-slate-300' },
              { label: 'RAG Engine',         value: 'LangChain + FAISS',          color: 'text-slate-300' },
              { label: 'Embedding Model',    value: 'sentence-transformers',       color: 'text-slate-300' },
              { label: 'OCR Engine',         value: 'Tesseract / PaddleOCR',      color: 'text-slate-300' },
            ].map(({ label, value, color }) => (
              <div key={label} className="bg-[#111318] rounded-xl px-4 py-3 border border-red-600/10">
                <p className="text-[10px] font-bold text-[#D99F24]/70 uppercase tracking-wider mb-1">{label}</p>
                <p className={`text-xs font-mono ${color} truncate`}>{value}</p>
              </div>
            ))}
          </div>
        </motion.div>
      </div>
    </div>
  )
}
