import { useState, useRef, useEffect } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { useLocation } from 'react-router-dom'
import { Send, ChevronDown, ChevronUp, FileText, Cpu, ShieldCheck,
         AlertCircle, Loader2, Zap, Square,
         BookOpen, Briefcase, FlaskConical, Settings } from 'lucide-react'
import toast from 'react-hot-toast'
import { api } from '../api/client'
import type { QueryResponse, Source } from '../api/types'
import PipelineViz from '../components/PipelineViz'
import ExperimentBadge from '../components/ExperimentBadge'
import { ApiErrorState } from '../components/ApiState'
import { useApiResource } from '../hooks/useApiResource'

const STAGES = ['embed', 'faiss', 'bm25', 'merge', 'rerank', 'generate', 'done']

const STAGE_LABELS: Record<string, string> = {
  embed:    'Embedding query…',
  faiss:    'Semantic search (FAISS)…',
  bm25:     'Keyword search (BM25)…',
  merge:    'Merging & deduplicating…',
  rerank:   'Re-ranking chunks…',
  generate: 'Generating answer…',
  done:     'Complete',
}

const CORPUS_FILTERS = [
  { icon: BookOpen,    label: 'All Corpus' },
  { icon: Briefcase,   label: 'Contracts' },
  { icon: FlaskConical,label: 'Research' },
  { icon: FileText,    label: 'Technical' },
]

function answerText(answer: QueryResponse['answer']): string {
  return typeof answer === 'string'
    ? answer
    : Object.entries(answer).map(([model, text]) => `${model}: ${text}`).join('\n\n')
}

function ConfidenceBadge({ level, pct }: { level: string; pct: number }) {
  const color = level === 'HIGH'   ? 'text-emerald-400 border-emerald-500/30 bg-emerald-500/10'
              : level === 'MEDIUM' ? 'text-amber-400 border-amber-500/30 bg-amber-500/10'
              :                     'text-red-400 border-red-500/30 bg-red-500/10'
  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border text-xs font-semibold ${color}`}>
      <ShieldCheck className="w-3 h-3" />
      {level} · {pct}%
    </span>
  )
}

function SourceCard({ source, idx }: { source: Source; idx: number }) {
  return (
    <motion.div
      initial={{ opacity: 0, x: -10 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: idx * 0.05 }}
      className="flex items-start gap-3 px-4 py-3 rounded-xl bg-[#111318] border border-red-600/15 hover:border-[#D99F24]/30 transition-all"
    >
      <div className="w-6 h-6 rounded-full bg-[#D99F24]/10 border border-[#D99F24]/25 flex items-center justify-center flex-shrink-0 mt-0.5">
        <span className="text-[10px] font-bold text-[#D99F24]">{idx + 1}</span>
      </div>
      <div className="flex-1 min-w-0">
        <p className="text-xs font-medium text-white/80 truncate">{source.source}</p>
        <p className="text-[11px] text-white/35 mt-0.5">
          Page {source.page} · Score {source.score.toFixed(3)}
        </p>
      </div>
    </motion.div>
  )
}

export default function Query() {
  const [question, setQuestion] = useState('')
  const [loading, setLoading]   = useState(false)
  const [result, setResult]     = useState<QueryResponse | null>(null)
  const [activeStage, setActiveStage] = useState<string | undefined>()
  const [showSources, setShowSources] = useState(true)
  const [currentExp, setCurrentExp]   = useState('E1')
  const [requestError, setRequestError] = useState<string | null>(null)
  const [controller, setController] = useState<AbortController | null>(null)
  const [activeFilter, setActiveFilter] = useState(0)
  const textareaRef = useRef<HTMLTextAreaElement>(null)

  const location = useLocation()
  const { data: systemStatus, loading: statusLoading, error: statusError, reload: reloadStatus } =
    useApiResource(api.getStatus)

  // Pre-fill from navigation state (search hub on Dashboard)
  useEffect(() => {
    const state = location.state as { query?: string } | undefined
    if (state?.query) {
      setQuestion(state.query)
    }
  }, [location.state])

  const animateStages = async () => {
    for (const stage of STAGES.slice(0, -1)) {
      setActiveStage(stage)
      await new Promise(r => setTimeout(r, 600))
    }
  }

  const handleQuery = async () => {
    if (!question.trim()) return
    if (systemStatus && !systemStatus.index_ready) {
      setRequestError('No vector index is ready. Upload and process documents before asking a question.')
      return
    }
    const nextController = new AbortController()
    setLoading(true)
    setResult(null)
    setActiveStage(undefined)
    setRequestError(null)
    setController(nextController)
    try {
      void animateStages()
      const data = await api.query(question, nextController.signal)
      setResult(data)
      setCurrentExp(data.experiment || 'E1')
      setActiveStage('done')
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') return
      const message = error instanceof Error ? error.message : 'Query failed.'
      setRequestError(message)
      toast.error(message)
    } finally {
      setLoading(false)
      setController(null)
    }
  }

  const cancelQuery = () => controller?.abort()

  const handleKey = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      void handleQuery()
    }
  }

  return (
    <div className="w-full flex flex-col gap-6">

      {/* ── Page Header ── */}
      <motion.div initial={{ opacity: 0, y: -10 }} animate={{ opacity: 1, y: 0 }} className="flex items-center gap-4">
        <div className="w-1 h-8 rounded-full bg-gradient-to-b from-red-500 to-red-700 shadow-red-glow flex-shrink-0" />
        <div>
          <p className="text-xs font-bold text-[#D99F24] uppercase tracking-widest font-mono">RAG Interface</p>
          <h2 className="text-2xl font-extrabold text-white tracking-tight">AI Chat</h2>
          <div className="h-px w-20 bg-gradient-to-r from-[#D99F24]/50 to-transparent mt-1" />
        </div>
      </motion.div>

      {/* ── Alerts ── */}
      {statusError && (
        <div className="card">
          <ApiErrorState error={statusError} onRetry={() => void reloadStatus()} />
        </div>
      )}
      {!statusLoading && systemStatus && !systemStatus.index_ready && (
        <div className="card border-amber-500/30 bg-amber-500/5 p-4">
          <div className="flex items-start gap-3">
            <AlertCircle className="mt-0.5 h-5 w-5 flex-shrink-0 text-amber-400" />
            <div>
              <p className="text-sm font-semibold text-amber-400">Knowledge base not ready</p>
              <p className="mt-1 text-xs text-white/50">
                Upload documents and choose Process All before sending a query.
              </p>
            </div>
          </div>
        </div>
      )}
      {requestError && !loading && (
        <div className="rounded-xl border border-red-500/30 bg-red-500/5 px-4 py-3 text-sm text-red-400" role="alert">
          {requestError}
        </div>
      )}

      {/* ── Corpus Options Bar ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.08 }}
        className="bg-[#0C0D12] border border-red-600/30 rounded-xl p-4 flex items-center justify-between shadow-red-glow"
      >
        <div className="flex items-center gap-1">
          <p className="text-xs font-bold text-[#D99F24] uppercase tracking-widest mr-3">OPTIONS:</p>
          {CORPUS_FILTERS.map(({ icon: Icon, label }, idx) => (
            <button
              key={label}
              onClick={() => setActiveFilter(idx)}
              className={`flex flex-col items-center gap-1.5 px-4 py-2 rounded-xl transition-all text-center ${
                activeFilter === idx
                  ? 'bg-[#D99F24]/10 border border-[#D99F24]/40 text-[#D99F24]'
                  : 'text-white/40 hover:text-white/70 hover:bg-white/5 border border-transparent'
              }`}
            >
              <Icon className="w-5 h-5" />
              <span className="text-[10px] font-mono">{label}</span>
            </button>
          ))}
        </div>
        <button className="flex items-center gap-2 px-3 py-1.5 rounded-xl border border-white/10 text-xs text-slate-400 hover:text-white hover:border-red-500/30 transition-all">
          <Settings className="w-3.5 h-3.5" /> Settings
        </button>
      </motion.div>

      {/* ── Query Input ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.15 }}
        className="bg-[#0C0D12] border border-red-600/40 focus-within:border-red-500/70 focus-within:shadow-red-glow rounded-xl p-3 transition-all"
      >
        <div className="flex gap-3 items-end">
          <textarea
            ref={textareaRef}
            id="query-input"
            value={question}
            onChange={e => setQuestion(e.target.value)}
            onKeyDown={handleKey}
            placeholder="Ask a question about your documents… (Enter to send)"
            rows={3}
            className="flex-1 bg-transparent border-0 outline-none text-white placeholder-white/25 resize-none font-sans text-sm leading-relaxed"
            disabled={loading}
          />
          {loading ? (
            <motion.button
              type="button"
              onClick={cancelQuery}
              className="flex items-center gap-2 px-4 py-3 rounded-xl border border-white/10 text-white/50 hover:text-white hover:border-red-500/40 self-stretch flex-shrink-0 transition-all"
            >
              <Square className="h-4 w-4 fill-current" />
            </motion.button>
          ) : (
            <motion.button
              type="button"
              id="query-submit-btn"
              whileTap={{ scale: 0.95 }}
              onClick={() => void handleQuery()}
              disabled={!question.trim() || statusLoading || Boolean(statusError) || Boolean(systemStatus && !systemStatus.index_ready)}
              className="bg-gradient-to-r from-red-900 via-red-700 to-red-950 border border-red-400/60 shadow-red-glow p-3 rounded-xl self-stretch flex-shrink-0 flex items-center justify-center disabled:opacity-40 disabled:cursor-not-allowed transition-all hover:shadow-red-glow-lg"
            >
              <Send className="w-5 h-5 text-[#D99F24]" />
            </motion.button>
          )}
        </div>

        {loading && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            className="mt-2 flex items-center gap-2 text-xs text-[#D99F24]/70"
          >
            <Zap className="w-3 h-3 animate-pulse" />
            {activeStage ? STAGE_LABELS[activeStage] : 'Processing…'}
          </motion.div>
        )}
      </motion.div>

      {/* ── Pipeline live view ── */}
      <motion.div
        initial={{ opacity: 0, y: 10 }}
        animate={{ opacity: 1, y: 0 }}
        transition={{ delay: 0.2 }}
        className="card p-5"
      >
        <div className="flex items-center justify-between mb-4">
          <p className="text-xs font-semibold text-white/40 uppercase tracking-widest">
            {loading && activeStage ? STAGE_LABELS[activeStage] : 'Pipeline'}
          </p>
          <ExperimentBadge exp={currentExp} />
        </div>
        <PipelineViz
          experiment={currentExp}
          activeStage={loading ? activeStage : undefined}
          status={loading ? 'running' : result ? 'done' : 'idle'}
        />
      </motion.div>

      {/* ── Results ── */}
      <AnimatePresence mode="wait">
        {result && (
          <motion.div
            key="results"
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0 }}
            className="space-y-4"
          >
            {/* Meta bar */}
            <div className="flex flex-wrap items-center gap-3 px-1">
              <ExperimentBadge exp={result.experiment} />
              <span className="badge badge-sky">
                <Zap className="w-3 h-3" />{result.latency}s
              </span>
              <span className="badge border border-white/10 text-white/40">
                {result.retrieved} retrieved → {result.final} final
              </span>
              {result.confidence_level && result.confidence_percentage !== undefined && (
                <ConfidenceBadge level={result.confidence_level} pct={result.confidence_percentage} />
              )}
            </div>

            {/* Answer Card */}
            <div className="card p-6 border-l-2 border-red-500/60">
              <div className="flex items-center gap-2 mb-4">
                <Cpu className="w-4 h-4 text-[#D99F24]" />
                <span className="text-xs font-semibold text-[#D99F24] uppercase tracking-widest">Answer</span>
              </div>
              <p className="text-white/85 leading-relaxed text-sm whitespace-pre-wrap">
                {answerText(result.answer)}
              </p>
            </div>

            {/* Sources drawer */}
            <div className="card overflow-hidden">
              <button
                onClick={() => setShowSources(v => !v)}
                className="w-full flex items-center justify-between px-6 py-4 hover:bg-red-950/10 transition-colors duration-200"
              >
                <div className="flex items-center gap-2">
                  <FileText className="w-4 h-4 text-[#D99F24]/60" />
                  <span className="text-sm font-semibold text-white/70">
                    Sources ({result.sources.length})
                  </span>
                </div>
                {showSources
                  ? <ChevronUp className="w-4 h-4 text-white/30" />
                  : <ChevronDown className="w-4 h-4 text-white/30" />
                }
              </button>
              <div className="border-t border-red-600/15" />

              <AnimatePresence>
                {showSources && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={{ duration: 0.25 }}
                    className="overflow-hidden"
                  >
                    <div className="px-6 pb-5 pt-4 grid gap-2">
                      {result.sources.length === 0 ? (
                        <p className="text-xs text-white/30 py-4 text-center">No sources available</p>
                      ) : result.sources.map((src, i) => (
                        <SourceCard key={i} source={src} idx={i} />
                      ))}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* ── Empty state ── */}
      {!result && !loading && (
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.4 }}
          className="flex-1 flex flex-col items-center justify-center gap-4 text-white/20 py-16"
        >
          <div className="w-16 h-16 rounded-full border border-red-600/20 bg-red-950/10 flex items-center justify-center">
            <Send className="w-6 h-6 text-[#D99F24]/40" />
          </div>
          <p className="text-sm">Start a conversation to get helpful answers</p>
        </motion.div>
      )}
    </div>
  )
}
